# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Measure the installed Torch -> ACLNN binary with a cold L2 before every call."""

import argparse
import csv
import ctypes
import hashlib
import json
import logging
import os
from pathlib import Path
import statistics
import sys

logger = logging.getLogger(__name__)
if not logger.handlers:
    logger.addHandler(logging.StreamHandler(sys.stdout))
logger.setLevel(logging.INFO)
logger.propagate = False


def device_processes(device):
    class Parameter(ctypes.Structure):
        _fields_ = [
            (name, ctypes.c_uint)
            for name in ("owner_type", "owner_id", "resource_type", "tsid")
        ]
        _fields_.append(("reserve", ctypes.c_uint * 8))

    class Info(ctypes.Structure):
        _fields_ = [
            ("buf_len", ctypes.c_uint),
            ("buf", ctypes.c_void_p),
            ("reserve", ctypes.c_uint * 8),
        ]

    driver = ctypes.CDLL("/usr/local/Ascend/driver/lib64/driver/libdrvdsmi_host.so")
    values = (ctypes.c_int * 64)()
    parameter = Parameter(2, 0, 8, 0)
    info = Info(ctypes.sizeof(values), ctypes.addressof(values))
    result = driver.dsmi_get_resource_info(
        device, ctypes.byref(parameter), ctypes.byref(info)
    )
    if result:
        raise RuntimeError(f"device process query failed: {result}")
    return {pid for pid in list(values)[: info.buf_len // 4] if pid > 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=1, help="physical NPU id")
    parser.add_argument("--quant", type=int, choices=(0, 1), default=0)
    parser.add_argument("--repeat", type=int, default=40)
    parser.add_argument("--flush-mb", type=int, default=256)
    parser.add_argument("--seed", type=int, default=2122)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeat < 1 or args.flush_mb < 256:
        parser.error("repeat must be positive and flush-mb must be >=256")
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = str(args.device)
    import torch
    import torch_npu
    import pypto_gym

    sys.path.insert(0, str(Path(__file__).resolve().parent / "assets"))
    from mega_mhc_pypto_golden_cpu import make_inputs, mega_mhc_pypto_golden_cpu
    from mega_mhc_pypto_precision_compare import assert_outputs

    logger.info("INSTALLED_PACKAGE %s", pypto_gym.__file__)
    torch.set_num_threads(4)
    torch.npu.set_device(0)
    torch.npu.set_device_limit(0, cube_num=28, vector_num=56)
    torch.npu.set_stream_limit(torch.npu.current_stream(), cube_num=28, vector_num=56)
    acl = ctypes.CDLL("libascendcl.so")
    acl.aclrtSetOpExecuteTimeOutWithMs.argtypes = [ctypes.c_uint32]
    if acl.aclrtSetOpExecuteTimeOutWithMs(3000) != 0:
        raise RuntimeError("aclrtSetOpExecuteTimeOutWithMs(3000) failed")
    pypto_gym.load()
    cpu = make_inputs(96, 5120, seed=args.seed)
    expected = mega_mhc_pypto_golden_cpu(*cpu, quant_mode=args.quant)
    inputs = tuple(value.to("npu") for value in cpu)

    def run():
        return torch.ops.pypto_gym.mega_mhc_pypto(*inputs, quant_mode=args.quant)

    # Runtime execution must use the installed binary; importing a DSL module here is forbidden.
    outputs = run()
    torch.npu.synchronize()
    assert_outputs(outputs, expected)
    buf = torch.ones(
        args.flush_mb * 1024 * 1024 // 4, dtype=torch.float32, device="npu"
    )
    temp = torch.empty_like(buf)

    def prefill():
        torch.add(buf, 0.125, out=temp)
        torch.mul(temp, 0.5, out=buf)
        torch.add(buf, 0.25, out=temp)

    for _ in range(5):
        prefill()
        run()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, capture_error_mode="relaxed"):
        prefill()
        outputs = run()
    for _ in range(5):
        graph.replay()
    torch.npu.synchronize()
    if device_processes(args.device) != {os.getpid()}:
        raise RuntimeError("device is not exclusive before profiling")
    args.output.mkdir(parents=True, exist_ok=True)
    config = torch_npu.profiler._ExperimentalConfig(
        export_type=[torch_npu.profiler.ExportType.Text],
        profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
        aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
    )
    with torch_npu.profiler.profile(
        activities=[torch_npu.profiler.ProfilerActivity.NPU],
        experimental_config=config,
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(args.output)),
    ):
        for _ in range(args.repeat):
            graph.replay()
        torch.npu.synchronize()
    if device_processes(args.device) != {os.getpid()}:
        raise RuntimeError("device is not exclusive after profiling")
    if any(
        name == "pypto_pro" or name.startswith("pypto_pro.") for name in sys.modules
    ):
        raise RuntimeError("runtime imported JIT compiler")
    accuracy = assert_outputs(outputs, expected)
    for original, value in zip(cpu, inputs):
        torch.testing.assert_close(value.cpu(), original, atol=0, rtol=0)
    path = max(args.output.rglob("kernel_details.csv"), key=lambda p: p.stat().st_mtime)
    with path.open() as file:
        rows = [
            row
            for row in csv.DictReader(file)
            if "megamhc" in row["Name"].replace("_", "").lower()
        ]
    if len(rows) != args.repeat:
        raise RuntimeError(f"expected {args.repeat} fused launches, got {len(rows)}")
    if max(int(row["Block Num"]) for row in rows) > 28:
        raise RuntimeError("kernel Block Num exceeds 28")
    duration = [float(row["Duration(us)"]) for row in rows]
    prefix = Path(os.environ["ASCEND_HOME_PATH"]).resolve()
    vendor = prefix / "opp/vendors/pypto_gym"
    files = [
        p
        for p in vendor.rglob("*")
        if p.is_file() and (p.suffix in (".so", ".o", ".json") or "tiling" in p.name)
    ]
    result = dict(
        shape=[96, 5120],
        quant_mode=args.quant,
        samples=len(rows),
        mean_us=statistics.mean(duration),
        min_us=min(duration),
        max_us=max(duration),
        physical_device=args.device,
        device_limit=dict(cube=28, vector=56),
        max_mix_blocks=max(int(row["Block Num"]) for row in rows),
        prefill=dict(
            torch_ops=["add", "mul", "add"],
            buffer_MiB=args.flush_mb,
            before_every_call=True,
        ),
        execution="installed Torch -> ACLNN -> precompiled kernel; no JIT",
        installed_python=pypto_gym.__file__,
        profile_csv=str(path.resolve()),
        accuracy=accuracy,
        installed_artifacts={
            str(p.relative_to(prefix)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in files
        },
    )
    (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    logger.info(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
