# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""External msprof/msprof op driver for the installed binary. No nested profiler."""

import argparse
import ctypes
import hashlib
import json
import logging
import os
from pathlib import Path
import sys
import time

logger = logging.getLogger(__name__)
if not logger.handlers:
    logger.addHandler(logging.StreamHandler(sys.stdout))
logger.setLevel(logging.INFO)
logger.propagate = False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=1, help="physical NPU id")
    parser.add_argument(
        "--tokens",
        type=int,
        nargs="+",
        default=[96],
        help="one or more positive token counts",
    )
    parser.add_argument("--quant", type=int, choices=(0, 1), default=0)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    if args.repeat < 1 or args.warmup < 0 or min(args.tokens) < 1:
        parser.error("tokens/repeat must be positive and warmup nonnegative")
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = str(args.device)
    import torch
    import torch_npu  # noqa: F401  Registers the torch.npu backend used below.
    import pypto_gym
    from bench_mega_mhc_pypto_t96_binary import device_processes

    sys.path.insert(0, str(Path(__file__).resolve().parent / "assets"))
    from mega_mhc_pypto_golden_cpu import make_inputs, mega_mhc_pypto_golden_cpu
    from mega_mhc_pypto_precision_compare import assert_outputs

    logger.info("PROFILE_INIT %s %s", pypto_gym.__file__, args.quant)
    torch.set_num_threads(4)
    torch.npu.set_device(0)
    torch.npu.set_device_limit(0, cube_num=28, vector_num=56)
    torch.npu.set_stream_limit(torch.npu.current_stream(), cube_num=28, vector_num=56)
    acl = ctypes.CDLL("libascendcl.so")
    acl.aclrtSetOpExecuteTimeOutWithMs.argtypes = [ctypes.c_uint32]
    if acl.aclrtSetOpExecuteTimeOutWithMs(3000) != 0:
        raise RuntimeError("aclrtSetOpExecuteTimeOutWithMs(3000) failed")
    pypto_gym.load()
    # empty() introduces no AI Core task before the three prefill operators.
    buf = torch.empty(256 * 1024 * 1024 // 4, dtype=torch.float32, device="npu")
    temp = torch.empty_like(buf)
    allowed = {os.getpid()}
    parent = os.getppid()
    for _ in range(20):
        try:
            process = Path("/proc") / str(parent)
            command = (process / "cmdline").read_bytes().replace(b"\0", b" ")
            if b"msprof" in command or b"msopprof" in command:
                allowed.add(parent)
            parent = int((process / "stat").read_text().rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError):
            break
        if parent <= 1:
            break
    results = []
    fused_launches = 0
    for tokens in args.tokens:
        cpu = make_inputs(tokens, 5120, seed=2122)
        expected = mega_mhc_pypto_golden_cpu(*cpu, quant_mode=args.quant)
        inputs = tuple(value.to("npu") for value in cpu)
        # Require a quiet window before sampling; no occupied-device data is accepted.
        deadline = time.monotonic() + 10
        quiet_since = None
        while True:
            before = device_processes(args.device)
            now = time.monotonic()
            if before - allowed:
                quiet_since = None
            elif quiet_since is None:
                quiet_since = now
            elif now - quiet_since >= 0.5:
                break
            if now >= deadline:
                raise RuntimeError(
                    f"nonexclusive NPU before capture: {before - allowed}"
                )
            time.sleep(0.02)
        logger.info("PROFILE_LAUNCH %s", args.warmup + args.repeat)
        for _ in range(args.warmup + args.repeat):
            torch.add(buf, 0.125, out=temp)
            torch.mul(temp, 0.5, out=buf)
            torch.add(buf, 0.25, out=temp)
            outputs = torch.ops.pypto_gym.mega_mhc_pypto(*inputs, quant_mode=args.quant)
        torch.npu.synchronize()
        after = device_processes(args.device)
        if after - allowed:
            raise RuntimeError(f"nonexclusive NPU after capture: {after - allowed}")
        accuracy = assert_outputs(outputs, expected)
        for original, value in zip(cpu, inputs):
            torch.testing.assert_close(original, value.cpu(), rtol=0, atol=0)
        if any(
            name == "pypto_pro" or name.startswith("pypto_pro.") for name in sys.modules
        ):
            raise RuntimeError("runtime imported JIT compiler")
        prefix = Path(os.environ["ASCEND_HOME_PATH"]).resolve()
        obj = next(
            (
                prefix
                / "opp/vendors/pypto_gym/op_impl/ai_core/tbe/kernel/ascend950/mega_mhc_pypto"
            ).glob("*.o")
        )
        result = dict(
            shape=[tokens, 5120],
            quant_mode=args.quant,
            warmup=args.warmup,
            measured_repeats=args.repeat,
            total_fused_launches=args.warmup + args.repeat,
            first_fused_call_in_process=(fused_launches == 0),
            fused_launches_before_case=fused_launches,
            physical_device=args.device,
            max_cube=28,
            max_vector=56,
            prefill=dict(
                buffer_MiB=256, ops=["add", "mul", "add"], before_every_launch=True
            ),
            accuracy=accuracy,
            installed_package=pypto_gym.__file__,
            installed_binary=str(obj),
            binary_sha256=hashlib.sha256(obj.read_bytes()).hexdigest(),
            exclusive_before=sorted(before),
            exclusive_after=sorted(after),
            pid=os.getpid(),
        )
        results.append(result)
        fused_launches += args.warmup + args.repeat
    result = results[0] if len(results) == 1 else dict(cases=results)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(result, indent=2) + "\n")
    logger.info("PROFILE_PASS")


if __name__ == "__main__":
    main()
