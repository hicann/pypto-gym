#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Reproducible cold-L2 performance harness for attn_prologue_pypto.

Protocol (validated on Ascend 950PR, see README "性能定位"):
- cold L2: before EVERY measured launch, a 128 MB uint8 `add_(1)` write
  stream runs and the host synchronizes, so L2 holds only dirty flush
  lines and all operand reads come from HBM (64/256/512 MB flushes were
  verified equivalent; a pure-read `sum()` flush is equivalent too).
- warmup: 3 unmeasured launches per mode first (clock ramp).
- timing: msopprof `OpBasicInfo` Task Duration (hardware counter).  The
  `torch.npu.Event` method is NOT used for reporting: it brackets the host
  launch path (tiling/allocation/enqueue) and inflates ~2x under host load.
- back-to-back launches overlap on the device: never issue measured runs
  without a synchronize between them (contaminates neighbouring kernels).

Acquire (hardware timing, W8 then W4, 2*(warmup+reps) matching launches):

    msprof op --aic-metrics=PipeUtilization \\
        --kernel-name='*AttnProloguePypto*' \\
        --launch-count=106 --launch-skip-before-match=0 --warm-up=0 \\
        --output=$OUT \\
        python bench_perf.py --t 96 --warmup 3 --reps 50

Parse (skips the warmup launches, reports mean/median/min/p90 per mode):

    python bench_perf.py --parse $OUT

Without msprof the runner still executes the same call sequence for smoke
testing; add --events for device-event timings (host-polluted, never use
them for performance numbers).
"""

from __future__ import annotations

import argparse
import importlib.util
import logging
import os
import statistics
import sys

logger = logging.getLogger(__name__)
if not logger.handlers:
    logger.addHandler(logging.StreamHandler(sys.stdout))
logger.setLevel(logging.INFO)
logger.propagate = False

OP_ROOT = os.path.dirname(os.path.abspath(__file__))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def build_args(t: int, flush_mb: int):
    """Per-case operand tuples for W8A8 and A8W4(grid) plus the flush buffer."""
    import torch
    import torch_npu  # noqa: F401
    import pypto_gym

    pypto_gym.load()
    op = torch.ops.pypto_gym.attn_prologue_pypto

    tst = _load(
        "apt_bench_test",
        os.path.join(OP_ROOT, "tests", "test_attn_prologue_pypto.py"),
    )
    golden = tst.golden
    device = "npu:0"
    torch.npu.set_device(device)
    torch.manual_seed(0)
    weights = golden.SharedWeights()
    dev_weights = tst.DeviceWeights(weights, device)
    case = next(c for c in golden.all_cases() if c.token_count == t)
    inputs = golden.make_case_inputs(case, weights)
    values = dev_weights.as_dict()
    for name in tst._PER_TOKEN_FIELDS:
        values[name] = tst._device_input(
            name, getattr(inputs, name), device, tst._to_nz
        )
    values["kv_cache"] = inputs.kv_cache.to(device)

    w4a = tst._load_asset(
        "attn_prologue_pypto_w4a8_asset", "attn_prologue_pypto_w4a8.py"
    )
    wqb_f = weights.dequantized()["wqb"].float()
    codes, scales, _ = w4a.w4_weight(wqb_f.to(torch.bfloat16))
    carrier = w4a.pack_wqb_grid(codes).contiguous().to(device)
    dswqb = scales.contiguous().to(device).view(tst._E8M0)

    def mode_args(wqb, dsw):
        return (
            values["x"],
            values["wqa"],
            wqb,
            values["wkv"],
            values["descale_x"],
            values["descale_wqa"],
            dsw,
            values["descale_wkv"],
            values["norm_weight_qr"],
            values["norm_weight_kv"],
            values["rope_sin"],
            values["rope_cos"],
            values["cache_index"],
            values["kv_cache"],
        )

    flush = torch.empty(flush_mb * 1024 * 1024, dtype=torch.uint8, device=device)
    modes = (
        ("W8A8", mode_args(values["wqb"], values["descale_wqb"])),
        ("A8W4", mode_args(carrier, dswqb)),
    )
    logger.info(f"case {case.case_id}  T={case.token_count}  flush={flush_mb}MB")
    return op, modes, flush


def run(t, warmup, reps, flush_mb, events):
    import torch

    op, modes, flush = build_args(t, flush_mb)
    for tag, args in modes:
        wqb_dtype = "w4a8" if tag == "A8W4" else "w8a8"
        for _ in range(warmup):
            op(
                *args,
                qr_norm=None,
                norm_eps=1e-6,
                wqa_dtype="w8a8",
                wqb_dtype=wqb_dtype,
            )
        torch.npu.synchronize()
        for _ in range(reps):
            flush.add_(1)
            torch.npu.synchronize()
            op(
                *args,
                qr_norm=None,
                norm_eps=1e-6,
                wqa_dtype="w8a8",
                wqb_dtype=wqb_dtype,
            )
        torch.npu.synchronize()
        logger.info(f"{tag}: {warmup} warmup + {reps} cold-L2 launches issued")
        if events:
            times = []
            for _ in range(reps):
                flush.add_(1)
                torch.npu.synchronize()
                s = torch.npu.Event(enable_timing=True)
                e = torch.npu.Event(enable_timing=True)
                s.record()
                op(
                    *args,
                    qr_norm=None,
                    norm_eps=1e-6,
                    wqa_dtype="w8a8",
                    wqb_dtype=wqb_dtype,
                )
                e.record()
                torch.npu.synchronize()
                times.append(s.elapsed_time(e) * 1000)
            times.sort()
            logger.info(
                f"{tag} device-events (HOST-POLLUTED, smoke only): "
                f"med={times[len(times) // 2]:.1f}us"
            )


def parse(out_dir, warmup):
    import csv  # noqa: F401
    import glob

    rows = []
    for d in sorted(
        glob.glob(os.path.join(out_dir, "OPPROF_*", "AttnProloguePypto_*"))
    ):
        key = int(d.rstrip("/").split("_")[-3])
        tag = "A8W4" if key & 4 else "W8A8"
        files = sorted(
            glob.glob(os.path.join(d, "*", "OpBasicInfo_*.csv")),
            key=lambda f: int(f.split(os.sep)[-2]),
        )
        durs = [float(open(f).readlines()[1].split(",")[2]) for f in files]
        if len(durs) <= warmup:
            continue
        measured = durs[warmup:]
        q = statistics.quantiles(measured, n=10) if len(measured) > 1 else measured
        rows.append(
            (
                tag,
                len(measured),
                statistics.mean(measured),
                statistics.median(measured),
                min(measured),
                q[8],
            )
        )
    logger.info(
        f"{'mode':6s} {'n':>4s} {'mean':>8s} {'p50':>8s} {'min':>8s} {'p90':>8s}  (us)"
    )
    for tag, n, mean, med, mn, p90 in rows:
        logger.info(f"{tag:6s} {n:4d} {mean:8.2f} {med:8.2f} {mn:8.2f} {p90:8.2f}")
    if len(rows) == 2:
        (t8, *_), (t4, *r4) = rows if rows[0][0] == "W8A8" else rows[::-1]
        mean4 = r4[1]
        logger.info(
            f"delta (A8W4 - W8A8): {mean4 - rows[0][2]:+.2f}us "
            f"({(mean4 / rows[0][2] - 1) * 100:+.1f}%)"
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--t", type=int, default=96, help="case token count")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--flush-mb", type=int, default=128)
    ap.add_argument(
        "--events",
        action="store_true",
        help="also print host-polluted device-event timings (smoke)",
    )
    ap.add_argument(
        "--parse",
        metavar="MSPROF_DIR",
        help="parse an msopprof output dir instead of running",
    )
    args = ap.parse_args()
    if args.parse:
        parse(args.parse, args.warmup)
    else:
        run(args.t, args.warmup, args.reps, args.flush_mb, args.events)


if __name__ == "__main__":
    main()
