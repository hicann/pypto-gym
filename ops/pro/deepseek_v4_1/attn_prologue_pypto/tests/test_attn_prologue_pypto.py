#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""attn_prologue_pypto PyPTO-Pro 测试入口（精度 + 可选性能）。

职责
----
唯一执行入口：构造 CPU 输入（复用独立 golden 的 fixture）→ 搬到 NPU（权重 ``to_nz``、
FP8 字节重解释）→ 调用公开 wrapper ``attn_prologue_pypto(...)`` → 用 FP64 值域判据
（``attn_prologue_pypto_precision``）逐 case 比较 → 写 ``reports/pro_pypto/validation.json``。

精度判据（冻结）
--------------------------------------
* Q：全有限，且 ``|got-ref| > 0.02 + 0.02*|ref|`` 比例 ≤ 0.1%。
* QR/descale/KV 字节：FP32 首过提名整行 → 独立 FP64 复核，``hard`` 必须为 0。
* 未命中 cache slot：逐字节不变。

运行
----
    D=<attn_prologue 算子目录>
    python $D/tests/test_attn_prologue_pypto.py                 # 全 32 case 精度（默认 1 卡）
    python $D/tests/test_attn_prologue_pypto.py --t 1,72,1024   # 子集
    python $D/tests/test_attn_prologue_pypto.py --case-id decode-b12-s6-t72
    python $D/tests/test_attn_prologue_pypto.py --list          # 列出 case（不碰 NPU）
    pytest $D/tests -q                                    # 4 个冒烟 case

CPU golden 与判据自检不需要 NPU；只有 NPU 路径才 import torch_npu / 算子。
"""

from __future__ import annotations

import argparse
import dataclasses  # noqa: F401
import gc
import importlib
import importlib.util
import json
import logging
import os
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
OP_ROOT = HERE.parent
for _p in (str(HERE), str(HERE / "assets"), str(OP_ROOT / "op_kernel")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _load_asset(module_name, filename):
    """Load one asset by path so renamed operators cannot collide on module names."""
    spec = importlib.util.spec_from_file_location(
        module_name, HERE / "assets" / filename
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


golden = _load_asset(
    "attn_prologue_pypto_gym_golden_cpu", "attn_prologue_pypto_golden_cpu.py"
)
verify = _load_asset(
    "attn_prologue_pypto_gym_precision", "attn_prologue_pypto_precision.py"
)

LOG = logging.getLogger("attn_prologue_pypto.test")

_FRACTAL_NZ = 29
_E4M3 = torch.float8_e4m3fn
_E8M0 = torch.float8_e8m0fnu
_WEIGHT_FIELDS = (
    "wqa",
    "wqb",
    "wkv",
    "descale_wqa",
    "descale_wqb",
    "descale_wkv",
    "norm_weight_qr",
    "norm_weight_kv",
)
_PER_TOKEN_FIELDS = ("x", "descale_x", "rope_sin", "rope_cos", "cache_index")


def _default_device() -> str:
    return os.environ.get("TILE_FWK_DEVICE_ID", "0")


def _resolve_device(spec: str) -> str:
    LOG.info("============ device: %s", spec)
    if spec.startswith("npu"):
        return spec
    return f"npu:{spec}"


def _to_nz(weight: torch.Tensor) -> torch.Tensor:
    import torch_npu  # noqa: F401

    return torch_npu.npu_format_cast(weight.contiguous(), _FRACTAL_NZ)


def _device_input(name, value, device, to_nz):
    """Move one ND fixture to the public API, preserving encoded FP8 bytes.

    FP8/E8M0 carriers are reinterpreted (view), never numerically cast; only the
    three weights go through ``to_nz``. Non-FP8 fields are a plain ``.to``.
    """
    weights = ("wqa", "wqb", "wkv")
    if name in ("x",) + weights:
        dtype = _E4M3
    elif name in ("descale_x", "descale_wqa", "descale_wqb", "descale_wkv"):
        dtype = _E8M0
    else:
        return value.to(device)
    if value.dtype not in (torch.int8, torch.uint8, dtype):
        raise TypeError(f"{name} must contain encoded {dtype} bytes, got {value.dtype}")
    payload = value.contiguous().view(torch.int8).to(device)
    if name in weights:
        payload = to_nz(payload)
    return payload.view(dtype)


class DeviceWeights:
    """Cache the NZ-converted / device-moved weight fields per device."""

    def __init__(self, weights: golden.SharedWeights, device: str):
        self._fields = {
            name: _device_input(name, value, device, _to_nz)
            for name, value in weights.fields.items()
        }

    def as_dict(self):
        return dict(self._fields)


def _load_wrapper():
    """Lazily load the public wrapper from the installed package when requested."""
    import torch_npu  # noqa: F401

    module_name = os.environ.get("GYM_TEST_OP_MODULE")
    if module_name:
        return importlib.import_module(module_name).attn_prologue_pypto

    spec = importlib.util.spec_from_file_location(
        "attn_prologue_pypto_gym_kernel",
        OP_ROOT / "op_kernel" / "attn_prologue_pypto.py",
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["attn_prologue_pypto_gym_kernel"] = module
    spec.loader.exec_module(module)
    return module.attn_prologue_pypto


def _run_case(
    case, device, weights, shadow, wrapper, dev_weights, *, row_chunk=256, norm_eps=1e-6
):
    inputs = golden.make_case_inputs(case, weights)
    cache = inputs.kv_cache.to(device)
    values = dev_weights.as_dict()
    for name in _PER_TOKEN_FIELDS:
        values[name] = _device_input(name, getattr(inputs, name), device, _to_nz)
    values["kv_cache"] = cache
    q, qr, descale_qr = wrapper(
        values["x"],
        values["wqa"],
        values["wqb"],
        values["wkv"],
        values["descale_x"],
        values["descale_wqa"],
        values["descale_wqb"],
        values["descale_wkv"],
        values["norm_weight_qr"],
        values["norm_weight_kv"],
        values["rope_sin"],
        values["rope_cos"],
        values["cache_index"],
        cache,
        norm_eps=norm_eps,
    )
    torch.npu.synchronize()
    outputs = (q, qr, descale_qr)
    t0 = time.time()
    stats = verify.validate_outputs(
        inputs,
        weights,
        outputs,
        cache,
        row_chunk=row_chunk,
        shadow=shadow,
        norm_eps=norm_eps,
    )
    elapsed = time.time() - t0
    record = dict(
        **case.record(),
        reference_norm_eps=norm_eps,
        row_chunk=row_chunk,
        compare_elapsed_s=round(elapsed, 3),
        **stats.output(),
    )
    # free device tensors before the next case
    del q, qr, descale_qr, outputs, cache, values
    gc.collect()
    try:
        torch.npu.empty_cache()
    except Exception:  # noqa: BLE001
        pass
    return record


def _select_cases(args):
    cases = golden.all_cases()
    if args.phase != "all":
        cases = [c for c in cases if c.phase == args.phase]
    if args.case_id:
        want = set(args.case_id)
        cases = [c for c in cases if c.case_id in want]
    if args.t:
        want_t = set(args.t)
        cases = [c for c in cases if c.token_count in want_t]
    if args.unique_t:
        seen, kept = set(), []
        for c in cases:
            if c.token_count in seen:
                continue
            seen.add(c.token_count)
            kept.append(c)
        cases = kept
    return cases


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="attn_prologue_pypto Pro accuracy/perf entry"
    )
    parser.add_argument("--phase", choices=["all", "decode", "prefill"], default="all")
    parser.add_argument("--case-id", action="append")
    parser.add_argument("--t", type=int, action="append")
    parser.add_argument("--unique-t", action="store_true")
    parser.add_argument("--device", default=_default_device())
    parser.add_argument("--row-chunk", type=int, default=256)
    parser.add_argument("--norm-eps", type=float, default=1e-6)
    parser.add_argument(
        "--out",
        default=str(OP_ROOT / "tests" / "reports" / "pro_pypto" / "validation.json"),
    )
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--cpu-threads", type=int, default=min(16, os.cpu_count() or 4))
    args = parser.parse_args(argv)

    # handler 指向 stdout：--list 的 JSON 契约走 stdout，且满足 G.LOG.02（统一用 logging）
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    cases = _select_cases(args)
    if args.list:
        LOG.info(json.dumps([c.record() for c in cases], indent=2))
        return 0
    if not cases:
        LOG.error("no cases selected")
        return 2

    device = _resolve_device(args.device)
    torch.set_num_threads(args.cpu_threads)
    wrapper = _load_wrapper()
    import torch_npu  # noqa: F401

    torch.npu.set_device(device)
    weights = golden.SharedWeights()
    shadow = verify.FP64Shadow(weights)
    dev_weights = DeviceWeights(weights, device)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results, all_pass = [], True
    for idx, case in enumerate(cases, 1):
        LOG.info(
            "[%d/%d] RUN %s (T=%d, %s)",
            idx,
            len(cases),
            case.case_id,
            case.token_count,
            device,
        )
        LOG.info("%s", case)
        try:
            rec = _run_case(
                case,
                device,
                weights,
                shadow,
                wrapper,
                dev_weights,
                row_chunk=args.row_chunk,
                norm_eps=args.norm_eps,
            )
        except Exception as exc:  # noqa: BLE001
            rec = dict(
                **case.record(), passed=False, error=f"{type(exc).__name__}: {exc}"
            )
            LOG.exception("case %s raised", case.case_id)
        ok = bool(rec.get("passed"))
        all_pass = all_pass and ok
        results.append(rec)
        LOG.info(
            "  -> %s  q_bad_rate=%s qr_hard=%s kv_hard=%s untouched_bad=%s",
            "PASS" if ok else "FAIL",
            rec.get("q_bad_rate"),
            rec.get("qr_hard"),
            rec.get("kv_hard"),
            rec.get("untouched_bad"),
        )
        out_path.write_text(
            json.dumps(
                {
                    "operator": "attn_prologue_pypto",
                    "device": device,
                    "case_count": len(results),
                    "all_passed": all_pass,
                    "cases": results,
                },
                indent=2,
            )
        )
    LOG.info("=" * 60)
    LOG.info(
        "%d/%d cases passed", sum(1 for r in results if r.get("passed")), len(results)
    )
    LOG.info("report: %s", out_path)
    return 0 if all_pass else 1


# ---------------------------------------------------------------------------
# pytest smoke path (CPU collection stays NPU-free)
# ---------------------------------------------------------------------------
try:
    import pytest

    pytestmark = pytest.mark.soc("950")
    _SMOKE = [
        "decode-b1-s1-t1",
        "decode-b12-s6-t72",
        "prefill-b1-s1024-t1024",
        "prefill-b1-s2048-t2048",
    ]

    @pytest.fixture(scope="module")
    def runtime():
        device = _resolve_device(_default_device())
        wrapper = _load_wrapper()
        import torch_npu  # noqa: F401

        torch.npu.set_device(device)
        weights = golden.SharedWeights()
        shadow = verify.FP64Shadow(weights)
        dev_weights = DeviceWeights(weights, device)
        yield device, wrapper, weights, shadow, dev_weights
        gc.collect()
        try:
            torch.npu.empty_cache()
        except Exception:  # noqa: BLE001
            pass

    @pytest.fixture(scope="module")
    def binary_runtime():
        """Installed torch/ACLNN binary path; skipped when the package is absent."""
        try:
            import pypto_gym

            pypto_gym.load()
            _ = torch.ops.pypto_gym.attn_prologue_pypto
        except Exception as exc:  # noqa: BLE001
            pytest.skip(f"attn_prologue_pypto binary package unavailable: {exc}")
        device = _resolve_device(_default_device())
        import torch_npu  # noqa: F401

        torch.npu.set_device(device)
        weights = golden.SharedWeights()
        shadow = verify.FP64Shadow(weights)
        dev_weights = DeviceWeights(weights, device)
        yield device, weights, shadow, dev_weights
        gc.collect()
        try:
            torch.npu.empty_cache()
        except Exception:  # noqa: BLE001
            pass

    def _binary_inputs(case, device, weights, dev_weights):
        inputs = golden.make_case_inputs(case, weights)
        values = dev_weights.as_dict()
        for name in _PER_TOKEN_FIELDS:
            values[name] = _device_input(name, getattr(inputs, name), device, _to_nz)
        return inputs, values, inputs.kv_cache.to(device)

    def _run_binary(case, device, weights, dev_weights, *, qr_norm=None):
        inputs, values, cache = _binary_inputs(case, device, weights, dev_weights)
        with torch.no_grad():
            q, qr, dqr, cache = torch.ops.pypto_gym.attn_prologue_pypto(
                values["x"],
                values["wqa"],
                values["wqb"],
                values["wkv"],
                values["descale_x"],
                values["descale_wqa"],
                values["descale_wqb"],
                values["descale_wkv"],
                values["norm_weight_qr"],
                values["norm_weight_kv"],
                values["rope_sin"],
                values["rope_cos"],
                values["cache_index"],
                cache,
                qr_norm=qr_norm,
                norm_eps=1e-6,
            )
        torch.npu.synchronize()
        return inputs, (q, qr, dqr), cache

    @pytest.mark.parametrize("case_id", ["decode-b12-s6-t72", "decode-b32-s6-t192"])
    def test_binary_attn_prologue_pypto_accuracy(case_id, binary_runtime):
        """torch.ops/ACLNN path; T=72 and T=192 cover narrow/wide QB."""
        device, weights, shadow, dev_weights = binary_runtime
        case = next(c for c in golden.all_cases() if c.case_id == case_id)
        inputs, outputs, cache = _run_binary(case, device, weights, dev_weights)
        stats = verify.compare(inputs, weights, outputs, cache, shadow=shadow)
        assert stats.passed

    @pytest.mark.parametrize("b", [22, 43])
    def test_binary_decode_tail_accuracy(b, binary_runtime):
        """Decode tails include a two-row second M256 block (T258)."""
        device, weights, shadow, dev_weights = binary_runtime
        case = golden.Case("decode", b, 6)
        inputs, outputs, cache = _run_binary(case, device, weights, dev_weights)
        stats = verify.compare(inputs, weights, outputs, cache, shadow=shadow)
        assert stats.passed

    @pytest.mark.parametrize("case_id", ["decode-b12-s6-t72", "decode-b32-s6-t192"])
    def test_binary_qr_norm_optional(case_id, binary_runtime):
        device, weights, shadow, dev_weights = binary_runtime
        case = next(c for c in golden.all_cases() if c.case_id == case_id)
        inputs, (q1, qr1, d1), _ = _run_binary(case, device, weights, dev_weights)
        qn = torch.empty((case.token_count, 1280), dtype=torch.bfloat16, device=device)
        _, (q2, qr2, d2), _ = _run_binary(
            case, device, weights, dev_weights, qr_norm=qn
        )
        assert torch.equal(q1, q2)
        assert torch.equal(qr1.view(torch.uint8), qr2.view(torch.uint8))
        assert torch.equal(d1.view(torch.uint8), d2.view(torch.uint8))
        assert torch.isfinite(qn.float()).all()
        qn_ref = shadow.recompute_full(
            inputs, torch.arange(case.token_count), "qr", norm_eps=1e-6
        )[3].to(torch.bfloat16)
        diff = (qn.cpu().float() - qn_ref.float()).abs()
        assert (diff <= 0.01 + 0.01 * qn_ref.float().abs()).all()
        assert (qn.cpu() != qn_ref).float().mean() <= 1e-4

    @pytest.mark.parametrize(
        "case_id",
        [
            "decode-b12-s6-t72",
            "decode-b32-s6-t192",
            "decode-b32-s12-t384",
            "decode-b32-s16-t512",
            "prefill-b1-s1024-t1024",
        ],
    )
    def test_binary_wqb_w4a8(case_id, binary_runtime):
        """ACLNN path with the packed MXFP4 WQB carrier (tiling-key WqbW4 bit)."""
        device, weights, shadow, dev_weights = binary_runtime
        carrier, dswqb, wqb_w4 = _w4_weight_tensors(weights, device)
        case = next(c for c in golden.all_cases() if c.case_id == case_id)
        inputs, values, cache8 = _binary_inputs(case, device, weights, dev_weights)
        with torch.no_grad():
            q8, qr8, d8, cache8 = torch.ops.pypto_gym.attn_prologue_pypto(
                values["x"],
                values["wqa"],
                values["wqb"],
                values["wkv"],
                values["descale_x"],
                values["descale_wqa"],
                values["descale_wqb"],
                values["descale_wkv"],
                values["norm_weight_qr"],
                values["norm_weight_kv"],
                values["rope_sin"],
                values["rope_cos"],
                values["cache_index"],
                cache8,
                norm_eps=1e-6,
            )
            cache4 = inputs.kv_cache.to(device)
            q4, qr4, d4, cache4 = torch.ops.pypto_gym.attn_prologue_pypto(
                values["x"],
                values["wqa"],
                carrier,
                values["wkv"],
                values["descale_x"],
                values["descale_wqa"],
                dswqb,
                values["descale_wkv"],
                values["norm_weight_qr"],
                values["norm_weight_kv"],
                values["rope_sin"],
                values["rope_cos"],
                values["cache_index"],
                cache4,
                norm_eps=1e-6,
                wqb_dtype="w4a8",
            )
        torch.npu.synchronize()
        assert torch.equal(qr8.view(torch.uint8), qr4.view(torch.uint8))
        assert torch.equal(d8.view(torch.uint8), d4.view(torch.uint8))
        assert torch.equal(cache8, cache4)
        assert torch.isfinite(q4.float()).all()
        row_limit = 512 if case_id.startswith("prefill") else None
        q_ref = _w4_reference_q(
            qr4, d4, wqb_w4, inputs, weights.profile, row_limit=row_limit
        )
        q4_cpu = q4[: q_ref.shape[0]].cpu().float() if row_limit else q4.cpu().float()
        diff = (q4_cpu - q_ref.float()).abs()
        tol = 0.02 + 0.02 * q_ref.float().abs()
        assert (diff > tol).float().mean().item() <= 1e-3, (
            f"W4 binary q mismatch: max={diff.max().item():.4e}"
        )

    def test_binary_wqb_dtype(binary_runtime):
        """W8 is the default; a mismatching explicit dtype or carrier fails."""
        device, weights, _, dev_weights = binary_runtime
        case = next(c for c in golden.all_cases() if c.case_id == "decode-b12-s6-t72")
        inputs, values, cache = _binary_inputs(case, device, weights, dev_weights)
        args = tuple(
            values[name]
            for name in (
                "x",
                "wqa",
                "wqb",
                "wkv",
                "descale_x",
                "descale_wqa",
                "descale_wqb",
                "descale_wkv",
                "norm_weight_qr",
                "norm_weight_kv",
                "rope_sin",
                "rope_cos",
                "cache_index",
            )
        )
        op = torch.ops.pypto_gym.attn_prologue_pypto
        with torch.no_grad():
            default = op(*args, cache)
            explicit = op(*args, inputs.kv_cache.to(device), wqb_dtype="w8a8")
            with pytest.raises(RuntimeError):
                op(*args, cache, wqb_dtype="w4a8")
            carrier, _, _ = _w4_weight_tensors(weights, device)
            w4_args = list(args)
            w4_args[2] = carrier
            with pytest.raises(RuntimeError):
                op(*w4_args, cache)
        torch.npu.synchronize()
        for a, b in zip(default, explicit):
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))

    @pytest.mark.parametrize("case_id", ["decode-b16-s6-t96", "decode-b32-s6-t192"])
    def test_binary_paged_cache_row_stride(case_id, binary_runtime):
        device, weights, shadow, dev_weights = binary_runtime
        case = next(c for c in golden.all_cases() if c.case_id == case_id)
        _, values, _ = _binary_inputs(case, device, weights, dev_weights)
        cache_index = values["cache_index"]
        page, block, cols = 2, 128, golden.kv_record_bytes(512)
        sentinel = 0xA5
        ref = torch.full(
            (page, block, 1, cols), sentinel, dtype=torch.uint8, device=device
        )
        page_stride, row_stride, prefix = 131072, 576, 256
        body = (page - 1) * page_stride + (block - 1) * row_stride + cols
        flat = torch.full((prefix + body,), sentinel, dtype=torch.uint8, device=device)
        paged = torch.as_strided(
            flat[prefix:],
            (page, block, 1, cols),
            (page_stride, row_stride, row_stride, 1),
        )
        args = (
            values["x"],
            values["wqa"],
            values["wqb"],
            values["wkv"],
            values["descale_x"],
            values["descale_wqa"],
            values["descale_wqb"],
            values["descale_wkv"],
            values["norm_weight_qr"],
            values["norm_weight_kv"],
            values["rope_sin"],
            values["rope_cos"],
            cache_index,
        )
        with torch.no_grad():
            torch.ops.pypto_gym.attn_prologue_pypto(*args, ref, norm_eps=1e-6)
            torch.ops.pypto_gym.attn_prologue_pypto(*args, paged, norm_eps=1e-6)
        torch.npu.synchronize()
        ref_flat = ref.reshape(-1).cpu()
        paged_flat = flat[prefix:].cpu()
        written = torch.zeros(paged_flat.numel(), dtype=torch.bool)
        for slot in cache_index.cpu().tolist():
            base = (slot // block) * page_stride + (slot % block) * row_stride
            assert torch.equal(
                paged_flat[base:base + cols],
                ref_flat[slot * cols:(slot + 1) * cols],
            )  # fmt: skip
            written[base:base + cols] = True  # fmt: skip
        assert (paged_flat[~written] == sentinel).all()
        assert (flat[:prefix] == sentinel).all()

    @pytest.mark.parametrize("case_id", _SMOKE)
    def test_attn_prologue_pypto_accuracy(case_id, runtime):
        device, wrapper, weights, shadow, dev_weights = runtime
        case = next(c for c in golden.all_cases() if c.case_id == case_id)
        rec = _run_case(case, device, weights, shadow, wrapper, dev_weights)
        assert rec["case_id"] == case_id
        assert rec.get("passed"), rec

    @pytest.mark.parametrize("t", [33, 97, 193])
    def test_shared_pipeline_tail_accuracy(t, runtime):
        """Check split-M tails and M96 tile transitions against FP64 golden."""
        device, wrapper, weights, shadow, dev_weights = runtime
        rec = _run_case(
            golden.Case("prefill", 1, t), device, weights, shadow, wrapper, dev_weights
        )
        assert rec.get("passed"), rec

    @pytest.mark.parametrize("b", [22, 43])
    def test_wide_decode_tail_accuracy(b, runtime):
        """Verify T132/T258 against the independent FP64 value criteria."""
        device, wrapper, weights, shadow, dev_weights = runtime
        rec = _run_case(
            golden.Case("decode", b, 6), device, weights, shadow, wrapper, dev_weights
        )
        assert rec.get("passed"), rec

    @pytest.mark.parametrize(
        "case",
        [golden.Case("prefill", 1, 97), golden.Case("decode", 43, 6)],
        ids=["t97", "wide_decode_t258"],
    )
    @pytest.mark.parametrize("backend", ["jit", "binary", "frontend"])
    def test_weight_mode_default_equivalence(case, backend, request):
        """Default and explicit W8 strings must describe the same operation."""
        if backend == "jit":
            device, wrapper, weights, _, dev_weights = request.getfixturevalue(
                "runtime"
            )
        else:
            device, weights, _, dev_weights = request.getfixturevalue("binary_runtime")
            if backend == "frontend":
                import pypto_gym

                wrapper = pypto_gym.attn_prologue_pypto
            else:

                def wrapper(*args, **kwargs):
                    return torch.ops.pypto_gym.attn_prologue_pypto(*args, **kwargs)[:3]

        inputs = golden.make_case_inputs(case, weights)
        values = dev_weights.as_dict()
        for name in _PER_TOKEN_FIELDS:
            values[name] = _device_input(name, getattr(inputs, name), device, _to_nz)
        cache = inputs.kv_cache.to(device)
        args = (
            values["x"],
            values["wqa"],
            values["wqb"],
            values["wkv"],
            values["descale_x"],
            values["descale_wqa"],
            values["descale_wqb"],
            values["descale_wkv"],
            values["norm_weight_qr"],
            values["norm_weight_kv"],
            values["rope_sin"],
            values["rope_cos"],
            values["cache_index"],
            cache,
        )
        plain = wrapper(*args)
        torch.npu.synchronize()
        plain_cache = cache.clone()
        explicit = wrapper(*args, wqa_dtype="w8a8", wqb_dtype="w8a8")
        torch.npu.synchronize()
        assert all(
            torch.equal(a.view(torch.uint8), b.view(torch.uint8))
            for a, b in zip(plain, explicit)
        )
        assert torch.equal(cache, plain_cache)

    def _check_paged_layout(runtime, page_stride, row_stride, prefix=256):
        device, wrapper, weights, shadow, dev_weights = runtime
        case = next(c for c in golden.all_cases() if c.case_id == "decode-b16-s6-t96")
        inputs = golden.make_case_inputs(case, weights)
        values = dev_weights.as_dict()
        for name in _PER_TOKEN_FIELDS:
            values[name] = _device_input(name, getattr(inputs, name), device, _to_nz)
        cache_index = values["cache_index"]
        page, block, cols = 2, 128, golden.kv_record_bytes(512)
        sentinel = 0xA5
        ref = torch.full(
            (page, block, 1, cols), sentinel, dtype=torch.uint8, device=device
        )
        body = (page - 1) * page_stride + (block - 1) * row_stride + cols
        flat = torch.full((prefix + body,), sentinel, dtype=torch.uint8, device=device)
        paged = torch.as_strided(
            flat[prefix:],
            (page, block, 1, cols),
            (page_stride, row_stride, row_stride, 1),
        )
        assert paged.stride(0) == page_stride and paged.stride(1) == row_stride
        wrapper(
            values["x"],
            values["wqa"],
            values["wqb"],
            values["wkv"],
            values["descale_x"],
            values["descale_wqa"],
            values["descale_wqb"],
            values["descale_wkv"],
            values["norm_weight_qr"],
            values["norm_weight_kv"],
            values["rope_sin"],
            values["rope_cos"],
            cache_index,
            ref,
            norm_eps=1e-6,
        )
        torch.npu.synchronize()
        wrapper(
            values["x"],
            values["wqa"],
            values["wqb"],
            values["wkv"],
            values["descale_x"],
            values["descale_wqa"],
            values["descale_wqb"],
            values["descale_wkv"],
            values["norm_weight_qr"],
            values["norm_weight_kv"],
            values["rope_sin"],
            values["rope_cos"],
            cache_index,
            paged,
            norm_eps=1e-6,
        )
        torch.npu.synchronize()
        ref_flat = ref.reshape(-1).cpu()
        paged_flat = flat[prefix:].cpu()
        written = torch.zeros(paged_flat.numel(), dtype=torch.bool)
        for slot in cache_index.cpu().tolist():
            base = (slot // block) * page_stride + (slot % block) * row_stride
            assert torch.equal(
                paged_flat[base:base + cols],
                ref_flat[slot * cols:(slot + 1) * cols],
            )  # fmt: skip
            written[base:base + cols] = True  # fmt: skip
        assert (paged_flat[~written] == sentinel).all()
        assert (flat[:prefix] == sentinel).all()

    def test_paged_cache_block_stride(runtime):
        _check_paged_layout(runtime, page_stride=131072, row_stride=544)

    def test_paged_cache_row_stride(runtime):
        _check_paged_layout(runtime, page_stride=131072, row_stride=576)

    _w4_weights_cache = {}

    def _w4_weight_tensors(weights, device):
        """Packed MXFP4 WQB carrier, its E8M0 scales and the decoded weights (built once)."""
        key = (id(weights), device)
        if key not in _w4_weights_cache:
            w4a = _load_asset(
                "attn_prologue_pypto_w4a8_asset", "attn_prologue_pypto_w4a8.py"
            )
            wqb_f = weights.dequantized()["wqb"].float()
            codes, scales, w4_f = w4a.w4_weight(wqb_f.to(torch.bfloat16))
            carrier = w4a.pack_wqb_grid(codes).contiguous().to(device)
            _w4_weights_cache[key] = (
                carrier,
                scales.contiguous().to(device).view(_E8M0),
                w4_f,
            )
        return _w4_weights_cache[key]

    def _w4_reference_q(
        qr, dqr, wqb_w4, inputs, profile, row_chunk=256, row_limit=None
    ):
        """QB stage reference: q = TailRoPE(dequant(qr) @ wqb_w4^T) in BF16.

        ``row_limit`` bounds the FP64 reference to the first rows; used by the
        big-T W4 cases so the CPU matmul stays tractable (the quantized math is
        identical for every row, so a row-prefix check pins correctness)."""
        _, _, n, d, _ = profile
        t = (
            inputs.x.shape[0]
            if row_limit is None
            else min(inputs.x.shape[0], row_limit)
        )
        parts = []
        for start in range(0, t, row_chunk):
            stop = min(start + row_chunk, t)
            rows = slice(start, stop)
            a = golden.dequantize_mxfp8(qr[rows].cpu(), dqr[rows].cpu())
            qb = a @ wqb_w4.T
            parts.append(
                golden.apply_tail_rope(
                    qb.reshape(stop - start, n, d),
                    inputs.rope_sin[rows],
                    inputs.rope_cos[rows],
                ).to(torch.bfloat16)
            )
        return torch.cat(parts)

    def _assert_qr_norm_close_to_fp64(norm8, norm4, inputs, shadow):
        """qr_norm of the W8 and the W4 run: identical, or both within one BF16 ulp of FP64.

        The W4 A1 splits K into two halves for small T; its FP32 merge can cross
        a BF16 rounding midpoint relative to W8's full-K order.  For rows whose
        result nearly cancels, the FP32 accumulation error of either order can
        also land one BF16 ulp away from the FP64-rounded value.  Adjudicate the
        differing elements against FP64: each side must be the rounded value or
        one of its two BF16 neighbours.
        """
        if torch.equal(norm8, norm4):
            return
        a, b = norm8.cpu(), norm4.cpu()
        rows = torch.nonzero((a != b).any(dim=1), as_tuple=False).flatten()
        _, _, _, truth = shadow.recompute_full(inputs, rows, "qr")
        expected = truth.to(torch.bfloat16)
        expected_bits = expected.view(torch.int16).to(torch.int32)
        for got in (a[rows], b[rows]):
            got_bits = got.view(torch.int16).to(torch.int32)
            exact = got_bits == expected_bits
            adjacent = (got_bits - expected_bits).abs() == 1
            assert torch.isfinite(got).all()
            assert (exact | adjacent).all()

    @pytest.mark.parametrize(
        "case_id",
        [
            "decode-b12-s6-t72",
            "decode-b32-s6-t192",
            "decode-b32-s12-t384",
            "decode-b32-s16-t512",
            "prefill-b1-s1024-t1024",
        ],
    )
    def test_wqb_w4a8(case_id, runtime):
        """WQB W4A8: MXFP4 grid carrier matches the FP8 run outside the QB stage."""
        # Cases pin every decode-path producer: 1-tile distributed, 2-tile pair
        # and the 3-31-tile distributed branch (T=384/512/1024).  The T=1024
        # FP64 reference is bounded to the first 512 rows (identical math per
        # row) to keep the CPU check tractable.
        device, wrapper, weights, shadow, dev_weights = runtime
        carrier, dswqb, wqb_w4 = _w4_weight_tensors(weights, device)
        case = next(c for c in golden.all_cases() if c.case_id == case_id)
        inputs = golden.make_case_inputs(case, weights)
        values = dev_weights.as_dict()
        for name in _PER_TOKEN_FIELDS:
            values[name] = _device_input(name, getattr(inputs, name), device, _to_nz)
        cache8 = inputs.kv_cache.to(device)
        q8, qr8, d8 = wrapper(
            values["x"],
            values["wqa"],
            values["wqb"],
            values["wkv"],
            values["descale_x"],
            values["descale_wqa"],
            values["descale_wqb"],
            values["descale_wkv"],
            values["norm_weight_qr"],
            values["norm_weight_kv"],
            values["rope_sin"],
            values["rope_cos"],
            values["cache_index"],
            cache8,
            norm_eps=1e-6,
        )
        cache4 = inputs.kv_cache.to(device)
        q4, qr4, d4 = wrapper(
            values["x"],
            values["wqa"],
            carrier,
            values["wkv"],
            values["descale_x"],
            values["descale_wqa"],
            dswqb,
            values["descale_wkv"],
            values["norm_weight_qr"],
            values["norm_weight_kv"],
            values["rope_sin"],
            values["rope_cos"],
            values["cache_index"],
            cache4,
            norm_eps=1e-6,
            wqb_dtype="w4a8",
        )
        torch.npu.synchronize()
        # wqb only feeds the QB stage: every other output must stay byte-identical
        assert torch.equal(qr8.view(torch.uint8), qr4.view(torch.uint8))
        assert torch.equal(d8.view(torch.uint8), d4.view(torch.uint8))
        assert torch.equal(cache8, cache4)
        assert torch.isfinite(q4.float()).all()
        row_limit = 512 if case_id.startswith("prefill") else None
        q_ref = _w4_reference_q(
            qr4, d4, wqb_w4, inputs, weights.profile, row_limit=row_limit
        )
        q4_cpu = q4[: q_ref.shape[0]].cpu().float() if row_limit else q4.cpu().float()
        diff = (q4_cpu - q_ref.float()).abs()
        tol = 0.02 + 0.02 * q_ref.float().abs()
        assert (diff > tol).float().mean().item() <= 1e-3, (
            f"W4 q mismatch: max={diff.max().item():.4e}"
        )

    def test_wqb_w4a8_split_t(runtime):
        """W4A8 on the split-T producer (128 tiles, n_tiles >= SPLIT_T_TILES)."""
        # The FP64 reference would need ~1.4 TFLOP of CPU matmul at this shape,
        # so correctness is pinned by the byte-identical outputs plus the
        # measured W4-vs-W8 quantization envelope (T=96 characterization:
        # cosine 0.9884, L2 15.1%).
        device, wrapper, weights, shadow, dev_weights = runtime
        carrier, dswqb, wqb_w4 = _w4_weight_tensors(weights, device)
        case = next(
            c for c in golden.all_cases() if c.case_id == "prefill-b16-s1024-t16384"
        )
        assert (case.token_count + 127) // 128 >= 128, "case must trigger split-T"
        inputs = golden.make_case_inputs(case, weights)
        values = dev_weights.as_dict()
        for name in _PER_TOKEN_FIELDS:
            values[name] = _device_input(name, getattr(inputs, name), device, _to_nz)
        cache8 = inputs.kv_cache.to(device)
        args8 = (
            values["x"],
            values["wqa"],
            values["wqb"],
            values["wkv"],
            values["descale_x"],
            values["descale_wqa"],
            values["descale_wqb"],
            values["descale_wkv"],
            values["norm_weight_qr"],
            values["norm_weight_kv"],
            values["rope_sin"],
            values["rope_cos"],
            values["cache_index"],
            cache8,
        )
        q8, qr8, d8 = wrapper(*args8, norm_eps=1e-6)
        cache4 = inputs.kv_cache.to(device)
        args4 = (
            values["x"],
            values["wqa"],
            carrier,
            values["wkv"],
            values["descale_x"],
            values["descale_wqa"],
            dswqb,
            values["descale_wkv"],
            values["norm_weight_qr"],
            values["norm_weight_kv"],
            values["rope_sin"],
            values["rope_cos"],
            values["cache_index"],
            cache4,
        )
        q4, qr4, d4 = wrapper(*args4, norm_eps=1e-6, wqb_dtype="w4a8")
        torch.npu.synchronize()
        assert torch.equal(qr8.view(torch.uint8), qr4.view(torch.uint8))
        assert torch.equal(d8.view(torch.uint8), d4.view(torch.uint8))
        assert torch.equal(cache8, cache4)
        assert torch.isfinite(q4.float()).all()
        head = slice(0, 512)
        a8 = q8[head].cpu().float()
        a4 = q4[head].cpu().float()
        cos = torch.nn.functional.cosine_similarity(a4.flatten(), a8.flatten(), dim=0)
        l2 = (a4 - a8).norm() / a8.norm()
        assert cos.item() > 0.98, f"split-T W4/W8 cosine {cos.item():.4f}"
        assert l2.item() < 0.20, f"split-T W4/W8 L2 rel {l2.item():.4f}"

    def test_wqb_w4a8_qr_norm(runtime):
        """W4A8 with the optional qr_norm output (QrNorm x WqbW4 key combo)."""
        device, wrapper, weights, shadow, dev_weights = runtime
        carrier, dswqb, wqb_w4 = _w4_weight_tensors(weights, device)
        case = next(c for c in golden.all_cases() if c.case_id == "decode-b12-s6-t72")
        inputs = golden.make_case_inputs(case, weights)
        values = dev_weights.as_dict()
        for name in _PER_TOKEN_FIELDS:
            values[name] = _device_input(name, getattr(inputs, name), device, _to_nz)
        t = inputs.x.shape[0]
        qn8 = torch.empty((t, 1280), dtype=torch.bfloat16, device=device)
        qn4 = torch.empty((t, 1280), dtype=torch.bfloat16, device=device)
        q8, qr8, d8 = wrapper(
            values["x"],
            values["wqa"],
            values["wqb"],
            values["wkv"],
            values["descale_x"],
            values["descale_wqa"],
            values["descale_wqb"],
            values["descale_wkv"],
            values["norm_weight_qr"],
            values["norm_weight_kv"],
            values["rope_sin"],
            values["rope_cos"],
            values["cache_index"],
            inputs.kv_cache.to(device),
            qr_norm=qn8,
            norm_eps=1e-6,
        )
        q4, qr4, d4 = wrapper(
            values["x"],
            values["wqa"],
            carrier,
            values["wkv"],
            values["descale_x"],
            values["descale_wqa"],
            dswqb,
            values["descale_wkv"],
            values["norm_weight_qr"],
            values["norm_weight_kv"],
            values["rope_sin"],
            values["rope_cos"],
            values["cache_index"],
            inputs.kv_cache.to(device),
            qr_norm=qn4,
            norm_eps=1e-6,
            wqb_dtype="w4a8",
        )
        torch.npu.synchronize()
        _assert_qr_norm_close_to_fp64(qn8, qn4, inputs, shadow)
        assert torch.equal(qr8.view(torch.uint8), qr4.view(torch.uint8))
        assert torch.equal(d8.view(torch.uint8), d4.view(torch.uint8))
        q_ref = _w4_reference_q(qr4, d4, wqb_w4, inputs, weights.profile)
        diff = (q4.cpu().float() - q_ref.float()).abs()
        tol = 0.02 + 0.02 * q_ref.float().abs()
        assert (diff > tol).float().mean().item() <= 1e-3

    @pytest.mark.parametrize("backend", ["jit", "binary"])
    @pytest.mark.parametrize("t", [72, 129, 192, 258, 576])
    def test_wqb_w4a8_fp64_paged_cache(t, backend, request):
        """Decode: independent FP64 QB reference, norm, packed A1 and paged tail."""
        if backend == "jit":
            device, wrapper, weights, _, dev_weights = request.getfixturevalue(
                "runtime"
            )
        else:
            device, weights, _, dev_weights = request.getfixturevalue("binary_runtime")

            def wrapper(*args, **kwargs):
                result = torch.ops.pypto_gym.attn_prologue_pypto(*args, **kwargs)
                return result[:3]

        case = golden.Case("decode", 1, t)
        inputs, values, cache8 = _binary_inputs(case, device, weights, dev_weights)
        args = [
            values[name]
            for name in (
                "x",
                "wqa",
                "wqb",
                "wkv",
                "descale_x",
                "descale_wqa",
                "descale_wqb",
                "descale_wkv",
                "norm_weight_qr",
                "norm_weight_kv",
                "rope_sin",
                "rope_cos",
                "cache_index",
            )
        ]
        carrier, scales, w4_f = _w4_weight_tensors(weights, device)
        decoded = w4_f.double()
        norm8 = torch.empty((t, 1280), dtype=torch.bfloat16, device=device)
        norm4 = torch.empty_like(norm8)
        with torch.no_grad():
            _, qr8, d8 = wrapper(*args, cache8, qr_norm=norm8)
            args[2], args[6] = carrier, scales
            # A storage-offset view with padded page/row strides exercises W4
            # together with the existing KV-cache physical ABI.
            bs = 16
            pages = cache8.shape[0] * cache8.shape[1] // bs
            storage = torch.full(
                (256 + pages * 131072,), 0xA5, dtype=torch.uint8, device=device
            )
            cache4 = torch.as_strided(
                storage, (pages, bs, 1, 544), (131072, 576, 544, 1), storage_offset=256
            )
            q4, qr4, d4 = wrapper(*args, cache4, qr_norm=norm4, wqb_dtype="w4a8")
        torch.npu.synchronize()
        assert torch.equal(qr8.view(torch.uint8), qr4.view(torch.uint8))
        assert torch.equal(d8.view(torch.uint8), d4.view(torch.uint8))
        _assert_qr_norm_close_to_fp64(norm8, norm4, inputs, verify.FP64Shadow(weights))
        assert torch.isfinite(q4.float()).all()
        # Compare only written records; sentinel areas are checked separately.
        indices = inputs.cache_index.tolist()
        cache4_cpu, cache8_cpu = cache4.cpu(), cache8.cpu()
        for index in indices:
            assert torch.equal(
                cache4_cpu[index // bs, index % bs, 0],
                cache8_cpu[index // cache8.shape[1], index % cache8.shape[1], 0],
            )
        seen = torch.zeros(storage.numel(), dtype=torch.bool)
        for index in indices:
            start = 256 + index // bs * 131072 + index % bs * 576
            seen[start:start + 544] = True  # fmt: skip
        assert (storage.cpu()[~seen] == 0xA5).all()
        parts = []
        for start in range(0, t, 128):
            stop = min(t, start + 128)
            activation = golden.dequantize_mxfp8(
                qr4[start:stop].cpu(), d4[start:stop].cpu(), torch.float64
            )
            qb = activation @ decoded.T
            parts.append(
                golden.apply_tail_rope(
                    qb.reshape(stop - start, 64, 512),
                    inputs.rope_sin[start:stop],
                    inputs.rope_cos[start:stop],
                ).to(torch.bfloat16)
            )
        ref = torch.cat(parts).float()
        diff = (q4.cpu().float() - ref).abs()
        assert (diff > 0.02 + 0.02 * ref.abs()).float().mean().item() <= 1e-3

    @pytest.mark.parametrize("backend", ["jit", "binary"])
    def test_wqb_w4a8_qr_norm_absent(backend, request):
        """W4's default three outputs are identical with/without qr_norm."""
        if backend == "jit":
            device, wrapper, weights, _, dev_weights = request.getfixturevalue(
                "runtime"
            )
        else:
            device, weights, _, dev_weights = request.getfixturevalue("binary_runtime")

            def wrapper(*args, **kwargs):
                return torch.ops.pypto_gym.attn_prologue_pypto(*args, **kwargs)[:3]

        _, values, cache = _binary_inputs(
            golden.Case("decode", 1, 72), device, weights, dev_weights
        )
        args = [
            values[name]
            for name in (
                "x",
                "wqa",
                "wqb",
                "wkv",
                "descale_x",
                "descale_wqa",
                "descale_wqb",
                "descale_wkv",
                "norm_weight_qr",
                "norm_weight_kv",
                "rope_sin",
                "rope_cos",
                "cache_index",
            )
        ]
        args[2], args[6], _ = _w4_weight_tensors(weights, device)
        norm = torch.empty((72, 1280), dtype=torch.bfloat16, device=device)
        cache_with_norm = cache.clone()
        with torch.no_grad():
            plain = wrapper(*args, cache, wqb_dtype="w4a8")
            emitted = wrapper(*args, cache_with_norm, qr_norm=norm, wqb_dtype="w4a8")
        torch.npu.synchronize()
        assert all(
            torch.equal(a.view(torch.uint8), b.view(torch.uint8))
            for a, b in zip(plain, emitted)
        )
        assert torch.equal(cache, cache_with_norm)

    @pytest.mark.parametrize("backend", ["jit", "binary", "frontend"])
    def test_weight_mode_rejects_mismatch(backend, request):
        if backend == "jit":
            device, wrapper, weights, _, dev_weights = request.getfixturevalue(
                "runtime"
            )
            error = ValueError
        else:
            device, weights, _, dev_weights = request.getfixturevalue("binary_runtime")
            if backend == "frontend":
                import pypto_gym

                wrapper = pypto_gym.attn_prologue_pypto
                error = (ValueError, RuntimeError)
            else:
                wrapper = torch.ops.pypto_gym.attn_prologue_pypto
                error = RuntimeError
        case = golden.Case("decode", 1, 72)
        _, values, cache = _binary_inputs(case, device, weights, dev_weights)
        args = [
            values[name]
            for name in (
                "x",
                "wqa",
                "wqb",
                "wkv",
                "descale_x",
                "descale_wqa",
                "descale_wqb",
                "descale_wkv",
                "norm_weight_qr",
                "norm_weight_kv",
                "rope_sin",
                "rope_cos",
                "cache_index",
            )
        ]
        with torch.no_grad(), pytest.raises(error):
            wrapper(*args, cache, wqb_dtype="w4a8")
        with pytest.raises(error, match="wqa_dtype=w4a8 is not supported"):
            wrapper(*args, cache, wqa_dtype="w4a8")
        for name in ("wqa_dtype", "wqb_dtype"):
            for value in ("fp8", "fp4", "w16a8", False, 0, 4, 8, 8.0, None):
                with pytest.raises((ValueError, TypeError, RuntimeError)):
                    wrapper(*args, cache, **{name: value})
        carrier, _, _ = _w4_weight_tensors(weights, device)
        args[2] = carrier
        with torch.no_grad(), pytest.raises(error):
            wrapper(*args, cache)
        args[2] = carrier[:, ::2]
        with torch.no_grad(), pytest.raises(error):
            wrapper(*args, cache, wqb_dtype="w4a8")

    def test_single_jit_kernel():
        """The precompiled build accepts exactly one @pl.jit kernel per kernel module."""
        from pypto_pro.runtime.jit import _TileJitKernel

        source = OP_ROOT / "op_kernel" / "attn_prologue_pypto.py"
        spec = importlib.util.spec_from_file_location(
            "_attn_prologue_single_jit_check", source
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        kernels = [
            name
            for name, value in vars(module).items()
            if isinstance(value, _TileJitKernel)
        ]
        assert kernels == ["attn_prologue_pypto_kernel"], kernels

    def test_qr_norm_optional(runtime):
        device, wrapper, weights, shadow, dev_weights = runtime
        case = next(c for c in golden.all_cases() if c.case_id == "decode-b12-s6-t72")
        inputs = golden.make_case_inputs(case, weights)
        values = dev_weights.as_dict()
        for name in _PER_TOKEN_FIELDS:
            values[name] = _device_input(name, getattr(inputs, name), device, _to_nz)
        cache = inputs.kv_cache.to(device)
        args = (
            values["x"],
            values["wqa"],
            values["wqb"],
            values["wkv"],
            values["descale_x"],
            values["descale_wqa"],
            values["descale_wqb"],
            values["descale_wkv"],
            values["norm_weight_qr"],
            values["norm_weight_kv"],
            values["rope_sin"],
            values["rope_cos"],
            values["cache_index"],
            cache,
        )
        q1, qr1, d1 = wrapper(*args, norm_eps=1e-6)
        qn = torch.empty((case.token_count, 1280), dtype=torch.bfloat16, device=device)
        q2, qr2, d2 = wrapper(*args, qr_norm=qn, norm_eps=1e-6)
        torch.npu.synchronize()
        assert torch.equal(q1, q2)
        assert torch.equal(qr1.view(torch.uint8), qr2.view(torch.uint8))
        assert torch.equal(d1.view(torch.uint8), d2.view(torch.uint8))
        assert qn.shape == (case.token_count, 1280)
        assert qn.dtype == torch.bfloat16
        assert torch.isfinite(qn.float()).all()
        assert qn.float().abs().max() > 0
        qn_ref = shadow.recompute_full(
            inputs, torch.arange(case.token_count), "qr", norm_eps=1e-6
        )[3].to(torch.bfloat16)
        assert tuple(qn_ref.shape) == tuple(qn.shape)
        diff = (qn.cpu().float() - qn_ref.float()).abs()
        assert (diff <= 0.01 + 0.01 * qn_ref.float().abs()).all()
        assert (qn.cpu() != qn_ref).float().mean() <= 1e-4

    def test_fp8_value_criterion():
        verify.test_fp8_value_criterion()

    def test_full_output_validator():
        verify.test_full_output_validator()

except ImportError:  # pragma: no cover - pytest optional
    pass


if __name__ == "__main__":
    raise SystemExit(main())
