# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Float tolerances, E4M3 payload ULP checks and byte-exact E8M0 scales."""

import torch

NAMES = (
    "new_residual",
    "new_post_mix",
    "new_comb_res_mix",
    "y_bf16",
    "new_prev_mix",
    "y_quant",
    "y_scale",
)
LIMITS = (
    (1e-4, 2**-7),
    (2.5e-5, 0.005),
    (2.5e-5, 0.005),
    (1e-4, 2**-7),
    (2.5e-5, 0.005),
    (0.0, 0.0),
    (0.0, 0.0),
)


def _as_byte(t):
    return t.detach().cpu().contiguous().reshape(-1).view(torch.uint8)


def _assert_payload(av, ev):
    # Widen before subtraction to avoid byte overflow. Order negative E4M3
    # codes by value and collapse +/-0 so a sign crossing has the correct ULP
    # distance. 0x7f and 0xff are the two E4M3FN NaN encodings.
    codes = (av.to(torch.int16), ev.to(torch.int16))
    ordered = []
    for bits in codes:
        magnitude = bits & 0x7F
        if (magnitude == 0x7F).any():
            raise AssertionError("y_quant: output/reference is not finite")
        ordered.append(torch.where(bits & 0x80 != 0, -magnitude, magnitude))
    distance = (ordered[0] - ordered[1]).abs()
    total = distance.numel()
    mismatches = int((distance > 1).sum().item())
    # 0.1% = 1/1000, with exact boundaries for small and empty tensors.
    if mismatches * 1000 > total:
        raise AssertionError(
            f"y_quant: {mismatches}/{total} elements exceed 1 ULP; "
            "at most 0.1% may exceed 1 ULP"
        )
    return {
        "exact": torch.equal(av, ev),
        "numel": total,
        "ulp_tolerance": 1,
        "max_ulp": distance.max().item() if total else 0,
        "mismatches": mismatches,
        "mismatch_fraction": mismatches / total if total else 0.0,
        "max_mismatch_fraction": 0.001,
    }


def assert_outputs(actual, expected):
    if len(expected) not in (5, 7) or len(actual) < len(expected):
        raise AssertionError(
            f"expected 5 or 7 outputs, got actual={len(actual)} expected={len(expected)}"
        )
    # The seven-output golden identifies quant mode. Its BF16 y slot is not
    # part of the quant output contract; only the internal rounding is required.
    quant_mode = len(expected) == 7
    report = {}
    for name, a, e, (atol, rtol) in zip(NAMES, actual, expected, LIMITS):
        if quant_mode and name == "y_bf16":
            continue
        a = a.detach().cpu()
        e = e.detach().cpu()
        if name in ("y_quant", "y_scale"):
            # The golden scale is raw uint8 [T,H/32], while the public output
            # is E8M0 [T,H/64,2]. Compare their equivalent byte layouts.
            if a.element_size() != 1 or e.element_size() != 1:
                raise AssertionError(f"{name}: expected one-byte elements")
            av, ev = _as_byte(a), _as_byte(e)
            if av.numel() != ev.numel():
                raise AssertionError(
                    f"{name}: numel mismatch {av.numel()} vs {ev.numel()}"
                )
            if name == "y_quant":
                report[name] = _assert_payload(av, ev)
                continue
            if not torch.equal(av, ev):
                raise AssertionError(f"{name}: {(av != ev).sum().item()} bytes differ")
            report[name] = {"exact": True}
            continue
        if a.shape != e.shape or a.dtype != e.dtype:
            raise AssertionError(f"{name}: shape/dtype mismatch")
        if not a.is_contiguous():
            raise AssertionError(f"{name}: output is not contiguous")
        if not torch.isfinite(a).all() or not torch.isfinite(e).all():
            raise AssertionError(f"{name}: output/reference is not finite")
        error = (a.float() - e.float()).abs()
        tolerance = atol + rtol * e.float().abs()
        total = error.numel()
        mismatches = int((error > tolerance).sum().item())
        # 0.5% = 1/200. Integer arithmetic keeps the boundary exact, including
        # tensors with fewer than 200 elements and empty outputs.
        if mismatches * 200 > total:
            raise AssertionError(
                f"{name}: {mismatches}/{total} elements exceed "
                f"atol={atol} + rtol={rtol} * abs(reference); "
                "at most 0.5% may exceed tolerance"
            )
        report[name] = {
            "atol": atol,
            "rtol": rtol,
            "numel": total,
            "mismatches": mismatches,
            "mismatch_fraction": mismatches / total if total else 0.0,
            "max_mismatch_fraction": 0.005,
            "max_abs": error.max().item() if total else 0.0,
            "max_tolerance_fraction": (error / tolerance).max().item()
            if total
            else 0.0,
        }
    return report
