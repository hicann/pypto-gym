# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Public Torch frontend for the precompiled MegaMhcPypto operator."""

import math
import torch


def mega_mhc_pypto(
    x,
    residual,
    previous_mix,
    post_mix,
    comb_res_mix,
    fn,
    mix_scales,
    mix_bases,
    rmsnorm_weight,
    *,
    hc_norm_eps=1e-6,
    hc_pre_eps=1e-6,
    sinkhorn_eps=1e-6,
    num_sinkhorn_iters=20,
    rmsnorm_eps=1e-6,
    batch=None,
    quant_mode=0,
):
    """Return (new_residual, new_post_mix, new_comb_res_mix, y, new_previous_mix,
    y_quant, y_scale).

    Runs the installed ACLNN binary on the current NPU stream. batch=None selects
    automatically; batch=16 forces batch16. Outputs are allocated internally.
    The operator provides forward computation only.

    hc_post_scale is not a parameter: the model-side HcPre kernel hardcodes
    post = 2 * sigmoid(...), so the operator applies a factor of 2 internally.

    quant_mode=0 leaves y_quant/y_scale as allocated but uninitialized; quant_mode=1
    fills them with MXFP8 (E4M3 + E8M0); its BF16 y slot is undefined.
    """
    if batch is not None and (type(batch) is not int or batch != 16):
        raise ValueError("public batch must be None or 16")
    values = (hc_norm_eps, hc_pre_eps, sinkhorn_eps, rmsnorm_eps)
    if any(
        isinstance(v, bool)
        or not isinstance(v, (float, int))
        or not math.isfinite(v)
        or v < 0
        for v in values
    ):
        raise ValueError("eps values must be finite nonnegative scalars")
    if hc_norm_eps <= 0 or rmsnorm_eps <= 0:
        raise ValueError("the two RMS eps values must be positive")
    if type(num_sinkhorn_iters) is not int or not 1 <= num_sinkhorn_iters <= 65535:
        raise ValueError("num_sinkhorn_iters must be an integer in [1,65535]")
    if quant_mode not in (0, 1):
        raise ValueError("quant_mode must be 0 or 1")
    inputs = (
        x,
        residual,
        previous_mix,
        post_mix,
        comb_res_mix,
        fn,
        mix_scales,
        mix_bases,
        rmsnorm_weight,
    )
    attrs = dict(
        hc_norm_eps=hc_norm_eps,
        hc_pre_eps=hc_pre_eps,
        sinkhorn_eps=sinkhorn_eps,
        num_sinkhorn_iters=num_sinkhorn_iters,
        rmsnorm_eps=rmsnorm_eps,
        batch=0 if batch is None else batch,
        quant_mode=quant_mode,
    )
    return torch.ops.pypto_gym.mega_mhc_pypto.default(*inputs, **attrs)
