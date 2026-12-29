# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Public Torch frontend for the precompiled AttnProloguePypto operator.

``kv_cache`` is an in-place input (``Tensor(a!)``).  npugraph_ex /
static_kernel_compile cannot lower the ``auto_functionalized_v2`` node torch
would insert for a custom operator, so this module mirrors the mla_prolog_v3
pattern:

  * ``py_functionalize_impl`` rewrites compile-time calls to the pure facade
    ``attn_prologue_pypto_functional`` (clone + in-place kernel + returned
    cache) and propagates the cache update with ``ctx.replace/commit_update``;
  * a ``Functionalize`` dispatcher kernel is registered explicitly, otherwise
    ``can_auto_functionalize`` stays true and ``auto_functionalized_v2`` is
    used instead;
  * the facade is registered as an ACLGraph "inplaceable" op, so the graph pass
    can rewrite it back to the in-place operator when the cache is not a graph
    input (see README).

Eager calls keep using the in-place operator unchanged.
"""

import importlib
import math
import os
from typing import Optional, Tuple

import torch
from torch.library import Library, impl

_NAMESPACE = "pypto_gym"
_OP_NAME = "attn_prologue_pypto"
_FUNCTIONAL_OP_NAME = f"{_NAMESPACE}::attn_prologue_pypto_functional"

_N, _D = 64, 512  # head count / head size, baked into the kernel
_R = 1280  # qr rank
_SCALE_GROUPS = _R // 64  # descale_qr rows per token
_KV_CACHE_ARG_INDEX = 13  # 0-based positional index of kv_cache in the op args

_LIB = None


def _library():
    """Fragment handle for registering extra kernels on the pypto_gym namespace."""
    global _LIB
    if _LIB is None:
        try:
            _LIB = Library(_NAMESPACE, "DEF")
        except RuntimeError:
            _LIB = Library(_NAMESPACE, "FRAGMENT")
    return _LIB


def _functional_registered():
    """Whether this process already registered the graph-mode facade."""
    try:
        return hasattr(torch.ops.pypto_gym, "attn_prologue_pypto_functional")
    except AttributeError:
        return False


if not _functional_registered():

    @torch.library.custom_op(_FUNCTIONAL_OP_NAME, mutates_args=(), device_types=None)
    def _attn_prologue_functional(
        x: torch.Tensor,
        wqa: torch.Tensor,
        wqb: torch.Tensor,
        wkv: torch.Tensor,
        descale_x: torch.Tensor,
        descale_wqa: torch.Tensor,
        descale_wqb: torch.Tensor,
        descale_wkv: torch.Tensor,
        norm_weight_qr: torch.Tensor,
        norm_weight_kv: torch.Tensor,
        rope_sin: torch.Tensor,
        rope_cos: torch.Tensor,
        cache_index: torch.Tensor,
        kv_cache: torch.Tensor,
        qr_norm: Optional[torch.Tensor] = None,
        norm_eps: float = 1e-6,
        wqa_dtype: str = "w8a8",
        wqb_dtype: str = "w8a8",
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pure facade: work on a private cache copy and return it."""
        new_cache = kv_cache.clone()
        q, qr, descale_qr, _ = torch.ops.pypto_gym.attn_prologue_pypto.default(
            x,
            wqa,
            wqb,
            wkv,
            descale_x,
            descale_wqa,
            descale_wqb,
            descale_wkv,
            norm_weight_qr,
            norm_weight_kv,
            rope_sin,
            rope_cos,
            cache_index,
            new_cache,
            qr_norm=qr_norm,
            norm_eps=norm_eps,
            wqa_dtype=wqa_dtype,
            wqb_dtype=wqb_dtype,
        )
        return q, qr, descale_qr, new_cache

    @_attn_prologue_functional.register_fake
    def _attn_prologue_functional_fake(
        x,
        wqa,
        wqb,
        wkv,
        descale_x,
        descale_wqa,
        descale_wqb,
        descale_wkv,
        norm_weight_qr,
        norm_weight_kv,
        rope_sin,
        rope_cos,
        cache_index,
        kv_cache,
        qr_norm=None,
        norm_eps=1e-6,
        wqa_dtype: str = "w8a8",
        wqb_dtype: str = "w8a8",
    ):
        t = x.shape[0]
        return (
            torch.empty((t, _N, _D), dtype=torch.bfloat16, device=x.device),
            torch.empty((t, _R), dtype=torch.float8_e4m3fn, device=x.device),
            torch.empty(
                (t, _SCALE_GROUPS, 2), dtype=torch.float8_e8m0fnu, device=x.device
            ),
            torch.empty_like(kv_cache),
        )


def _register_functionalization():
    """Route compile-time in-place calls to the pure facade (mla_prolog_v3 pattern)."""
    try:
        op = torch.ops.pypto_gym.attn_prologue_pypto.default
    except AttributeError:
        return
    if getattr(op, "_gym_functionalize_registered", False):
        return
    op._gym_functionalize_registered = True

    @op.py_functionalize_impl
    def _attn_prologue_functionalize(
        ctx,
        x,
        wqa,
        wqb,
        wkv,
        descale_x,
        descale_wqa,
        descale_wqb,
        descale_wkv,
        norm_weight_qr,
        norm_weight_kv,
        rope_sin,
        rope_cos,
        cache_index,
        kv_cache,
        qr_norm=None,
        *,
        norm_eps=1e-6,
        wqa_dtype: str = "w8a8",
        wqb_dtype: str = "w8a8",
    ):
        pos = (
            x,
            wqa,
            wqb,
            wkv,
            descale_x,
            descale_wqa,
            descale_wqb,
            descale_wkv,
            norm_weight_qr,
            norm_weight_kv,
            rope_sin,
            rope_cos,
            cache_index,
            kv_cache,
        )
        pos_u = ctx.unwrap_tensors(pos)
        qr_u = None if qr_norm is None else ctx.unwrap_tensors((qr_norm,))[0]
        with ctx.redispatch_to_next():
            outs = torch.ops.pypto_gym.attn_prologue_pypto_functional(
                *pos_u,
                qr_norm=qr_u,
                norm_eps=norm_eps,
                wqa_dtype=wqa_dtype,
                wqb_dtype=wqb_dtype,
            )
        q, qr, descale_qr, new_cache = outs
        ctx.replace(kv_cache, new_cache)
        ctx.commit_update(kv_cache)
        ctx.sync(kv_cache)
        return ctx.wrap_tensors((q, qr, descale_qr, new_cache))

    @impl(_library(), _OP_NAME, "Functionalize")
    def _attn_prologue_functionalize_dispatch(*args, **kwargs):
        """C++ dispatcher Functionalize kernel (required in addition to py impl)."""
        from torch._subclasses.functional_tensor import CppFunctionalizeAPI

        return _attn_prologue_functionalize(CppFunctionalizeAPI(), *args, **kwargs)


def _register_aclgraph_reinplace():
    """Let the ACLGraph pass rewrite the facade back to the in-place operator.

    Only fires when ``kv_cache`` is not a program input (see graph_pass Step 1b).
    """
    try:
        functional = torch.ops.pypto_gym.attn_prologue_pypto_functional.default
        inplace = torch.ops.pypto_gym.attn_prologue_pypto.default
    except AttributeError:
        return
    modules = (
        # npugraph_ex and torch_npu.dynamo.npugraph_ex import the same file as
        # two distinct module objects with separate registries; the ACLGraph
        # pass reads the top-level one.
        "npugraph_ex._acl_concrete_graph.graph_pass",
        "torch_npu.dynamo.npugraph_ex._acl_concrete_graph.graph_pass",
        "torchair._acl_concrete_graph.graph_pass",
        "torch_npu.dynamo.torchair._acl_concrete_graph.graph_pass",
    )
    for module_name in modules:
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        registry = getattr(module, "inplaceable_npu_ops", None)
        entry = getattr(module, "InplaceableNpuOp", None)
        if registry is None or entry is None:
            continue
        extra_check = getattr(
            module, "check_multi_stream_for_multi_reinplace", lambda node: True
        )
        registry[functional] = entry(
            inplace_op=inplace,
            mutated_arg=[_KV_CACHE_ARG_INDEX],
            extra_check=extra_check,
        )


_register_functionalization()
# Opt-in: torch_npu 2.13's multi-inplace pass rewrites the getitem users of a
# tuple-returning functional op to the mutated buffer, which corrupts the graph.
# Enable only with a torch_npu build that fixes that pass.
if os.environ.get("GYM_PROLOGUE_ACLGRAPH_REINPLACE") == "1":
    _register_aclgraph_reinplace()


def _check_args(qr_norm, norm_eps, wqa_dtype, wqb_dtype):
    for name, value in (("wqa_dtype", wqa_dtype), ("wqb_dtype", wqb_dtype)):
        if not isinstance(value, str) or value not in ("w8a8", "w4a8"):
            raise ValueError(f'{name} must be "w8a8" or "w4a8", got {value!r}')
    if wqa_dtype != "w8a8":
        raise ValueError("wqa_dtype=w4a8 is not supported by this kernel; use w8a8")
    if (
        isinstance(norm_eps, bool)
        or not isinstance(norm_eps, (int, float))
        or not math.isfinite(norm_eps)
        or norm_eps <= 0
    ):
        raise ValueError("norm_eps must be a finite positive scalar")


def attn_prologue_pypto(
    x,
    wqa,
    wqb,
    wkv,
    descale_x,
    descale_wqa,
    descale_wqb,
    descale_wkv,
    norm_weight_qr,
    norm_weight_kv,
    rope_sin,
    rope_cos,
    cache_index,
    kv_cache,
    qr_norm=None,
    norm_eps=1e-6,
    *,
    wqa_dtype="w8a8",
    wqb_dtype="w8a8",
):
    """Return (q, qr, descale_qr); kv_cache is updated in place.

    Runs the installed ACLNN binary on the current NPU stream. Inputs follow the
    operator contract: x/wqa/wkv are E4M3 (weights FRACTAL_NZ), descales E8M0,
    rope/norm weights FP32, cache_index INT64 and kv_cache UINT8 [P,BS,1,544].
    ``wqb_dtype="w8a8"`` (default) requires E4M3 FRACTAL_NZ [N*D,R]
    (W8A8). ``wqb_dtype="w4a8"`` requires the plain ND packed-grid UINT8
    [R/32, N*D*16] (A8W4; one grid row per K32 block, no format cast).
    ``wqa_dtype="w8a8"`` is the only supported Wqa mode.
    Quantization is not inferred from the carrier dtype. The operator provides forward
    computation only.

    Under ``torch.compile`` the call is functionalized to the pure facade; the
    updated cache is propagated by AOT functionalization.  Use
    :func:`attn_prologue_pypto_functional` to consume the returned cache and
    avoid the graph-boundary write-back.
    """
    _check_args(qr_norm, norm_eps, wqa_dtype, wqb_dtype)
    q, qr, descale_qr, _ = torch.ops.pypto_gym.attn_prologue_pypto.default(
        x,
        wqa,
        wqb,
        wkv,
        descale_x,
        descale_wqa,
        descale_wqb,
        descale_wkv,
        norm_weight_qr,
        norm_weight_kv,
        rope_sin,
        rope_cos,
        cache_index,
        kv_cache,
        qr_norm=qr_norm,
        norm_eps=float(norm_eps),
        wqa_dtype=wqa_dtype,
        wqb_dtype=wqb_dtype,
    )
    return q, qr, descale_qr.view(torch.int8)


def attn_prologue_pypto_functional(
    x,
    wqa,
    wqb,
    wkv,
    descale_x,
    descale_wqa,
    descale_wqb,
    descale_wkv,
    norm_weight_qr,
    norm_weight_kv,
    rope_sin,
    rope_cos,
    cache_index,
    kv_cache,
    qr_norm=None,
    norm_eps=1e-6,
    *,
    wqa_dtype="w8a8",
    wqb_dtype="w8a8",
):
    """Functional entry: return (q, qr, descale_qr, new_kv_cache).

    ``kv_cache`` is **not** modified.  The caller must thread ``new_kv_cache``
    to every later consumer; this avoids the graph-boundary write-back copy.
    """
    _check_args(qr_norm, norm_eps, wqa_dtype, wqb_dtype)
    q, qr, descale_qr, new_cache = torch.ops.pypto_gym.attn_prologue_pypto_functional(
        x,
        wqa,
        wqb,
        wkv,
        descale_x,
        descale_wqa,
        descale_wqb,
        descale_wkv,
        norm_weight_qr,
        norm_weight_kv,
        rope_sin,
        rope_cos,
        cache_index,
        kv_cache,
        qr_norm=qr_norm,
        norm_eps=float(norm_eps),
        wqa_dtype=wqa_dtype,
        wqb_dtype=wqb_dtype,
    )
    return q, qr, descale_qr.view(torch.int8), new_cache
