# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Static-kernel compile guard for attn_prologue_pypto.

`python3 build_ci.py -c -s --ops attn_prologue_pypto` installs the wheel and
runs this directory in torch mode, so this module exercises the full
``npugraph_ex + static_kernel_compile=True`` path through the public frontend.

The kernel mutates ``kv_cache`` (``Tensor(a!)``). A registered
``py_functionalize_impl`` rewrites compile-time calls to the pure facade
``attn_prologue_pypto_functional``, and a ``Functionalize`` dispatcher kernel
keeps torch from inserting ``auto_functionalized_v2``.

Covered cases:
  * production: ``kv_cache`` is a graph input -> facade + one boundary ``copy_``;
  * functional entry: the caller threads the returned cache -> no graph copy;
  * reinplace (opt-in): cache created inside the graph -> backend rewrites the
    facade to the in-place op.  torch_npu 2.13's multi-inplace pass corrupts the
    getitem users of a tuple-returning op, so it is skipped unless
    ``GYM_PROLOGUE_ACLGRAPH_REINPLACE=1`` and a fixed backend is installed.

Assertions:
  * the facade operator is registered;
  * compiled q/qr/descale_qr equal the eager reference;
  * the caller's kv_cache is byte-identical to the eager reference;
  * a static kernel run package / opcompile json is produced.

Environment:
  GYM_STATIC_KERNEL_DIR    stable output/cache dir (default: one directory shared
                           by the tests of this module)
  GYM_PROLOGUE_ACLGRAPH_REINPLACE=1   enable the reinplace mechanism case
"""

import importlib
import os
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
torch_npu = pytest.importorskip("torch_npu")
pypto_gym = pytest.importorskip("pypto_gym")

HERE = Path(__file__).resolve().parent
_ASSETS = HERE / "assets"
if str(_ASSETS) not in sys.path:
    sys.path.insert(0, str(_ASSETS))
golden = pytest.importorskip("attn_prologue_pypto_golden_cpu")

OP_NAME = "attn_prologue_pypto"
_NZ = 29
_E4M3 = torch.float8_e4m3fn
_E8M0 = torch.float8_e8m0fnu
_WEIGHTS = ("wqa", "wqb", "wkv")
_PER_TOKEN = ("x", "descale_x", "rope_sin", "rope_cos", "cache_index")


def _npu_available() -> bool:
    try:
        return bool(torch.npu.is_available() and torch.npu.device_count() > 0)
    except Exception:
        return False


def _npugraph_ex_available() -> bool:
    try:
        return "npugraph_ex" in torch._dynamo.list_backends()
    except Exception:
        return False


pytestmark = [
    # The operator only supports Ascend 950; stest filters cases by this marker.
    pytest.mark.soc("950"),
    pytest.mark.static_kernel_compile,
    pytest.mark.skipif(not _npu_available(), reason="NPU is not available"),
    pytest.mark.skipif(
        not _npugraph_ex_available(), reason="npugraph_ex backend is not registered"
    ),
]


def _to_device(name, value, device):
    """Move one ND fixture to device, preserving encoded FP8 bytes (weights NZ)."""
    if name in ("x",) + _WEIGHTS:
        dtype = _E4M3
    elif name in ("descale_x", "descale_wqa", "descale_wqb", "descale_wkv"):
        dtype = _E8M0
    else:
        return value.to(device)
    payload = value.contiguous().view(torch.int8).to(device)
    if name in _WEIGHTS:
        payload = torch_npu.npu_format_cast(payload, _NZ)
    return payload.view(dtype)


def _build_inputs(device):
    """Production-shape weights + one T=96 decode case from the operator golden."""
    weights = golden.SharedWeights()
    case = golden.Case("decode", 16, 6)  # T = 96
    inputs = golden.make_case_inputs(case, weights)
    values = {
        name: _to_device(name, value, device) for name, value in weights.fields.items()
    }
    for name in _PER_TOKEN:
        values[name] = _to_device(name, getattr(inputs, name), device)
    values["kv_cache"] = inputs.kv_cache.to(device)
    return values


def _call(compute, values, cache):
    return compute(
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
        qr_norm=None,
        norm_eps=1e-6,
    )


class _ComputeOnly(torch.nn.Module):
    """Call the public frontend; graph mode routes to the functional facade."""

    def __init__(self, compute):
        super().__init__()
        self.compute = compute

    def forward(self, x, wqa, wqb, wkv, dx, dwa, dwb, dwkv, nq, nkv, rs, rc, ci, cache):
        return self.compute(
            x,
            wqa,
            wqb,
            wkv,
            dx,
            dwa,
            dwb,
            dwkv,
            nq,
            nkv,
            rs,
            rc,
            ci,
            cache,
            qr_norm=None,
            norm_eps=1e-6,
        )


def _equal(a, b):
    """torch.equal on NPU cannot compare FP8 (aclnnEqual rejects it); use bytes."""
    if a.dtype in (torch.float8_e4m3fn, torch.float8_e8m0fnu):
        return torch.equal(a.view(torch.uint8), b.view(torch.uint8))
    return torch.equal(a, b)


@pytest.fixture(scope="module")
def static_kernel_dir(tmp_path_factory):
    """Output directory shared by the static-kernel tests of this module.

    ``op_compiler`` only builds a run package for an operator that is not a static
    kernel yet. The first test to compile installs the static kernel and the
    operator is reselected in this process, so later tests compile nothing new.
    One shared directory lets every test find the run package and opcompile json
    regardless of execution order.
    """
    default_dir = str(tmp_path_factory.mktemp("static_kernel"))
    out_dir = Path(os.environ.get("GYM_STATIC_KERNEL_DIR", default_dir)).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def test_static_kernel_compile(device, static_kernel_dir, monkeypatch):
    compute = pypto_gym.get_ops(OP_NAME)
    assert compute is not None, f"{OP_NAME} is not available in the installed wheel"
    # Loading the binding imports the frontend, which registers the facade.
    assert hasattr(torch.ops.pypto_gym, "attn_prologue_pypto_functional"), (
        "functional facade was not registered by the frontend"
    )

    out_dir = static_kernel_dir
    # static_kernel_compile writes under cwd/static_kernel_compile_outputs/.
    monkeypatch.chdir(out_dir)

    values = _build_inputs(device)
    cache_ref = values["kv_cache"].clone()
    cache_run = values["kv_cache"].clone()

    ref = _call(compute, values, cache_ref)
    torch.npu.synchronize()

    options = {
        "static_kernel_compile": True,
        # All three weights use FRACTAL_NZ; npugraph_ex input cloning would
        # reset their format metadata to ND.
        "clone_input": False,
    }
    compiled = torch.compile(
        _ComputeOnly(compute),
        backend="npugraph_ex",
        options=options,
        dynamic=False,
        fullgraph=True,
    )
    out = compiled(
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
        cache_run,
    )
    torch.npu.synchronize()

    for index, (got, want) in enumerate(zip(out, ref)):
        assert _equal(got, want), (
            f"static compiled output #{index} mismatch (maxdiff="
            f"{(got.float() - want.float()).abs().max().item():.3e})"
        )
    assert torch.equal(cache_run, cache_ref), "kv_cache was not updated identically"

    runs = list(out_dir.rglob("static_kernel_*.run"))
    assert runs, f"static_kernel_compile produced no run package under {out_dir}"
    opcompile = list(out_dir.rglob("AttnProloguePypto_*.json"))
    assert opcompile, "static_kernel_compile produced no AttnProloguePypto json"


# The opc compile dominates the runtime; let the on-board scheduler see it.
test_static_kernel_compile.duration_estimate = 600


def test_functional_entry_threads_cache(device_id, static_kernel_dir, monkeypatch):
    """1-copy path: caller consumes the returned cache instead of in-place update."""
    fe = importlib.import_module("pypto_gym._bindings.frontends.attn_prologue_pypto")
    functional = fe.attn_prologue_pypto_functional
    compute = pypto_gym.get_ops(OP_NAME)
    assert compute is not None, f"{OP_NAME} is not available in the installed wheel"

    torch.npu.set_device(device_id)
    device = f"npu:{device_id}"
    out_dir = static_kernel_dir
    monkeypatch.chdir(out_dir)

    values = _build_inputs(device)
    initial = values["kv_cache"].clone()
    cache_ref = values["kv_cache"].clone()
    cache_run = values["kv_cache"].clone()

    ref = _call(compute, values, cache_ref)
    torch.npu.synchronize()

    class Net(torch.nn.Module):
        def forward(
            self, x, wqa, wqb, wkv, dx, dwa, dwb, dwkv, nq, nkv, rs, rc, ci, cache
        ):
            return functional(
                x,
                wqa,
                wqb,
                wkv,
                dx,
                dwa,
                dwb,
                dwkv,
                nq,
                nkv,
                rs,
                rc,
                ci,
                cache,
                qr_norm=None,
                norm_eps=1e-6,
            )

    options = {"static_kernel_compile": True, "clone_input": False}
    compiled = torch.compile(
        Net(), backend="npugraph_ex", options=options, dynamic=False, fullgraph=True
    )
    out = compiled(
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
        cache_run,
    )
    torch.npu.synchronize()

    for index in range(3):
        assert _equal(out[index], ref[index]), f"output #{index} mismatch"
    assert torch.equal(out[3], cache_ref), "functional cache mismatch"
    assert torch.equal(cache_run, initial), "functional entry must not mutate kv_cache"
    assert list(out_dir.rglob("static_kernel_*.run"))
    assert list(out_dir.rglob("AttnProloguePypto_*.json"))


# The opc compile is the same order as the production case.
test_functional_entry_threads_cache.duration_estimate = 600


@pytest.mark.skipif(
    os.environ.get("GYM_PROLOGUE_ACLGRAPH_REINPLACE") != "1",
    reason="opt-in: torch_npu 2.13 multi-inplace pass corrupts tuple outputs",
)
def test_reinplace_internal_cache(device_id, static_kernel_dir, monkeypatch):
    """0-copy mechanism: cache is created inside the graph and reinplaced.

    Requires a torch_npu build whose multi-inplace pass keeps the functional
    op's getitem users intact.  With torch_npu 2.13 the pass rewrites them to
    the mutated buffer and the graph fails with an IndexError.
    """
    fe = importlib.import_module("pypto_gym._bindings.frontends.attn_prologue_pypto")
    compute = pypto_gym.get_ops(OP_NAME)
    graph_pass = pytest.importorskip("npugraph_ex._acl_concrete_graph.graph_pass")
    functional_op = torch.ops.pypto_gym.attn_prologue_pypto_functional.default
    assert functional_op in graph_pass.inplaceable_npu_ops

    calls = []
    opdef = fe._attn_prologue_functional
    original = opdef._backend_fns[None]

    def spy(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    opdef._backend_fns[None] = spy
    try:
        torch.npu.set_device(device_id)
        device = f"npu:{device_id}"
        out_dir = static_kernel_dir
        monkeypatch.chdir(out_dir)

        values = _build_inputs(device)
        shape = tuple(values["kv_cache"].shape)
        cache_ref = torch.zeros(shape, dtype=torch.uint8, device=device)
        ref = _call(compute, values, cache_ref)
        torch.npu.synchronize()

        class Net(torch.nn.Module):
            def forward(
                self, x, wqa, wqb, wkv, dx, dwa, dwb, dwkv, nq, nkv, rs, rc, ci
            ):
                cache = torch.zeros(shape, dtype=torch.uint8, device=x.device)
                q, qr, descale_qr = compute(
                    x,
                    wqa,
                    wqb,
                    wkv,
                    dx,
                    dwa,
                    dwb,
                    dwkv,
                    nq,
                    nkv,
                    rs,
                    rc,
                    ci,
                    cache,
                    qr_norm=None,
                    norm_eps=1e-6,
                )
                return q, qr, descale_qr, cache

        options = {"static_kernel_compile": True, "clone_input": False}
        compiled = torch.compile(
            Net(), backend="npugraph_ex", options=options, dynamic=False, fullgraph=True
        )
        out = compiled(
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
        )
        torch.npu.synchronize()

        for index in range(3):
            assert _equal(out[index], ref[index]), f"output #{index} mismatch"
        assert torch.equal(out[3], cache_ref), "cache mismatch"
        assert not calls, "functional facade ran: reinplace did not fire"
        assert list(out_dir.rglob("static_kernel_*.run"))
    finally:
        opdef._backend_fns[None] = original
