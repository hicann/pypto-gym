# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Static-kernel compile guard for mega_mhc_pypto.

`python3 build_ci.py -c -s --ops mega_mhc_pypto` installs the wheel and runs
this directory in torch mode, so this module exercises the full
``npugraph_ex + static_kernel_compile=True`` path.

The operator schema is already functionalization-safe (no output alias), and
the kernel uses the raw-pointer ACLNN ABI.  The only graph-mode requirement is
``clone_input=False``: npugraph_ex's input cloning (``empty_like``) breaks the
kernel's GM addressing for this fused MIX kernel (AI Core MTE fault), so the
captured graph must consume the caller's buffers directly.

quant_mode=0 leaves y_quant/y_scale uninitialized; only outputs 0..4 are
defined and compared.

Environment:
  GYM_STATIC_KERNEL_DIR    stable output/cache dir (default: pytest tmp_path)
"""

import os
import sys
from pathlib import Path

import pytest

from op_caller import get_mode

if get_mode() != "torch":
    pytest.skip(
        "static kernel compilation requires the Torch binding", allow_module_level=True
    )

torch = pytest.importorskip("torch")
torch_npu = pytest.importorskip("torch_npu")
pypto_gym = pytest.importorskip("pypto_gym")

HERE = Path(__file__).resolve().parent
_ASSETS = HERE / "assets"
if str(_ASSETS) not in sys.path:
    sys.path.insert(0, str(_ASSETS))
golden = pytest.importorskip("mega_mhc_pypto_golden_cpu")

OP_NAME = "mega_mhc_pypto"
T_DEFAULT, H_DEFAULT = 96, 5120
# quant_mode=0: outputs 0..4 are defined, y_quant/y_scale are uninitialized.
_DEFINED_OUTPUTS = 5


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


class _ComputeOnly(torch.nn.Module):
    def __init__(self, compute):
        super().__init__()
        self.compute = compute

    def forward(
        self,
        x,
        residual,
        previous_mix,
        post_mix,
        comb_res_mix,
        fn,
        mix_scales,
        mix_bases,
        rmsnorm_weight,
    ):
        return self.compute(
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


def _ensure_device_limits(device_id):
    """Pin the MIX grid, but only if no other module set it first.

    ``set_device_limit``/``set_stream_limit`` are process-wide call-once APIs;
    the acceptance module's autouse fixture also calls them.
    """
    torch.npu.set_device(device_id)
    if not getattr(torch.npu.set_device_limit, "called", False):
        torch.npu.set_device_limit(
            torch.npu.current_device(), cube_num=28, vector_num=56
        )
    if not getattr(torch.npu.set_stream_limit, "called", False):
        torch.npu.set_stream_limit(
            torch.npu.current_stream(), cube_num=28, vector_num=56
        )


def test_static_kernel_compile(device_id, tmp_path, monkeypatch):
    compute = pypto_gym.get_ops(OP_NAME)
    assert compute is not None, f"{OP_NAME} is not available in the installed wheel"

    # The binary acceptance suite pins the MIX grid to 28 cube / 56 vector.
    _ensure_device_limits(device_id)
    device = f"npu:{device_id}"

    out_dir = Path(os.environ.get("GYM_STATIC_KERNEL_DIR", str(tmp_path))).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    # static_kernel_compile writes under cwd/static_kernel_compile_outputs/.
    monkeypatch.chdir(out_dir)

    cpu = golden.make_inputs(T_DEFAULT, H_DEFAULT, seed=2096)
    inputs = tuple(value.to(device) for value in cpu)

    ref = compute(*inputs)
    torch.npu.synchronize()

    options = {
        "static_kernel_compile": True,
        # empty_like input clones change the GM addressing this MIX kernel uses.
        "clone_input": False,
    }
    compiled = torch.compile(
        _ComputeOnly(compute),
        backend="npugraph_ex",
        options=options,
        dynamic=False,
        fullgraph=True,
    )
    out = compiled(*inputs)
    torch.npu.synchronize()

    for index in range(_DEFINED_OUTPUTS):
        assert torch.equal(out[index], ref[index]), (
            f"static compiled output #{index} mismatch"
        )

    runs = list(out_dir.rglob("static_kernel_*.run"))
    assert runs, f"static_kernel_compile produced no run package under {out_dir}"
    opcompile = list(out_dir.rglob("MegaMhcPypto_*.json"))
    assert opcompile, "static_kernel_compile produced no MegaMhcPypto json"
