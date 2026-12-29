# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""End-to-end operator checks for typical shapes and shape/value boundaries."""

import math
import os

import pytest
import torch
import torch_npu  # Register the NPU backend.

from mega_mhc_pypto_golden_cpu import make_inputs, mega_mhc_pypto_golden_cpu
from mega_mhc_pypto_precision_compare import assert_outputs
from op_caller import get_mode, get_op_caller

pytestmark = pytest.mark.soc("950")
torch_only = pytest.mark.skipif(
    get_mode() != "torch", reason="requires the Torch binding"
)


def operator_entry(api="python"):
    if get_mode() == "torch" and api == "torch":
        import pypto_gym

        pypto_gym.load("mega_mhc_pypto")
        return torch.ops.pypto_gym.mega_mhc_pypto
    return get_op_caller("mega_mhc_pypto")


@pytest.fixture(scope="module", autouse=True)
def limit_mix_cores():
    """Use at most 28 mix cores in all modes."""
    torch.npu.set_device(int(os.environ.get("TILE_FWK_DEVICE_ID", 0)))
    torch.npu.set_device_limit(torch.npu.current_device(), cube_num=28, vector_num=56)
    torch.npu.set_stream_limit(torch.npu.current_stream(), cube_num=28, vector_num=56)


# T, H, input distribution, batch override, and API variant for Torch mode.
# Each entry is one complete operator call, not a sub-kernel or framework test.
CASES = [
    # One typical shape for each supported H, including the two larger workloads.
    pytest.param(128, 1024, "random", None, "python", id="typical_t128_h1024"),
    pytest.param(128, 2048, "random", None, "torch", id="typical_t128_h2048"),
    pytest.param(128, 3072, "random", None, "python", id="typical_t128_h3072"),
    pytest.param(200, 4096, "random", None, "torch", id="typical_t200_h4096"),
    pytest.param(128, 5120, "random", None, "python", id="typical_t128_h5120"),
    pytest.param(80, 5120, "random", None, "torch", id="typical_t80_h5120"),
    pytest.param(96, 5120, "random", None, "torch", id="typical_t96_h5120"),
    pytest.param(100, 5120, "random", None, "torch", id="typical_t100_h5120"),
    pytest.param(120, 5120, "random", None, "torch", id="typical_t120_h5120"),
    pytest.param(144, 5120, "random", None, "torch", id="typical_t144_h5120"),
    pytest.param(128, 6144, "random", None, "torch", id="typical_t128_h6144"),
    pytest.param(1025, 7168, "random", None, "python", id="typical_t1025_h7168"),
    # Empty and smallest nonempty token dimensions.
    pytest.param(0, 1024, "random", None, "torch", id="empty_t0_h1024"),
    pytest.param(1, 7168, "random", None, "python", id="single_t1_h7168"),
    # Partial/full/next token job (32 tokens in the batch16 configuration).
    pytest.param(31, 4096, "random", None, "torch", id="small_tail_t31_h4096"),
    pytest.param(32, 4096, "random", None, "python", id="small_tail_t32_h4096"),
    pytest.param(33, 4096, "random", None, "torch", id="small_tail_t33_h4096"),
    # Partial/full/next block for the two batch16 block capacities.
    pytest.param(255, 4096, "random", None, "python", id="block_t255_h4096"),
    pytest.param(256, 4096, "random", None, "torch", id="block_t256_h4096"),
    pytest.param(257, 4096, "random", None, "python", id="block_t257_h4096"),
    pytest.param(223, 7168, "random", None, "torch", id="block_t223_h7168"),
    pytest.param(224, 7168, "random", None, "python", id="block_t224_h7168"),
    pytest.param(225, 7168, "random", None, "torch", id="block_t225_h7168"),
    # The automatic batch16 -> batch8 shape threshold, including a batch8 tail.
    pytest.param(4095, 7168, "random", None, "python", id="dispatch_t4095_h7168"),
    pytest.param(4096, 7168, "random", None, "torch", id="dispatch_t4096_h7168"),
    pytest.param(4097, 7168, "random", None, "python", id="dispatch_t4097_h7168"),
    # Degenerate RMS inputs: zero and small nonzero values.
    pytest.param(1, 1024, "zero", None, "torch", id="zeros_t1_h1024"),
    pytest.param(5, 3072, "tiny", None, "python", id="near_zero_t5_h3072"),
    # A caller may still force batch16 at the automatic switch point.
    pytest.param(4096, 7168, "random", 16, "torch", id="force_batch16_t4096_h7168"),
]


def guarded(shape, dtype, device):
    base = torch.full((math.prod(shape) + 256,), 37, dtype=dtype, device=device)
    return base[128:-128].view(shape), base


def check_guards(bases):
    for base in bases:
        assert bool((base[:128] == 37).all()), "prefix guard overwritten"
        assert bool((base[-128:] == 37).all()), "suffix guard overwritten"


@pytest.mark.parametrize("tokens,hidden,data_mode,batch,api", CASES)
def test_mega_mhc_pypto(tokens, hidden, data_mode, batch, api, device):
    cpu = make_inputs(tokens, hidden, seed=2026 + tokens, mode=data_mode)
    expected = mega_mhc_pypto_golden_cpu(*cpu)
    input_pairs = [guarded(tuple(value.shape), value.dtype, device) for value in cpu]
    inputs = tuple(pair[0] for pair in input_pairs)
    for value, original in zip(inputs, cpu):
        value.copy_(original)
    options = {} if batch is None else {"batch": batch}
    outputs = operator_entry(api)(*inputs, **options)
    torch.npu.synchronize()
    assert_outputs(outputs, expected)
    for value, original in zip(inputs, cpu):
        torch.testing.assert_close(value.cpu(), original, rtol=0, atol=0)
    check_guards([base for _, base in input_pairs])


@torch_only
def test_mega_mhc_pypto_rejects_internal_storage(device):
    inputs = [value.to(device) for value in make_inputs(33, 1024, seed=2026)]
    inputs[0] = torch_npu.npu_format_cast(inputs[0], 29)  # FRACTAL_NZ
    assert inputs[0].is_contiguous()  # Logical contiguity cannot detect NZ.
    torch.npu.synchronize()

    # Validation must fail on the caller thread, before any ACLNN work is queued.
    with pytest.raises(RuntimeError, match="x must use contiguous ND or NCHW storage"):
        operator_entry("torch")(*inputs)
    torch.npu.synchronize()


@pytest.mark.parametrize("tokens", [80, 96])
@pytest.mark.parametrize("quant_mode", [0, 1])
def test_mega_mhc_pypto_format0_residual(tokens, quant_mode, device):
    cpu = make_inputs(tokens, 5120, seed=2122)
    expected = mega_mhc_pypto_golden_cpu(*cpu, quant_mode=quant_mode)
    inputs = [value.to(device) for value in cpu]
    inputs[1] = torch_npu.npu_format_cast(inputs[1], 0)
    assert torch_npu.get_npu_format(inputs[1]) == 0
    assert inputs[1].is_contiguous()
    address = inputs[1].data_ptr()
    outputs = operator_entry("torch")(*inputs, quant_mode=quant_mode)
    torch.npu.synchronize()
    assert_outputs(outputs, expected)
    assert inputs[1].data_ptr() == address
    assert torch_npu.get_npu_format(inputs[1]) == 0
    torch.testing.assert_close(inputs[1].cpu(), cpu[1], rtol=0, atol=0)


@pytest.mark.parametrize(
    "tokens,hidden",
    [
        (80, 5120),
        (96, 5120),
        (100, 5120),
        (120, 5120),
        (144, 5120),
        (128, 1024),
        (200, 4096),
        pytest.param(1, 5120, id="quant_single_t1_h5120"),
        pytest.param(97, 3072, id="quant_tail_t97_h3072"),
        pytest.param(257, 5120, id="quant_workspace_reuse_t257_h5120"),
    ],
)
def test_mega_mhc_pypto_quant(tokens, hidden, device):
    cpu = make_inputs(tokens, hidden, seed=2026 + tokens, mode="random")
    expected = mega_mhc_pypto_golden_cpu(*cpu, quant_mode=1)
    inputs = tuple(value.to(device) for value in cpu)
    outputs = operator_entry("torch")(*inputs, quant_mode=1)
    torch.npu.synchronize()
    assert_outputs(outputs, expected)


@pytest.mark.parametrize("tokens", [80, 96, 100, 120, 144])
@pytest.mark.parametrize("batch", [None, 16])
@pytest.mark.parametrize(
    "seed,mode", [(2123, "random"), (2026, "random"), (2122, "zero"), (2122, "tiny")]
)
def test_mega_mhc_pypto_quant_contract(tokens, seed, mode, batch, device):
    """Validate the shared pipeline with exact MXFP8 output bytes."""
    cpu = make_inputs(tokens, 5120, seed=seed, mode=mode)
    expected = mega_mhc_pypto_golden_cpu(*cpu, quant_mode=1)
    inputs = tuple(value.to(device) for value in cpu)
    outputs = operator_entry()(*inputs, batch=batch, quant_mode=1)
    torch.npu.synchronize()
    assert_outputs(outputs, expected)
    for value, original in zip(inputs, cpu):
        torch.testing.assert_close(value.cpu(), original, rtol=0, atol=0)
