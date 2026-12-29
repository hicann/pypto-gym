# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""WQB W4A8 test asset: MXFP4 quantization, packing grid and reference decode.

The weight contract is the packed-grid carrier: OCP E2M1 codes, two per byte
with the low nibble holding the even K value, arranged K32-block-major as the
row-major byte matrix ``[R/32, N*D*16]`` (one grid row per K32 block, 16 packed
bytes per output row).  A 128-N band's (N16,K32) panels are 2 KB contiguous
runs; the operator decodes one fractal per register straight into NZ order and
inserts into the L1 ring, so no host-side format cast is needed.

Only ``frozen`` E2M1/QAT-free math lives here; the device kernel never imports
this module.
"""

from __future__ import annotations

import torch

# OCP MXFP4 E2M1 values indexed by code (bit 3 = sign).
E2M1_VALUES = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)
E2M1 = torch.tensor(E2M1_VALUES, dtype=torch.float64)


def quantize_mx_fp4(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize BF16 values in groups of 32 to E2M1 codes plus E8M0 bytes.

    The shared exponent is the group's largest BF16 biased exponent (clamped to
    8) and the E8M0 byte is ``e - 1``, so the largest element lands in ``[2, 4)``
    and no code saturates.  Magnitudes round to nearest with ties to the even
    code index.
    """
    if x.device.type != "cpu" or x.dtype != torch.bfloat16 or x.shape[-1] % 64:
        raise ValueError("CPU BF16 input with K divisible by 64 required")
    blocks = x.contiguous().reshape(*x.shape[:-1], -1, 32)
    exponent = ((blocks.view(torch.int16).to(torch.int32) & 0x7F80) >> 7).amax(-1)
    exponent = exponent.clamp_min(8)
    grouped = blocks.double()
    scale = (exponent - 1).to(torch.uint8)
    scaled = grouped / torch.pow(2.0, exponent.double() - 128)[..., None]
    magnitude = scaled.abs()
    grid = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float64)
    index = torch.bucketize(magnitude, grid, right=True).sub(1).clamp(0, 6)
    lower = grid[index]
    upper = grid[index + 1]
    raise_index = (magnitude - lower) > (upper - magnitude)
    tie = (magnitude - lower) == (upper - magnitude)
    raise_index = raise_index | (tie & (index % 2 == 1))
    code = (index + raise_index.to(torch.int64)).clamp(max=7).to(torch.uint8)
    code = code + torch.where(scaled < 0, 8, 0).to(torch.uint8)
    return code.reshape(x.shape), scale.reshape(*x.shape[:-1], x.shape[-1] // 64, 2)


def pack_fp4_codes(codes: torch.Tensor) -> torch.Tensor:
    """Pack logical E2M1 codes into ND bytes: low nibble = even K, high = odd K."""
    if codes.dtype != torch.uint8 or codes.ndim < 1 or codes.shape[-1] % 2:
        raise ValueError("codes must be uint8 with an even last dimension")
    return (codes[..., 0::2] & 0x0F) | ((codes[..., 1::2] & 0x0F) << 4)


def pack_wqb_grid(codes: torch.Tensor) -> torch.Tensor:
    """[N*D,R] codes -> the packed-grid carrier [R/32, N*D*16] (K32-major).

    One grid row holds a K32 block of every output row (16 packed bytes each),
    so a 128-N band's (N16,K32) panels are 2 KB contiguous runs and the kernel
    decodes one NZ fractal per 256-byte register straight into the L1 insert.
    Plain row-major bytes: no ``npu_format_cast`` anywhere.
    """
    if codes.dtype != torch.uint8 or codes.ndim != 2:
        raise ValueError("codes must be uint8 [N*D,R]")
    n, r = codes.shape
    if r % 32:
        raise ValueError("R must be a multiple of 32")
    packed = pack_fp4_codes(codes.view(n, r // 32, 32))  # [n, R/32, 16]
    return packed.permute(1, 0, 2).contiguous().view(r // 32, n * 16)


def decode_w4(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Dequantize E2M1 codes with the packed E8M0 layout (FP32 out)."""
    factor = torch.pow(
        2.0, scales.view(torch.uint8).reshape(*codes.shape[:-1], -1).double() - 127
    )
    values = E2M1[codes.long()].reshape(*codes.shape[:-1], -1, 32)
    return (values * factor[..., None]).reshape(codes.shape).float()


def w4_weight(
    bf16_weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """BF16 weight [N,K] -> (codes, E8M0 scales, FP32 dequantized weight)."""
    codes, scales = quantize_mx_fp4(bf16_weight)
    return codes, scales, decode_w4(codes, scales)
