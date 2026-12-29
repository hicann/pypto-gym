# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ruff: noqa: F821
"""Unified FP32 attention prologue; independent original W4 and new W8.

T is dynamic in [1, 262144]. QA and QR normalization remain FP32 until MXFP8
quantization; QB remains FP32 until final RoPE/BF16 output. Packed A1 scales
are optional; ordinary logical scales use the same compute and sync pipeline.
W8 QB uses M256/N256 with resident QR for T > 128 (BigM), M128/N256 for
96 < T <= 128 (MidM), and M96/N256 for smaller T.
W4 uses its full original M128/N128/K256 pipeline, including split-K A1,
including two-M128 weight reuse for T129..256 and next-task vector production.
One MIX kernel hosts three implementations: the fused single-tile W4 path
(W4Fused), the other W4 shapes (WqbW4) and W8.
"""

import dataclasses
import torch

import torch_npu  # noqa: F401

import pypto_pro.language as pl
from pypto_pro.language import Vf as vf  # noqa: N813
from pypto_pro.runtime.platform import get_platform_info
from pypto_pro.runtime.tilingkey import TilingKeyField

# ---------------------------------------------------------------------------
# Frozen geometry / tiling constants
# ---------------------------------------------------------------------------
H = 5120  # hidden size (QA/KV reduction)
R = 1280  # rank size (QA output width / QB reduction)
N = 64  # head count
D = 512  # head size (KV output width / per-head Q width)
DR = 64  # RoPE width (tail)
DR_HALF = DR // 2  # 32

A1_M = 96
A1_N = 64
BASE_M = 128  # Physical QB/L0 tile capacity; logical row tiles use A1_M.
ROWS_VEC = BASE_M // 2  # Physical table capacity for each AIV half.
VL = 64  # FP32 lanes per vector register

W8_A1_PREFETCH = 4  # Load/consume distance; also used by the K index.
K0 = 128  # L0 K step; A1 loads two steps per K256 L1 panel.
SK0 = K0 // 32  # 4 MX scale groups per K step
NK_A = H // K0  # 40 (QA/KV K steps)
NK_B = R // K0  # 10 (QB K steps)
SQ_ALL_A = H // 32  # 160 (A-scale groups over full H)
SQ_ALL_B = R // 32  # 40  (A-scale groups over full R)

BN_A = 128  # QA/KV output column block
BN_B = 256  # QB output column block
BN_MAX = 256
QA_BLOCKS = R // BN_A  # 10
KV_BLOCKS = D // BN_A  # 4
HEAD_BLOCKS = D // BN_B  # 2 col-blocks per head
BEATS_PER_TILE = N * HEAD_BLOCKS  # 128
NA1 = QA_BLOCKS + KV_BLOCKS  # 14 A1 output col-blocks per tile (QA then KV)
# A1 groups 2 output col-blocks per unit so ONE X K-window load
# feeds both blocks' MMA -> X L2->L1 traffic halves (14 reloads/tile -> 7).  Needs
# 2 L0C accumulators (a1_acc depth-2) and 2 weight-scale slots (sb_l1 depth-2).
# QA_BLOCKS(10) and KV_BLOCKS(4) are both even, so groups are uniform (no rag).
A1_GRP = 2
QA_GROUPS = QA_BLOCKS // A1_GRP  # 5
KV_GROUPS = KV_BLOCKS // A1_GRP  # 2
NA1G = QA_GROUPS + KV_GROUPS  # 7 A1 groups per tile
# Work-distribution threshold: with at least this many T-tiles, split-T (one core
# owns a whole tile, qr staged once per tile) is best; below it, spread the QB
# (tile,head) units and the A1 (tile,block) units across all cores so decode/mid-T
# engage every core instead of idling 30 of 32.  Mirrors indexer_prologue_qw.
SPLIT_T_TILES = 32

MX_GROUP = 32
E8M0_BIAS = 127
QUANT_EXP_HEADROOM = 8
FP32_EXP_SHIFT = 23
E4M3_MAX = 448.0
INV_RANK = 1.0 / R  # hoisted: scalar float division is illegal inside a VF
INV_HEAD = 1.0 / D
QR_GROUPS = R // MX_GROUP  # 40
QR_PAD = ((R + VL - 1) // VL + 1) * VL  # 1344: pad qa/gamma so the last 32-group's
#                                          64-lane load stays in-tile
KV_VEC = D // VL  # 8 full 64-lane vectors per KV row
KV_QUANT_GROUPS = D // MX_GROUP  # 16 group-32 scales in the KV cache record
KV_RECORD_BYTES = D + 2 * KV_QUANT_GROUPS  # 544: E4M3 payload + BF16 scales
INV_E4M3_MAX = 0.002232142857142857  # 1/448, same literal as kv_compress

FRACTAL_NZ = 29
T_MAX = 262144


class AttnProloguePyptoTilingKey:
    """Weight L2 policy + optional qr_norm emission (host tiling keys).

    Profile 0: stream weights with NotAllocKeep (W8 T <= 96; W4 T <= 256).
    Profile 1: use the default policy so weights stay resident across tiles.
    QrNorm 0: the optional qr_norm output is absent; QrNorm 1: it is emitted.
    WideM selects W8 M256/N128 for T > 128 (legacy).  MidM (bit 5) selects
    the M128/N256 QB variant for 96 < T <= 128; BigM (bit 6) selects the
    M256/N256 QB with resident QR for T > 128; otherwise M96/N256.
    WqbW4 (bit 4) selects full original M128/N128/K256 W4 and ignores WideM.
    MidM (bit 5) selects the W8 N256 QB with a 128-row tile for 96 < T <= 128.
    BigM (bit 6) selects the W8 M256/N256 QB with resident QR for T > 128.
    W4Fused (bit 7) selects the fused W4 path for a single 128-row tile
    (T <= 128); the host sets it together with WqbW4.
    """

    Profile = TilingKeyField(bits=1, values=[0, 1])
    QrNorm = TilingKeyField(bits=1, values=[0, 1])
    PackedA1 = TilingKeyField(bits=1, values=[0, 1])
    WideM = TilingKeyField(bits=1, values=[0, 1])
    WqbW4 = TilingKeyField(bits=1, values=[0, 1])
    MidM = TilingKeyField(bits=1, values=[0, 1])
    BigM = TilingKeyField(bits=1, values=[0, 1])
    W4Fused = TilingKeyField(bits=1, values=[0, 1])


@dataclasses.dataclass
class AttnProloguePyptoTiling:
    t: int
    cache_rows: int
    block_size: int
    block_stride: int
    row_stride: int
    ws_rows: int
    norm_eps: float
    emit_qr_norm: int


# cross-core event ids: 0,1 = Cube->Vec "acc ready"; 2,3 = Vec->Cube "slot free".
# sync_all(MIX) steals 11,12,13 (AIC) / 12,13 (AIV) -> never use them by hand.
EV_READY = 0
EV_FREE = 3
EV_HEAD_READY = 10
HANDOFF_ROWS = 48
HANDOFF_DEPTH = 3
HANDOFF_WIDTH = 256
HANDOFF_SLOT_BYTES = HANDOFF_ROWS * HANDOFF_WIDTH * 4
HANDOFF_MUTEX = [14, 15, 26, 27][:HANDOFF_DEPTH]
_AIC_RESERVED = (11, 12, 13)

# ---------------------------------------------------------------------------
# On-chip address maps (byte offsets).  There is no allocator and overlap is not
# checked, so every map ends in an explicit fit assertion (see _check_constants).
# ---------------------------------------------------------------------------
# L1 (Mat, 512 KB)  — mapped for K0=256.  a_l1 (X K-slice) and b_nz (W
# K-slice) double in bytes; the depth-4 weight rotation is kept contiguous.  All
# region starts are 8 KB (0x2000) aligned as before; total 0x6C000=432 KB<=512 KB.
L1_A_L1 = 0x00000  # X K-slice [BASE_M,K0=256] e4m3 NZ, depth2 (0x00000,0x08000)=64KB
L1_SA_L1 = 0x10000  # descale_x [BASE_M,SQ_ALL_A] e8m0 ZZ (20KB)
L1_B_NZ = 0x16000  # W (wqa/wkv/wqb) K-slice [BN,K0=256] e4m3 NZ, depth4 slots 0,1
L1_SB_L1 = 0x36000  # descale_w [SQ_ALL_A,BN_A] e8m0 NN, depth2 (40KB)
L1_QR_L1 = 0x40000  # qr resident [BASE_M,R] e4m3 NZ (QB, 160KB)
L1_SQ_K = 0x68000  # descale_qr [BASE_M,SQ_ALL_B] e8m0 ZZ (QB)
L1_SW_K = 0x6A000  # descale_wqb [SQ_ALL_B,BN_B] e8m0 NN (QB), depth2 slot0
# sw_k rotates depth-2 (slot1 at 0x6C000): a single slot would make every beat's
# descale_wqb load WAR-stall on the previous beat's L1->L0B_MX scale moves; the
# rotation lets beat k+1's load issue while beat k's reads retire (same mechanism
# class as the b_nz rotation and the qr-load tile-change hoist).
L1_SW_K2 = 0x6C000  # descale_wqb depth2 slot1
# The two remaining scale buffers also rotate depth-2 (parked in the free L1
# tail) so a unit's load never WAR-stalls on the previous unit's last
# L1->L0_MX moves (same mechanism as the sw_k rotation).
L1_SA_L1_2 = 0x6E000  # descale_x depth2 slot1 (20KB)
L1_SQ_K2 = 0x74000  # descale_qr depth2 slot1 (5KB)
L1_B_NZ2 = 0x26000  # W K-slice depth4 slots 2,3 (0x26000,0x2E000)
L1_END = 0x7C000
L1_BYTES = 512 * 1024
# B 2-tile pair (pair-major QR hoist): A1 and B are separated by barrier2, so
# the B-only buffers are overlaid on the A1-dead region + the B tail.
# Layout during B:
#   QR tile0 [BASE_M,R]      0x40000 (existing L1_QR_L1, 160 KB)
#   QR tile1 [BASE_M,R]      0x00000 (overlay A1 X/scale/weight, 160 KB)
#   Wqb 5 x [BN_B,K0]        0x28000,0x30000,0x38000,0x68000,0x70000 (160 KB)
#   descale_qr tile0/tile1   0x78000,0x79400 (5 KB each)
#   descale_wqb full         0x7A800 (5 KB)
L1_QR1 = 0x00000  # QR tile1 [BASE_M,R] e4m3 NZ (160 KB)
L1_WBLK = 0x28000  # first of five Wqb K-slice slots
L1_SQK0 = 0x78000  # QR tile0 scale [BASE_M,SQ_ALL_B] e8m0 ZZ
L1_SQK1 = 0x79400  # QR tile1 scale
L1_SWBLK = 0x7A800  # descale_wqb [SQ_ALL_B,BN_B] e8m0 NN

# L0A (Left, 64 KB) / L0B (Right, 64 KB): [BASE_M,K0] / [K0,BN] e4m3, depth2
# At K0=256 each slot is 32 KB so depth-2 EXACTLY fills the 64 KB L0A/L0B.
L0A_BASE = 0x0000  # slots 0x0000, 0x8000
L0B_BASE = 0x0000  # slots 0x0000, 0x8000
L0_SLOT = BASE_M * K0  # 32 KB
L0_BYTES = 64 * 1024
# L0A_MX / L0B_MX (4 KB each): scale slot address == data slot address >> 4
L0MX_BASE = 0x0000  # slots 0x0000, 0x0800  (== 0x0000>>4, 0x8000>>4)
L0MX_BYTES = 4 * 1024

# L0C (Acc, 256 KB)
L0C_A1_ACC = 0x00000  # QA/KV acc [BASE_M,BN_A] FP32, depth2 (0x00000,0x10000)
L0C_Q_ACC = 0x20000  # QB acc [BASE_M,BN_B] FP32, depth2 (0x20000,0x30000)
L0C_END = 0x40000
L0C_BYTES = 256 * 1024

# UB (Vec, usable 216 KB)
UB_CV0 = 0x00000  # cv_ub slot0 [ROWS_VEC,BN_B] FP32 (32 KB)
UB_CV1 = 0x08000  # cv_ub slot1
UB_QA_ROW = 0x10000  # A2: qa row [1,QR_PAD] FP32
UB_GAMMA_QR = 0x11600  # A2: gamma_qr [1,QR_PAD] FP32
UB_QR_PAYLOAD = 0x12C00  # A2: qr payload [1,R] UINT8
UB_EXP = 0x13200  # A2: exponent scratch [1,VL] INT32
UB_SCALE_U8 = 0x13400  # A2: packed scale bytes [1,VL] UINT8
UB_KV_ROW = 0x13600  # A2: kv row [1,D] FP32
UB_GAMMA_KV = 0x13E00  # A2: gamma_kv [1,D] FP32
UB_KVB = 0x14600  # A2: kv record [1,544] UINT8 (payload + BF16 scales)
UB_COS_ROW = 0x14A00  # A2: cos row [1,DR] FP32
UB_SIN_ROW = 0x14C00  # A2: sin row [1,DR] FP32
UB_Q_BF16_0 = 0x15000  # B-epi: q bf16 out [ROWS_VEC,BN_B] depth2 (0x15000,0x19000)
UB_Q_BF16_1 = 0x19000
UB_COS_UB = 0x1D000  # B-epi: cos [ROWS_VEC,DR] FP32
UB_SIN_UB = 0x21000  # B-epi: sin [ROWS_VEC,DR] FP32
# L1 split-K (decode-only, gate n_tiles*NA1*2 <= num_cores): second ws band row
# staged for the A2 merge (fl(band0+band1) == 2-band Kahan, comp starts at 0).
UB_QA_ROW2 = 0x25000  # A2 merge: qa band-1 row [1,QR_PAD] FP32
UB_KV_ROW2 = 0x26600  # A2 merge: kv band-1 row [1,D] FP32
# Barrier-window preload: stage A2's first KV_PRE cos/sin rows BEFORE barrier1
# (the vector side is idle during A1) so the task-split KV arm skips those GM
# latencies inside the exposed A2 window.
# KV_PRE=4 covers EVERY KV task in the gated domain (n_tiles==2 => t_live<=256,
# stripe 64 => <=4 KV tasks per AIV); slots are [1,DR] FP32 at 512B stride.
KV_PRE = 4
UB_COS_PRE = 0x26E00  # preloaded cos rows, KV_PRE slots (256B used / 512B stride)
UB_SIN_PRE = 0x27600  # preloaded sin rows, KV_PRE slots
UB_QR_NORM = 0x27E00  # A2: normalized QR BF16 [1,R]
UB_COS_UB2 = 0x28800  # B-epi: tile1 cos [ROWS_VEC,DR] FP32
UB_SIN_UB2 = 0x2C800  # B-epi: tile1 sin [ROWS_VEC,DR] FP32
UB_END = 0x30800
UB_BYTES = 216 * 1024
UB_PRE_STRIDE = 512
# Preload mutex reservation: section_vector ids 0..17 are taken by the A2 /
# B-epi / split-K tiles (see make_tile_group calls); cos_pre/sin_pre take 18..25.
COS_PRE_MUTEX = (18, 19, 20, 21)
SIN_PRE_MUTEX = (22, 23, 24, 25)
_VEC_MUTEX_TAKEN = tuple(range(0, 18))


# Experiment live-region map; A1 and B accumulators share dead storage.
L1_A_L1 = 0
L1_SA_L1 = 327680
L1_B_NZ = 90112
L1_B_NZ2 = 155648
L1_SB_L1 = 368640
L1_QR_L1 = 262144
L1_SQ_K = 425984
L1_SW_K = 434176
L1_SW_K2 = 450560
L1_SA_L1_2 = 348160
L1_SQ_K2 = 491520
L1_END = 499712
L0_SLOT = 32768
L0C_A1_ACC = 0
L0C_Q_ACC = 0
L0C_END = 262144
UB_CV0 = 0
UB_CV1 = 65536
UB_QA_ROW = 131072
UB_GAMMA_QR = 136704
UB_QR_PAYLOAD = 142336
UB_EXP = 143872
UB_SCALE_U8 = 144384
UB_KV_ROW = 144896
UB_GAMMA_KV = 146944
UB_KVB = 148992
UB_COS_ROW = 150016
UB_SIN_ROW = 150528
UB_Q_BF16_0 = 0
UB_Q_BF16_1 = 65536
UB_QA_ROW2 = 151040
UB_KV_ROW2 = 156672
UB_COS_PRE = 158720
UB_SIN_PRE = 160768
UB_QR_NORM = 162816
UB_COS_UB = 151040
UB_SIN_UB = 167424
UB_COS_UB2 = 151040
UB_SIN_UB2 = 167424
UB_END = 183808


# Phase B overlays dead A2 scratch. Output BF16 aliases each FP32 row at half width.
UB_COS_UB = HANDOFF_DEPTH * HANDOFF_SLOT_BYTES
UB_SIN_UB = UB_COS_UB + HANDOFF_ROWS * DR * 4
UB_COS_UB2 = UB_COS_UB
UB_SIN_UB2 = UB_SIN_UB
UB_END = max(UB_QR_NORM + R * 2, UB_SIN_UB + HANDOFF_ROWS * DR * 4)


def _check_constant(cond, msg):
    """Import-time hard check (module ``assert`` is stripped under ``python -O``)."""
    if not cond:
        raise RuntimeError(msg)


_check_constant(UB_END <= UB_BYTES, "UB layout exceeds UB_BYTES")


def _check_constants():
    # event-id reservations
    ids = (
        {EV_READY + i for i in range(HANDOFF_DEPTH)}
        | {EV_FREE + i for i in range(HANDOFF_DEPTH)}
        | {EV_HEAD_READY}
    )
    _check_constant(
        not (ids & set(_AIC_RESERVED)),
        f"cross-core event ids {sorted(ids)} hit sync_all(MIX) reserved {_AIC_RESERVED}",
    )
    _check_constant(all(0 <= i <= 15 for i in ids), "event id out of 0..15")
    # MX scale address == data address >> 4
    _check_constant(L0MX_BASE == (L0A_BASE >> 4), "L0A_MX base != L0A base >> 4")
    _check_constant(
        (L0A_BASE + L0_SLOT) >> 4 == L0MX_BASE + (L0_SLOT >> 4),
        "rotating L0A slot does not rotate its MX scale slot at >>4",
    )
    _check_constant(
        L0MX_BASE + 2 * (L0_SLOT >> 4) <= L0MX_BYTES, "L0_MX depth-2 overflow"
    )
    # memory-map fit
    _check_constant(L1_END <= L1_BYTES, f"L1 overflow: {L1_END} > {L1_BYTES}")
    _check_constant(L0C_END <= L0C_BYTES, f"L0C overflow: {L0C_END} > {L0C_BYTES}")
    # A1 depth-2 region fits (no overlap into the next region)
    _check_constant(
        L1_SB_L1 + SQ_ALL_A * A1_N <= L1_BYTES, "sb_l1 depth-2 overflows into qr_l1"
    )
    _check_constant(
        L1_SW_K + SQ_ALL_B * BN_B <= L1_SW_K2 and L1_SW_K2 + SQ_ALL_B * BN_B <= L1_END,
        "sw_k depth-2 slots overlap or overflow L1",
    )
    _check_constant(
        L1_SA_L1_2 + BASE_M * SQ_ALL_A <= L1_SQ_K2
        and L1_SQ_K2 + BASE_M * SQ_ALL_B <= L1_END
        and L1_SA_L1 + A1_M * SQ_ALL_A <= L1_SA_L1_2,
        "sa_l1/sq_k depth-2 tail slots overlap or overflow L1",
    )
    _check_constant(
        2 * BASE_M * BN_A * 4 <= L0C_BYTES, "a1_acc depth-2 overflows into q_acc"
    )
    _check_constant(
        QA_BLOCKS % A1_GRP == 0 and KV_BLOCKS % A1_GRP == 0,
        "A1 grouping needs QA_BLOCKS/KV_BLOCKS divisible by A1_GRP",
    )
    _check_constant(2 * L0_SLOT <= L0_BYTES, "L0A/L0B depth-2 overflow")
    _check_constant(
        UB_KVB + KV_RECORD_BYTES <= UB_COS_ROW,
        "kv record buffer overflows into cos_row",
    )
    _check_constant(
        KV_RECORD_BYTES == D + 2 * (D // MX_GROUP),
        "KV record must be payload + one BF16 scale per 32 values",
    )
    _check_constant(
        UB_QR_NORM + R * 2 <= UB_END, "qr_norm tile does not fit before UB_END"
    )
    _check_constant(UB_END <= UB_BYTES, f"UB overflow: {UB_END} > {UB_BYTES}")
    # Wide QB overlays dead A1/A2 storage. Its data and MX slot strides are
    # coupled by >>4; both FP32 handoff slots include in-place BF16 output.
    _check_constant(
        10 * 128 * K0 == 163840
        and 163840 + 256 * R == 491520
        and 491520 + 256 * SQ_ALL_B == 501760
        and 501760 + 2 * SQ_ALL_B * 128 == 512000
        and 512000 <= L1_BYTES,
        "wide QB L1 regions overlap or overflow",
    )
    _check_constant(
        2 * 256 * K0 <= L0_BYTES
        and (32768 >> 4) == 2048
        and (16384 >> 4) == 1024
        and 2 * 2048 <= L0MX_BYTES,
        "wide QB L0/MX slot overflow",
    )
    # Tall A1 (W8 T > 128): X ring 5 x 64 KB, X scale [256,SQ_ALL_A], W scale,
    # then W ring 5 x 16 KB, all inside L1 and clear of the QB-only tail.
    _check_constant(
        5 * 256 * 256 == 327680
        and 327680 + 256 * SQ_ALL_A == L1_SB_L1
        and L1_SB_L1 + SQ_ALL_A * A1_N <= 0x60000
        and 0x60000 + 5 * A1_N * 256 <= L1_END
        and (32768 >> 4) == 2048,
        "tall A1 regions overlap or overflow",
    )
    _check_constant(2 * 256 * 128 * 4 == L0C_BYTES, "wide QB L0C overflow")
    _check_constant(
        2 * 128 * 128 * 4 == 131072
        and 131072 + 2 * 128 * DR * 4 == 196608
        and 196608 <= UB_BYTES,
        "wide QB UB regions overlap or overflow",
    )
    # preload slot fit + vec mutex-id reservation (no collision with 0..17)
    _check_constant(
        UB_COS_PRE + KV_PRE * UB_PRE_STRIDE <= UB_SIN_PRE
        and UB_SIN_PRE + KV_PRE * UB_PRE_STRIDE <= UB_END,
        "cos_pre/sin_pre slots overlap or overflow UB",
    )
    _check_constant(
        DR * 4 <= UB_PRE_STRIDE, "preload slot stride too small for [1,DR] FP32"
    )
    _check_constant(
        len(COS_PRE_MUTEX) == KV_PRE and len(SIN_PRE_MUTEX) == KV_PRE,
        "preload groups need one mutex id per slot",
    )
    _pre_ids = set(COS_PRE_MUTEX) | set(SIN_PRE_MUTEX)
    _check_constant(
        not (_pre_ids & set(_VEC_MUTEX_TAKEN)),
        f"preload mutex ids {sorted(_pre_ids)} collide with vec ids {_VEC_MUTEX_TAKEN}",
    )
    _check_constant(len(_pre_ids) == 2 * KV_PRE, "preload mutex ids must be distinct")
    # Between-barrier prefetch uses b_nz slots only; it must not exceed the
    # rotation depth (else a prefetched window would be overwritten pre-consume)
    # and must stay congruent 0 (mod depth) so b_zn alignment is preserved.
    _check_constant(NK_B >= 4, "prefetch count must equal b_nz depth (4)")
    # geometry sanity
    _check_constant(H % K0 == 0 and R % K0 == 0, "H/R must be multiples of K0")
    _check_constant(NK_A % 2 == 0, "L1 split-K SK=2 needs an even NK_A")
    _check_constant(K0 % 64 == 0, "matmul_mx requires K multiple of 64")
    _check_constant(
        R % MX_GROUP == 0 and D % MX_GROUP == 0, "R/D must be multiples of MX_GROUP"
    )
    _check_constant(D % BN_B == 0 and HEAD_BLOCKS >= 1, "D must be a multiple of BN_B")
    _check_constant(
        QR_PAD % VL == 0 and QR_PAD >= R + VL,
        "QR_PAD must cover the last group over-read",
    )


_check_constants()


# ---------------------------------------------------------------------------
# Vector helpers (raw VF).  NOTE: a @pl.vector_function cannot call a plain
# Python helper nor return a register, so the RMSNorm reduction and the RoPE
# gather-index construction are inlined into each VF that needs them.
# ---------------------------------------------------------------------------
@pl.vector_function
def qr_row_vf(
    qa_tile,
    gamma_tile,
    qr_u8_tile,
    qr_norm_tile,
    enable_qr_norm: pl.DT_INT32,
    exp_tile,
    scale_tile,
    eps: pl.DT_FP32,
):
    """One QR row: RMSNorm(R) -> dynamic MXFP8 quant -> payload bytes + scale bytes.

    Matches golden exactly: ``normed = (qa*rstd)*gamma``; per 32-group shared
    exponent ``e=max((bitcast_i32(amax)>>23)-135,-127)``; zero group -> scale byte 0
    and payload 0; ``payload=E4M3(clamp(normed*2^-e,±448))`` (RNE, saturate); scale
    byte ``e+127``.  Exponents are packed to bytes with PACK4 into ``scale_tile``.
    """
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    gmask = vf.update_mask(MX_GROUP, dtype=pl.DT_FP32)  # 32 active lanes
    one = vf.full(1.0, preg, dtype=pl.DT_FP32)

    # ---- RMSNorm over R: rstd = 1/sqrt(mean(v^2)+eps) (inline) ----
    acc = vf.full(0.0, preg, dtype=pl.DT_FP32)
    for j in pl.range(R // VL):
        xj = vf.load_align(qa_tile, j * VL)
        sq = vf.mul(xj, xj, preg)
        s = vf.reduce_sum(sq, preg)
        acc = vf.add(acc, s, preg)
    ss = vf.full(acc, preg, pos=pl.DuplicatePos.LOWEST)  # broadcast lane0 -> all
    ms = vf.muls(ss, INV_RANK, preg)
    ms = vf.adds(ms, eps, preg)
    root = vf.sqrt(ms, preg)
    rstd = vf.div(one, root, preg)

    zero_i = vf.full(0, preg, dtype=pl.DT_INT32)
    for g in pl.range(QR_GROUPS):
        off = g * MX_GROUP
        v = vf.load_align(qa_tile, off)
        v = vf.mul(v, rstd, gmask)
        gam = vf.load_align(gamma_tile, off)
        v = vf.mul(v, gam, gmask)  # normed = (qa*rstd)*gamma
        if enable_qr_norm:
            qb = vf.astype(
                v,
                gmask,
                dtype=pl.DT_BF16,
                layout=pl.CastLayout.ZERO,
                round_mode=pl.VFRoundMode.CAST_RINT,
            )
            qbu = vf.bit_cast(qb, dtype=pl.DT_UINT32)
            vf.store_align(qr_norm_tile, qbu, gmask, off, dist=pl.StoreDist.PACK)
        absv = vf.abs(v, gmask)
        m = vf.reduce_max(absv, gmask)
        amax = vf.full(m, gmask, pos=pl.DuplicatePos.LOWEST)
        # shared exponent
        ab = vf.bit_cast(amax, dtype=pl.DT_INT32)
        exp_bits = vf.shift_right(ab, FP32_EXP_SHIFT, gmask)
        e = vf.adds(exp_bits, -(E8M0_BIAS + QUANT_EXP_HEADROOM), gmask)
        e = vf.maxs(e, -E8M0_BIAS, gmask)
        nonzero = vf.ne(ab, zero_i, gmask)
        # reciprocal 2^-e via the FP32 exponent field (no divide)
        neg_e = vf.neg(e, gmask)
        field = vf.adds(neg_e, E8M0_BIAS, gmask)
        field = vf.shift_left(field, FP32_EXP_SHIFT, gmask)
        recip = vf.bit_cast(field, dtype=pl.DT_FP32)
        # payload = E4M3(clamp(normed*recip, ±448))
        scaled = vf.mul(v, recip, gmask)
        scaled = vf.maxs(scaled, -E4M3_MAX, gmask)
        scaled = vf.mins(scaled, E4M3_MAX, gmask)
        payload = vf.astype(
            scaled,
            gmask,
            dtype=pl.DT_FP8E4M3FN,
            layout=pl.CastLayout.ZERO,
            round_mode=pl.VFRoundMode.CAST_RINT,
            saturate=pl.SaturateMode.ON,
        )
        vf.store_align(qr_u8_tile, payload, gmask, off, dist=pl.StoreDist.PACK4)
        # scale byte = e+127 (zero group -> 0)
        e_byte = vf.adds(e, E8M0_BIAS, gmask)
        e_byte = vf.select(e_byte, zero_i, nonzero)
        vf.store_align(exp_tile, e_byte, gmask, g, dist=pl.StoreDist.FIRST_ELEMENT)

    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
    pack_mask = vf.update_mask(QR_GROUPS, dtype=pl.DT_FP32)  # 40 lanes
    exp_reg = vf.load_align(exp_tile, 0)
    vf.store_align(scale_tile, exp_reg, pack_mask, 0, dist=pl.StoreDist.PACK4)


@pl.vector_function
def kv_row_vf(kv_tile, gamma_tile, cos_tile, sin_tile, kv_bf16, eps: pl.DT_FP32):
    """One KV row: RMSNorm(D) -> TailRoPE(last Dr) -> BF16.

    Non-tail vectors are ``(kv*rstd)*gamma`` -> BF16.  The tail is de-interleaved
    (gather), normalized per half, RoPE'd with GPTJ_INTERLEAVED, then BF16.  The
    BF16 row is the input of ``kv_compress_row_vf``; the FP32 values are rounded
    once here, matching the standalone kv_compress input dtype.
    """
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    m_half = vf.update_mask(DR_HALF, dtype=pl.DT_FP32)  # 32 active lanes
    one = vf.full(1.0, preg, dtype=pl.DT_FP32)
    # ---- GPTJ_INTERLEAVED gather indices (clamped to 0..63), inline ----
    lane = vf.arange(0, dtype=pl.DT_INT32)
    max63 = vf.full(63, preg, dtype=pl.DT_INT32)
    two = vf.shift_left(lane, 1, preg)
    even_idx = vf.min(two, max63, preg)
    even_u = vf.bit_cast(even_idx, dtype=pl.DT_UINT32)
    odd_raw = vf.adds(two, 1, preg)
    odd_idx = vf.min(odd_raw, max63, preg)
    odd_u = vf.bit_cast(odd_idx, dtype=pl.DT_UINT32)

    # ---- RMSNorm over D (inline) ----
    acc = vf.full(0.0, preg, dtype=pl.DT_FP32)
    for j in pl.range(D // VL):
        xj = vf.load_align(kv_tile, j * VL)
        sq = vf.mul(xj, xj, preg)
        s = vf.reduce_sum(sq, preg)
        acc = vf.add(acc, s, preg)
    ss = vf.full(acc, preg, pos=pl.DuplicatePos.LOWEST)
    ms = vf.muls(ss, INV_HEAD, preg)
    ms = vf.adds(ms, eps, preg)
    root = vf.sqrt(ms, preg)
    rstd = vf.div(one, root, preg)

    # non-tail vectors: columns [0, D-DR)
    for j in pl.range(KV_VEC - 1):
        off = j * VL
        v = vf.load_align(kv_tile, off)
        v = vf.mul(v, rstd, preg)
        gam = vf.load_align(gamma_tile, off)
        v = vf.mul(v, gam, preg)
        b = vf.astype(
            v,
            preg,
            dtype=pl.DT_BF16,
            layout=pl.CastLayout.ZERO,
            round_mode=pl.VFRoundMode.CAST_RINT,
        )
        bu = vf.bit_cast(b, dtype=pl.DT_UINT32)
        vf.store_align(kv_bf16, bu, preg, off, dist=pl.StoreDist.PACK)

    # tail: columns [D-DR, D) with GPTJ_INTERLEAVED RoPE
    tail_off = D - DR
    t = vf.load_align(kv_tile, tail_off)  # 64 lanes = tail[0..63]
    gt = vf.load_align(gamma_tile, tail_off)
    even = vf.gather(t, even_u)
    odd = vf.gather(t, odd_u)
    even_g = vf.gather(gt, even_u)
    odd_g = vf.gather(gt, odd_u)
    even = vf.mul(even, rstd, m_half)
    even = vf.mul(even, even_g, m_half)
    odd = vf.mul(odd, rstd, m_half)
    odd = vf.mul(odd, odd_g, m_half)
    cos_row = vf.load_align(cos_tile, 0)  # cos[0..63]
    sin_row = vf.load_align(sin_tile, 0)  # sin[0..63]
    ce = vf.gather(cos_row, even_u)
    se = vf.gather(sin_row, even_u)
    co = vf.gather(cos_row, odd_u)
    so = vf.gather(sin_row, odd_u)
    even_cos = vf.mul(even, ce, m_half)
    odd_sin = vf.mul(odd, se, m_half)
    first = vf.sub(even_cos, odd_sin, m_half)
    even_sin = vf.mul(even, so, m_half)
    odd_cos = vf.mul(odd, co, m_half)
    second = vf.add(even_sin, odd_cos, m_half)
    il0, il1 = vf.interleave(first, second)
    fb = vf.astype(
        il0,
        preg,
        dtype=pl.DT_BF16,
        layout=pl.CastLayout.ZERO,
        round_mode=pl.VFRoundMode.CAST_RINT,
    )
    fbu = vf.bit_cast(fb, dtype=pl.DT_UINT32)
    vf.store_align(kv_bf16, fbu, preg, tail_off, dist=pl.StoreDist.PACK)


@pl.vector_function
def kv_compress_row_vf(kv_bf16, kvb_tile, kvb_scale):
    """One BF16 KV row -> kv_compress FP8 E4M3 group-32 record.

    Per group: ``s = round_up_pow2(max(amax,1e-4)/448)`` in FP32;
    ``payload = E4M3(clamp(x/s, ±448))``; scale stored as BF16.  The payload and
    the 16 BF16 scales fill the 544-byte cache record.
    """
    pm32 = vf.update_mask(MX_GROUP, dtype=pl.DT_FP32)
    pm1 = vf.update_mask(1, dtype=pl.DT_FP32)
    emask = vf.full(0x7F800000, pm1, dtype=pl.DT_UINT32)
    mmask = vf.full(0x007FFFFF, pm1, dtype=pl.DT_UINT32)
    increment = vf.full(0x00800000, pm1, dtype=pl.DT_UINT32)
    zero32 = vf.full(0, pm1, dtype=pl.DT_UINT32)
    for g in pl.range(KV_QUANT_GROUPS):
        low = vf.load_align(kv_bf16, g * MX_GROUP, dist=pl.LoadDist.UNPK)
        x32 = vf.astype(low, pm32, dtype=pl.DT_FP32, layout=pl.CastLayout.ZERO)
        ax = vf.abs(x32, pm32)
        amax = vf.reduce_max(ax, pm32)
        amax = vf.full(amax, pm32, pos=pl.DuplicatePos.LOWEST)
        floor_max = vf.maxs(amax, 1.0e-4, pm1)
        unrounded = vf.muls(floor_max, INV_E4M3_MAX, pm1)
        raw = vf.bit_cast(unrounded, dtype=pl.DT_UINT32)
        exp = vf.and_(raw, emask, pm1)
        mantissa = vf.and_(raw, mmask, pm1)
        nz = vf.ne(mantissa, 0, pm1)
        inc = vf.select(increment, zero32, nz)
        rounded_exp = vf.add(exp, inc, pm1)
        scale32 = vf.bit_cast(rounded_exp, dtype=pl.DT_FP32)
        scale_broadcast = vf.full(scale32, pm32)
        divided = vf.div(x32, scale_broadcast, pm32)
        bounded = vf.maxs(divided, -E4M3_MAX, pm32)
        bounded = vf.mins(bounded, E4M3_MAX, pm32)
        quantized = vf.astype(
            bounded,
            pm32,
            dtype=pl.DT_FP8E4M3FN,
            layout=pl.CastLayout.ZERO,
            round_mode=pl.VFRoundMode.CAST_RINT,
            saturate=pl.SaturateMode.ON,
        )
        qbytes = vf.bit_cast(quantized, dtype=pl.DT_UINT8)
        vf.store_align(
            kvb_tile, qbytes, pm32, g * MX_GROUP, dist=pl.StoreDist.PACK4_B32
        )
        sb16 = vf.astype(
            scale32,
            pm1,
            dtype=pl.DT_BF16,
            layout=pl.CastLayout.ZERO,
            round_mode=pl.VFRoundMode.CAST_RINT,
            saturate=pl.SaturateMode.OFF,
        )
        vf.store_align(kvb_scale, sb16, pm1, g, dist=pl.StoreDist.FIRST_ELEMENT_B16)


@pl.vector_function
def q_bf16_vf(cv_tile, q_tile, rows: pl.DT_INT64):
    """Non-tail Q col-block: BF16 cast all BN_B columns for ``rows`` rows."""
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    for r in pl.range(rows):
        base = r * BN_B
        x0 = vf.load_align(cv_tile, base + 0)
        b0 = vf.astype(
            x0,
            preg,
            dtype=pl.DT_BF16,
            layout=pl.CastLayout.ZERO,
            round_mode=pl.VFRoundMode.CAST_RINT,
        )
        b0u = vf.bit_cast(b0, dtype=pl.DT_UINT32)
        vf.store_align(q_tile, b0u, preg, base + 0, dist=pl.StoreDist.PACK)
        x0 = vf.load_align(cv_tile, base + 64)
        b0 = vf.astype(
            x0,
            preg,
            dtype=pl.DT_BF16,
            layout=pl.CastLayout.ZERO,
            round_mode=pl.VFRoundMode.CAST_RINT,
        )
        b0u = vf.bit_cast(b0, dtype=pl.DT_UINT32)
        vf.store_align(q_tile, b0u, preg, base + 64, dist=pl.StoreDist.PACK)
        x0 = vf.load_align(cv_tile, base + 128)
        b0 = vf.astype(
            x0,
            preg,
            dtype=pl.DT_BF16,
            layout=pl.CastLayout.ZERO,
            round_mode=pl.VFRoundMode.CAST_RINT,
        )
        b0u = vf.bit_cast(b0, dtype=pl.DT_UINT32)
        vf.store_align(q_tile, b0u, preg, base + 128, dist=pl.StoreDist.PACK)
        x0 = vf.load_align(cv_tile, base + 192)
        b0 = vf.astype(
            x0,
            preg,
            dtype=pl.DT_BF16,
            layout=pl.CastLayout.ZERO,
            round_mode=pl.VFRoundMode.CAST_RINT,
        )
        b0u = vf.bit_cast(b0, dtype=pl.DT_UINT32)
        vf.store_align(q_tile, b0u, preg, base + 192, dist=pl.StoreDist.PACK)


@pl.vector_function
def q_rope_bf16_vf(cv_tile, q_tile, cos_tile, sin_tile, rows: pl.DT_INT64):
    """Tail Q col-block (last of a head): BF16 prefix + TailRoPE(GPTJ_INTERLEAVED).

    Columns [0,BN_B-DR) are plain BF16; the last DR columns are de-interleaved,
    RoPE'd (no gamma/rstd for Q), cast to BF16 and written as two halves.
    """
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    m_half = vf.update_mask(DR_HALF, dtype=pl.DT_FP32)
    tail_col = BN_B - DR  # 64
    for r in pl.range(rows):
        base = r * BN_B
        x0 = vf.load_align(cv_tile, base + 0)
        b0 = vf.astype(
            x0,
            preg,
            dtype=pl.DT_BF16,
            layout=pl.CastLayout.ZERO,
            round_mode=pl.VFRoundMode.CAST_RINT,
        )
        b0u = vf.bit_cast(b0, dtype=pl.DT_UINT32)
        vf.store_align(q_tile, b0u, preg, base + 0, dist=pl.StoreDist.PACK)
        x0 = vf.load_align(cv_tile, base + 64)
        b0 = vf.astype(
            x0,
            preg,
            dtype=pl.DT_BF16,
            layout=pl.CastLayout.ZERO,
            round_mode=pl.VFRoundMode.CAST_RINT,
        )
        b0u = vf.bit_cast(b0, dtype=pl.DT_UINT32)
        vf.store_align(q_tile, b0u, preg, base + 64, dist=pl.StoreDist.PACK)
        x0 = vf.load_align(cv_tile, base + 128)
        b0 = vf.astype(
            x0,
            preg,
            dtype=pl.DT_BF16,
            layout=pl.CastLayout.ZERO,
            round_mode=pl.VFRoundMode.CAST_RINT,
        )
        b0u = vf.bit_cast(b0, dtype=pl.DT_UINT32)
        vf.store_align(q_tile, b0u, preg, base + 128, dist=pl.StoreDist.PACK)
        # tail columns [BN_B-DR, BN_B) = [192,256)
        # GPTJ_INTERLEAVED rotate: one dual-dst de-interleave per operand, no gathers.
        even, odd = vf.load_align(cv_tile, base + tail_col, dist=pl.LoadDist.DINTLV_B32)
        ce, co = vf.load_align(cos_tile, r * DR, dist=pl.LoadDist.DINTLV_B32)
        se, so = vf.load_align(sin_tile, r * DR, dist=pl.LoadDist.DINTLV_B32)
        even_cos = vf.mul(even, ce, m_half)
        odd_sin = vf.mul(odd, se, m_half)
        first = vf.sub(even_cos, odd_sin, m_half)
        even_sin = vf.mul(even, so, m_half)
        odd_cos = vf.mul(odd, co, m_half)
        second = vf.add(even_sin, odd_cos, m_half)
        il0, il1 = vf.interleave(first, second)
        fb = vf.astype(
            il0,
            preg,
            dtype=pl.DT_BF16,
            layout=pl.CastLayout.ZERO,
            round_mode=pl.VFRoundMode.CAST_RINT,
        )
        fbu = vf.bit_cast(fb, dtype=pl.DT_UINT32)
        vf.store_align(q_tile, fbu, preg, base + tail_col, dist=pl.StoreDist.PACK)


# ---------------------------------------------------------------------------
# QB helpers are traced into the single shared Cube/Vector pipeline.
# ---------------------------------------------------------------------------
def _qb_head_block(local_beat, cid, cores):
    """Pair full heads first, then distribute the remaining half-heads."""
    pair_beats = 2 * (N // cores)
    task = 2 * (local_beat // 2 * cores + cid) + local_beat % 2
    if local_beat >= pair_beats:
        task = pair_beats * cores + (local_beat - pair_beats) * cores + cid
    return 2 * ((task // 2 * 33 + 22) % N) + task % 2


def _qb_beat(
    qr_l1,
    sq_k,
    b_nz,
    b_zn,
    sw_k,
    l0a,
    l0b,
    scale_a_l0,
    scale_b_l0,
    q_acc,
    cv_ub,
    cv_hi,
    bfull_w,
    bfull_r,
    descale_wqb,
    wqb,
    col0,
    beat,
    local_beat,
    beat_count,
    n_tiles,
    rows_full,
    depth,
):
    """Full ten K128 panels: two five-panel lanes, next output replaces consumed panels."""
    rows_r = (rows_full + 31) // 32 * 32
    cid = pl.get_block_idx() // pl.get_subblock_num()
    cores = pl.get_block_num()
    next_round = local_beat + 1
    if next_round == beat_count:
        next_round = 0
    next_hb = _qb_head_block(next_round, cid, cores)
    has_next = beat + 1 < n_tiles * beat_count
    swk = sw_k[beat % 2]
    pl.set_validshape(swk, [SQ_ALL_B, BN_B])
    if has_next:
        sw_next = sw_k[(beat + 1) % 2]
        pl.set_validshape(sw_next, [SQ_ALL_B, BN_B])
        if Profile == 0:
            pl.load(
                sw_next,
                descale_wqb,
                [next_hb * BN_B, 0, 0],
                order=[1, 0],
                l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep,
            )
        else:
            pl.load(sw_next, descale_wqb, [next_hb * BN_B, 0, 0], order=[1, 0])
    for kk in pl.range(NK_B):
        bz = bfull_r[kk]
        pl.set_validshape(bz, [K0, BN_B])
        lb = l0b.next()
        pl.set_validshape(lb, [K0, BN_B])
        pl.move(lb, bz)
        la = l0a.next()
        pl.set_validshape(la, [rows_r, K0])
        pl.move(la, qr_l1.current(), offset=[0, kk * K0])
        sa = scale_a_l0.next()
        pl.move(sa, sq_k.current(), offset=[0, kk * SK0])
        sb = scale_b_l0.next()
        pl.set_validshape(sb, [SK0, BN_B])
        pl.move(sb, swk, offset=[kk * SK0, 0])
        if has_next:
            bw = bfull_w[kk]
            pl.set_validshape(bw, [BN_B, K0])
            if Profile == 0:
                pl.load(
                    bw,
                    wqb,
                    [next_hb * BN_B, kk * K0],
                    l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep,
                )
            else:
                pl.load(bw, wqb, [next_hb * BN_B, kk * K0])
        if kk == 0:
            pl.matmul_mx(q_acc[beat % 2], la, lb, sa, sb)
        else:
            pl.matmul_mx_acc(q_acc[beat % 2], q_acc[beat % 2], la, lb, sa, sb)
    pl.set_validshape(q_acc[beat % 2], [rows_r, BN_B])
    if beat == 0:
        pl.system.wait_cross_core(pipe=pl.PipeType.FIX, event_id=EV_HEAD_READY)
    handoff_index = beat // 1
    ring_slot = handoff_index % depth
    if beat % 1 == 0 and handoff_index >= depth:
        pl.system.wait_cross_core(pipe=pl.PipeType.FIX, event_id=EV_FREE + ring_slot)
    slot = cv_ub[ring_slot]
    pl.set_validshape(slot, [rows_r // 2, BN_B])
    pl.move(slot, q_acc[beat % 2], acc_to_vec_mode=pl.AccToVecMode.DualModeSplitM)
    if beat % 1 == 0 or beat == 4:
        pl.system.set_cross_core(pipe=pl.PipeType.FIX, event_id=EV_READY + ring_slot)


def _a1_block_sk_hier(
    x,
    wgt,
    dsw,
    ws_out,
    sa_l1,
    sb_l1,
    a256_w,
    a256_r,
    b256_w,
    b256_r,
    l0a,
    l0b,
    scale_a_l0,
    scale_b_l0,
    a0deep,
    b0deep,
    sa0deep,
    sb0deep,
    a1_acc,
    ws_row,
    rows_full,
    c0,
    kk_lo,
    kk_hi,
    stream,
):
    """A1 full K5120: K256 five-slot L1 and K128 four-slot L0."""
    rows_r = (rows_full + 15) // 16 * 16
    sb = sb_l1[0]
    pl.set_validshape(sb, [SQ_ALL_A, A1_N])
    if PackedA1 == 1:
        raw_a1_scale = pl.reinterpret(
            sb, dtype=pl.DT_UINT64, shape=[1, SQ_ALL_A * A1_N // 8], layout=pl.ND
        )
        pl.set_validshape(raw_a1_scale, [1, SQ_ALL_A * A1_N // 8])
        packed_a1_scale = pl.make_tensor(
            dsw, [1, dsw.shape[0] * SQ_ALL_A // 8], dtype=pl.DT_UINT64
        )
        pl.load(
            raw_a1_scale,
            packed_a1_scale,
            [0, c0 * SQ_ALL_A // 8],
            l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep,
        )
    else:
        pl.load(sb, dsw, [c0, 0, 0], order=[1, 0])
    panels = (kk_hi - kk_lo) // 2
    for step in pl.range(panels + W8_A1_PREFETCH):
        if step < panels:
            kp = kk_lo // 2 + step
            xa = a256_w.next()
            pl.set_validshape(xa, [rows_full, 256])
            pl.load(xa, x, [ws_row, kp * 256])
            wb = b256_w.next()
            pl.set_validshape(wb, [A1_N, 256])
            if Profile == 0 or stream:
                pl.load(
                    wb, wgt, [c0, kp * 256], l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep
                )
            else:
                pl.load(wb, wgt, [c0, kp * 256])
        if step >= W8_A1_PREFETCH:
            xr = a256_r.next()
            wr = b256_r.next()
            pl.set_validshape(xr, [rows_full, 256])
            pl.set_validshape(wr, [256, A1_N])
            for half in pl.range(2):
                kk = kk_lo + (step - W8_A1_PREFETCH) * 2 + half
                la = a0deep.next()
                pl.set_validshape(la, [rows_r, K0])
                pl.move(la, xr, offset=[0, half * K0])
                lb = b0deep.next()
                pl.set_validshape(lb, [K0, A1_N])
                pl.move(lb, wr, offset=[half * K0, 0])
                sa = sa0deep.next()
                pl.move(sa, sa_l1.current(), offset=[0, kk * SK0])
                sbm = sb0deep.next()
                pl.set_validshape(sbm, [SK0, A1_N])
                pl.move(sbm, sb, offset=[kk * SK0, 0])
                if kk == kk_lo:
                    pl.matmul_mx(a1_acc[0], la, lb, sa, sbm)
                else:
                    pl.matmul_mx_acc(a1_acc[0], a1_acc[0], la, lb, sa, sbm)
    pl.set_validshape(a1_acc[0], [rows_full, A1_N])
    pl.store(ws_out, a1_acc[0], [ws_row, c0])


def _a1_block_full_deep(
    x,
    wgt,
    dsw,
    ws_out,
    sa_l1,
    sb_l1,
    a256_w,
    a256_r,
    b256_w,
    b256_r,
    l0a,
    l0b,
    scale_a_l0,
    scale_b_l0,
    a0deep,
    b0deep,
    sa0deep,
    sb0deep,
    a1_acc,
    tile_row,
    rows_full,
    c0,
    stream,
):
    _a1_block_sk_hier(
        x,
        wgt,
        dsw,
        ws_out,
        sa_l1,
        sb_l1,
        a256_w,
        a256_r,
        b256_w,
        b256_r,
        l0a,
        l0b,
        scale_a_l0,
        scale_b_l0,
        a0deep,
        b0deep,
        sa0deep,
        sb0deep,
        a1_acc,
        tile_row,
        rows_full,
        c0,
        0,
        NK_A,
        stream,
    )


def _a1_block_two_deep(
    x,
    wgt,
    dsw,
    ws_out,
    sx0,
    sx1,
    sw,
    xw0,
    xr0,
    xw1,
    xr1,
    ww,
    wr,
    la_deep,
    lb_deep,
    sa_deep,
    sb_deep,
    accs,
    row0,
    rows0,
    row1,
    rows1,
    c0,
    stream,
):
    """A1 full K over two row blocks at once: every weight panel serves both.

    Same per-row accumulation order as ``_a1_block_full_deep`` (K128 MX
    steps, first step initialises the accumulator), so the outputs are
    byte-identical to computing the blocks separately.
    """
    rows_r0 = (rows0 + 15) // 16 * 16
    rows_r1 = (rows1 + 15) // 16 * 16
    sb = sw[0]
    pl.set_validshape(sb, [SQ_ALL_A, A1_N])
    if PackedA1 == 1:
        raw_a1_scale = pl.reinterpret(
            sb, dtype=pl.DT_UINT64, shape=[1, SQ_ALL_A * A1_N // 8], layout=pl.ND
        )
        pl.set_validshape(raw_a1_scale, [1, SQ_ALL_A * A1_N // 8])
        packed_a1_scale = pl.make_tensor(
            dsw, [1, dsw.shape[0] * SQ_ALL_A // 8], dtype=pl.DT_UINT64
        )
        pl.load(
            raw_a1_scale,
            packed_a1_scale,
            [0, c0 * SQ_ALL_A // 8],
            l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep,
        )
    else:
        pl.load(sb, dsw, [c0, 0, 0], order=[1, 0])
    panels = NK_A // 2
    for step in pl.range(panels + W4_A1_TWO_PREFETCH):
        if step < panels:
            xa0 = xw0.next()
            pl.set_validshape(xa0, [rows0, 256])
            pl.load(xa0, x, [row0, step * 256])
            xa1 = xw1.next()
            pl.set_validshape(xa1, [rows1, 256])
            pl.load(xa1, x, [row1, step * 256])
            wb = ww.next()
            pl.set_validshape(wb, [A1_N, 256])
            if Profile == 0 or stream:
                pl.load(
                    wb, wgt, [c0, step * 256], l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep
                )
            else:
                pl.load(wb, wgt, [c0, step * 256])
        if step >= W4_A1_TWO_PREFETCH:
            xr_0 = xr0.next()
            xr_1 = xr1.next()
            wr_ = wr.next()
            pl.set_validshape(xr_0, [rows0, 256])
            pl.set_validshape(xr_1, [rows1, 256])
            pl.set_validshape(wr_, [256, A1_N])
            for half in pl.range(2):
                kk = (step - W4_A1_TWO_PREFETCH) * 2 + half
                lb = lb_deep.next()
                pl.set_validshape(lb, [K0, A1_N])
                pl.move(lb, wr_, offset=[half * K0, 0])
                sbm = sb_deep.next()
                pl.set_validshape(sbm, [SK0, A1_N])
                pl.move(sbm, sb, offset=[kk * SK0, 0])
                la = la_deep.next()
                pl.set_validshape(la, [rows_r0, K0])
                pl.move(la, xr_0, offset=[0, half * K0])
                sa = sa_deep.next()
                pl.move(sa, sx0.current(), offset=[0, kk * SK0])
                if kk == 0:
                    pl.matmul_mx(accs[0], la, lb, sa, sbm)
                else:
                    pl.matmul_mx_acc(accs[0], accs[0], la, lb, sa, sbm)
                # the second block's window is a [128, K0] view of the same L0A slots
                la = pl.reinterpret(la_deep.next(), shape=[128, K0], layout=pl.NZ)
                pl.set_validshape(la, [rows_r1, K0])
                pl.move(la, xr_1, offset=[0, half * K0])
                sa = pl.reinterpret(sa_deep.next(), shape=[128, SK0], layout=pl.ZZ)
                pl.move(sa, sx1.current(), offset=[0, kk * SK0])
                if kk == 0:
                    pl.matmul_mx(accs[1], la, lb, sa, sbm)
                else:
                    pl.matmul_mx_acc(accs[1], accs[1], la, lb, sa, sbm)
    pl.set_validshape(accs[0], [rows0, A1_N])
    pl.store(ws_out, accs[0], [row0, c0])
    pl.set_validshape(accs[1], [rows1, A1_N])
    pl.store(ws_out, accs[1], [row1, c0])


@pl.vector_function
def wqb_w4_decode_vf(pk_a, pk_b, conv, n_pair: pl.DT_INT64):
    """Exact E2M1 * 2**-6 expansion into NZ E4M3 bytes (no GM decode)."""
    mask = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT8)
    sign = vf.full(0x80, dtype=pl.DT_UINT8)
    expo = vf.full(0x1C, dtype=pl.DT_UINT8)
    for i in pl.range(n_pair):
        p0 = vf.load_align(pk_a, i * 256)
        p1 = vf.load_align(pk_b, i * 256)
        lo0 = vf.or_(
            vf.and_(vf.shift_left(p0, 4, mask), sign, mask),
            vf.and_(vf.shift_left(p0, 2, mask), expo, mask),
            mask,
        )
        hi0 = vf.or_(
            vf.and_(p0, sign, mask),
            vf.and_(vf.shift_right(p0, 2, mask), expo, mask),
            mask,
        )
        lo1 = vf.or_(
            vf.and_(vf.shift_left(p1, 4, mask), sign, mask),
            vf.and_(vf.shift_left(p1, 2, mask), expo, mask),
            mask,
        )
        hi1 = vf.or_(
            vf.and_(p1, sign, mask),
            vf.and_(vf.shift_right(p1, 2, mask), expo, mask),
            mask,
        )
        vf.store_align(conv + i * 512, lo0, hi0, mask, dist=pl.StoreDist.INTLV_B8)
        vf.store_align(
            conv + 4096 + i * 512, lo1, hi1, mask, dist=pl.StoreDist.INTLV_B8
        )
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)


def _qb_w4_decode_slice(grid, pk, pkz, cv, ring, slot, col, kk, sub, buf):
    """Each AIV loads four K32 grid rows and inserts its K128 half into L1.

    Chunk 0 uses the single 8 KiB cv buffer; chunk 1 expands in place into
    the packed slot. Its load frontier stays ahead of stores, as in the
    source W4 branch. A shared mutex protects the packed/NZ alias.
    """
    packed = pk[buf]
    pl.set_validshape(packed, [4, 2048])
    if Profile == 0:
        pl.load(
            packed,
            grid,
            [kk * 8 + sub * 4, col * 16],
            l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep,
        )
    else:
        pl.load(packed, grid, [kk * 8 + sub * 4, col * 16])
    a = pl.reinterpret(packed[0:1, 0:2048], shape=[64, 32])
    b = pl.reinterpret(packed[1:2, 0:2048], shape=[64, 32])
    pl.set_validshape(a, [64, 32])
    pl.set_validshape(b, [64, 32])
    wqb_w4_decode_vf(a, b, cv.current(), 8)
    pl.set_validshape(cv.current(), [128, 64])
    pl.set_validshape(ring[slot], [128, 256])
    pl.insert(ring[slot], cv.current(), [0, sub * 128])
    a = pl.reinterpret(packed[2:3, 0:2048], shape=[64, 32])
    b = pl.reinterpret(packed[3:4, 0:2048], shape=[64, 32])
    pl.set_validshape(a, [64, 32])
    pl.set_validshape(b, [64, 32])
    wqb_w4_decode_vf(a, b, packed, 8)
    pl.set_validshape(pkz[buf], [128, 64])
    pl.insert(ring[slot], pkz[buf], [0, sub * 128 + 64])


def _qb_wide_load(wbuf, sbuf, wqb, dsw, task, k, load_scale, stream):
    """DSL distributed QB: K128 weight panels, replaced after consumption.

    ``stream`` (runtime) selects NotAllocKeep for launches of at most three
    M256 row tiles, whose Wqb panels are each read at most three times."""
    col = task % (N * D // 128) * 128
    if load_scale:
        scale = sbuf.next()
        pl.set_validshape(scale, [SQ_ALL_B, 128])
        if stream:
            pl.load(
                scale,
                dsw,
                [col, 0, 0],
                order=[1, 0],
                l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep,
            )
        else:
            pl.load(scale, dsw, [col, 0, 0], order=[1, 0])
    panel = wbuf.next()
    pl.set_validshape(panel, [128, K0])
    if stream:
        pl.load(panel, wqb, [col, k * K0], l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep)
    else:
        pl.load(panel, wqb, [col, k * K0])


def _qb_wide_cube(qr, dqr, wqb, dsw, t, cid, cores):
    """M256/N128 QB, matching DSL _DistributedResidentWqb's task/ring order.

    L1 bytes: weights [0,65536), QR [65536,393216), QR scale
    [393216,403456), two weight scales [403456,413696). L0A/L0B
    data and MX rings use matching >>4 strides. All fit checks are above.
    """
    qb_m = 256 if WideM else 96
    # W8 layout: weight ring 10 x 16 KB at 0x00000, activation [256,R] at
    # 0x28000 (163840), activation scale at 491520, weight scales at 501760
    # (two slots, end 512000 <= 512 KB).
    qr_addr = 98304 if WqbW4 else 163840
    qs_addr = 425984 if WqbW4 else 491520
    ws_addr = 436224 if WqbW4 else 501760
    decoded = pl.make_tile_group(
        type=pl.TileType(
            shape=[256, 128],
            dtype=pl.DT_FP8E4M3FN,
            target_memory=pl.MemorySpace.Mat,
            layout=pl.ZN,
            valid_shape=[-1, -1],
            compact=1,
        ),
        addrs=[0, 32768, 65536],
        mutex_ids=[24, 25, 28],
    )
    bw = pl.make_tile_group(
        type=pl.TileType(
            shape=[128, K0],
            dtype=pl.DT_FP8E4M3FN,
            target_memory=pl.MemorySpace.Mat,
            layout=pl.NZ,
            valid_shape=[-1, -1],
            compact=1,
        ),
        addrs=[0, 16384, 32768, 49152, 65536, 81920, 98304, 114688, 131072, 147456],
        mutex_ids=[3, 4, 22, 23, 29, 0, 1, 5, 25, 30],
    )
    br = pl.make_tile_group(
        type=pl.TileType(
            shape=[K0, 128],
            dtype=pl.DT_FP8E4M3FN,
            target_memory=pl.MemorySpace.Mat,
            layout=pl.ZN,
            valid_shape=[-1, -1],
            compact=1,
        ),
        addrs=[0, 16384, 32768, 49152, 65536, 81920, 98304, 114688, 131072, 147456],
        mutex_ids=[3, 4, 22, 23, 29, 0, 1, 5, 25, 30],
    )
    sw = pl.make_tile_group(
        type=pl.TileType(
            shape=[SQ_ALL_B, 128],
            dtype=pl.DT_FP8E8M0,
            target_memory=pl.MemorySpace.Mat,
            layout=pl.NN,
            valid_shape=[-1, -1],
        ),
        addrs=[ws_addr, ws_addr + 5120],
        mutex_ids=[8, 26],
    )
    sr = pl.make_tile_group(
        type=pl.TileType(
            shape=[SQ_ALL_B, 128],
            dtype=pl.DT_FP8E8M0,
            target_memory=pl.MemorySpace.Mat,
            layout=pl.NN,
            valid_shape=[-1, -1],
        ),
        addrs=[ws_addr, ws_addr + 5120],
        mutex_ids=[8, 26],
    )
    act = pl.make_tile_group(
        type=pl.TileType(
            shape=[256, R],
            dtype=pl.DT_FP8E4M3FN,
            target_memory=pl.MemorySpace.Mat,
            layout=pl.NZ,
            valid_shape=[-1, -1],
        ),
        addrs=qr_addr,
        mutex_ids=[6],
    )
    asc = pl.make_tile_group(
        type=pl.TileType(
            shape=[256, SQ_ALL_B],
            dtype=pl.DT_FP8E8M0,
            target_memory=pl.MemorySpace.Mat,
            layout=pl.ZZ,
            valid_shape=[-1, -1],
        ),
        addrs=qs_addr,
        mutex_ids=[7],
    )
    la = pl.make_tile_group(
        type=pl.TileType(
            shape=[256, K0],
            dtype=pl.DT_FP8E4M3FN,
            target_memory=pl.MemorySpace.Left,
            layout=pl.NZ,
            valid_shape=[-1, -1],
        ),
        addrs=[0, 32768],
        mutex_ids=[9, 10],
    )
    lb = pl.make_tile_group(
        type=pl.TileType(
            shape=[K0, 128],
            dtype=pl.DT_FP8E4M3FN,
            target_memory=pl.MemorySpace.Right,
            layout=pl.ZN,
        ),
        addrs=[0, 16384],
        mutex_ids=[11, 12],
    )
    sa = pl.make_tile_group(
        type=pl.TileType(
            shape=[256, SK0],
            dtype=pl.DT_FP8E8M0,
            target_memory=pl.MemorySpace.ScaleLeft,
            layout=pl.ZZ,
            valid_shape=[-1, -1],
        ),
        addrs=[0, 2048],
        mutex_ids=[13, 16],
    )
    sb = pl.make_tile_group(
        type=pl.TileType(
            shape=[SK0, 128],
            dtype=pl.DT_FP8E8M0,
            target_memory=pl.MemorySpace.ScaleRight,
            layout=pl.NN,
        ),
        addrs=[0, 1024],
        mutex_ids=[17, 18],
    )
    acc = pl.make_tile_group(
        type=pl.TileType(
            shape=[256, 128],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Acc,
            layout=pl.NZ,
            fractal=1024,
        ),
        addrs=[0, 131072],
        mutex_ids=[20, 21],
    )
    handoff = pl.make_tile_group(
        type=pl.TileType(
            shape=[128, 128],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Vec,
            valid_shape=[-1, -1],
        ),
        addrs=[0, 65536],
        mutex_ids=[14, 15],
    )
    if WqbW4:
        initial_scale = sw.next()
        pl.set_validshape(initial_scale, [SQ_ALL_B, 128])
        pl.load(initial_scale, dsw, [cid * 128, 0, 0], order=[1, 0])
    else:
        stream = t <= 3 * qb_m
        for k in pl.range(10):
            _qb_wide_load(bw, sw, wqb, dsw, cid, k, k == 0, stream)
    # A1 visibility and QR publication retain the same explicit grid joins.
    pl.system.wait_cross_core(pipe=pl.PipeType.S, event_id=9)
    pl.system.set_cross_core(
        pipe=pl.PipeType.FIX, event_id=14, sync_mode=pl.CrossCoreSyncMode.INTER_BLOCK
    )
    pl.system.wait_cross_core(
        pipe=pl.PipeType.S, event_id=14, sync_mode=pl.CrossCoreSyncMode.INTER_BLOCK
    )
    pl.system.set_cross_core(pipe=pl.PipeType.MTE3, event_id=15)
    pl.system.wait_cross_core(pipe=pl.PipeType.S, event_id=7)
    pl.system.set_cross_core(
        pipe=pl.PipeType.FIX, event_id=8, sync_mode=pl.CrossCoreSyncMode.INTER_BLOCK
    )
    pl.system.wait_cross_core(
        pipe=pl.PipeType.S, event_id=8, sync_mode=pl.CrossCoreSyncMode.INTER_BLOCK
    )
    total = (t + qb_m - 1) // qb_m * (N * D // 128)
    for task in pl.range(cid, total, cores):
        mt = task // (N * D // 128)
        rows = pl.min(qb_m, t - mt * qb_m)
        rounded = (rows + 31) // 32 * 32
        emitted = (task - cid) // cores
        weight_scale = sr.next()
        if task + cores < total:
            next_scale = sw.next()
            pl.set_validshape(next_scale, [SQ_ALL_B, 128])
            if stream:
                pl.load(
                    next_scale,
                    dsw,
                    [(task + cores) % (N * D // 128) * 128, 0, 0],
                    order=[1, 0],
                    l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep,
                )
            else:
                pl.load(
                    next_scale,
                    dsw,
                    [(task + cores) % (N * D // 128) * 128, 0, 0],
                    order=[1, 0],
                )
        if task == cid or mt != (task - cores) // (N * D // 128):
            pl.set_validshape(act.current(), [rows, R])
            pl.load(act.current(), qr, [mt * qb_m, 0])
            pl.set_validshape(asc.current(), [rows, SQ_ALL_B])
            pl.load(asc.current(), dqr, [mt * qb_m, 0, 0], order=[0, 1])
        for k in pl.range(NK_B):
            left = la.next()
            pl.set_validshape(left, [rounded, K0])
            pl.move(left, act.current(), offset=[0, k * K0])
            right = lb.next()
            if WqbW4:
                decoded_slot = (emitted * 5 + k // 2) % 3
                if k % 2 == 0:
                    pl.system.wait_cross_core(
                        pipe=pl.PipeType.MTE1, event_id=5 + decoded_slot
                    )
                pl.move(right, decoded[decoded_slot], offset=[k % 2 * K0, 0])
                if k % 2 == 1:
                    pl.system.set_cross_core(
                        pipe=pl.PipeType.MTE1,
                        event_id=9 if decoded_slot == 0 else 13 + decoded_slot,
                    )
            else:
                pl.move(right, br.next())
            left_scale = sa.next()
            pl.set_validshape(left_scale, [rounded, SK0])
            pl.move(left_scale, asc.current(), offset=[0, k * SK0])
            right_scale = sb.next()
            pl.move(right_scale, weight_scale, offset=[k * SK0, 0])
            if k == 0:
                pl.matmul_mx(acc[emitted % 2], left, right, left_scale, right_scale)
            else:
                pl.matmul_mx_acc(
                    acc[emitted % 2],
                    acc[emitted % 2],
                    left,
                    right,
                    left_scale,
                    right_scale,
                )
            if WqbW4 == 0:
                # Depth equals NK_B: step k frees panel k's slot, which takes
                # the next task's panel k.
                if task + cores < total:
                    _qb_wide_load(bw, sw, wqb, dsw, task + cores, k, False, stream)
        if emitted == 0:
            pl.system.wait_cross_core(pipe=pl.PipeType.FIX, event_id=EV_HEAD_READY)
        if emitted >= 2:
            pl.system.wait_cross_core(
                pipe=pl.PipeType.FIX, event_id=EV_FREE + emitted % 2
            )
        pl.set_validshape(acc[emitted % 2], [rounded, 128])
        pl.set_validshape(handoff[emitted % 2], [rounded // 2, 128])
        pl.move(
            handoff[emitted % 2],
            acc[emitted % 2],
            acc_to_vec_mode=pl.AccToVecMode.DualModeSplitM,
        )
        pl.system.set_cross_core(pipe=pl.PipeType.FIX, event_id=EV_READY + emitted % 2)


@pl.vector_function
def _qb_wide_output_vf(
    values, output, cosine, sine, rows: pl.DT_INT64, tail: pl.DT_INT64
):
    """FP32 handoff -> final BF16; GPTJ RoPE only on each head's last N128."""
    mask = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    half_mask = vf.update_mask(DR_HALF, dtype=pl.DT_FP32)
    lane = vf.arange(0, dtype=pl.DT_INT32)
    idx0 = vf.min(
        vf.shift_left(lane, 1, mask), vf.full(63, mask, dtype=pl.DT_INT32), mask
    )
    even_idx = vf.bit_cast(idx0, dtype=pl.DT_UINT32)
    odd_idx = vf.bit_cast(
        vf.min(vf.adds(idx0, 1, mask), vf.full(63, mask, dtype=pl.DT_INT32), mask),
        dtype=pl.DT_UINT32,
    )
    for r in pl.range(rows):
        first = vf.load_align(values, r * 128)
        if WqbW4:
            first = vf.muls(first, 64.0, mask)
        encoded = vf.astype(
            first,
            mask,
            dtype=pl.DT_BF16,
            layout=pl.CastLayout.ZERO,
            round_mode=pl.VFRoundMode.CAST_RINT,
        )
        vf.store_align(
            output,
            vf.bit_cast(encoded, dtype=pl.DT_UINT32),
            mask,
            r * 128,
            dist=pl.StoreDist.PACK,
        )
        second = vf.load_align(values, r * 128 + 64)
        if WqbW4:
            second = vf.muls(second, 64.0, mask)
        if tail:
            even = vf.gather(second, even_idx)
            odd = vf.gather(second, odd_idx)
            c = vf.load_align(cosine, r * DR)
            s = vf.load_align(sine, r * DR)
            e = vf.sub(
                vf.mul(even, vf.gather(c, even_idx), half_mask),
                vf.mul(odd, vf.gather(s, even_idx), half_mask),
                half_mask,
            )
            o = vf.add(
                vf.mul(even, vf.gather(s, odd_idx), half_mask),
                vf.mul(odd, vf.gather(c, odd_idx), half_mask),
                half_mask,
            )
            second, unused = vf.interleave(e, o)
        encoded = vf.astype(
            second,
            mask,
            dtype=pl.DT_BF16,
            layout=pl.CastLayout.ZERO,
            round_mode=pl.VFRoundMode.CAST_RINT,
        )
        vf.store_align(
            output,
            vf.bit_cast(encoded, dtype=pl.DT_UINT32),
            mask,
            r * 128 + 64,
            dist=pl.StoreDist.PACK,
        )


def _qb_wide_vector(q2d, cosine, sine, t, cid, cores, sub, wqb):
    qb_m = 256 if WideM else 96
    table_rows = 64 if WqbW4 else 128
    handoff = pl.make_tile_group(
        type=pl.TileType(
            shape=[128, 128],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Vec,
            valid_shape=[-1, -1],
        ),
        addrs=[0, 65536],
        mutex_ids=[14, 15],
    )
    output = pl.make_tile_group(
        type=pl.TileType(
            shape=[128, 128],
            dtype=pl.DT_BF16,
            target_memory=pl.MemorySpace.Vec,
            valid_shape=[-1, -1],
        ),
        addrs=[0, 65536],
        mutex_ids=[14, 15],
    )
    cos = pl.make_tile_group(
        type=pl.TileType(
            shape=[table_rows, DR],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Vec,
            valid_shape=[-1, -1],
        ),
        addrs=131072,
        mutex_ids=[12],
    )
    sin = pl.make_tile_group(
        type=pl.TileType(
            shape=[table_rows, DR],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Vec,
            valid_shape=[-1, -1],
        ),
        addrs=131072 + table_rows * DR * 4,
        mutex_ids=[13],
    )
    if WqbW4:
        pk = pl.make_tile_group(
            type=pl.TileType(
                shape=[4, 2048],
                dtype=pl.DT_UINT8,
                target_memory=pl.MemorySpace.Vec,
                valid_shape=[-1, -1],
            ),
            addrs=[163840, 172032, 180224, 188416],
            mutex_ids=[22, 23, 24, 25],
        )
        pkz = pl.make_tile_group(
            type=pl.TileType(
                shape=[128, 64],
                dtype=pl.DT_FP8E4M3FN,
                target_memory=pl.MemorySpace.Vec,
                layout=pl.NZ,
                valid_shape=[-1, -1],
                fractal=512,
            ),
            addrs=[163840, 172032, 180224, 188416],
            mutex_ids=[22, 23, 24, 25],
        )
        cv = pl.make_tile_group(
            type=pl.TileType(
                shape=[128, 64],
                dtype=pl.DT_FP8E4M3FN,
                target_memory=pl.MemorySpace.Vec,
                layout=pl.NZ,
                valid_shape=[-1, -1],
                fractal=512,
            ),
            addrs=196608,
            mutex_ids=[26],
        )
        ring = pl.make_tile_group(
            type=pl.TileType(
                shape=[128, 256],
                dtype=pl.DT_FP8E4M3FN,
                target_memory=pl.MemorySpace.Mat,
                layout=pl.NZ,
                valid_shape=[-1, -1],
                compact=1,
            ),
            addrs=[0, 32768, 65536],
            mutex_ids=[27, 28, 29],
        )
        grid = pl.make_tensor(
            pl.make_ptr(wqb, dtype=pl.DT_UINT8),
            [R // 32, N * D * 16],
            dtype=pl.DT_UINT8,
        )
    total = (t + qb_m - 1) // qb_m * (N * D // 128)
    for task in pl.range(cid, total, cores):
        mt = task // (N * D // 128)
        col = task % (N * D // 128)
        full = pl.min(qb_m, t - mt * qb_m)
        half = (full + 31) // 32 * 16
        rows = pl.max(0, pl.min(half, full - sub * half))
        ro = mt * qb_m + sub * half
        emitted = (task - cid) // cores
        if WqbW4:
            for kk in pl.range(5):
                idx = emitted * 5 + kk
                decoded_slot = idx % 3
                if idx >= 3:
                    pl.system.wait_cross_core(
                        pipe=pl.PipeType.MTE3,
                        event_id=9 if decoded_slot == 0 else 13 + decoded_slot,
                    )
                _qb_w4_decode_slice(
                    grid, pk, pkz, cv, ring, decoded_slot, col * 128, kk, sub, idx % 4
                )
                pl.system.set_cross_core(
                    pipe=pl.PipeType.MTE3, event_id=5 + decoded_slot
                )
        slot = emitted % 2
        pl.system.wait_cross_core(pipe=pl.PipeType.V, event_id=EV_READY + slot)
        if rows > 0:
            for start in pl.range(0, rows, table_rows):
                count = pl.min(table_rows, rows - start)
                if col % 4 == 3:
                    pl.set_validshape(cos.current(), [count, DR])
                    pl.set_validshape(sin.current(), [count, DR])
                    pl.load(cos.current(), cosine, [ro + start, 0])
                    pl.load(sin.current(), sine, [ro + start, 0])
                values = handoff[slot][start:start + count, 0:128]  # fmt: skip
                out = output[slot][start:start + count, 0:128]  # fmt: skip
                pl.set_validshape(values, [count, 128])
                pl.set_validshape(out, [count, 128])
                _qb_wide_output_vf(
                    values, out, cos.current(), sin.current(), count, (col % 4) // 3
                )
                pl.store(q2d, out, [ro + start, col * 128])
        pl.system.set_cross_core(pipe=pl.PipeType.MTE3, event_id=EV_FREE + slot)


def _qb_big_load(wbuf, sbuf, wqb, dsw, task, k, load_scale, stream):
    """BigM (T>128): one N256 K128 panel per slot; scale ring advances per task.

    ``stream`` (runtime) selects NotAllocKeep: a single-tile launch reads each
    Wqb panel exactly once."""
    col = (task % (N * D // BN_B)) * BN_B
    if load_scale:
        scale = sbuf.next()
        pl.set_validshape(scale, [SQ_ALL_B, BN_B])
        if stream:
            pl.load(
                scale,
                dsw,
                [col, 0, 0],
                order=[1, 0],
                l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep,
            )
        else:
            pl.load(scale, dsw, [col, 0, 0], order=[1, 0])
    panel = wbuf.next()
    pl.set_validshape(panel, [BN_B, K0])
    if stream:
        pl.load(panel, wqb, [col, k * K0], l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep)
    else:
        pl.load(panel, wqb, [col, k * K0])


def _qb_big_cube(qr, dqr, wqb, dsw, t, cid, cores):
    """M256/N256 QB (T>128): QR resident, 4-slot weight ring, 128 head-half tasks.

    Mirrors the DSL _SharedActivationWqbProjection shape: the whole 320 KB QR
    tile stays in L1 while each N256 weight panel is streamed once.  L1 map:
    weights [0,131072), QR [131072,458752), QR scale [458752,468992),
    two weight scales [468992,489472).  L0C holds one [256,256] FP32 acc
    (depth 1), the UB one [128,256] FP32 handoff.
    """
    qr_off = 131072
    qs_off = 458752
    ws_off = 468992
    bw = pl.make_tile_group(
        type=pl.TileType(
            shape=[BN_B, K0],
            dtype=pl.DT_FP8E4M3FN,
            target_memory=pl.MemorySpace.Mat,
            layout=pl.NZ,
            valid_shape=[-1, -1],
            compact=1,
        ),
        addrs=[0, 32768, 65536, 98304],
        mutex_ids=[3, 4, 22, 23],
    )
    br = pl.make_tile_group(
        type=pl.TileType(
            shape=[K0, BN_B],
            dtype=pl.DT_FP8E4M3FN,
            target_memory=pl.MemorySpace.Mat,
            layout=pl.ZN,
            valid_shape=[-1, -1],
            compact=1,
        ),
        addrs=[0, 32768, 65536, 98304],
        mutex_ids=[3, 4, 22, 23],
    )
    sw = pl.make_tile_group(
        type=pl.TileType(
            shape=[SQ_ALL_B, BN_B],
            dtype=pl.DT_FP8E8M0,
            target_memory=pl.MemorySpace.Mat,
            layout=pl.NN,
            valid_shape=[-1, -1],
        ),
        addrs=[ws_off, ws_off + 10240],
        mutex_ids=[8, 26],
    )
    sr = pl.make_tile_group(
        type=pl.TileType(
            shape=[SQ_ALL_B, BN_B],
            dtype=pl.DT_FP8E8M0,
            target_memory=pl.MemorySpace.Mat,
            layout=pl.NN,
            valid_shape=[-1, -1],
        ),
        addrs=[ws_off, ws_off + 10240],
        mutex_ids=[8, 26],
    )
    act = pl.make_tile_group(
        type=pl.TileType(
            shape=[256, R],
            dtype=pl.DT_FP8E4M3FN,
            target_memory=pl.MemorySpace.Mat,
            layout=pl.NZ,
            valid_shape=[-1, -1],
        ),
        addrs=qr_off,
        mutex_ids=[6],
    )
    asc = pl.make_tile_group(
        type=pl.TileType(
            shape=[256, SQ_ALL_B],
            dtype=pl.DT_FP8E8M0,
            target_memory=pl.MemorySpace.Mat,
            layout=pl.ZZ,
            valid_shape=[-1, -1],
        ),
        addrs=qs_off,
        mutex_ids=[7],
    )
    la = pl.make_tile_group(
        type=pl.TileType(
            shape=[256, K0],
            dtype=pl.DT_FP8E4M3FN,
            target_memory=pl.MemorySpace.Left,
            layout=pl.NZ,
            valid_shape=[-1, -1],
        ),
        addrs=[0, 32768],
        mutex_ids=[9, 10],
    )
    lb = pl.make_tile_group(
        type=pl.TileType(
            shape=[K0, BN_B],
            dtype=pl.DT_FP8E4M3FN,
            target_memory=pl.MemorySpace.Right,
            layout=pl.ZN,
        ),
        addrs=[0, 32768],
        mutex_ids=[11, 12],
    )
    sa = pl.make_tile_group(
        type=pl.TileType(
            shape=[256, SK0],
            dtype=pl.DT_FP8E8M0,
            target_memory=pl.MemorySpace.ScaleLeft,
            layout=pl.ZZ,
            valid_shape=[-1, -1],
        ),
        addrs=[0, 2048],
        mutex_ids=[13, 16],
    )
    sb = pl.make_tile_group(
        type=pl.TileType(
            shape=[SK0, BN_B],
            dtype=pl.DT_FP8E8M0,
            target_memory=pl.MemorySpace.ScaleRight,
            layout=pl.NN,
        ),
        addrs=[0, 2048],
        mutex_ids=[17, 18],
    )
    acc = pl.make_tile_group(
        type=pl.TileType(
            shape=[256, BN_B],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Acc,
            layout=pl.NZ,
            fractal=1024,
        ),
        addrs=0,
        mutex_ids=[20],
    )
    handoff = pl.make_tile_group(
        type=pl.TileType(
            shape=[128, BN_B],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Vec,
            valid_shape=[-1, -1],
        ),
        addrs=0,
        mutex_ids=[14],
    )
    stream = t <= 256
    for k in pl.range(4):
        _qb_big_load(bw, sw, wqb, dsw, cid, k, k == 0, stream)
    pl.system.wait_cross_core(pipe=pl.PipeType.S, event_id=9)
    pl.system.set_cross_core(
        pipe=pl.PipeType.FIX, event_id=14, sync_mode=pl.CrossCoreSyncMode.INTER_BLOCK
    )
    pl.system.wait_cross_core(
        pipe=pl.PipeType.S, event_id=14, sync_mode=pl.CrossCoreSyncMode.INTER_BLOCK
    )
    pl.system.set_cross_core(pipe=pl.PipeType.MTE3, event_id=15)
    pl.system.wait_cross_core(pipe=pl.PipeType.S, event_id=7)
    pl.system.set_cross_core(
        pipe=pl.PipeType.FIX, event_id=8, sync_mode=pl.CrossCoreSyncMode.INTER_BLOCK
    )
    pl.system.wait_cross_core(
        pipe=pl.PipeType.S, event_id=8, sync_mode=pl.CrossCoreSyncMode.INTER_BLOCK
    )
    tasks = N * D // BN_B
    total = (t + 255) // 256 * tasks
    for task in pl.range(cid, total, cores):
        mt = task // tasks
        col = task % tasks  # noqa: F841
        rows = pl.min(256, t - mt * 256)
        rounded = (rows + 31) // 32 * 32
        emitted = (task - cid) // cores
        weight_scale = sr.next()
        pl.set_validshape(weight_scale, [SQ_ALL_B, BN_B])
        if task + cores < total:
            next_scale = sw.next()
            pl.set_validshape(next_scale, [SQ_ALL_B, BN_B])
            if stream:
                pl.load(
                    next_scale,
                    dsw,
                    [((task + cores) % tasks) * BN_B, 0, 0],
                    order=[1, 0],
                    l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep,
                )
            else:
                pl.load(
                    next_scale,
                    dsw,
                    [((task + cores) % tasks) * BN_B, 0, 0],
                    order=[1, 0],
                )
        if task == cid or mt != (task - cores) // tasks:
            pl.set_validshape(act.current(), [rows, R])
            pl.load(act.current(), qr, [mt * 256, 0])
            pl.set_validshape(asc.current(), [rows, SQ_ALL_B])
            pl.load(asc.current(), dqr, [mt * 256, 0, 0], order=[0, 1])
        if emitted > 0:
            pl.system.wait_cross_core(pipe=pl.PipeType.FIX, event_id=EV_FREE)
        for k in pl.range(NK_B):
            left = la.next()
            pl.set_validshape(left, [rounded, K0])
            pl.move(left, act.current(), offset=[0, k * K0])
            right = lb.next()
            pl.move(right, br.next())
            left_scale = sa.next()
            pl.set_validshape(left_scale, [rounded, SK0])
            pl.move(left_scale, asc.current(), offset=[0, k * SK0])
            right_scale = sb.next()
            pl.move(right_scale, weight_scale, offset=[k * SK0, 0])
            if k == 0:
                pl.matmul_mx(acc[0], left, right, left_scale, right_scale)
            else:
                pl.matmul_mx_acc(acc[0], acc[0], left, right, left_scale, right_scale)
            if k + 4 < NK_B:
                _qb_big_load(bw, sw, wqb, dsw, task, k + 4, False, stream)
            elif task + cores < total:
                _qb_big_load(
                    bw, sw, wqb, dsw, task + cores, k + 4 - NK_B, False, stream
                )
        if emitted == 0:
            pl.system.wait_cross_core(pipe=pl.PipeType.FIX, event_id=EV_HEAD_READY)
        pl.set_validshape(acc[0], [rounded, BN_B])
        pl.set_validshape(handoff[0], [rounded // 2, BN_B])
        pl.move(handoff[0], acc[0], acc_to_vec_mode=pl.AccToVecMode.DualModeSplitM)
        pl.system.set_cross_core(pipe=pl.PipeType.FIX, event_id=EV_READY)


def _qb_big_vector(q2d, cosine, sine, t, cid, cores, sub):
    """BigM epilogue: one 128-row FP32 handoff slot, N256 BF16 + tail RoPE."""
    handoff = pl.make_tile_group(
        type=pl.TileType(
            shape=[128, BN_B],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Vec,
            valid_shape=[-1, -1],
        ),
        addrs=0,
        mutex_ids=[14],
    )
    output = pl.make_tile_group(
        type=pl.TileType(
            shape=[128, BN_B],
            dtype=pl.DT_BF16,
            target_memory=pl.MemorySpace.Vec,
            valid_shape=[-1, -1],
        ),
        addrs=0,
        mutex_ids=[14],
    )
    cos = pl.make_tile_group(
        type=pl.TileType(
            shape=[128, DR],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Vec,
            valid_shape=[-1, -1],
        ),
        addrs=131072,
        mutex_ids=[12],
    )
    sin = pl.make_tile_group(
        type=pl.TileType(
            shape=[128, DR],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Vec,
            valid_shape=[-1, -1],
        ),
        addrs=131072 + 128 * DR * 4,
        mutex_ids=[13],
    )
    tasks = N * D // BN_B
    total = (t + 255) // 256 * tasks
    for task in pl.range(cid, total, cores):
        mt = task // tasks
        col = task % tasks
        full = pl.min(256, t - mt * 256)
        half = (full + 31) // 32 * 16
        rows = pl.max(0, pl.min(half, full - sub * half))
        ro = mt * 256 + sub * half
        pl.system.wait_cross_core(pipe=pl.PipeType.V, event_id=EV_READY)
        if rows > 0:
            if col % (D // BN_B) == (D // BN_B) - 1:
                pl.set_validshape(cos.current(), [rows, DR])
                pl.set_validshape(sin.current(), [rows, DR])
                pl.load(cos.current(), cosine, [ro, 0])
                pl.load(sin.current(), sine, [ro, 0])
            slot = handoff[0]
            out = output[0]
            pl.set_validshape(slot, [rows, BN_B])
            pl.set_validshape(out, [rows, BN_B])
            if col % (D // BN_B) == (D // BN_B) - 1:
                q_rope_bf16_vf(slot, out, cos.current(), sin.current(), rows)
            else:
                q_bf16_vf(slot, out, rows)
            pl.store(q2d, out, [ro, col * BN_B])
        pl.system.set_cross_core(pipe=pl.PipeType.V, event_id=EV_FREE)


# W4: full original pipeline with independent geometry and events.
W4_H = 5120  # hidden size (QA/KV reduction)


W4_R = 1280  # rank size (QA output width / QB reduction)


W4_N = 64  # head count


W4_D = 512  # head size (KV output width / per-head Q width)


W4_DR = 64  # RoPE width (tail)


W4_DR_HALF = W4_DR // 2  # 32


W4_BASE_M = 128  # T-tile height (GEMM M)


W4_W4_WEIGHT_L2_STREAM_MAX_T = (
    2 * W4_BASE_M
)  # one tile or a two-tile QB weight-sharing pair


W4_ROWS_VEC = W4_BASE_M // 2  # 64 rows per AIV half (DualModeSplitM)


W4_VL = 64  # FP32 lanes per vector register


W4_K0 = 256  # L0 K step (multiple of 64, mandatory for matmul_mx).


W4_SK0 = W4_K0 // 32  # 8 MX scale groups per K step


W4_NK_A = W4_H // W4_K0  # 20  (QA/KV K steps)


W4_NK_B = W4_R // W4_K0  # 5   (QB K steps)


W4_SQ_ALL_A = W4_H // 32  # 160 (A-scale groups over full H)


W4_SQ_ALL_B = W4_R // 32  # 40  (A-scale groups over full R)


W4_BN_A = 128  # QA/KV output column block


W4_BN_B = 128  # QB output column block


W4_QA_BLOCKS = W4_R // W4_BN_A  # 10


W4_KV_BLOCKS = W4_D // W4_BN_A  # 4


W4_HEAD_BLOCKS = W4_D // W4_BN_B  # 4 col-blocks per head


W4_BEATS_PER_TILE = W4_N * W4_HEAD_BLOCKS  # 256


W4_NA1 = W4_QA_BLOCKS + W4_KV_BLOCKS  # 14 A1 output col-blocks per tile (QA then KV)


W4_A1_GRP = 2


W4_QA_GROUPS = W4_QA_BLOCKS // W4_A1_GRP  # 5


W4_KV_GROUPS = W4_KV_BLOCKS // W4_A1_GRP  # 2


W4_NA1G = W4_QA_GROUPS + W4_KV_GROUPS  # 7 A1 groups per tile


W4_SPLIT_T_TILES = 32


W4_MX_GROUP = 32


W4_E8M0_BIAS = 127


W4_QUANT_EXP_HEADROOM = 8


W4_FP32_EXP_SHIFT = 23


W4_E4M3_MAX = 448.0


W4_INV_RANK = 1.0 / W4_R  # hoisted: scalar float division is illegal inside a VF


W4_INV_HEAD = 1.0 / W4_D


W4_QR_GROUPS = W4_R // W4_MX_GROUP  # 40


W4_QR_PAD = (
    (W4_R + W4_VL - 1) // W4_VL + 1
) * W4_VL  # 1344: pad qa/gamma so the last 32-group's


W4_KV_VEC = W4_D // W4_VL  # 8 full 64-lane vectors per KV row


W4_KV_QUANT_GROUPS = W4_D // W4_MX_GROUP  # 16 group-32 scales in the KV cache record


W4_KV_RECORD_BYTES = W4_D + 2 * W4_KV_QUANT_GROUPS  # 544: E4M3 payload + BF16 scales


W4_INV_E4M3_MAX = 0.002232142857142857  # 1/448, same literal as kv_compress


W4_FRACTAL_NZ = 29


W4_T_MAX = 262144


W4_WQB_W4_CHUNK_N = W4_BN_B  # 128 N rows (one band) per chunk


W4_WQB_W4_CHUNK_K = 64  # 64 K columns (2 MX groups)


W4_WQB_W4_CHUNKS = W4_K0 // W4_WQB_W4_CHUNK_K  # 4 chunks per K0 slice


W4_WQB_W4_PK_COLS = 16  # packed bytes per row per K32 block


W4_WQB_W4_PK_TILE_ROWS = 4  # pk tile [4,2048]: rows = this AIV's four


W4_WQB_W4_PK_TILE_COLS = 2048  # K32 rows of one K0 half-slice, one 8 KB load


W4_WQB_W4_PK_BYTES = (
    W4_WQB_W4_CHUNK_N * W4_WQB_W4_PK_COLS
)  # 2 KB packed (N16,K32) panel


W4_WQB_W4_CV_BYTES = (
    W4_WQB_W4_CHUNK_N * W4_WQB_W4_CHUNK_K
)  # 8 KB decoded chunk (NZ order)


W4_WQB_W4_FRACTAL = 512  # 16 N x 32 K E4M3 bytes per (N16,K32)


W4_WQB_W4_PANELS = (
    W4_WQB_W4_CV_BYTES // W4_WQB_W4_FRACTAL
)  # 16 fractal panels per chunk


W4_WQB_W4_GRID_ROWS = W4_R // 32  # 40 K32-block rows of the packed grid


W4_WQB_W4_GRID_PITCH = W4_N * W4_D * 16  # bytes per grid row (one K32 block)


W4_WQB_W4_DECODE_SCALE = 64.0  # 2**6: undo the exact 2**-6 expansion


W4_WQB_W4_PK_DEPTH = 4  # packed half-slice pk ring depth


W4_WQB_W4_SLOTS = 3  # decoded L1 ring depth


W4_WQB_W4_EV_READY = 4  # 4,5,6  Vector -> Cube "slice decoded"


W4_WQB_W4_EV_FREE = 7  # 7,8,9  Cube -> Vector "slot consumed"


W4_WQB_W4_CARRIER_ROWS = W4_WQB_W4_GRID_ROWS  # 40 K32-block rows


W4_WQB_W4_CARRIER_COLS = W4_WQB_W4_GRID_PITCH  # 524288 bytes per row


W4_WQB_W4_CARRIER_BYTES = W4_WQB_W4_CARRIER_ROWS * W4_WQB_W4_CARRIER_COLS  # 21 MB


W4_EV_READY = 0


W4_EV_FREE = 2


W4__AIC_RESERVED = (11, 12, 13)


W4_L1_A_L1 = 0x00000  # X K-slice [BASE_M,K0=256] e4m3 NZ, depth2 (0x00000,0x08000)=64KB


W4_L1_SA_L1 = 0x10000  # descale_x [BASE_M,SQ_ALL_A] e8m0 ZZ (20KB)


W4_L1_B_NZ = 0x16000  # W (wqa/wkv/wqb) K-slice [BN,K0=256] e4m3 NZ, depth4 slots 0,1


W4_L1_SB_L1 = 0x36000  # descale_w [SQ_ALL_A,BN_A] e8m0 NN, depth2 (40KB)


W4_L1_QR_L1 = 0x40000  # qr resident [BASE_M,R] e4m3 NZ (QB, 160KB)


W4_L1_SQ_K = 0x68000  # descale_qr [BASE_M,SQ_ALL_B] e8m0 ZZ (QB)


W4_L1_SW_K = 0x6A000  # descale_wqb [SQ_ALL_B,BN_B] e8m0 NN (QB), depth2 slot0


W4_L1_SW_K2 = 0x6C000  # descale_wqb depth2 slot1


W4_L1_SA_L1_2 = 0x6E000  # descale_x depth2 slot1 (20KB)


W4_L1_SQ_K2 = 0x74000  # descale_qr depth2 slot1 (5KB)


W4_L1_B_NZ2 = 0x26000  # W K-slice depth4 slots 2,3 (0x26000,0x2E000)


W4_L1_END = 0x7C000


W4_L1_BYTES = 512 * 1024
W4_A1_TWO_PREFETCH = 2  # X panels in flight per row block (two-block A1)


W4_L1_QR1 = 0x00000  # QR tile1 [BASE_M,R] e4m3 NZ (160 KB)


W4_L1_WBLK = 0x28000  # first of five Wqb K-slice slots


W4_L1_SQK0 = 0x78000  # QR tile0 scale [BASE_M,SQ_ALL_B] e8m0 ZZ


W4_L1_SQK1 = 0x79400  # QR tile1 scale


W4_L1_SWBLK = 0x7A800  # descale_wqb [SQ_ALL_B,BN_B] e8m0 NN


W4_L1_W4A8_RING1 = W4_L1_B_NZ  # 0x16000,0x1E000,0x26000 (96 KB, n_tiles==1)


W4_L1_W4A8_RING2 = W4_L1_WBLK  # 0x28000,0x30000,0x38000 (96 KB, n_tiles==2)


W4_L0A_BASE = 0x0000  # slots 0x0000, 0x8000


W4_L0B_BASE = 0x0000  # slots 0x0000, 0x8000


W4_L0_SLOT = W4_BASE_M * W4_K0  # 32 KB


W4_L0_BYTES = 64 * 1024


W4_L0MX_BASE = 0x0000  # slots 0x0000, 0x0800  (== 0x0000>>4, 0x8000>>4)


W4_L0MX_BYTES = 4 * 1024


W4_L0C_A1_ACC = 0x00000  # QA/KV acc [BASE_M,BN_A] FP32, depth2 (0x00000,0x10000)


W4_L0C_Q_ACC = 0x20000  # QB acc [BASE_M,BN_B] FP32, depth2 (0x20000,0x30000)


W4_L0C_END = 0x40000


W4_L0C_BYTES = 256 * 1024


W4_UB_CV0 = 0x00000  # cv_ub slot0 [ROWS_VEC,BN_B] FP32 (32 KB)


W4_UB_CV1 = 0x08000  # cv_ub slot1


W4_UB_QA_ROW = 0x10000  # A2: qa row [1,QR_PAD] FP32


W4_UB_GAMMA_QR = 0x11600  # A2: gamma_qr [1,QR_PAD] FP32


W4_UB_QR_PAYLOAD = 0x12C00  # A2: qr payload [1,R] UINT8


W4_UB_EXP = 0x13200  # A2: exponent scratch [1,VL] INT32


W4_UB_SCALE_U8 = 0x13400  # A2: packed scale bytes [1,VL] UINT8


W4_UB_KV_ROW = 0x13600  # A2: kv row [1,D] FP32


W4_UB_GAMMA_KV = 0x13E00  # A2: gamma_kv [1,D] FP32


W4_UB_KVB = 0x14600  # A2: kv record [1,544] UINT8 (payload + BF16 scales)


W4_UB_COS_ROW = 0x14A00  # A2: cos row [1,DR] FP32


W4_UB_SIN_ROW = 0x14C00  # A2: sin row [1,DR] FP32


W4_UB_Q_BF16_0 = 0x15000  # B-epi: q bf16 out [ROWS_VEC,BN_B] depth2 (0x15000,0x19000)


W4_UB_Q_BF16_1 = 0x19000


W4_UB_COS_UB = 0x1D000  # B-epi: cos [ROWS_VEC,DR] FP32


W4_UB_SIN_UB = 0x21000  # B-epi: sin [ROWS_VEC,DR] FP32


W4_UB_QA_ROW2 = 0x25000  # A2 merge: qa band-1 row [1,QR_PAD] FP32


W4_UB_KV_ROW2 = 0x26600  # A2 merge: kv band-1 row [1,D] FP32


W4_KV_PRE = 4


W4_UB_COS_PRE = 0x26E00  # preloaded cos rows, KV_PRE slots (256B used / 512B stride)


W4_UB_SIN_PRE = 0x27600  # preloaded sin rows, KV_PRE slots


W4_UB_QR_NORM = 0x27E00  # A2: normalized QR BF16 [1,R]


W4_UB_COS_UB2 = 0x28800  # B-epi: tile1 cos [ROWS_VEC,DR] FP32


W4_UB_SIN_UB2 = 0x2C800  # B-epi: tile1 sin [ROWS_VEC,DR] FP32


W4_UB_W4_PKA0 = 0x10000  # sub0 pk slot0 [4,2048] (8 KB)


W4_UB_W4_CV0 = 0x12000  # sub0 cv slot (single) [128,64] E4M3 (8 KB)


W4_UB_W4_PKA1 = 0x38800  # sub0 pk slot1 (UB tail)


W4_UB_W4_PKA4 = 0x25000  # sub0 pk slot2 (B-dead R2 gap)


W4_UB_W4_PKA6 = 0x3A800  # sub0 pk slot3 (UB tail)


W4_UB_W4_PKA2 = 0x30800  # sub1 pk slot0


W4_UB_W4_CV2 = 0x32800  # sub1 cv slot (single)


W4_UB_W4_PKA3 = 0x34800  # sub1 pk slot1


W4_UB_W4_PKA5 = 0x3D800  # sub1 pk slot2 (addressable stretch)


W4_UB_W4_PKA7 = 0x36800  # sub1 pk slot3


W4_UB_END = 0x3D800


W4_UB_BYTES = 256 * 1024


W4_UB_PRE_STRIDE = 512


W4_COS_PRE_MUTEX = (18, 19, 20, 21)


W4_SIN_PRE_MUTEX = (22, 23, 24, 25)


W4__VEC_MUTEX_TAKEN = tuple(range(0, 18))


def _w4_original_check_constant(cond, msg):
    """Import-time hard check (module ``assert`` is stripped under ``python -O``)."""
    if not cond:
        raise RuntimeError(msg)


def _w4_original_check_constants():
    # event-id reservations
    ids = {W4_EV_READY, W4_EV_READY + 1, W4_EV_FREE, W4_EV_FREE + 1}
    _w4_original_check_constant(
        not (ids & set(W4__AIC_RESERVED)),
        f"cross-core event ids {sorted(ids)} hit sync_all(MIX) reserved {_AIC_RESERVED}",
    )
    _w4_original_check_constant(all(0 <= i <= 15 for i in ids), "event id out of 0..15")
    # MX scale address == data address >> 4
    _w4_original_check_constant(
        W4_L0MX_BASE == (W4_L0A_BASE >> 4), "L0A_MX base != L0A base >> 4"
    )
    _w4_original_check_constant(
        (W4_L0A_BASE + W4_L0_SLOT) >> 4 == W4_L0MX_BASE + (W4_L0_SLOT >> 4),
        "rotating L0A slot does not rotate its MX scale slot at >>4",
    )
    _w4_original_check_constant(
        W4_L0MX_BASE + 2 * (W4_L0_SLOT >> 4) <= W4_L0MX_BYTES, "L0_MX depth-2 overflow"
    )
    # memory-map fit
    _w4_original_check_constant(
        W4_L1_END <= W4_L1_BYTES, f"L1 overflow: {L1_END} > {L1_BYTES}"
    )
    _w4_original_check_constant(
        W4_L1_QR1 + W4_BASE_M * W4_R <= W4_L1_WBLK,
        "B QR tile1 overlay overflows into Wqb slots",
    )
    _w4_original_check_constant(
        W4_L1_WBLK + 3 * W4_L0_SLOT <= W4_L1_QR_L1,
        "B Wqb 3-slot overlay overflows into QR tile0",
    )
    _w4_original_check_constant(
        0x70000 + W4_L0_SLOT <= W4_L1_SQK0, "B Wqb 5th slot overflows into QR scale0"
    )
    _w4_original_check_constant(
        W4_L1_SQK0 + W4_BASE_M * W4_SQ_ALL_B <= W4_L1_SQK1,
        "B QR scale0 overflows into QR scale1",
    )
    _w4_original_check_constant(
        W4_L1_SQK1 + W4_BASE_M * W4_SQ_ALL_B <= W4_L1_SWBLK,
        "B QR scale1 overflows into Wqb scale",
    )
    _w4_original_check_constant(
        W4_L1_SWBLK + W4_SQ_ALL_B * W4_BN_B <= W4_L1_END, "B Wqb scale overflows L1_END"
    )
    _w4_original_check_constant(
        W4_L0C_END <= W4_L0C_BYTES, f"L0C overflow: {L0C_END} > {L0C_BYTES}"
    )
    # A1 depth-2 region fits (no overlap into the next region)
    _w4_original_check_constant(
        W4_L1_SB_L1 + 2 * W4_SQ_ALL_A * W4_BN_A <= W4_L1_QR_L1,
        "sb_l1 depth-2 overflows into qr_l1",
    )
    _w4_original_check_constant(
        W4_L1_SW_K + W4_SQ_ALL_B * W4_BN_B <= W4_L1_SW_K2
        and W4_L1_SW_K2 + W4_SQ_ALL_B * W4_BN_B <= W4_L1_END,
        "sw_k depth-2 slots overlap or overflow L1",
    )
    _w4_original_check_constant(
        W4_L1_SA_L1_2 + W4_BASE_M * W4_SQ_ALL_A <= W4_L1_SQ_K2
        and W4_L1_SQ_K2 + W4_BASE_M * W4_SQ_ALL_B <= W4_L1_END
        and W4_L1_SW_K2 + W4_SQ_ALL_B * W4_BN_B <= W4_L1_SA_L1_2,
        "sa_l1/sq_k depth-2 tail slots overlap or overflow L1",
    )
    _w4_original_check_constant(
        W4_L0C_A1_ACC + 2 * W4_BASE_M * W4_BN_A * 4 <= W4_L0C_Q_ACC,
        "a1_acc depth-2 overflows into q_acc",
    )
    _w4_original_check_constant(
        W4_QA_BLOCKS % W4_A1_GRP == 0 and W4_KV_BLOCKS % W4_A1_GRP == 0,
        "A1 grouping needs QA_BLOCKS/KV_BLOCKS divisible by A1_GRP",
    )
    _w4_original_check_constant(
        2 * W4_L0_SLOT <= W4_L0_BYTES, "L0A/L0B depth-2 overflow"
    )
    _w4_original_check_constant(
        W4_UB_KVB + W4_KV_RECORD_BYTES <= W4_UB_COS_ROW,
        "kv record buffer overflows into cos_row",
    )
    _w4_original_check_constant(
        W4_KV_RECORD_BYTES == W4_D + 2 * (W4_D // W4_MX_GROUP),
        "KV record must be payload + one BF16 scale per 32 values",
    )
    _w4_original_check_constant(
        W4_UB_QR_NORM + W4_R * 2 <= W4_UB_END, "qr_norm tile does not fit before UB_END"
    )
    _w4_original_check_constant(
        W4_UB_END <= W4_UB_BYTES, f"UB overflow: {UB_END} > {UB_BYTES}"
    )
    # preload slot fit + vec mutex-id reservation (no collision with 0..17)
    _w4_original_check_constant(
        W4_UB_COS_PRE + W4_KV_PRE * W4_UB_PRE_STRIDE <= W4_UB_SIN_PRE
        and W4_UB_SIN_PRE + W4_KV_PRE * W4_UB_PRE_STRIDE <= W4_UB_END,
        "cos_pre/sin_pre slots overlap or overflow UB",
    )
    _w4_original_check_constant(
        W4_DR * 4 <= W4_UB_PRE_STRIDE, "preload slot stride too small for [1,DR] FP32"
    )
    _w4_original_check_constant(
        len(W4_COS_PRE_MUTEX) == W4_KV_PRE and len(W4_SIN_PRE_MUTEX) == W4_KV_PRE,
        "preload groups need one mutex id per slot",
    )
    _pre_ids = set(W4_COS_PRE_MUTEX) | set(W4_SIN_PRE_MUTEX)
    _w4_original_check_constant(
        not (_pre_ids & set(W4__VEC_MUTEX_TAKEN)),
        f"preload mutex ids {sorted(_pre_ids)} collide with vec ids {_VEC_MUTEX_TAKEN}",
    )
    _w4_original_check_constant(
        len(_pre_ids) == 2 * W4_KV_PRE, "preload mutex ids must be distinct"
    )
    # WQB W4A8 decode ring / events / scratch
    _w4_events = {W4_WQB_W4_EV_READY + s for s in range(W4_WQB_W4_SLOTS)} | {
        W4_WQB_W4_EV_FREE + s for s in range(W4_WQB_W4_SLOTS)
    }
    _w4_original_check_constant(
        not (_w4_events & (ids | set(W4__AIC_RESERVED))),
        f"W4A8 event ids {sorted(_w4_events)} collide with cv/barrier ids",
    )
    _w4_original_check_constant(max(_w4_events) <= 15, "W4A8 event id out of 0..15")
    _w4_original_check_constant(
        W4_K0 % W4_WQB_W4_CHUNK_K == 0 and W4_WQB_W4_CHUNK_K % W4_MX_GROUP == 0,
        "W4A8 chunk must tile K0 into whole MX groups",
    )
    _w4_original_check_constant(
        W4_WQB_W4_PK_BYTES == W4_WQB_W4_CHUNK_N * 16
        and W4_WQB_W4_PK_BYTES * 4 == W4_WQB_W4_CV_BYTES
        and W4_WQB_W4_CHUNKS == W4_K0 // W4_WQB_W4_CHUNK_K,
        "W4A8 packed chunk must be quarter its decoded E4M3 size",
    )
    _w4_original_check_constant(
        W4_WQB_W4_CARRIER_ROWS == W4_R // 32
        and W4_WQB_W4_CARRIER_COLS == W4_N * W4_D * 16
        and W4_WQB_W4_CARRIER_BYTES == W4_N * W4_D * W4_R // 2,
        "W4A8 carrier is the packed grid [R/32, N*D*16]",
    )
    _w4_original_check_constant(
        W4_WQB_W4_PK_TILE_ROWS * W4_WQB_W4_PK_TILE_COLS == 4 * W4_WQB_W4_PK_BYTES
        and W4_WQB_W4_PK_COLS == 16
        and W4_WQB_W4_PANELS == 16
        and W4_WQB_W4_PANELS * W4_WQB_W4_FRACTAL == W4_WQB_W4_CV_BYTES
        and W4_WQB_W4_GRID_PITCH == W4_N * W4_D * 16,
        "W4A8 chunk must be 16 whole (N16,K32) fractal panels",
    )
    _w4_original_check_constant(
        W4_K0 == W4_WQB_W4_CHUNKS * W4_WQB_W4_CHUNK_K and W4_WQB_W4_CHUNK_N == W4_BN_B,
        "W4A8 chunks must tile one K0 slice of a full 128-N band",
    )
    _w4_original_check_constant(
        W4_UB_W4_PKA0 + W4_WQB_W4_PK_TILE_ROWS * W4_WQB_W4_PK_BYTES == W4_UB_W4_CV0
        and W4_UB_W4_CV0 + W4_WQB_W4_CV_BYTES <= W4_UB_COS_ROW
        and W4_UB_W4_PKA4 + W4_WQB_W4_PK_TILE_ROWS * W4_WQB_W4_PK_BYTES
        <= W4_UB_COS_UB2,
        "W4A8 sub0 slot0/2 overlaps or overflows the dead A2 rows",
    )
    _w4_original_check_constant(
        W4_UB_W4_PKA2 + W4_WQB_W4_PK_TILE_ROWS * W4_WQB_W4_PK_BYTES == W4_UB_W4_CV2
        and W4_UB_W4_CV2 + W4_WQB_W4_CV_BYTES == W4_UB_W4_PKA3
        and W4_UB_W4_PKA3 + W4_WQB_W4_PK_TILE_ROWS * W4_WQB_W4_PK_BYTES == W4_UB_W4_PKA7
        and W4_UB_W4_PKA7 + W4_WQB_W4_PK_TILE_ROWS * W4_WQB_W4_PK_BYTES == W4_UB_W4_PKA1
        and W4_UB_W4_PKA1 + W4_WQB_W4_PK_TILE_ROWS * W4_WQB_W4_PK_BYTES == W4_UB_W4_PKA6
        and W4_UB_W4_PKA6 + W4_WQB_W4_PK_TILE_ROWS * W4_WQB_W4_PK_BYTES <= W4_UB_END
        and W4_UB_W4_PKA5 + W4_WQB_W4_PK_TILE_ROWS * W4_WQB_W4_PK_BYTES <= W4_UB_BYTES,
        "W4A8 scratch overlaps or overflows the UB tail",
    )
    _w4_original_check_constant(
        W4_L1_W4A8_RING1 + W4_WQB_W4_SLOTS * W4_L0_SLOT <= W4_L1_SB_L1,
        "W4A8 ring1 (n_tiles==1) overflows into sb_l1",
    )
    _w4_original_check_constant(
        W4_L1_W4A8_RING2 + W4_WQB_W4_SLOTS * W4_L0_SLOT <= W4_L1_QR_L1,
        "W4A8 ring2 (n_tiles==2) overflows into QR tile0",
    )
    # Between-barrier prefetch uses b_nz slots only; it must not exceed the
    # rotation depth (else a prefetched window would be overwritten pre-consume)
    # and must stay congruent 0 (mod depth) so b_zn alignment is preserved.
    _w4_original_check_constant(
        W4_NK_B - 1 == 4, "prefetch count must equal b_nz depth (4)"
    )
    # geometry sanity
    _w4_original_check_constant(
        W4_H % W4_K0 == 0 and W4_R % W4_K0 == 0, "H/R must be multiples of K0"
    )
    _w4_original_check_constant(W4_NK_A % 2 == 0, "L1 split-K SK=2 needs an even NK_A")
    _w4_original_check_constant(W4_K0 % 64 == 0, "matmul_mx requires K multiple of 64")
    _w4_original_check_constant(
        W4_R % W4_MX_GROUP == 0 and W4_D % W4_MX_GROUP == 0,
        "R/D must be multiples of MX_GROUP",
    )
    _w4_original_check_constant(
        W4_D % W4_BN_B == 0 and W4_HEAD_BLOCKS >= 1, "D must be a multiple of BN_B"
    )
    _w4_original_check_constant(
        W4_QR_PAD % W4_VL == 0 and W4_QR_PAD >= W4_R + W4_VL,
        "QR_PAD must cover the last group over-read",
    )


@pl.vector_function
def _w4_original_qr_row_vf(
    qa_tile,
    gamma_tile,
    qr_u8_tile,
    qr_norm_tile,
    enable_qr_norm: pl.DT_INT32,
    exp_tile,
    scale_tile,
    eps: pl.DT_FP32,
):
    """One QR row: RMSNorm(R) -> dynamic MXFP8 quant -> payload bytes + scale bytes.

    Matches golden exactly: ``normed = (qa*rstd)*gamma``; per 32-group shared
    exponent ``e=max((bitcast_i32(amax)>>23)-135,-127)``; zero group -> scale byte 0
    and payload 0; ``payload=E4M3(clamp(normed*2^-e,±448))`` (RNE, saturate); scale
    byte ``e+127``.  Exponents are packed to bytes with PACK4 into ``scale_tile``.
    """
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    gmask = vf.update_mask(W4_MX_GROUP, dtype=pl.DT_FP32)  # 32 active lanes
    one = vf.full(1.0, preg, dtype=pl.DT_FP32)

    # ---- RMSNorm over R: rstd = 1/sqrt(mean(v^2)+eps) (inline) ----
    acc = vf.full(0.0, preg, dtype=pl.DT_FP32)
    for j in pl.range(W4_R // W4_VL):
        xj = vf.load_align(qa_tile, j * W4_VL)
        sq = vf.mul(xj, xj, preg)
        s = vf.reduce_sum(sq, preg)
        acc = vf.add(acc, s, preg)
    ss = vf.full(acc, preg, pos=pl.DuplicatePos.LOWEST)  # broadcast lane0 -> all
    ms = vf.muls(ss, W4_INV_RANK, preg)
    ms = vf.adds(ms, eps, preg)
    root = vf.sqrt(ms, preg)
    rstd = vf.div(one, root, preg)

    zero_i = vf.full(0, preg, dtype=pl.DT_INT32)
    for g in pl.range(W4_QR_GROUPS):
        off = g * W4_MX_GROUP
        v = vf.load_align(qa_tile, off)
        v = vf.mul(v, rstd, gmask)
        gam = vf.load_align(gamma_tile, off)
        v = vf.mul(v, gam, gmask)  # normed = (qa*rstd)*gamma
        if enable_qr_norm:
            qb = vf.astype(
                v,
                gmask,
                dtype=pl.DT_BF16,
                layout=pl.CastLayout.ZERO,
                round_mode=pl.VFRoundMode.CAST_RINT,
            )
            qbu = vf.bit_cast(qb, dtype=pl.DT_UINT32)
            vf.store_align(qr_norm_tile, qbu, gmask, off, dist=pl.StoreDist.PACK)
        absv = vf.abs(v, gmask)
        m = vf.reduce_max(absv, gmask)
        amax = vf.full(m, gmask, pos=pl.DuplicatePos.LOWEST)
        # shared exponent
        ab = vf.bit_cast(amax, dtype=pl.DT_INT32)
        exp_bits = vf.shift_right(ab, W4_FP32_EXP_SHIFT, gmask)
        e = vf.adds(exp_bits, -(W4_E8M0_BIAS + W4_QUANT_EXP_HEADROOM), gmask)
        e = vf.maxs(e, -W4_E8M0_BIAS, gmask)
        nonzero = vf.ne(ab, zero_i, gmask)
        # reciprocal 2^-e via the FP32 exponent field (no divide)
        neg_e = vf.neg(e, gmask)
        field = vf.adds(neg_e, W4_E8M0_BIAS, gmask)
        field = vf.shift_left(field, W4_FP32_EXP_SHIFT, gmask)
        recip = vf.bit_cast(field, dtype=pl.DT_FP32)
        # payload = E4M3(clamp(normed*recip, ±448))
        scaled = vf.mul(v, recip, gmask)
        scaled = vf.maxs(scaled, -W4_E4M3_MAX, gmask)
        scaled = vf.mins(scaled, W4_E4M3_MAX, gmask)
        payload = vf.astype(
            scaled,
            gmask,
            dtype=pl.DT_FP8E4M3FN,
            layout=pl.CastLayout.ZERO,
            round_mode=pl.VFRoundMode.CAST_RINT,
            saturate=pl.SaturateMode.ON,
        )
        vf.store_align(qr_u8_tile, payload, gmask, off, dist=pl.StoreDist.PACK4)
        # scale byte = e+127 (zero group -> 0)
        e_byte = vf.adds(e, W4_E8M0_BIAS, gmask)
        e_byte = vf.select(e_byte, zero_i, nonzero)
        vf.store_align(exp_tile, e_byte, gmask, g, dist=pl.StoreDist.FIRST_ELEMENT)

    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
    pack_mask = vf.update_mask(W4_QR_GROUPS, dtype=pl.DT_FP32)  # 40 lanes
    exp_reg = vf.load_align(exp_tile, 0)
    vf.store_align(scale_tile, exp_reg, pack_mask, 0, dist=pl.StoreDist.PACK4)


@pl.vector_function
def _w4_original_kv_row_vf(
    kv_tile, gamma_tile, cos_tile, sin_tile, kv_bf16, eps: pl.DT_FP32
):
    """One KV row: RMSNorm(D) -> TailRoPE(last Dr) -> BF16.

    Non-tail vectors are ``(kv*rstd)*gamma`` -> BF16.  The tail is de-interleaved
    (gather), normalized per half, RoPE'd with GPTJ_INTERLEAVED, then BF16.  The
    BF16 row is the input of ``kv_compress_row_vf``; the FP32 values are rounded
    once here, matching the standalone kv_compress input dtype.
    """
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    m_half = vf.update_mask(W4_DR_HALF, dtype=pl.DT_FP32)  # 32 active lanes
    one = vf.full(1.0, preg, dtype=pl.DT_FP32)
    # ---- GPTJ_INTERLEAVED gather indices (clamped to 0..63), inline ----
    lane = vf.arange(0, dtype=pl.DT_INT32)
    max63 = vf.full(63, preg, dtype=pl.DT_INT32)
    two = vf.shift_left(lane, 1, preg)
    even_idx = vf.min(two, max63, preg)
    even_u = vf.bit_cast(even_idx, dtype=pl.DT_UINT32)
    odd_raw = vf.adds(two, 1, preg)
    odd_idx = vf.min(odd_raw, max63, preg)
    odd_u = vf.bit_cast(odd_idx, dtype=pl.DT_UINT32)

    # ---- RMSNorm over D (inline) ----
    acc = vf.full(0.0, preg, dtype=pl.DT_FP32)
    for j in pl.range(W4_D // W4_VL):
        xj = vf.load_align(kv_tile, j * W4_VL)
        sq = vf.mul(xj, xj, preg)
        s = vf.reduce_sum(sq, preg)
        acc = vf.add(acc, s, preg)
    ss = vf.full(acc, preg, pos=pl.DuplicatePos.LOWEST)
    ms = vf.muls(ss, W4_INV_HEAD, preg)
    ms = vf.adds(ms, eps, preg)
    root = vf.sqrt(ms, preg)
    rstd = vf.div(one, root, preg)

    # non-tail vectors: columns [0, D-DR)
    for j in pl.range(W4_KV_VEC - 1):
        off = j * W4_VL
        v = vf.load_align(kv_tile, off)
        v = vf.mul(v, rstd, preg)
        gam = vf.load_align(gamma_tile, off)
        v = vf.mul(v, gam, preg)
        b = vf.astype(
            v,
            preg,
            dtype=pl.DT_BF16,
            layout=pl.CastLayout.ZERO,
            round_mode=pl.VFRoundMode.CAST_RINT,
        )
        bu = vf.bit_cast(b, dtype=pl.DT_UINT32)
        vf.store_align(kv_bf16, bu, preg, off, dist=pl.StoreDist.PACK)

    # tail: columns [D-DR, D) with GPTJ_INTERLEAVED RoPE
    tail_off = W4_D - W4_DR
    t = vf.load_align(kv_tile, tail_off)  # 64 lanes = tail[0..63]
    gt = vf.load_align(gamma_tile, tail_off)
    even = vf.gather(t, even_u)
    odd = vf.gather(t, odd_u)
    even_g = vf.gather(gt, even_u)
    odd_g = vf.gather(gt, odd_u)
    even = vf.mul(even, rstd, m_half)
    even = vf.mul(even, even_g, m_half)
    odd = vf.mul(odd, rstd, m_half)
    odd = vf.mul(odd, odd_g, m_half)
    cos_row = vf.load_align(cos_tile, 0)  # cos[0..63]
    sin_row = vf.load_align(sin_tile, 0)  # sin[0..63]
    ce = vf.gather(cos_row, even_u)
    se = vf.gather(sin_row, even_u)
    co = vf.gather(cos_row, odd_u)
    so = vf.gather(sin_row, odd_u)
    even_cos = vf.mul(even, ce, m_half)
    odd_sin = vf.mul(odd, se, m_half)
    first = vf.sub(even_cos, odd_sin, m_half)
    even_sin = vf.mul(even, so, m_half)
    odd_cos = vf.mul(odd, co, m_half)
    second = vf.add(even_sin, odd_cos, m_half)
    il0, il1 = vf.interleave(first, second)
    fb = vf.astype(
        il0,
        preg,
        dtype=pl.DT_BF16,
        layout=pl.CastLayout.ZERO,
        round_mode=pl.VFRoundMode.CAST_RINT,
    )
    fbu = vf.bit_cast(fb, dtype=pl.DT_UINT32)
    vf.store_align(kv_bf16, fbu, preg, tail_off, dist=pl.StoreDist.PACK)


@pl.vector_function
def _w4_original_kv_compress_row_vf(kv_bf16, kvb_tile, kvb_scale):
    """One BF16 KV row -> kv_compress FP8 E4M3 group-32 record.

    Per group: ``s = round_up_pow2(max(amax,1e-4)/448)`` in FP32;
    ``payload = E4M3(clamp(x/s, ±448))``; scale stored as BF16.  The payload and
    the 16 BF16 scales fill the 544-byte cache record.
    """
    pm32 = vf.update_mask(W4_MX_GROUP, dtype=pl.DT_FP32)
    pm1 = vf.update_mask(1, dtype=pl.DT_FP32)
    emask = vf.full(0x7F800000, pm1, dtype=pl.DT_UINT32)
    mmask = vf.full(0x007FFFFF, pm1, dtype=pl.DT_UINT32)
    increment = vf.full(0x00800000, pm1, dtype=pl.DT_UINT32)
    zero32 = vf.full(0, pm1, dtype=pl.DT_UINT32)
    for g in pl.range(W4_KV_QUANT_GROUPS):
        low = vf.load_align(kv_bf16, g * W4_MX_GROUP, dist=pl.LoadDist.UNPK)
        x32 = vf.astype(low, pm32, dtype=pl.DT_FP32, layout=pl.CastLayout.ZERO)
        ax = vf.abs(x32, pm32)
        amax = vf.reduce_max(ax, pm32)
        amax = vf.full(amax, pm32, pos=pl.DuplicatePos.LOWEST)
        floor_max = vf.maxs(amax, 1.0e-4, pm1)
        unrounded = vf.muls(floor_max, W4_INV_E4M3_MAX, pm1)
        raw = vf.bit_cast(unrounded, dtype=pl.DT_UINT32)
        exp = vf.and_(raw, emask, pm1)
        mantissa = vf.and_(raw, mmask, pm1)
        nz = vf.ne(mantissa, 0, pm1)
        inc = vf.select(increment, zero32, nz)
        rounded_exp = vf.add(exp, inc, pm1)
        scale32 = vf.bit_cast(rounded_exp, dtype=pl.DT_FP32)
        scale_broadcast = vf.full(scale32, pm32)
        divided = vf.div(x32, scale_broadcast, pm32)
        bounded = vf.maxs(divided, -W4_E4M3_MAX, pm32)
        bounded = vf.mins(bounded, W4_E4M3_MAX, pm32)
        quantized = vf.astype(
            bounded,
            pm32,
            dtype=pl.DT_FP8E4M3FN,
            layout=pl.CastLayout.ZERO,
            round_mode=pl.VFRoundMode.CAST_RINT,
            saturate=pl.SaturateMode.ON,
        )
        qbytes = vf.bit_cast(quantized, dtype=pl.DT_UINT8)
        vf.store_align(
            kvb_tile, qbytes, pm32, g * W4_MX_GROUP, dist=pl.StoreDist.PACK4_B32
        )
        sb16 = vf.astype(
            scale32,
            pm1,
            dtype=pl.DT_BF16,
            layout=pl.CastLayout.ZERO,
            round_mode=pl.VFRoundMode.CAST_RINT,
            saturate=pl.SaturateMode.OFF,
        )
        vf.store_align(kvb_scale, sb16, pm1, g, dist=pl.StoreDist.FIRST_ELEMENT_B16)


@pl.vector_function
def _w4_original_q_bf16_vf(cv_tile, q_tile, rows: pl.DT_INT64, scale: pl.DT_FP32):
    """Non-tail Q col-block: BF16 cast all BN_B columns for ``rows`` rows.

    ``scale`` is 1.0 for the FP8 wqb path and WQB_W4_DECODE_SCALE (2**6) when
    wqb was expanded from E2M1 nibbles, whose E4M3 pattern is the true value
    times 2**-6.  A power-of-two multiply is exact in FP32, so the BF16 round
    happens on the same value the standard W4A8 math defines.
    """
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    for r in pl.range(rows):
        base = r * W4_BN_B
        x0 = vf.load_align(cv_tile, base)
        x0 = vf.muls(x0, scale, preg)
        b0 = vf.astype(
            x0,
            preg,
            dtype=pl.DT_BF16,
            layout=pl.CastLayout.ZERO,
            round_mode=pl.VFRoundMode.CAST_RINT,
        )
        b0u = vf.bit_cast(b0, dtype=pl.DT_UINT32)
        vf.store_align(q_tile, b0u, preg, base, dist=pl.StoreDist.PACK)
        x1 = vf.load_align(cv_tile, base + W4_VL)
        x1 = vf.muls(x1, scale, preg)
        b1 = vf.astype(
            x1,
            preg,
            dtype=pl.DT_BF16,
            layout=pl.CastLayout.ZERO,
            round_mode=pl.VFRoundMode.CAST_RINT,
        )
        b1u = vf.bit_cast(b1, dtype=pl.DT_UINT32)
        vf.store_align(q_tile, b1u, preg, base + W4_VL, dist=pl.StoreDist.PACK)


@pl.vector_function
def _w4_original_q_rope_bf16_vf(
    cv_tile, q_tile, cos_tile, sin_tile, rows: pl.DT_INT64, scale: pl.DT_FP32
):
    """Tail Q col-block (last of a head): BF16 prefix + TailRoPE(GPTJ_INTERLEAVED).

    Columns [0,BN_B-DR) are plain BF16; the last DR columns are de-interleaved,
    RoPE'd (no gamma/rstd for Q), cast to BF16 and written as two halves.
    ``scale`` carries the W4A8 2**6 compensation; RoPE is linear, so applying
    it to the FP32 inputs is exact.
    """
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    m_half = vf.update_mask(W4_DR_HALF, dtype=pl.DT_FP32)
    tail_col = W4_BN_B - W4_DR  # 64
    for r in pl.range(rows):
        base = r * W4_BN_B
        # prefix columns [0, BN_B-DR) = [0,64)
        x0 = vf.load_align(cv_tile, base)
        x0 = vf.muls(x0, scale, preg)
        b0 = vf.astype(
            x0,
            preg,
            dtype=pl.DT_BF16,
            layout=pl.CastLayout.ZERO,
            round_mode=pl.VFRoundMode.CAST_RINT,
        )
        b0u = vf.bit_cast(b0, dtype=pl.DT_UINT32)
        vf.store_align(q_tile, b0u, preg, base, dist=pl.StoreDist.PACK)
        # tail columns [BN_B-DR, BN_B) = [64,128)
        # GPTJ_INTERLEAVED rotate: one dual-dst de-interleave per operand, no gathers.
        even, odd = vf.load_align(cv_tile, base + tail_col, dist=pl.LoadDist.DINTLV_B32)
        even = vf.muls(even, scale, preg)
        odd = vf.muls(odd, scale, preg)
        ce, co = vf.load_align(cos_tile, r * W4_DR, dist=pl.LoadDist.DINTLV_B32)
        se, so = vf.load_align(sin_tile, r * W4_DR, dist=pl.LoadDist.DINTLV_B32)
        even_cos = vf.mul(even, ce, m_half)
        odd_sin = vf.mul(odd, se, m_half)
        first = vf.sub(even_cos, odd_sin, m_half)
        even_sin = vf.mul(even, so, m_half)
        odd_cos = vf.mul(odd, co, m_half)
        second = vf.add(even_sin, odd_cos, m_half)
        il0, il1 = vf.interleave(first, second)
        fb = vf.astype(
            il0,
            preg,
            dtype=pl.DT_BF16,
            layout=pl.CastLayout.ZERO,
            round_mode=pl.VFRoundMode.CAST_RINT,
        )
        fbu = vf.bit_cast(fb, dtype=pl.DT_UINT32)
        vf.store_align(q_tile, fbu, preg, base + tail_col, dist=pl.StoreDist.PACK)


@pl.vector_function
def _w4_original_wqb_w4_decode_vf(pk_a, pk_b, conv, n_pair: pl.DT_INT64):
    """Expand packed E2M1 panels straight into the NZ-ordered E4M3FN chunk tile.

    ``pk_a``/``pk_b`` are reinterpret row views of the [4, 2048] pk slot (one
    K32 grid row each = eight (N16, K32) panels of 16 N rows x 16 packed bytes,
    N-major, low nibble = even K).  One 256-byte register load is exactly one
    panel; the 10-ALU expansion builds the lo/hi E4M3 patterns and one
    interleaving store emits 512 bytes = the panel's decoded NZ fractal
    (16 N x 32 K) placed directly at its panel offset of ``conv`` -- pk_a
    panels fill the even-K32 half of the chunk, pk_b panels the odd half,
    which is exactly the NZ slot order ``pl.insert`` consumes, so no UB
    layout conversion exists at all.  ``conv`` is either the cv tile (chunk 0)
    or the pk slot itself (chunk 1's in-place expand).  The expansion is exact and equals
    the true E2M1 value times 2**-6; B-epi removes that factor with
    WQB_W4_DECODE_SCALE, so no decoded weight buffer ever exists in GM.
    Loads are grouped per iteration so their latency hides under the first
    expansion.  (A 16-entry LUT-gather variant measured 5 us SLOWER at T=96:
    the cross-lane shuffle of vf.gather costs more than the 10-ALU chain.)
    ``n_pair`` counts (N16,K32) panel pairs, one per pk row view.
    """
    p8 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT8)
    sign = vf.full(0x80, dtype=pl.DT_UINT8)
    expo = vf.full(0x1C, dtype=pl.DT_UINT8)
    half = W4_WQB_W4_CV_BYTES // 2
    for i in pl.range(n_pair):
        i256 = i * 256
        i512 = i * 512
        p0 = vf.load_align(pk_a, i256)
        p1 = vf.load_align(pk_b, i256)
        lo0_sh4 = vf.shift_left(p0, 4, p8)
        lo0_sh2 = vf.shift_left(p0, 2, p8)
        lo0_sign = vf.and_(lo0_sh4, sign, p8)
        lo0_expo = vf.and_(lo0_sh2, expo, p8)
        lo0 = vf.or_(lo0_sign, lo0_expo, p8)
        hi0_sh2 = vf.shift_right(p0, 2, p8)
        hi0_sign = vf.and_(p0, sign, p8)
        hi0_expo = vf.and_(hi0_sh2, expo, p8)
        hi0 = vf.or_(hi0_sign, hi0_expo, p8)
        lo1_sh4 = vf.shift_left(p1, 4, p8)
        lo1_sh2 = vf.shift_left(p1, 2, p8)
        lo1_sign = vf.and_(lo1_sh4, sign, p8)
        lo1_expo = vf.and_(lo1_sh2, expo, p8)
        lo1 = vf.or_(lo1_sign, lo1_expo, p8)
        hi1_sh2 = vf.shift_right(p1, 2, p8)
        hi1_sign = vf.and_(p1, sign, p8)
        hi1_expo = vf.and_(hi1_sh2, expo, p8)
        hi1 = vf.or_(hi1_sign, hi1_expo, p8)
        vf.store_align(conv + i512, lo0, hi0, p8, dist=pl.StoreDist.INTLV_B8)
        vf.store_align(conv + half + i512, lo1, hi1, p8, dist=pl.StoreDist.INTLV_B8)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)


def _w4_original_wqb_w4_col0(hb):
    """Global first N row of a (head,block) band; also its packed-grid column."""
    return (hb // W4_HEAD_BLOCKS) * W4_D + (hb % W4_HEAD_BLOCKS) * W4_BN_B


def _w4_original_qb_w4_load_slice(grid, pk, k_row, kk, sub, buf):
    """Prefetch one packed K0 slice into its UB pk slot (MTE2 only)."""
    pk_t = pk[sub * W4_WQB_W4_PK_DEPTH + buf]
    pl.set_validshape(pk_t, [W4_WQB_W4_PK_TILE_ROWS, W4_WQB_W4_PK_TILE_COLS])
    if Profile == 0:  # noqa: F821
        pl.load(
            pk_t,
            grid,
            [kk * (W4_K0 // 32) + sub * 4, k_row * 16],
            l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep,
        )
    else:
        pl.load(pk_t, grid, [kk * (W4_K0 // 32) + sub * 4, k_row * 16])


def _w4_original_qb_w4_extract_slice(pk, pkz, cv, ring, slot, kk, sub, buf):
    """Expand a prefetched packed slice into the L1 ring slot (VF + insert)."""
    pk_t = pk[sub * W4_WQB_W4_PK_DEPTH + buf]
    pkz_t = pkz[sub * W4_WQB_W4_PK_DEPTH + buf]
    # chunk 0: expand K32 rows 0-1 into this AIV's single cv slot; its
    # rewrite is one slice after its insert (cv blocking was measured absent).
    pk_a = pl.reinterpret(pk_t[0:1, 0:W4_WQB_W4_PK_BYTES], shape=[64, 32])
    pk_b = pl.reinterpret(pk_t[1:2, 0:W4_WQB_W4_PK_BYTES], shape=[64, 32])
    pl.set_validshape(pk_a, [64, 32])
    pl.set_validshape(pk_b, [64, 32])
    cv_t = cv[sub]
    _w4_original_wqb_w4_decode_vf(pk_a, pk_b, cv_t, W4_WQB_W4_PK_BYTES // 256)
    pl.set_validshape(cv_t, [W4_WQB_W4_CHUNK_N, W4_WQB_W4_CHUNK_K])
    pl.set_validshape(ring[slot], [W4_BN_B, W4_K0])
    pl.insert(ring[slot], cv_t, [0, sub * 2 * W4_WQB_W4_CHUNK_K])
    # chunk 1: expand K32 rows 2-3 IN PLACE into the pk slot itself -- the
    # input bytes are consumed by then and the 512 B store frontier always
    # trails the 256 B load frontier (store 512(i+1) <= load 4096+256(i+1)
    # for every iteration), so no register ever reads overwritten data.  The
    # insert reads the slot through the NZ-alias group pkz (same address, same
    # mutex id), and the next MTE2 load of this slot waits on that shared id.
    pk_a = pl.reinterpret(pk_t[2:3, 0:W4_WQB_W4_PK_BYTES], shape=[64, 32])
    pk_b = pl.reinterpret(pk_t[3:4, 0:W4_WQB_W4_PK_BYTES], shape=[64, 32])
    pl.set_validshape(pk_a, [64, 32])
    pl.set_validshape(pk_b, [64, 32])
    _w4_original_wqb_w4_decode_vf(pk_a, pk_b, pk_t, W4_WQB_W4_PK_BYTES // 256)
    pl.set_validshape(pkz_t, [W4_WQB_W4_CHUNK_N, W4_WQB_W4_CHUNK_K])
    pl.insert(ring[slot], pkz_t, [0, (sub * 2 + 1) * W4_WQB_W4_CHUNK_K])


def _w4_original_qb_w4_produce_hb(wqb, pk, pkz, cv, ring, hb, slice0, sub):
    """Decode one (head,block) band's NK_B K0 slices into the shared L1 ring.

    Runs on both AIV subcores of the block, one beat ahead of the Cube consumer.
    Each subcore decodes half of every K0 slice (sub0: chunks c=0,1 i.e. K32
    rows 0..3; sub1: c=2,3 i.e. rows 4..7), so its four K32 rows are contiguous
    in the grid and arrive in one 8 KB descriptor, and the Cube's single
    INTRA_BLOCK wait only fires when both halves have landed.  ``buf`` rotates
    the WQB_W4_PK_DEPTH pk slots per slice so up to three loads queue ahead
    of the decodes.  The first WQB_W4_SLOTS slices of the whole task are written without a FREE
    wait (the ring starts empty); later slices wait for the Cube's release.
    """
    k_row = _w4_original_wqb_w4_col0(hb)
    grid = pl.make_tensor(
        pl.make_ptr(wqb, dtype=pl.DT_UINT8),
        [W4_WQB_W4_GRID_ROWS, W4_WQB_W4_GRID_PITCH],
        dtype=pl.DT_UINT8,
    )
    # Software pipeline: keep PK_DEPTH-1 packed slices in flight so the MTE2
    # latency of slice i+pref hides behind the decodes of i..i+pref-1.  The
    # in-place chunk-1 expansion reuses slice i's slot only after its decode,
    # and pref uses a different modulo slot, so the prefetch never races it.
    pref = W4_WQB_W4_PK_DEPTH - 1
    for kk in pl.range(pref):
        _w4_original_qb_w4_load_slice(
            grid, pk, k_row, kk, sub, (slice0 + kk) % W4_WQB_W4_PK_DEPTH
        )
    for kk in pl.range(W4_NK_B):
        idx = slice0 + kk
        slot = idx % W4_WQB_W4_SLOTS
        if idx >= W4_WQB_W4_SLOTS:
            pl.system.wait_cross_core(
                pipe=pl.PipeType.MTE3, event_id=W4_WQB_W4_EV_FREE + slot
            )
        _w4_original_qb_w4_extract_slice(
            pk, pkz, cv, ring, slot, kk, sub, idx % W4_WQB_W4_PK_DEPTH
        )
        pl.system.set_cross_core(
            pipe=pl.PipeType.MTE3, event_id=W4_WQB_W4_EV_READY + slot
        )
        if kk + pref < W4_NK_B:
            _w4_original_qb_w4_load_slice(
                grid, pk, k_row, kk + pref, sub, (idx + pref) % W4_WQB_W4_PK_DEPTH
            )


def _w4_original_qb_beat(
    qr_l1,
    sq_k,
    b_nz,
    b_zn,
    sw_k,
    l0a,
    l0b,
    scale_a_l0,
    scale_b_l0,
    q_acc,
    cv_ub,
    descale_wqb,
    wqb,
    col0,
    beat,
    pre,
    rows_full,
):
    """One QB (head,col-block) output: MXFP8 K=R reduction -> cv_ub handoff.

    ``pre`` (distributed path only): this beat's descale_wqb slot and Wqb
    windows kk=0..NK_B-2 were already loaded into exactly the slots this beat's
    rotations land on (prefetched between the two barriers); skip those GM loads
    and consume the prefetched data.  Window NK_B-1 is never prefetched (b_nz
    depth-4 < NK_B=5) and always loads.  All .next() calls stay unconditional so
    the rotation counters are identical on both paths.
    """
    # MMA and FIX must use the same packed L0C row stride. Round to 32 so
    # DualModeSplitM gives each AIV an aligned 16-row multiple; the vector
    # consumer uses this same split instead of a fixed 64-row boundary.
    rows_r = (rows_full + 31) // 32 * 32
    swk = sw_k.next()  # rotate per beat (kills the single-slot WAR)
    wqn = b_nz.next()
    if pre:
        pl.set_validshape(swk, [W4_SQ_ALL_B, W4_BN_B])
        pl.set_validshape(wqn, [W4_BN_B, W4_K0])
    else:
        pl.set_validshape(swk, [W4_SQ_ALL_B, W4_BN_B])
        pl.load(swk, descale_wqb, [col0, 0, 0], order=[1, 0])
        pl.set_validshape(wqn, [W4_BN_B, W4_K0])
        if Profile == 0:  # noqa: F821
            pl.load(wqn, wqb, [col0, 0], l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep)
        else:
            pl.load(wqn, wqb, [col0, 0])
    la = l0a.next()
    pl.set_validshape(la, [rows_r, W4_K0])
    pl.move(la, qr_l1.current(), offset=[0, 0])
    lb = l0b.next()
    pl.move(lb, b_zn.next())
    sa = scale_a_l0.next()
    pl.move(sa, sq_k.current(), offset=[0, 0])
    sb = scale_b_l0.next()
    pl.move(sb, swk, offset=[0, 0])
    pl.matmul_mx(q_acc[beat % 2], la, lb, sa, sb)
    for kk in pl.range(1, W4_NK_B):
        wqn = b_nz.next()
        if kk == W4_NK_B - 1:
            pl.set_validshape(wqn, [W4_BN_B, W4_K0])
            if Profile == 0:  # noqa: F821
                pl.load(
                    wqn,
                    wqb,
                    [col0, kk * W4_K0],
                    l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep,
                )
            else:
                pl.load(wqn, wqb, [col0, kk * W4_K0])
        elif pre:
            pl.set_validshape(wqn, [W4_BN_B, W4_K0])  # consume prefetched window
        else:
            pl.set_validshape(wqn, [W4_BN_B, W4_K0])
            if Profile == 0:  # noqa: F821
                pl.load(
                    wqn,
                    wqb,
                    [col0, kk * W4_K0],
                    l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep,
                )
            else:
                pl.load(wqn, wqb, [col0, kk * W4_K0])
        la = l0a.next()
        pl.set_validshape(la, [rows_r, W4_K0])
        pl.move(la, qr_l1.current(), offset=[0, kk * W4_K0])
        lb = l0b.next()
        pl.move(lb, b_zn.next())
        sa = scale_a_l0.next()
        pl.move(sa, sq_k.current(), offset=[0, kk * W4_SK0])
        sb = scale_b_l0.next()
        pl.move(sb, swk, offset=[kk * W4_SK0, 0])
        pl.matmul_mx_acc(q_acc[beat % 2], q_acc[beat % 2], la, lb, sa, sb)
    pl.set_validshape(q_acc[beat % 2], [rows_r, W4_BN_B])
    if beat >= 2:
        pl.system.wait_cross_core(pipe=pl.PipeType.FIX, event_id=W4_EV_FREE + beat % 2)
    slot = cv_ub[beat % 2]
    pl.set_validshape(slot, [rows_r // 2, W4_BN_B])
    pl.move(slot, q_acc[beat % 2], acc_to_vec_mode=pl.AccToVecMode.DualModeSplitM)
    pl.system.set_cross_core(pipe=pl.PipeType.FIX, event_id=W4_EV_READY + beat % 2)


def _w4_original_qb_beat_resident5(
    qr_tile,
    sqk,
    wb5_zn,
    swblk,
    l0a,
    l0b,
    scale_a_l0,
    scale_b_l0,
    q_acc,
    cv_ub,
    beat,
    rows_full,
):
    """One QB beat using five L1-resident Wqb K-slices (2-tile pair reuse)."""
    rows_r = (rows_full + 31) // 32 * 32
    for kk in pl.range(W4_NK_B):
        la = l0a.next()
        pl.set_validshape(la, [rows_r, W4_K0])
        pl.move(la, qr_tile, offset=[0, kk * W4_K0])
        lb = l0b.next()
        pl.move(lb, wb5_zn.next())
        sa = scale_a_l0.next()
        pl.move(sa, sqk, offset=[0, kk * W4_SK0])
        sb = scale_b_l0.next()
        pl.move(sb, swblk.current(), offset=[kk * W4_SK0, 0])
        if kk == 0:
            pl.matmul_mx(q_acc[beat % 2], la, lb, sa, sb)
        else:
            pl.matmul_mx_acc(q_acc[beat % 2], q_acc[beat % 2], la, lb, sa, sb)
    pl.set_validshape(q_acc[beat % 2], [rows_r, W4_BN_B])
    if beat >= 2:
        pl.system.wait_cross_core(pipe=pl.PipeType.FIX, event_id=W4_EV_FREE + beat % 2)
    slot = cv_ub[beat % 2]
    pl.set_validshape(slot, [rows_r // 2, W4_BN_B])
    pl.move(slot, q_acc[beat % 2], acc_to_vec_mode=pl.AccToVecMode.DualModeSplitM)
    pl.system.set_cross_core(pipe=pl.PipeType.FIX, event_id=W4_EV_READY + beat % 2)


def _w4_original_qb_beat_pair5(
    qr0,
    qr1,
    sqk0,
    sqk1,
    wb5_zn,
    swblk,
    l0a,
    l0b,
    scale_a_l0,
    scale_b_l0,
    q_acc,
    cv_ub,
    beat,
    rows0,
    rows1,
):
    """One interleaved K loop for a 2-tile pair: one L0B weight move serves both MMAs."""
    rows_r0 = (rows0 + 31) // 32 * 32
    rows_r1 = (rows1 + 31) // 32 * 32
    for kk in pl.range(W4_NK_B):
        lb = l0b.next()
        pl.move(lb, wb5_zn.next())
        sb = scale_b_l0.next()
        pl.move(sb, swblk.current(), offset=[kk * W4_SK0, 0])
        la0 = l0a.next()
        pl.set_validshape(la0, [rows_r0, W4_K0])
        pl.move(la0, qr0, offset=[0, kk * W4_K0])
        la1 = l0a.next()
        pl.set_validshape(la1, [rows_r1, W4_K0])
        pl.move(la1, qr1, offset=[0, kk * W4_K0])
        sa0 = scale_a_l0.next()
        pl.move(sa0, sqk0, offset=[0, kk * W4_SK0])
        sa1 = scale_a_l0.next()
        pl.move(sa1, sqk1, offset=[0, kk * W4_SK0])
        if kk == 0:
            pl.matmul_mx(q_acc[0], la0, lb, sa0, sb)
            pl.matmul_mx(q_acc[1], la1, lb, sa1, sb)
        else:
            pl.matmul_mx_acc(q_acc[0], q_acc[0], la0, lb, sa0, sb)
            pl.matmul_mx_acc(q_acc[1], q_acc[1], la1, lb, sa1, sb)
    pl.set_validshape(q_acc[0], [rows_r0, W4_BN_B])
    if beat >= 2:
        pl.system.wait_cross_core(pipe=pl.PipeType.FIX, event_id=W4_EV_FREE + beat % 2)
    slot0 = cv_ub[beat % 2]
    pl.set_validshape(slot0, [rows_r0 // 2, W4_BN_B])
    pl.move(slot0, q_acc[0], acc_to_vec_mode=pl.AccToVecMode.DualModeSplitM)
    pl.system.set_cross_core(pipe=pl.PipeType.FIX, event_id=W4_EV_READY + beat % 2)
    pl.set_validshape(q_acc[1], [rows_r1, W4_BN_B])
    if beat + 1 >= 2:
        pl.system.wait_cross_core(
            pipe=pl.PipeType.FIX, event_id=W4_EV_FREE + (beat + 1) % 2
        )
    slot1 = cv_ub[(beat + 1) % 2]
    pl.set_validshape(slot1, [rows_r1 // 2, W4_BN_B])
    pl.move(slot1, q_acc[1], acc_to_vec_mode=pl.AccToVecMode.DualModeSplitM)
    pl.system.set_cross_core(
        pipe=pl.PipeType.FIX, event_id=W4_EV_READY + (beat + 1) % 2
    )


def _w4_original_qb_beat_w4(
    qr_l1,
    sq_k,
    sw_k,
    l0a,
    l0b,
    scale_a_l0,
    scale_b_l0,
    q_acc,
    cv_ub,
    descale_wqb,
    ring_zn,
    col0,
    beat,
    rows_full,
    slice0,
):
    """One QB (head,col-block) output from L1-decoded W4A8 weights.

    Same MXFP8 K-loop and CV hand-off as ``_qb_beat``; only the B window source
    differs: the slot is produced by the Vector section (both AIVs) and gated by
    a per-slot READY/FREE pair instead of a GM load.
    """
    rows_r = (rows_full + 31) // 32 * 32
    swk = sw_k.next()
    pl.set_validshape(swk, [W4_SQ_ALL_B, W4_BN_B])
    pl.load(swk, descale_wqb, [col0, 0, 0], order=[1, 0])
    for kk in pl.range(W4_NK_B):
        slot = (slice0 + kk) % W4_WQB_W4_SLOTS
        pl.system.wait_cross_core(
            pipe=pl.PipeType.MTE1, event_id=W4_WQB_W4_EV_READY + slot
        )
        la = l0a.next()
        pl.set_validshape(la, [rows_r, W4_K0])
        pl.move(la, qr_l1.current(), offset=[0, kk * W4_K0])
        lb = l0b.next()
        pl.move(lb, ring_zn[slot])
        pl.system.set_cross_core(
            pipe=pl.PipeType.MTE1, event_id=W4_WQB_W4_EV_FREE + slot
        )
        sa = scale_a_l0.next()
        pl.move(sa, sq_k.current(), offset=[0, kk * W4_SK0])
        sb = scale_b_l0.next()
        pl.move(sb, swk, offset=[kk * W4_SK0, 0])
        if kk == 0:
            pl.matmul_mx(q_acc[beat % 2], la, lb, sa, sb)
        else:
            pl.matmul_mx_acc(q_acc[beat % 2], q_acc[beat % 2], la, lb, sa, sb)
    pl.set_validshape(q_acc[beat % 2], [rows_r, W4_BN_B])
    if beat >= 2:
        pl.system.wait_cross_core(pipe=pl.PipeType.FIX, event_id=W4_EV_FREE + beat % 2)
    slot = cv_ub[beat % 2]
    pl.set_validshape(slot, [rows_r // 2, W4_BN_B])
    pl.move(slot, q_acc[beat % 2], acc_to_vec_mode=pl.AccToVecMode.DualModeSplitM)
    pl.system.set_cross_core(pipe=pl.PipeType.FIX, event_id=W4_EV_READY + beat % 2)


def _w4_pair_beat_k128(
    qr0,
    qr1,
    sqk0,
    sqk1,
    ring_zn,
    swblk,
    ka4,
    kb4,
    ksa4,
    ksb4,
    q_acc,
    cv_ub,
    beat,
    rows0,
    rows1,
    slice0,
):
    """Pair beat with K128 half-steps: four L0A / L0B / scale slots each.

    With K256 windows the two tiles fill L0A (2 x 32 KB), so every L1->L0 move
    had to wait for both MMAs of the previous slice and nothing overlapped.
    K128 windows take 16 KB per tile, which leaves room for the next half-step
    beside the one being multiplied.
    """
    rows_r0 = (rows0 + 31) // 32 * 32
    rows_r1 = (rows1 + 31) // 32 * 32
    for kk in pl.range(W4_NK_B):
        slot = (slice0 + kk) % W4_WQB_W4_SLOTS
        pl.system.wait_cross_core(
            pipe=pl.PipeType.MTE1, event_id=W4_WQB_W4_EV_READY + slot
        )
        for half in pl.range(2):
            s = kk * 2 + half
            lb = kb4.next()
            pl.move(lb, ring_zn[slot], offset=[half * 128, 0])
            if half == 1:
                pl.system.set_cross_core(
                    pipe=pl.PipeType.MTE1, event_id=W4_WQB_W4_EV_FREE + slot
                )
            sb = ksb4.next()
            pl.move(sb, swblk.current(), offset=[s * 4, 0])
            la0 = ka4.next()
            pl.set_validshape(la0, [rows_r0, 128])
            pl.move(la0, qr0, offset=[0, s * 128])
            sa0 = ksa4.next()
            pl.move(sa0, sqk0, offset=[0, s * 4])
            la1 = ka4.next()
            pl.set_validshape(la1, [rows_r1, 128])
            pl.move(la1, qr1, offset=[0, s * 128])
            sa1 = ksa4.next()
            pl.move(sa1, sqk1, offset=[0, s * 4])
            if s == 0:
                pl.matmul_mx(q_acc[0], la0, lb, sa0, sb)
                pl.matmul_mx(q_acc[1], la1, lb, sa1, sb)
            else:
                pl.matmul_mx_acc(q_acc[0], q_acc[0], la0, lb, sa0, sb)
                pl.matmul_mx_acc(q_acc[1], q_acc[1], la1, lb, sa1, sb)
    pl.set_validshape(q_acc[0], [rows_r0, W4_BN_B])
    if beat >= 2:
        pl.system.wait_cross_core(pipe=pl.PipeType.FIX, event_id=W4_EV_FREE + beat % 2)
    slot0 = cv_ub[beat % 2]
    pl.set_validshape(slot0, [rows_r0 // 2, W4_BN_B])
    pl.move(slot0, q_acc[0], acc_to_vec_mode=pl.AccToVecMode.DualModeSplitM)
    pl.system.set_cross_core(pipe=pl.PipeType.FIX, event_id=W4_EV_READY + beat % 2)
    pl.set_validshape(q_acc[1], [rows_r1, W4_BN_B])
    if beat + 1 >= 2:
        pl.system.wait_cross_core(
            pipe=pl.PipeType.FIX, event_id=W4_EV_FREE + (beat + 1) % 2
        )
    slot1 = cv_ub[(beat + 1) % 2]
    pl.set_validshape(slot1, [rows_r1 // 2, W4_BN_B])
    pl.move(slot1, q_acc[1], acc_to_vec_mode=pl.AccToVecMode.DualModeSplitM)
    pl.system.set_cross_core(
        pipe=pl.PipeType.FIX, event_id=W4_EV_READY + (beat + 1) % 2
    )


def _w4_original_q_epi_beat(
    cv_ub, q_bf16, q2d, cos_ub, sin_ub, ro, store_rows, rows_vec, col0, beat, is_tail
):
    """One B-epi beat: consume cv_ub -> (RoPE if tail) BF16 -> store q col-block."""
    pl.system.wait_cross_core(pipe=pl.PipeType.V, event_id=W4_EV_READY + beat % 2)
    slot = cv_ub[beat % 2]
    pl.set_validshape(slot, [rows_vec, W4_BN_B])
    qt = q_bf16[beat % 2]
    pl.set_validshape(qt, [W4_ROWS_VEC, W4_BN_B])
    acc_scale = W4_WQB_W4_DECODE_SCALE if WqbW4 else 1.0  # noqa: F821
    if is_tail:
        _w4_original_q_rope_bf16_vf(
            slot, qt, cos_ub.current(), sin_ub.current(), store_rows, acc_scale
        )
    else:
        _w4_original_q_bf16_vf(slot, qt, store_rows, acc_scale)
    if store_rows > 0:
        pl.set_validshape(qt, [store_rows, W4_BN_B])
        pl.store(q2d, qt, [ro, col0])
    pl.system.set_cross_core(pipe=pl.PipeType.V, event_id=W4_EV_FREE + beat % 2)


def _w4_original_a1_group(
    x,
    wgt,
    dsw,
    ws_out,
    sa_l1,
    sb_l1,
    a_l1,
    b_nz,
    b_zn,
    l0a,
    l0b,
    scale_a_l0,
    scale_b_l0,
    a1_acc,
    tile_row,
    rows_full,
    c0,
    c1,
):
    """One A1 group: TWO output col-blocks (row offsets c0,c1) sharing ONE X
    K-window load per kk (halves X L2->L1 traffic).

    ``wgt``/``dsw``/``ws_out`` are the QA triple (wqa/descale_wqa/ws_qa) or the KV
    triple (wkv/descale_wkv/ws_kv).  Block j reduces the full K=H into a1_acc[j],
    initialised on kk==0 (matmul_mx) and accumulated after (matmul_mx_acc), exactly
    as the ungrouped V1 did per block; only the X load is shared.  sb_l1 rotates
    depth-2 so both blocks' weight scales stay resident across the kk loop.
    """
    # Tail tile: the NZ L1 X window is loaded with rows_full rows, so the L0A
    # move must be narrowed to match (rounded up to the 16-row NZ fractal, as
    # indexer_prologue_qw does).  Moving a full [BASE_M,K0] window instead
    # corrupts the WHOLE tail tile, not just the unloaded rows: measured on
    # DAV_3510, only output columns [0,16) of each BN_A block stayed correct
    # and the rest became NaN/~FLT_MAX whenever roundup16(rows_full) < BASE_M.
    rows_r = (rows_full + 15) // 16 * 16
    sb0 = sb_l1.next()
    pl.set_validshape(sb0, [W4_SQ_ALL_A, W4_BN_A])
    _load_a1_scale(sb0, dsw, c0)
    sb1 = sb_l1.next()
    pl.set_validshape(sb1, [W4_SQ_ALL_A, W4_BN_A])
    _load_a1_scale(sb1, dsw, c1)
    for kk in pl.range(W4_NK_A):
        xa = a_l1.next()  # ONE X K-window load, reused by both blocks
        pl.set_validshape(xa, [rows_full, W4_K0])
        pl.load(xa, x, [tile_row, kk * W4_K0])
        # ---- block 0 -> a1_acc[0] ----
        wqn = b_nz.next()
        pl.set_validshape(wqn, [W4_BN_A, W4_K0])
        if Profile == 0:  # noqa: F821
            pl.load(
                wqn, wgt, [c0, kk * W4_K0], l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep
            )
        else:
            pl.load(wqn, wgt, [c0, kk * W4_K0])
        la = l0a.next()
        pl.set_validshape(la, [rows_r, W4_K0])
        pl.move(la, xa)
        lb = l0b.next()
        pl.move(lb, b_zn.next())
        sa = scale_a_l0.next()
        pl.move(sa, sa_l1.current(), offset=[0, kk * W4_SK0])
        sb = scale_b_l0.next()
        pl.move(sb, sb0, offset=[kk * W4_SK0, 0])
        if kk == 0:
            pl.matmul_mx(a1_acc[0], la, lb, sa, sb)
        else:
            pl.matmul_mx_acc(a1_acc[0], a1_acc[0], la, lb, sa, sb)
        # ---- block 1 -> a1_acc[1] (reuses the SAME xa) ----
        wqn = b_nz.next()
        pl.set_validshape(wqn, [W4_BN_A, W4_K0])
        if Profile == 0:  # noqa: F821
            pl.load(
                wqn, wgt, [c1, kk * W4_K0], l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep
            )
        else:
            pl.load(wqn, wgt, [c1, kk * W4_K0])
        la = l0a.next()
        pl.set_validshape(la, [rows_r, W4_K0])
        pl.move(la, xa)
        lb = l0b.next()
        pl.move(lb, b_zn.next())
        sa = scale_a_l0.next()
        pl.move(sa, sa_l1.current(), offset=[0, kk * W4_SK0])
        sb = scale_b_l0.next()
        pl.move(sb, sb1, offset=[kk * W4_SK0, 0])
        if kk == 0:
            pl.matmul_mx(a1_acc[1], la, lb, sa, sb)
        else:
            pl.matmul_mx_acc(a1_acc[1], a1_acc[1], la, lb, sa, sb)
    pl.set_validshape(a1_acc[0], [rows_full, W4_BN_A])
    pl.store(ws_out, a1_acc[0], [tile_row, c0])
    pl.set_validshape(a1_acc[1], [rows_full, W4_BN_A])
    pl.store(ws_out, a1_acc[1], [tile_row, c1])


def _w4_original_a1_block(
    x,
    wgt,
    dsw,
    ws_out,
    sa_l1,
    sb_l1,
    a_l1,
    b_nz,
    b_zn,
    l0a,
    l0b,
    scale_a_l0,
    scale_b_l0,
    a1_acc,
    tile_row,
    rows_full,
    c0,
):
    """One A1 output col-block (UNGROUPED, decode path): full K=H reduction into
    a1_acc[0].  Used when there are too few T-tiles for A1_GRP grouping to fill
    the cores (grouping would halve A1 parallelism); 14 blocks/tile engage up to 14
    cores vs 7 for groups, and at decode A1 is weight-bandwidth-bound so more cores
    issuing MTE2 finishes sooner.  sb_l1[0] is a fixed slot (one block at a time)."""
    # Tail tile: the NZ L1 X window is loaded with rows_full rows, so the L0A
    # move must be narrowed to match (rounded up to the 16-row NZ fractal, as
    # indexer_prologue_qw does).  Moving a full [BASE_M,K0] window instead
    # corrupts the WHOLE tail tile, not just the unloaded rows: measured on
    # DAV_3510, only output columns [0,16) of each BN_A block stayed correct
    # and the rest became NaN/~FLT_MAX whenever roundup16(rows_full) < BASE_M.
    rows_r = (rows_full + 15) // 16 * 16
    sb = sb_l1[0]
    pl.set_validshape(sb, [W4_SQ_ALL_A, W4_BN_A])
    _load_a1_scale(sb, dsw, c0)
    for kk in pl.range(W4_NK_A):
        xa = a_l1.next()
        pl.set_validshape(xa, [rows_full, W4_K0])
        pl.load(xa, x, [tile_row, kk * W4_K0])
        wqn = b_nz.next()
        pl.set_validshape(wqn, [W4_BN_A, W4_K0])
        if Profile == 0:  # noqa: F821
            pl.load(
                wqn, wgt, [c0, kk * W4_K0], l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep
            )
        else:
            pl.load(wqn, wgt, [c0, kk * W4_K0])
        la = l0a.next()
        pl.set_validshape(la, [rows_r, W4_K0])
        pl.move(la, xa)
        lb = l0b.next()
        pl.move(lb, b_zn.next())
        sa = scale_a_l0.next()
        pl.move(sa, sa_l1.current(), offset=[0, kk * W4_SK0])
        sbm = scale_b_l0.next()
        pl.move(sbm, sb, offset=[kk * W4_SK0, 0])
        if kk == 0:
            pl.matmul_mx(a1_acc[0], la, lb, sa, sbm)
        else:
            pl.matmul_mx_acc(a1_acc[0], a1_acc[0], la, lb, sa, sbm)
    pl.set_validshape(a1_acc[0], [rows_full, W4_BN_A])
    pl.store(ws_out, a1_acc[0], [tile_row, c0])


def _w4_original_a1_block_sk(
    x,
    wgt,
    dsw,
    ws_out,
    sa_l1,
    sb_l1,
    a_l1,
    b_nz,
    b_zn,
    l0a,
    l0b,
    scale_a_l0,
    scale_b_l0,
    a1_acc,
    ws_row,
    rows_full,
    c0,
    kk_lo,
    kk_hi,
):
    """One A1 output col-block for ONE K-half (L1 split-K, decode-only path).

    Same as ``_a1_block`` except the reduction runs over ``[kk_lo, kk_hi)`` and the
    FP32 partial lands in the split-K band row ``ws_row`` (the wrapper doubles the
    ws rows under a byte-identical gate).  Valid only for ``n_tiles == 1`` (the gate
    ``n_tiles*NA1*2 <= num_cores`` admits no other value on a 32-core grid), hence
    the fixed X/store tile row 0.  Numerics: A2 merges the two bands with one FP32
    add -- for exactly 2 partials a Kahan compensated merge degenerates to the
    same ``fl(band0 + band1)`` (compensation starts at 0), keeping the summation
    order inside the FP64-adjudicated byte gate.
    """
    # Tail tile: the NZ L1 X window is loaded with rows_full rows, so the L0A
    # move must be narrowed to match (rounded up to the 16-row NZ fractal, as
    # indexer_prologue_qw does).  Moving a full [BASE_M,K0] window instead
    # corrupts the WHOLE tail tile, not just the unloaded rows: measured on
    # DAV_3510, only output columns [0,16) of each BN_A block stayed correct
    # and the rest became NaN/~FLT_MAX whenever roundup16(rows_full) < BASE_M.
    rows_r = (rows_full + 15) // 16 * 16
    sb = sb_l1[0]
    pl.set_validshape(sb, [W4_SQ_ALL_A, W4_BN_A])
    _load_a1_scale(sb, dsw, c0)
    for kk in pl.range(kk_lo, kk_hi):
        xa = a_l1.next()
        pl.set_validshape(xa, [rows_full, W4_K0])
        pl.load(xa, x, [0, kk * W4_K0])
        wqn = b_nz.next()
        pl.set_validshape(wqn, [W4_BN_A, W4_K0])
        if Profile == 0:  # noqa: F821
            pl.load(
                wqn, wgt, [c0, kk * W4_K0], l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep
            )
        else:
            pl.load(wqn, wgt, [c0, kk * W4_K0])
        la = l0a.next()
        pl.set_validshape(la, [rows_r, W4_K0])
        pl.move(la, xa)
        lb = l0b.next()
        pl.move(lb, b_zn.next())
        sa = scale_a_l0.next()
        pl.move(sa, sa_l1.current(), offset=[0, kk * W4_SK0])
        sbm = scale_b_l0.next()
        pl.move(sbm, sb, offset=[kk * W4_SK0, 0])
        if kk == kk_lo:
            pl.matmul_mx(a1_acc[0], la, lb, sa, sbm)
        else:
            pl.matmul_mx_acc(a1_acc[0], a1_acc[0], la, lb, sa, sbm)
    pl.set_validshape(a1_acc[0], [rows_full, W4_BN_A])
    pl.store(ws_out, a1_acc[0], [ws_row, c0])


def _attn_prologue_w4_impl(
    x_ptr: pl.Ptr[pl.DT_FP8E4M3FN],
    wqa_ptr: pl.Ptr[pl.DT_FP8E4M3FN],
    wqb_ptr: pl.Ptr[pl.DT_UINT8],
    wkv_ptr: pl.Ptr[pl.DT_FP8E4M3FN],
    descale_x_ptr: pl.Ptr[pl.DT_FP8E8M0],
    descale_wqa_ptr: pl.Ptr[pl.DT_FP8E8M0],
    descale_wqb_ptr: pl.Ptr[pl.DT_FP8E8M0],
    descale_wkv_ptr: pl.Ptr[pl.DT_FP8E8M0],
    norm_weight_qr_ptr: pl.Ptr[pl.DT_FP32],
    norm_weight_kv_ptr: pl.Ptr[pl.DT_FP32],
    rope_sin_ptr: pl.Ptr[pl.DT_FP32],
    rope_cos_ptr: pl.Ptr[pl.DT_FP32],
    cache_index_ptr: pl.Ptr[pl.DT_INT64],
    kv_cache_ptr: pl.Ptr[pl.DT_UINT8],
    qr_norm_ptr: pl.Ptr[pl.DT_BF16],
    q_ptr: pl.Ptr[pl.DT_BF16],
    qr_ptr: pl.Ptr[pl.DT_FP8E4M3FN],
    descale_qr_ptr: pl.Ptr[pl.DT_FP8E8M0],
    workspace: pl.Ptr[pl.DT_UINT8],
    tiling: AttnProloguePyptoTiling,
):
    """Fused attn_prologue_pypto MIX kernel; see the module docstring for the contract."""
    t_live = tiling.t
    n_tiles = (t_live + W4_BASE_M - 1) // W4_BASE_M
    num_cores = pl.get_block_num()
    core_id = pl.get_block_idx() // pl.get_subblock_num()
    # Weight L2 policy is a tiling-key constant (see AttnProloguePyptoTilingKey):
    # W8 keeps the one-tile boundary; W4 extends it to the two-tile QB pair.
    # Split-T relies on one core owning whole tiles. On a 28-core device a
    # 32-tile workload is badly imbalanced; use distributed-B until the tile
    # count is a multiple of the grid or large enough to amortize the tail.
    split_t = (n_tiles >= W4_SPLIT_T_TILES) and (
        n_tiles % num_cores == 0 or n_tiles >= 4 * num_cores
    )
    cache_rows = tiling.cache_rows
    block_size = tiling.block_size
    block_stride = tiling.block_stride
    row_stride = tiling.row_stride
    ws_qa = pl.make_tensor(workspace, [tiling.ws_rows, W4_R], dtype=pl.DT_FP32)
    ws_kv = pl.make_tensor(
        pl.addptr(workspace, tiling.ws_rows * W4_R * 4),
        [tiling.ws_rows, W4_D],
        dtype=pl.DT_FP32,
    )

    # GM operands arrive as raw pointers (epilogue house style); wrap them into
    # the typed views the body consumes.  The local names match the old typed
    # parameter declarations, so every load/store below stays unchanged.  The
    # NZ weights pass their physical layout to make_tensor; everything else is
    # a plain row-major view.
    x = pl.make_tensor(x_ptr, [t_live, W4_H], dtype=pl.DT_FP8E4M3FN)
    wqa = pl.make_tensor(
        wqa_ptr, [W4_R, W4_H], dtype=pl.DT_FP8E4M3FN, layout=pl.NZ
    )
    wkv = pl.make_tensor(
        wkv_ptr, [W4_D, W4_H], dtype=pl.DT_FP8E4M3FN, layout=pl.NZ
    )
    descale_x = pl.make_tensor(
        descale_x_ptr, [t_live, W4_H // 64, 2], dtype=pl.DT_FP8E8M0
    )
    descale_wqa = pl.make_tensor(
        descale_wqa_ptr, [W4_R, W4_H // 64, 2], dtype=pl.DT_FP8E8M0
    )
    descale_wqb = pl.make_tensor(
        descale_wqb_ptr, [W4_N * W4_D, W4_R // 64, 2], dtype=pl.DT_FP8E8M0
    )
    descale_wkv = pl.make_tensor(
        descale_wkv_ptr, [W4_D, W4_H // 64, 2], dtype=pl.DT_FP8E8M0
    )
    rope_sin = pl.make_tensor(rope_sin_ptr, [t_live, W4_DR], dtype=pl.DT_FP32)
    rope_cos = pl.make_tensor(rope_cos_ptr, [t_live, W4_DR], dtype=pl.DT_FP32)
    cache_index = pl.make_tensor(cache_index_ptr, [t_live], dtype=pl.DT_INT64)
    qr = pl.make_tensor(qr_ptr, [t_live, W4_R], dtype=pl.DT_FP8E4M3FN)
    descale_qr = pl.make_tensor(
        descale_qr_ptr, [t_live, W4_R // 64, 2], dtype=pl.DT_FP8E8M0
    )
    # 2-D views of higher-rank GM tensors (no data moved)
    q2d = pl.make_tensor(q_ptr, [t_live, W4_N * W4_D])
    qr_u8 = pl.make_tensor(qr_ptr, [t_live, W4_R], dtype=pl.DT_UINT8)
    qr_norm_gm = pl.make_tensor(qr_norm_ptr, [t_live, W4_R], dtype=pl.DT_BF16)
    dqr_u8 = pl.make_tensor(descale_qr_ptr, [t_live, W4_QR_GROUPS], dtype=pl.DT_UINT8)
    kv_cache_pages = pl.make_tensor(
        kv_cache_ptr, [cache_rows // block_size, block_stride], dtype=pl.DT_UINT8
    )
    gamma_qr_gm = pl.make_tensor(norm_weight_qr_ptr, [1, W4_R])
    gamma_kv_gm = pl.make_tensor(norm_weight_kv_ptr, [1, W4_D])
    # wqb arrives as an untyped carrier: the tiling key picks the view.
    # W8A8: FP8 E4M3 NZ weight [N*D,R].  W4A8: the packed-grid UINT8 carrier is
    # read through raw byte addresses by the Vector producer, so the FP8 view
    # below is simply unused (WqbW4==1 folds the W8 branches away).
    wqb_fp8 = pl.make_tensor(
        wqb_ptr, [W4_N * W4_D, W4_R], dtype=pl.DT_FP8E4M3FN, layout=pl.NZ
    )
    wqb_w4 = wqb_ptr  # raw W4 grid carrier [R/32, N*D*16] (W8 uses wqb_fp8)

    # cross-section handoff buffer (touched by BOTH sections) -> declared outside
    cv_ub = pl.make_tile_group(
        type=pl.TileType(
            shape=[W4_ROWS_VEC, W4_BN_B],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Vec,
        ),
        addrs=[W4_UB_CV0, W4_UB_CV1],
        mutex_ids=[14, 15],
    )

    # =================== CUBE SECTION ===================
    with pl.section_cube():
        # ---- L1 tiles ----
        a_l1 = pl.make_tile_group(
            type=pl.TileType(
                shape=[W4_BASE_M, W4_K0],
                dtype=pl.DT_FP8E4M3FN,
                target_memory=pl.MemorySpace.Mat,
                layout=pl.NZ,
                valid_shape=[-1, -1],
                compact=1,
            ),
            addrs=[W4_L1_A_L1, W4_L1_A_L1 + W4_L0_SLOT],
            mutex_ids=[0, 1],
        )
        sa_l1 = pl.make_tile_group(
            type=pl.TileType(
                shape=[W4_BASE_M, W4_SQ_ALL_A],
                dtype=pl.DT_FP8E8M0,
                target_memory=pl.MemorySpace.Mat,
                layout=pl.ZZ,
                valid_shape=[-1, -1],
            ),
            addrs=[W4_L1_SA_L1, W4_L1_SA_L1_2],
            mutex_ids=[2, 27],
        )
        b_nz = pl.make_tile_group(
            type=pl.TileType(
                shape=[W4_BN_A, W4_K0],
                dtype=pl.DT_FP8E4M3FN,
                target_memory=pl.MemorySpace.Mat,
                layout=pl.NZ,
                valid_shape=[-1, -1],
                compact=1,
            ),
            addrs=[
                W4_L1_B_NZ,
                W4_L1_B_NZ + W4_L0_SLOT,
                W4_L1_B_NZ2,
                W4_L1_B_NZ2 + W4_L0_SLOT,
            ],
            mutex_ids=[3, 4, 22, 23],
        )
        b_zn = pl.make_tile_group(
            type=pl.TileType(
                shape=[W4_K0, W4_BN_A],
                dtype=pl.DT_FP8E4M3FN,
                target_memory=pl.MemorySpace.Mat,
                layout=pl.ZN,
                valid_shape=[-1, -1],
                compact=1,
            ),
            addrs=[
                W4_L1_B_NZ,
                W4_L1_B_NZ + W4_L0_SLOT,
                W4_L1_B_NZ2,
                W4_L1_B_NZ2 + W4_L0_SLOT,
            ],
            mutex_ids=[3, 4, 22, 23],
        )
        sb_l1 = pl.make_tile_group(
            type=pl.TileType(
                shape=[W4_SQ_ALL_A, W4_BN_A],
                dtype=pl.DT_FP8E8M0,
                target_memory=pl.MemorySpace.Mat,
                layout=pl.NN,
                valid_shape=[-1, -1],
            ),
            addrs=[W4_L1_SB_L1, W4_L1_SB_L1 + W4_SQ_ALL_A * W4_BN_A],
            mutex_ids=[5, 25],
        )
        qr_l1 = pl.make_tile_group(
            type=pl.TileType(
                shape=[W4_BASE_M, W4_R],
                dtype=pl.DT_FP8E4M3FN,
                target_memory=pl.MemorySpace.Mat,
                layout=pl.NZ,
                valid_shape=[-1, -1],
            ),
            addrs=W4_L1_QR_L1,
            mutex_ids=[6],
        )
        sq_k = pl.make_tile_group(
            type=pl.TileType(
                shape=[W4_BASE_M, W4_SQ_ALL_B],
                dtype=pl.DT_FP8E8M0,
                target_memory=pl.MemorySpace.Mat,
                layout=pl.ZZ,
                valid_shape=[-1, -1],
            ),
            addrs=[W4_L1_SQ_K, W4_L1_SQ_K2],
            mutex_ids=[7, 28],
        )
        sw_k = pl.make_tile_group(
            type=pl.TileType(
                shape=[W4_SQ_ALL_B, W4_BN_B],
                dtype=pl.DT_FP8E8M0,
                target_memory=pl.MemorySpace.Mat,
                layout=pl.NN,
                valid_shape=[-1, -1],
            ),
            addrs=[W4_L1_SW_K, W4_L1_SW_K2],
            mutex_ids=[8, 26],
        )
        # B 2-tile pair: full (head,block) Wqb block resident in L1.  Overlaid on
        # the A1 L1 region; A1 is complete before barrier2, B starts after it.
        qr_pair = pl.make_tile_group(
            type=pl.TileType(
                shape=[W4_BASE_M, W4_R],
                dtype=pl.DT_FP8E4M3FN,
                target_memory=pl.MemorySpace.Mat,
                layout=pl.NZ,
                valid_shape=[-1, -1],
            ),
            addrs=[W4_L1_QR_L1, W4_L1_QR1],
            mutex_ids=[6, 31],
        )
        sqk0 = pl.make_tile_group(
            type=pl.TileType(
                shape=[W4_BASE_M, W4_SQ_ALL_B],
                dtype=pl.DT_FP8E8M0,
                target_memory=pl.MemorySpace.Mat,
                layout=pl.ZZ,
                valid_shape=[-1, -1],
            ),
            addrs=W4_L1_SQK0,
            mutex_ids=[7],
        )
        sqk1 = pl.make_tile_group(
            type=pl.TileType(
                shape=[W4_BASE_M, W4_SQ_ALL_B],
                dtype=pl.DT_FP8E8M0,
                target_memory=pl.MemorySpace.Mat,
                layout=pl.ZZ,
                valid_shape=[-1, -1],
            ),
            addrs=W4_L1_SQK1,
            mutex_ids=[28],
        )
        wb5 = pl.make_tile_group(
            type=pl.TileType(
                shape=[W4_BN_B, W4_K0],
                dtype=pl.DT_FP8E4M3FN,
                target_memory=pl.MemorySpace.Mat,
                layout=pl.NZ,
                valid_shape=[-1, -1],
            ),
            addrs=[
                W4_L1_WBLK,
                W4_L1_WBLK + W4_L0_SLOT,
                W4_L1_WBLK + 2 * W4_L0_SLOT,
                0x68000,
                0x70000,
            ],
            mutex_ids=[3, 4, 22, 23, 29],
        )
        wb5_zn = pl.make_tile_group(
            type=pl.TileType(
                shape=[W4_K0, W4_BN_B],
                dtype=pl.DT_FP8E4M3FN,
                target_memory=pl.MemorySpace.Mat,
                layout=pl.ZN,
                valid_shape=[-1, -1],
            ),
            addrs=[
                W4_L1_WBLK,
                W4_L1_WBLK + W4_L0_SLOT,
                W4_L1_WBLK + 2 * W4_L0_SLOT,
                0x68000,
                0x70000,
            ],
            mutex_ids=[3, 4, 22, 23, 29],
        )
        swblk = pl.make_tile_group(
            type=pl.TileType(
                shape=[W4_SQ_ALL_B, W4_BN_B],
                dtype=pl.DT_FP8E8M0,
                target_memory=pl.MemorySpace.Mat,
                layout=pl.NN,
                valid_shape=[-1, -1],
            ),
            addrs=W4_L1_SWBLK,
            mutex_ids=[8],
        )
        # ---- L0 tiles (shared by A1 and B: identical shapes) ----
        l0a = pl.make_tile_group(
            type=pl.TileType(
                shape=[W4_BASE_M, W4_K0],
                dtype=pl.DT_FP8E4M3FN,
                target_memory=pl.MemorySpace.Left,
                layout=pl.NZ,
            ),
            addrs=W4_L0A_BASE,
            mutex_ids=[9, 10],
        )
        l0b = pl.make_tile_group(
            type=pl.TileType(
                shape=[W4_K0, W4_BN_A],
                dtype=pl.DT_FP8E4M3FN,
                target_memory=pl.MemorySpace.Right,
                layout=pl.ZN,
            ),
            addrs=W4_L0B_BASE,
            mutex_ids=[11, 12],
        )
        # K128 half-step L0 rings for the pair beat (the K256 groups above stay
        # for the A1 phase; the two sets share addresses and are phase-disjoint).
        pair_la4 = pl.make_tile_group(
            type=pl.TileType(
                shape=[W4_BASE_M, 128],
                dtype=pl.DT_FP8E4M3FN,
                target_memory=pl.MemorySpace.Left,
                layout=pl.NZ,
            ),
            addrs=[0, 16384, 32768, 49152],
            mutex_ids=[9, 0, 10, 1],
        )
        pair_lb4 = pl.make_tile_group(
            type=pl.TileType(
                shape=[128, W4_BN_B],
                dtype=pl.DT_FP8E4M3FN,
                target_memory=pl.MemorySpace.Right,
                layout=pl.ZN,
            ),
            addrs=[0, 16384, 32768, 49152],
            mutex_ids=[11, 2, 12, 22],
        )
        pair_sa4 = pl.make_tile_group(
            type=pl.TileType(
                shape=[W4_BASE_M, 4],
                dtype=pl.DT_FP8E8M0,
                target_memory=pl.MemorySpace.ScaleLeft,
                layout=pl.ZZ,
            ),
            addrs=[0, 1024, 2048, 3072],
            mutex_ids=[13, 23, 16, 25],
        )
        pair_sb4 = pl.make_tile_group(
            type=pl.TileType(
                shape=[4, W4_BN_B],
                dtype=pl.DT_FP8E8M0,
                target_memory=pl.MemorySpace.ScaleRight,
                layout=pl.NN,
            ),
            addrs=[0, 1024, 2048, 3072],
            mutex_ids=[17, 26, 18, 27],
        )
        scale_a_l0 = pl.make_tile_group(
            type=pl.TileType(
                shape=[W4_BASE_M, W4_SK0],
                dtype=pl.DT_FP8E8M0,
                target_memory=pl.MemorySpace.ScaleLeft,
                layout=pl.ZZ,
            ),
            addrs=[W4_L0MX_BASE, W4_L0MX_BASE + (W4_L0_SLOT >> 4)],
            mutex_ids=[13, 16],
        )
        scale_b_l0 = pl.make_tile_group(
            type=pl.TileType(
                shape=[W4_SK0, W4_BN_A],
                dtype=pl.DT_FP8E8M0,
                target_memory=pl.MemorySpace.ScaleRight,
                layout=pl.NN,
            ),
            addrs=[W4_L0MX_BASE, W4_L0MX_BASE + (W4_L0_SLOT >> 4)],
            mutex_ids=[17, 18],
        )
        # ---- L0C accumulators ----
        a1_acc = pl.make_tile_group(
            type=pl.TileType(
                shape=[W4_BASE_M, W4_BN_A],
                dtype=pl.DT_FP32,
                target_memory=pl.MemorySpace.Acc,
                layout=pl.NZ,
                fractal=1024,
            ),
            addrs=[W4_L0C_A1_ACC, W4_L0C_A1_ACC + W4_BASE_M * W4_BN_A * 4],
            mutex_ids=[19, 24],
        )
        q_acc = pl.make_tile_group(
            type=pl.TileType(
                shape=[W4_BASE_M, W4_BN_B],
                dtype=pl.DT_FP32,
                target_memory=pl.MemorySpace.Acc,
                layout=pl.NZ,
                fractal=1024,
            ),
            addrs=[W4_L0C_Q_ACC, W4_L0C_Q_ACC + W4_BASE_M * W4_BN_B * 4],
            mutex_ids=[20, 21],
        )
        # ---- WQB W4A8 decoded K0-slice rings ----
        # Cube-side ZN views of the Vector-produced rings; ring1 overlays the
        # dead A1 weight slots, ring2 the dead first three wb5 slots.
        w4_ring1_zn = pl.make_tile_group(
            type=pl.TileType(
                shape=[W4_K0, W4_BN_B],
                dtype=pl.DT_FP8E4M3FN,
                target_memory=pl.MemorySpace.Mat,
                layout=pl.ZN,
                valid_shape=[-1, -1],
                compact=1,
            ),
            addrs=[W4_L1_W4A8_RING1 + s * W4_L0_SLOT for s in range(W4_WQB_W4_SLOTS)],
            mutex_ids=[0, 1, 2],
        )
        w4_ring2_zn = pl.make_tile_group(
            type=pl.TileType(
                shape=[W4_K0, W4_BN_B],
                dtype=pl.DT_FP8E4M3FN,
                target_memory=pl.MemorySpace.Mat,
                layout=pl.ZN,
                valid_shape=[-1, -1],
                compact=1,
            ),
            addrs=[W4_L1_W4A8_RING2 + s * W4_L0_SLOT for s in range(W4_WQB_W4_SLOTS)],
            mutex_ids=[3, 4, 5],
        )

        # ---------------- Stage A1: QA + KV projections -> GM workspace --------
        # ADAPTIVE A1 distribution (mirrors the B split-T/distributed gate).
        #  * grouped (enough tiles to fill cores, n_tiles*NA1G >= num_cores): the
        #    (tile, GROUP) units, A1_GRP=2 col-blocks SHARE one X K-window load per
        #    kk -> X L2->L1 traffic halves.  Best for prefill (X-reload dominated).
        #  * ungrouped (few tiles = decode): (tile, block) units, 14 blocks/tile
        #    engage up to 14 cores (vs 7 for groups); A1 is weight-bandwidth-bound
        #    at decode so more cores issuing MTE2 finishes sooner.  Protects decode.
        #  * tall (n_tiles == 2, T = 129..256): the W8 full-K N64 engine runs one
        #    column per core over all rows in a single wave (the reference DSL
        #    handles this range as one chunk too).  Per-row accumulation order is
        #    that of the full-K N128 arm it replaces, so outputs stay identical.
        # Both branches are traced (only one runs); the rotation counters merge like
        # the proven B split-T/distributed gate.
        if n_tiles == 2:
            # Same overlay as the W8 tall A1: X ring 5 x 64 KB at 0x00000,
            # X scale [256,SQ_ALL_A] at 327680, W scale at 368640, W ring
            # 5 x 16 KB at 0x60000; L0A two 256 x K0 slots (MX scale at >> 4).
            xw = pl.make_tile_group(
                type=pl.TileType(
                    shape=[256, 256],
                    dtype=pl.DT_FP8E4M3FN,
                    target_memory=pl.MemorySpace.Mat,
                    layout=pl.NZ,
                    valid_shape=[-1, -1],
                    compact=1,
                ),
                addrs=[0, 65536, 131072, 196608, 262144],
                mutex_ids=[0, 1, 6, 7, 8],
            )
            xr = pl.make_tile_group(
                type=pl.TileType(
                    shape=[256, 256],
                    dtype=pl.DT_FP8E4M3FN,
                    target_memory=pl.MemorySpace.Mat,
                    layout=pl.NZ,
                    valid_shape=[-1, -1],
                    compact=1,
                ),
                addrs=[0, 65536, 131072, 196608, 262144],
                mutex_ids=[0, 1, 6, 7, 8],
            )
            ww = pl.make_tile_group(
                type=pl.TileType(
                    shape=[A1_N, 256],
                    dtype=pl.DT_FP8E4M3FN,
                    target_memory=pl.MemorySpace.Mat,
                    layout=pl.NZ,
                    valid_shape=[-1, -1],
                    compact=1,
                ),
                addrs=[0x60000, 0x64000, 0x68000, 0x6C000, 0x70000],
                mutex_ids=[3, 4, 22, 23, 29],
            )
            wr = pl.make_tile_group(
                type=pl.TileType(
                    shape=[256, A1_N],
                    dtype=pl.DT_FP8E4M3FN,
                    target_memory=pl.MemorySpace.Mat,
                    layout=pl.ZN,
                    valid_shape=[-1, -1],
                    compact=1,
                ),
                addrs=[0x60000, 0x64000, 0x68000, 0x6C000, 0x70000],
                mutex_ids=[3, 4, 22, 23, 29],
            )
            la2 = pl.make_tile_group(
                type=pl.TileType(
                    shape=[256, K0],
                    dtype=pl.DT_FP8E4M3FN,
                    target_memory=pl.MemorySpace.Left,
                    layout=pl.NZ,
                    valid_shape=[-1, -1],
                ),
                addrs=[0, 32768],
                mutex_ids=[9, 10],
            )
            sa2 = pl.make_tile_group(
                type=pl.TileType(
                    shape=[256, SK0],
                    dtype=pl.DT_FP8E8M0,
                    target_memory=pl.MemorySpace.ScaleLeft,
                    layout=pl.ZZ,
                    valid_shape=[-1, -1],
                ),
                addrs=[0, 2048],
                mutex_ids=[13, 16],
            )
            lb4 = pl.make_tile_group(
                type=pl.TileType(
                    shape=[K0, A1_N],
                    dtype=pl.DT_FP8E4M3FN,
                    target_memory=pl.MemorySpace.Right,
                    layout=pl.ZN,
                    valid_shape=[-1, -1],
                ),
                addrs=[0, 8192, 16384, 24576],
                mutex_ids=[11, 12, 26, 28],
            )
            sb4 = pl.make_tile_group(
                type=pl.TileType(
                    shape=[SK0, A1_N],
                    dtype=pl.DT_FP8E8M0,
                    target_memory=pl.MemorySpace.ScaleRight,
                    layout=pl.NN,
                    valid_shape=[-1, -1],
                ),
                addrs=[0, 512, 1024, 1536],
                mutex_ids=[17, 18, 20, 21],
            )
            acc2 = pl.make_tile_group(
                type=pl.TileType(
                    shape=[256, A1_N],
                    dtype=pl.DT_FP32,
                    target_memory=pl.MemorySpace.Acc,
                    layout=pl.NZ,
                    fractal=1024,
                ),
                addrs=0,
                mutex_ids=[19],
            )
            sa_t = pl.make_tile_group(
                type=pl.TileType(
                    shape=[256, SQ_ALL_A],
                    dtype=pl.DT_FP8E8M0,
                    target_memory=pl.MemorySpace.Mat,
                    layout=pl.ZZ,
                    valid_shape=[-1, -1],
                ),
                addrs=327680,
                mutex_ids=[2],
            )
            sb_t = pl.make_tile_group(
                type=pl.TileType(
                    shape=[SQ_ALL_A, A1_N],
                    dtype=pl.DT_FP8E8M0,
                    target_memory=pl.MemorySpace.Mat,
                    layout=pl.NN,
                    valid_shape=[-1, -1],
                ),
                addrs=368640,
                mutex_ids=[5],
            )
            sal = sa_t.next()
            pl.set_validshape(sal, [t_live, SQ_ALL_A])
            pl.load(sal, descale_x, [0, 0, 0], order=[0, 1])
            for work in pl.range(core_id, (R + D) // A1_N, num_cores):
                column = work % ((R + D) // A1_N)
                if column < R // A1_N:
                    _a1_block_full_deep(
                        x,
                        wqa,
                        descale_wqa,
                        ws_qa,
                        sa_t,
                        sb_t,
                        xw,
                        xr,
                        ww,
                        wr,
                        l0a,
                        l0b,
                        scale_a_l0,
                        scale_b_l0,
                        la2,
                        lb4,
                        sa2,
                        sb4,
                        acc2,
                        0,
                        t_live,
                        column * A1_N,
                        1,
                    )
                else:
                    _a1_block_full_deep(
                        x,
                        wkv,
                        descale_wkv,
                        ws_kv,
                        sa_t,
                        sb_t,
                        xw,
                        xr,
                        ww,
                        wr,
                        l0a,
                        l0b,
                        scale_a_l0,
                        scale_b_l0,
                        la2,
                        lb4,
                        sa2,
                        sb4,
                        acc2,
                        0,
                        t_live,
                        (column - R // A1_N) * A1_N,
                        1,
                    )
        elif n_tiles == 3:
            # Tall A1 for T = 257..384: the W8 full-K N64 engine with one column
            # per core, over two row blocks at once (rows 0..255 and
            # 256..T-1).  Every weight panel is multiplied against both blocks,
            # so each core reads its weights once instead of once per tile.
            # Per-row accumulation order is unchanged, so outputs are identical.
            # L1 overlay: X ring 3 x 64 KB (block 0) at 0x00000 and
            # 3 x 32 KB (block 1) at 0x30000, X scales at 0x48000 / 0x52000,
            # W scale at 0x57000, W ring 5 x 16 KB at 0x5A000.
            xw = pl.make_tile_group(
                type=pl.TileType(
                    shape=[256, 256],
                    dtype=pl.DT_FP8E4M3FN,
                    target_memory=pl.MemorySpace.Mat,
                    layout=pl.NZ,
                    valid_shape=[-1, -1],
                    compact=1,
                ),
                addrs=[0, 65536, 131072],
                mutex_ids=[0, 1, 6],
            )
            xr = pl.make_tile_group(
                type=pl.TileType(
                    shape=[256, 256],
                    dtype=pl.DT_FP8E4M3FN,
                    target_memory=pl.MemorySpace.Mat,
                    layout=pl.NZ,
                    valid_shape=[-1, -1],
                    compact=1,
                ),
                addrs=[0, 65536, 131072],
                mutex_ids=[0, 1, 6],
            )
            xw1 = pl.make_tile_group(
                type=pl.TileType(
                    shape=[128, 256],
                    dtype=pl.DT_FP8E4M3FN,
                    target_memory=pl.MemorySpace.Mat,
                    layout=pl.NZ,
                    valid_shape=[-1, -1],
                    compact=1,
                ),
                addrs=[0x30000, 0x38000, 0x40000],
                mutex_ids=[7, 8, 25],
            )
            xr1 = pl.make_tile_group(
                type=pl.TileType(
                    shape=[128, 256],
                    dtype=pl.DT_FP8E4M3FN,
                    target_memory=pl.MemorySpace.Mat,
                    layout=pl.NZ,
                    valid_shape=[-1, -1],
                    compact=1,
                ),
                addrs=[0x30000, 0x38000, 0x40000],
                mutex_ids=[7, 8, 25],
            )
            ww = pl.make_tile_group(
                type=pl.TileType(
                    shape=[A1_N, 256],
                    dtype=pl.DT_FP8E4M3FN,
                    target_memory=pl.MemorySpace.Mat,
                    layout=pl.NZ,
                    valid_shape=[-1, -1],
                    compact=1,
                ),
                addrs=[0x5A000, 0x5E000, 0x62000, 0x66000, 0x6A000],
                mutex_ids=[3, 4, 22, 23, 29],
            )
            wr = pl.make_tile_group(
                type=pl.TileType(
                    shape=[256, A1_N],
                    dtype=pl.DT_FP8E4M3FN,
                    target_memory=pl.MemorySpace.Mat,
                    layout=pl.ZN,
                    valid_shape=[-1, -1],
                    compact=1,
                ),
                addrs=[0x5A000, 0x5E000, 0x62000, 0x66000, 0x6A000],
                mutex_ids=[3, 4, 22, 23, 29],
            )
            la2 = pl.make_tile_group(
                type=pl.TileType(
                    shape=[256, K0],
                    dtype=pl.DT_FP8E4M3FN,
                    target_memory=pl.MemorySpace.Left,
                    layout=pl.NZ,
                    valid_shape=[-1, -1],
                ),
                addrs=[0, 32768],
                mutex_ids=[9, 10],
            )
            sa2 = pl.make_tile_group(
                type=pl.TileType(
                    shape=[256, SK0],
                    dtype=pl.DT_FP8E8M0,
                    target_memory=pl.MemorySpace.ScaleLeft,
                    layout=pl.ZZ,
                    valid_shape=[-1, -1],
                ),
                addrs=[0, 2048],
                mutex_ids=[13, 16],
            )
            lb4 = pl.make_tile_group(
                type=pl.TileType(
                    shape=[K0, A1_N],
                    dtype=pl.DT_FP8E4M3FN,
                    target_memory=pl.MemorySpace.Right,
                    layout=pl.ZN,
                    valid_shape=[-1, -1],
                ),
                addrs=[0, 8192, 16384, 24576],
                mutex_ids=[11, 12, 26, 28],
            )
            sb4 = pl.make_tile_group(
                type=pl.TileType(
                    shape=[SK0, A1_N],
                    dtype=pl.DT_FP8E8M0,
                    target_memory=pl.MemorySpace.ScaleRight,
                    layout=pl.NN,
                    valid_shape=[-1, -1],
                ),
                addrs=[0, 512, 1024, 1536],
                mutex_ids=[17, 18, 20, 21],
            )
            acc2 = pl.make_tile_group(
                type=pl.TileType(
                    shape=[256, A1_N],
                    dtype=pl.DT_FP32,
                    target_memory=pl.MemorySpace.Acc,
                    layout=pl.NZ,
                    fractal=1024,
                ),
                addrs=[0, 65536],
                mutex_ids=[19, 24],
            )
            sx0 = pl.make_tile_group(
                type=pl.TileType(
                    shape=[256, SQ_ALL_A],
                    dtype=pl.DT_FP8E8M0,
                    target_memory=pl.MemorySpace.Mat,
                    layout=pl.ZZ,
                    valid_shape=[-1, -1],
                ),
                addrs=0x48000,
                mutex_ids=[2],
            )
            sx1 = pl.make_tile_group(
                type=pl.TileType(
                    shape=[128, SQ_ALL_A],
                    dtype=pl.DT_FP8E8M0,
                    target_memory=pl.MemorySpace.Mat,
                    layout=pl.ZZ,
                    valid_shape=[-1, -1],
                ),
                addrs=0x52000,
                mutex_ids=[27],
            )
            sw = pl.make_tile_group(
                type=pl.TileType(
                    shape=[SQ_ALL_A, A1_N],
                    dtype=pl.DT_FP8E8M0,
                    target_memory=pl.MemorySpace.Mat,
                    layout=pl.NN,
                    valid_shape=[-1, -1],
                ),
                addrs=0x57000,
                mutex_ids=[5],
            )
            rows1 = t_live - 256
            sal0 = sx0.next()
            pl.set_validshape(sal0, [256, SQ_ALL_A])
            pl.load(sal0, descale_x, [0, 0, 0], order=[0, 1])
            sal1 = sx1.next()
            pl.set_validshape(sal1, [rows1, SQ_ALL_A])
            pl.load(sal1, descale_x, [256, 0, 0], order=[0, 1])
            for work in pl.range(core_id, (R + D) // A1_N, num_cores):
                column = work % ((R + D) // A1_N)
                if column < R // A1_N:
                    _a1_block_two_deep(
                        x,
                        wqa,
                        descale_wqa,
                        ws_qa,
                        sx0,
                        sx1,
                        sw,
                        xw,
                        xr,
                        xw1,
                        xr1,
                        ww,
                        wr,
                        la2,
                        lb4,
                        sa2,
                        sb4,
                        acc2,
                        0,
                        256,
                        256,
                        rows1,
                        column * A1_N,
                        1,
                    )
                else:
                    _a1_block_two_deep(
                        x,
                        wkv,
                        descale_wkv,
                        ws_kv,
                        sx0,
                        sx1,
                        sw,
                        xw,
                        xr,
                        xw1,
                        xr1,
                        ww,
                        wr,
                        la2,
                        lb4,
                        sa2,
                        sb4,
                        acc2,
                        0,
                        256,
                        256,
                        rows1,
                        (column - R // A1_N) * A1_N,
                        1,
                    )
        elif n_tiles * W4_NA1G >= num_cores:
            for ua in pl.range(core_id, n_tiles * W4_NA1G, num_cores):
                tile = ua // W4_NA1G
                grp = ua % W4_NA1G
                tile_row = tile * W4_BASE_M
                rows_full = pl.min(W4_BASE_M, t_live - tile_row)
                # stage X's A-scale (descale_x) for this tile (shared by both blocks)
                sal = sa_l1.next()  # depth-2 rotation, kills the unit-edge WAR
                pl.set_validshape(sal, [rows_full, W4_SQ_ALL_A])
                pl.load(sal, descale_x, [tile_row, 0, 0], order=[0, 1])
                if grp < W4_QA_GROUPS:
                    _w4_original_a1_group(
                        x,
                        wqa,
                        descale_wqa,
                        ws_qa,
                        sa_l1,
                        sb_l1,
                        a_l1,
                        b_nz,
                        b_zn,
                        l0a,
                        l0b,
                        scale_a_l0,
                        scale_b_l0,
                        a1_acc,
                        tile_row,
                        rows_full,
                        (2 * grp) * W4_BN_A,
                        (2 * grp + 1) * W4_BN_A,
                    )
                else:
                    kgrp = grp - W4_QA_GROUPS
                    _w4_original_a1_group(
                        x,
                        wkv,
                        descale_wkv,
                        ws_kv,
                        sa_l1,
                        sb_l1,
                        a_l1,
                        b_nz,
                        b_zn,
                        l0a,
                        l0b,
                        scale_a_l0,
                        scale_b_l0,
                        a1_acc,
                        tile_row,
                        rows_full,
                        (2 * kgrp) * W4_BN_A,
                        (2 * kgrp + 1) * W4_BN_A,
                    )
        else:
            if n_tiles * W4_NA1 * 2 <= num_cores:
                # ---- L1 split-K (decode-only): SK=2 K-halves per col-block ----
                # 28 (blk,ks) units engage 28 cores instead of 14; A1 is per-core
                # MTE2-bound (~85 GB/s/core, below the ~1.5 TB/s aggregate stream
                # floor), so doubling the issuers shortens the A1 wall.  Unit
                # order ua = ks*NA1 + blk keeps adjacent cores on adjacent
                # 128-col bands within each K-half (band locality).  Gate is
                # BYTE-IDENTICAL to the
                # wrapper's ws-band allocation gate and to the A2 merge gate below
                # (fires only at n_tiles==1 on a 32-core grid).
                for ua in pl.range(core_id, n_tiles * W4_NA1 * 2, num_cores):
                    blk = ua % W4_NA1
                    ks = ua // W4_NA1
                    rows_full = pl.min(W4_BASE_M, t_live)
                    sal = sa_l1.next()
                    pl.set_validshape(sal, [rows_full, W4_SQ_ALL_A])
                    pl.load(sal, descale_x, [0, 0, 0], order=[0, 1])
                    kk_lo = ks * (W4_NK_A // 2)
                    if blk < W4_QA_BLOCKS:
                        _w4_original_a1_block_sk(
                            x,
                            wqa,
                            descale_wqa,
                            ws_qa,
                            sa_l1,
                            sb_l1,
                            a_l1,
                            b_nz,
                            b_zn,
                            l0a,
                            l0b,
                            scale_a_l0,
                            scale_b_l0,
                            a1_acc,
                            ks * n_tiles * W4_BASE_M,
                            rows_full,
                            blk * W4_BN_A,
                            kk_lo,
                            kk_lo + W4_NK_A // 2,
                        )
                    else:
                        bn = blk - W4_QA_BLOCKS
                        _w4_original_a1_block_sk(
                            x,
                            wkv,
                            descale_wkv,
                            ws_kv,
                            sa_l1,
                            sb_l1,
                            a_l1,
                            b_nz,
                            b_zn,
                            l0a,
                            l0b,
                            scale_a_l0,
                            scale_b_l0,
                            a1_acc,
                            ks * n_tiles * W4_BASE_M,
                            rows_full,
                            bn * W4_BN_A,
                            kk_lo,
                            kk_lo + W4_NK_A // 2,
                        )
            else:
                for ua in pl.range(core_id, n_tiles * W4_NA1, num_cores):
                    tile = ua // W4_NA1
                    blk = ua % W4_NA1
                    tile_row = tile * W4_BASE_M
                    rows_full = pl.min(W4_BASE_M, t_live - tile_row)
                    sal = sa_l1.next()  # depth-2 rotation, kills the unit-edge WAR
                    pl.set_validshape(sal, [rows_full, W4_SQ_ALL_A])
                    pl.load(sal, descale_x, [tile_row, 0, 0], order=[0, 1])
                    if blk < W4_QA_BLOCKS:
                        _w4_original_a1_block(
                            x,
                            wqa,
                            descale_wqa,
                            ws_qa,
                            sa_l1,
                            sb_l1,
                            a_l1,
                            b_nz,
                            b_zn,
                            l0a,
                            l0b,
                            scale_a_l0,
                            scale_b_l0,
                            a1_acc,
                            tile_row,
                            rows_full,
                            blk * W4_BN_A,
                        )
                    else:
                        bn = blk - W4_QA_BLOCKS
                        _w4_original_a1_block(
                            x,
                            wkv,
                            descale_wkv,
                            ws_kv,
                            sa_l1,
                            sb_l1,
                            a_l1,
                            b_nz,
                            b_zn,
                            l0a,
                            l0b,
                            scale_a_l0,
                            scale_b_l0,
                            a1_acc,
                            tile_row,
                            rows_full,
                            bn * W4_BN_A,
                        )

        # ---------------- barrier1: A1 results visible to Vector ----------------
        pl.system.sync_all(core_type=pl.SyncCoreType.MIX)
        # P2: Cube is idle between the barriers while Vector runs A2 (~4us at
        # T=192).  Prefetch the first distributed-B unit's descale_wqb + Wqb
        # windows kk=0..NK_B-2 into the EXACT slots the unit's first beat rotates
        # onto; that beat consumes them (pre=True) and skips those GM loads.
        # Slot bookkeeping (rotation counters stay deterministic):
        #  * sw_k: next()+load puts the descale in slot (q+1)%2; the bare next()
        #    restores parity so the first beat's next() re-hits the same slot.
        #  * b_nz: exactly depth(4) advances => counter stays congruent (mod 4)
        #    with b_zn (A1 pairs them 1:1) and the first beat's kk=0..3 next()
        #    land on the kk=0..3 prefetched windows in order; kk=NK_B-1 loads as
        #    usual into the slot whose kk=0 window the beat already consumed
        #    (mutex-ordered).  Both advances are 0 mod depth, so the split-T
        #    path's slot sequence is unchanged even though this branch traces.
        # Round H showed the NON-consuming warmup was a no-op; this variant
        # removes the first beat's 4x32KB + 5KB of load latency from B's exposed
        # critical path.  Gate == the distributed B branch below.
        if not split_t:
            if n_tiles != 2 and not WqbW4:  # noqa: F821
                hb0 = core_id % (W4_N * W4_HEAD_BLOCKS)
                col00 = (hb0 // W4_HEAD_BLOCKS) * W4_D + (
                    hb0 % W4_HEAD_BLOCKS
                ) * W4_BN_B
                swk = sw_k.next()
                pl.set_validshape(swk, [W4_SQ_ALL_B, W4_BN_B])
                pl.load(swk, descale_wqb, [col00, 0, 0], order=[1, 0])
                sw_k.next()  # parity restore (no load): first beat re-hits swk
                for kk in pl.range(W4_NK_B - 1):
                    wqn = b_nz.next()
                    pl.set_validshape(wqn, [W4_BN_B, W4_K0])
                    if Profile == 0:  # noqa: F821
                        pl.load(
                            wqn,
                            wqb_fp8,
                            [col00, kk * W4_K0],
                            l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep,
                        )
                    else:
                        pl.load(wqn, wqb_fp8, [col00, kk * W4_K0])
        # ---------------- barrier2: QR prefix visible to Cube ----------------
        if n_tiles <= 2:
            pl.system.wait_cross_core(pipe=pl.PipeType.S, event_id=15)
            # Grid-wide Cube rendezvous: every block has seen its own AIV's
            # QR-prefix event, so all QR stores are complete before B loads.
            # Event 14 is unused by the W4 path; 7..9 belong to the W4 decode
            # FREE ring and must not be touched here.
            pl.system.set_cross_core(
                pipe=pl.PipeType.FIX,
                event_id=14,
                sync_mode=pl.CrossCoreSyncMode.INTER_BLOCK,
            )
            pl.system.wait_cross_core(
                pipe=pl.PipeType.S,
                event_id=14,
                sync_mode=pl.CrossCoreSyncMode.INTER_BLOCK,
            )
        else:
            pl.system.sync_all(core_type=pl.SyncCoreType.MIX)

        # ---------------- Stage B: QB projection -> cv_ub (CV ping-pong) --------
        # Two work distributions sharing the same _qb_beat inner body:
        #  * split-T (n_tiles >= SPLIT_T_TILES): one core owns whole tiles, qr is
        #    staged once per tile and reused across all N*HEAD_BLOCKS beats.
        #  * distributed: (tile,head) units are spread over all cores so decode/mid-T
        #    engage every core; qr is staged per unit.
        if split_t:
            if WqbW4:  # noqa: F821
                for tile in pl.range(core_id, n_tiles, num_cores):
                    tile_row = tile * W4_BASE_M
                    rows_full = pl.min(W4_BASE_M, t_live - tile_row)
                    beat0 = (tile // num_cores) * W4_BEATS_PER_TILE
                    pl.set_validshape(qr_l1.current(), [rows_full, W4_R])
                    pl.load(qr_l1.current(), qr, [tile_row, 0])
                    sqk = sq_k.next()
                    pl.set_validshape(sqk, [rows_full, W4_SQ_ALL_B])
                    pl.load(sqk, descale_qr, [tile_row, 0, 0], order=[0, 1])
                    for head in pl.range(W4_N):
                        for block in pl.range(W4_HEAD_BLOCKS):
                            _w4_original_qb_beat_w4(
                                qr_l1,
                                sq_k,
                                sw_k,
                                l0a,
                                l0b,
                                scale_a_l0,
                                scale_b_l0,
                                q_acc,
                                cv_ub,
                                descale_wqb,
                                w4_ring1_zn,
                                head * W4_D + block * W4_BN_B,
                                beat0 + head * W4_HEAD_BLOCKS + block,
                                rows_full,
                                (beat0 + head * W4_HEAD_BLOCKS + block) * W4_NK_B,
                            )
            else:
                for tile in pl.range(core_id, n_tiles, num_cores):
                    tile_row = tile * W4_BASE_M
                    rows_full = pl.min(W4_BASE_M, t_live - tile_row)
                    beat0 = (tile // num_cores) * W4_BEATS_PER_TILE
                    pl.set_validshape(qr_l1.current(), [rows_full, W4_R])
                    pl.load(qr_l1.current(), qr, [tile_row, 0])
                    sqk = sq_k.next()  # depth-2 rotation, kills the tile-edge WAR
                    pl.set_validshape(sqk, [rows_full, W4_SQ_ALL_B])
                    pl.load(sqk, descale_qr, [tile_row, 0, 0], order=[0, 1])
                    for head in pl.range(W4_N):
                        for block in pl.range(W4_HEAD_BLOCKS):
                            _w4_original_qb_beat(
                                qr_l1,
                                sq_k,
                                b_nz,
                                b_zn,
                                sw_k,
                                l0a,
                                l0b,
                                scale_a_l0,
                                scale_b_l0,
                                q_acc,
                                cv_ub,
                                descale_wqb,
                                wqb_fp8,
                                head * W4_D + block * W4_BN_B,
                                beat0 + head * W4_HEAD_BLOCKS + block,
                                False,
                                rows_full,
                            )
        elif WqbW4:  # noqa: F821
            # ---- W4A8 wqb: the Vector section decodes the packed MXFP4 grid
            # into the L1 ring one beat ahead; the Cube only consumes slots.
            if n_tiles != 2:
                for wu in pl.range(core_id, n_tiles * W4_N * W4_HEAD_BLOCKS, num_cores):
                    klocal = (wu - core_id) // num_cores
                    tile = wu // (W4_N * W4_HEAD_BLOCKS)
                    hb = wu % (W4_N * W4_HEAD_BLOCKS)
                    tile_row = tile * W4_BASE_M
                    rows_full = pl.min(W4_BASE_M, t_live - tile_row)
                    prev_tile = (wu - num_cores) // (W4_N * W4_HEAD_BLOCKS)
                    if klocal == 0 or tile != prev_tile:
                        pl.set_validshape(qr_l1.current(), [rows_full, W4_R])
                        pl.load(qr_l1.current(), qr, [tile_row, 0])
                        sqk = sq_k.next()
                        pl.set_validshape(sqk, [rows_full, W4_SQ_ALL_B])
                        pl.load(sqk, descale_qr, [tile_row, 0, 0], order=[0, 1])
                    _w4_original_qb_beat_w4(
                        qr_l1,
                        sq_k,
                        sw_k,
                        l0a,
                        l0b,
                        scale_a_l0,
                        scale_b_l0,
                        q_acc,
                        cv_ub,
                        descale_wqb,
                        w4_ring1_zn,
                        (hb // W4_HEAD_BLOCKS) * W4_D + (hb % W4_HEAD_BLOCKS) * W4_BN_B,
                        klocal,
                        rows_full,
                        klocal * W4_NK_B,
                    )
            else:
                n_pairs = (n_tiles + 1) // 2
                max_units = (W4_N * W4_HEAD_BLOCKS + num_cores - 1) // num_cores
                for pair in pl.range(0, n_pairs):
                    tile0 = pair * 2
                    tile_row0 = tile0 * W4_BASE_M
                    rows0 = pl.min(W4_BASE_M, t_live - tile_row0)
                    tile1 = tile0 + 1
                    tile_row1 = tile1 * W4_BASE_M
                    rows1 = pl.min(W4_BASE_M, t_live - tile_row1)
                    pl.set_validshape(qr_pair[0], [rows0, W4_R])
                    pl.load(qr_pair[0], qr, [tile_row0, 0])
                    pl.set_validshape(sqk0.current(), [rows0, W4_SQ_ALL_B])
                    pl.load(sqk0.current(), descale_qr, [tile_row0, 0, 0], order=[0, 1])
                    if tile1 < n_tiles:
                        pl.set_validshape(qr_pair[1], [rows1, W4_R])
                        pl.load(qr_pair[1], qr, [tile_row1, 0])
                        pl.set_validshape(sqk1.current(), [rows1, W4_SQ_ALL_B])
                        pl.load(
                            sqk1.current(), descale_qr, [tile_row1, 0, 0], order=[0, 1]
                        )
                    for hb in pl.range(core_id, W4_N * W4_HEAD_BLOCKS, num_cores):
                        head = hb // W4_HEAD_BLOCKS
                        blk = hb % W4_HEAD_BLOCKS
                        col0 = head * W4_D + blk * W4_BN_B
                        hb_local = (hb - core_id) // num_cores
                        beat = 2 * (pair * max_units + hb_local)
                        pl.set_validshape(swblk.current(), [W4_SQ_ALL_B, W4_BN_B])
                        pl.load(
                            swblk.current(), descale_wqb, [col0, 0, 0], order=[1, 0]
                        )
                        if tile1 < n_tiles:
                            _w4_pair_beat_k128(
                                qr_pair[0],
                                qr_pair[1],
                                sqk0.current(),
                                sqk1.current(),
                                w4_ring2_zn,
                                swblk,
                                pair_la4,
                                pair_lb4,
                                pair_sa4,
                                pair_sb4,
                                q_acc,
                                cv_ub,
                                beat,
                                rows0,
                                rows1,
                                hb_local * W4_NK_B,
                            )
                        else:
                            _w4_original_qb_beat_resident5(
                                qr_pair[0],
                                sqk0.current(),
                                wb5_zn,
                                swblk,
                                l0a,
                                l0b,
                                scale_a_l0,
                                scale_b_l0,
                                q_acc,
                                cv_ub,
                                beat,
                                rows0,
                            )
        else:
            if n_tiles == 1:
                # Distribute at (tile,head,BLOCK) unit granularity: 32 cores stream
                # Wqb with adjacent cores on adjacent 128-row bands, maximizing NZ
                # k-frac page density so the 41.9 MB stream runs at the full aggregate
                # L2->L1 rate (a (tile,head)-major order would space cores 512 rows
                # apart and cost ~25% of the stream rate).  Per-beat loads/matmul are
                # byte-identical under either order; beats per core = n_tiles*256/32.
                # qr/descale_qr reloads are hoisted to tile changes (tile = wu // 256;
                # at T<=128 one load per core).
                for wu in pl.range(core_id, n_tiles * W4_N * W4_HEAD_BLOCKS, num_cores):
                    klocal = (wu - core_id) // num_cores
                    tile = wu // (W4_N * W4_HEAD_BLOCKS)
                    hb = wu % (W4_N * W4_HEAD_BLOCKS)
                    head = hb // W4_HEAD_BLOCKS
                    blk = hb % W4_HEAD_BLOCKS
                    tile_row = tile * W4_BASE_M
                    rows_full = pl.min(W4_BASE_M, t_live - tile_row)
                    prev_tile = (wu - num_cores) // (W4_N * W4_HEAD_BLOCKS)
                    if klocal == 0 or tile != prev_tile:
                        pl.set_validshape(qr_l1.current(), [rows_full, W4_R])
                        pl.load(qr_l1.current(), qr, [tile_row, 0])
                        sqk = sq_k.next()  # depth-2 rotation (only advances on reload;
                        pl.set_validshape(
                            sqk, [rows_full, W4_SQ_ALL_B]
                        )  # reads via .current()
                        pl.load(
                            sqk, descale_qr, [tile_row, 0, 0], order=[0, 1]
                        )  # see this slot)
                    _w4_original_qb_beat(
                        qr_l1,
                        sq_k,
                        b_nz,
                        b_zn,
                        sw_k,
                        l0a,
                        l0b,
                        scale_a_l0,
                        scale_b_l0,
                        q_acc,
                        cv_ub,
                        descale_wqb,
                        wqb_fp8,
                        head * W4_D + blk * W4_BN_B,
                        klocal,
                        klocal == 0,
                        rows_full,
                    )
            elif n_tiles == 2:
                n_pairs = (n_tiles + 1) // 2
                max_units = (W4_N * W4_HEAD_BLOCKS + num_cores - 1) // num_cores
                for pair in pl.range(0, n_pairs):
                    tile0 = pair * 2
                    tile_row0 = tile0 * W4_BASE_M
                    rows0 = pl.min(W4_BASE_M, t_live - tile_row0)
                    tile1 = tile0 + 1
                    tile_row1 = tile1 * W4_BASE_M
                    rows1 = pl.min(W4_BASE_M, t_live - tile_row1)
                    pl.set_validshape(qr_pair[0], [rows0, W4_R])
                    pl.load(qr_pair[0], qr, [tile_row0, 0])
                    pl.set_validshape(sqk0.current(), [rows0, W4_SQ_ALL_B])
                    pl.load(sqk0.current(), descale_qr, [tile_row0, 0, 0], order=[0, 1])
                    if tile1 < n_tiles:
                        pl.set_validshape(qr_pair[1], [rows1, W4_R])
                        pl.load(qr_pair[1], qr, [tile_row1, 0])
                        pl.set_validshape(sqk1.current(), [rows1, W4_SQ_ALL_B])
                        pl.load(
                            sqk1.current(), descale_qr, [tile_row1, 0, 0], order=[0, 1]
                        )
                    for hb in pl.range(core_id, W4_N * W4_HEAD_BLOCKS, num_cores):
                        head = hb // W4_HEAD_BLOCKS
                        blk = hb % W4_HEAD_BLOCKS
                        col0 = head * W4_D + blk * W4_BN_B
                        hb_local = (hb - core_id) // num_cores
                        beat = 2 * (pair * max_units + hb_local)
                        for kk in pl.range(W4_NK_B):
                            wq = wb5.next()
                            pl.set_validshape(wq, [W4_BN_B, W4_K0])
                            if Profile == 0:  # noqa: F821
                                pl.load(
                                    wq,
                                    wqb_fp8,
                                    [col0, kk * W4_K0],
                                    l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep,
                                )
                            else:
                                pl.load(wq, wqb_fp8, [col0, kk * W4_K0])
                        pl.set_validshape(swblk.current(), [W4_SQ_ALL_B, W4_BN_B])
                        pl.load(
                            swblk.current(), descale_wqb, [col0, 0, 0], order=[1, 0]
                        )
                        if tile1 < n_tiles:
                            _w4_original_qb_beat_pair5(
                                qr_pair[0],
                                qr_pair[1],
                                sqk0.current(),
                                sqk1.current(),
                                wb5_zn,
                                swblk,
                                l0a,
                                l0b,
                                scale_a_l0,
                                scale_b_l0,
                                q_acc,
                                cv_ub,
                                beat,
                                rows0,
                                rows1,
                            )
                        else:
                            _w4_original_qb_beat_resident5(
                                qr_pair[0],
                                sqk0.current(),
                                wb5_zn,
                                swblk,
                                l0a,
                                l0b,
                                scale_a_l0,
                                scale_b_l0,
                                q_acc,
                                cv_ub,
                                beat,
                                rows0,
                            )

            else:
                # Distribute at (tile,head,BLOCK) unit granularity: 32 cores stream
                # Wqb with adjacent cores on adjacent 128-row bands, maximizing NZ
                # k-frac page density so the 41.9 MB stream runs at the full aggregate
                # L2->L1 rate (a (tile,head)-major order would space cores 512 rows
                # apart and cost ~25% of the stream rate).  Per-beat loads/matmul are
                # byte-identical under either order; beats per core = n_tiles*256/32.
                # qr/descale_qr reloads are hoisted to tile changes (tile = wu // 256;
                # at T<=128 one load per core).
                for wu in pl.range(core_id, n_tiles * W4_N * W4_HEAD_BLOCKS, num_cores):
                    klocal = (wu - core_id) // num_cores
                    tile = wu // (W4_N * W4_HEAD_BLOCKS)
                    hb = wu % (W4_N * W4_HEAD_BLOCKS)
                    head = hb // W4_HEAD_BLOCKS
                    blk = hb % W4_HEAD_BLOCKS
                    tile_row = tile * W4_BASE_M
                    rows_full = pl.min(W4_BASE_M, t_live - tile_row)
                    prev_tile = (wu - num_cores) // (W4_N * W4_HEAD_BLOCKS)
                    if klocal == 0 or tile != prev_tile:
                        pl.set_validshape(qr_l1.current(), [rows_full, W4_R])
                        pl.load(qr_l1.current(), qr, [tile_row, 0])
                        sqk = sq_k.next()  # depth-2 rotation (only advances on reload;
                        pl.set_validshape(
                            sqk, [rows_full, W4_SQ_ALL_B]
                        )  # reads via .current()
                        pl.load(
                            sqk, descale_qr, [tile_row, 0, 0], order=[0, 1]
                        )  # see this slot)
                    _w4_original_qb_beat(
                        qr_l1,
                        sq_k,
                        b_nz,
                        b_zn,
                        sw_k,
                        l0a,
                        l0b,
                        scale_a_l0,
                        scale_b_l0,
                        q_acc,
                        cv_ub,
                        descale_wqb,
                        wqb_fp8,
                        head * W4_D + blk * W4_BN_B,
                        klocal,
                        klocal == 0,
                        rows_full,
                    )
    # =================== VECTOR SECTION ===================
    with pl.section_vector():
        sub = pl.get_subblock_idx()
        # ---- A2 UB tiles ----
        qa_row = pl.make_tile_group(
            type=pl.TileType(
                shape=[1, W4_QR_PAD], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
            ),
            addrs=W4_UB_QA_ROW,
            mutex_ids=[0],
        )
        gamma_qr = pl.make_tile_group(
            type=pl.TileType(
                shape=[1, W4_QR_PAD], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
            ),
            addrs=W4_UB_GAMMA_QR,
            mutex_ids=[1],
        )
        qr_payload = pl.make_tile_group(
            type=pl.TileType(
                shape=[1, W4_R], dtype=pl.DT_UINT8, target_memory=pl.MemorySpace.Vec
            ),
            addrs=W4_UB_QR_PAYLOAD,
            mutex_ids=[2],
        )
        qr_norm_tile = pl.make_tile_group(
            type=pl.TileType(
                shape=[1, W4_R], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Vec
            ),
            addrs=W4_UB_QR_NORM,
            mutex_ids=[18],
        )
        exp_tile = pl.make_tile_group(
            type=pl.TileType(
                shape=[1, W4_VL], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec
            ),
            addrs=W4_UB_EXP,
            mutex_ids=[3],
        )
        scale_u8 = pl.make_tile_group(
            type=pl.TileType(
                shape=[1, W4_VL], dtype=pl.DT_UINT8, target_memory=pl.MemorySpace.Vec
            ),
            addrs=W4_UB_SCALE_U8,
            mutex_ids=[4],
        )
        kv_row = pl.make_tile_group(
            type=pl.TileType(
                shape=[1, W4_D], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
            ),
            addrs=W4_UB_KV_ROW,
            mutex_ids=[5],
        )
        kv_bf16 = pl.make_tile_group(
            type=pl.TileType(
                shape=[1, W4_D], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Vec
            ),
            addrs=W4_UB_KV_ROW,
            mutex_ids=[5],
        )
        gamma_kv = pl.make_tile_group(
            type=pl.TileType(
                shape=[1, W4_D], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
            ),
            addrs=W4_UB_GAMMA_KV,
            mutex_ids=[6],
        )
        kvb = pl.make_tile_group(
            type=pl.TileType(
                shape=[1, W4_KV_RECORD_BYTES],
                dtype=pl.DT_UINT8,
                target_memory=pl.MemorySpace.Vec,
            ),
            addrs=W4_UB_KVB,
            mutex_ids=[7],
        )
        kvb_scale = pl.make_tile_group(
            type=pl.TileType(
                shape=[1, W4_KV_QUANT_GROUPS],
                dtype=pl.DT_BF16,
                target_memory=pl.MemorySpace.Vec,
            ),
            addrs=W4_UB_KVB + W4_D,
            mutex_ids=[7],
        )
        cos_row = pl.make_tile_group(
            type=pl.TileType(
                shape=[1, W4_DR], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
            ),
            addrs=W4_UB_COS_ROW,
            mutex_ids=[8],
        )
        sin_row = pl.make_tile_group(
            type=pl.TileType(
                shape=[1, W4_DR], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
            ),
            addrs=W4_UB_SIN_ROW,
            mutex_ids=[9],
        )
        # ---- B-epi UB tiles ----
        q_bf16 = pl.make_tile_group(
            type=pl.TileType(
                shape=[W4_ROWS_VEC, W4_BN_B],
                dtype=pl.DT_BF16,
                target_memory=pl.MemorySpace.Vec,
            ),
            addrs=[W4_UB_Q_BF16_0, W4_UB_Q_BF16_1],
            mutex_ids=[10, 11],
        )
        cos_ub = pl.make_tile_group(
            type=pl.TileType(
                shape=[W4_ROWS_VEC, W4_DR],
                dtype=pl.DT_FP32,
                target_memory=pl.MemorySpace.Vec,
            ),
            addrs=W4_UB_COS_UB,
            mutex_ids=[12],
        )
        sin_ub = pl.make_tile_group(
            type=pl.TileType(
                shape=[W4_ROWS_VEC, W4_DR],
                dtype=pl.DT_FP32,
                target_memory=pl.MemorySpace.Vec,
            ),
            addrs=W4_UB_SIN_UB,
            mutex_ids=[13],
        )
        cos_ub2 = pl.make_tile_group(
            type=pl.TileType(
                shape=[W4_ROWS_VEC, W4_DR],
                dtype=pl.DT_FP32,
                target_memory=pl.MemorySpace.Vec,
            ),
            addrs=W4_UB_COS_UB2,
            mutex_ids=[14],
        )
        sin_ub2 = pl.make_tile_group(
            type=pl.TileType(
                shape=[W4_ROWS_VEC, W4_DR],
                dtype=pl.DT_FP32,
                target_memory=pl.MemorySpace.Vec,
            ),
            addrs=W4_UB_SIN_UB2,
            mutex_ids=[15],
        )
        # ---- L1 split-K merge tiles (decode-only gate) ----
        qa_row2 = pl.make_tile_group(
            type=pl.TileType(
                shape=[1, W4_QR_PAD], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
            ),
            addrs=W4_UB_QA_ROW2,
            mutex_ids=[16],
        )
        kv_row2 = pl.make_tile_group(
            type=pl.TileType(
                shape=[1, W4_D], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
            ),
            addrs=W4_UB_KV_ROW2,
            mutex_ids=[17],
        )
        kv_bf16_2 = pl.make_tile_group(
            type=pl.TileType(
                shape=[1, W4_D], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Vec
            ),
            addrs=W4_UB_KV_ROW2,
            mutex_ids=[17],
        )
        # ---- P1: preloaded A2 cos/sin rows (decode task-split domain only) ----
        cos_pre = pl.make_tile_group(
            type=pl.TileType(
                shape=[1, W4_DR], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
            ),
            addrs=[W4_UB_COS_PRE + k * W4_UB_PRE_STRIDE for k in range(W4_KV_PRE)],
            mutex_ids=list(W4_COS_PRE_MUTEX),
        )
        sin_pre = pl.make_tile_group(
            type=pl.TileType(
                shape=[1, W4_DR], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
            ),
            addrs=[W4_UB_SIN_PRE + k * W4_UB_PRE_STRIDE for k in range(W4_KV_PRE)],
            mutex_ids=list(W4_SIN_PRE_MUTEX),
        )
        # ---- WQB W4A8 decode scratch (depth-2 per AIV) + producer ring views ----
        # Distinct mutex ids per group and slot let the MTE2 loads of the
        # next three slices overlap the VF expand of slice i and the inserts
        # before it.  Ids 0..7 belong to A2-only groups (dead in B), so the
        # packed groups reuse all eight; cv takes 8/9.  pk slots are indexed
        # sub*WQB_W4_PK_DEPTH + depth (one declaration serves both AIVs,
        # depth-4 per AIV).
        w4_pk = pl.make_tile_group(
            type=pl.TileType(
                shape=[W4_WQB_W4_PK_TILE_ROWS, W4_WQB_W4_PK_TILE_COLS],
                dtype=pl.DT_UINT8,
                target_memory=pl.MemorySpace.Vec,
            ),
            addrs=[
                W4_UB_W4_PKA0,
                W4_UB_W4_PKA1,
                W4_UB_W4_PKA4,
                W4_UB_W4_PKA6,
                W4_UB_W4_PKA2,
                W4_UB_W4_PKA3,
                W4_UB_W4_PKA5,
                W4_UB_W4_PKA7,
            ],
            mutex_ids=[0, 1, 2, 3, 4, 5, 6, 7],
        )
        # NZ-alias view of the pk slots: chunk 1's decoded output lands in the
        # pk slot itself, and pl.insert reads it through this NZ-declared group
        # (same addresses, same mutex ids, so the aliasing accesses serialize).
        w4_pkz = pl.make_tile_group(
            type=pl.TileType(
                shape=[W4_WQB_W4_CHUNK_N, W4_WQB_W4_CHUNK_K],
                dtype=pl.DT_FP8E4M3FN,
                target_memory=pl.MemorySpace.Vec,
                layout=pl.NZ,
            ),
            addrs=[
                W4_UB_W4_PKA0,
                W4_UB_W4_PKA1,
                W4_UB_W4_PKA4,
                W4_UB_W4_PKA6,
                W4_UB_W4_PKA2,
                W4_UB_W4_PKA3,
                W4_UB_W4_PKA5,
                W4_UB_W4_PKA7,
            ],
            mutex_ids=[0, 1, 2, 3, 4, 5, 6, 7],
        )
        w4_cv = pl.make_tile_group(
            type=pl.TileType(
                shape=[W4_WQB_W4_CHUNK_N, W4_WQB_W4_CHUNK_K],
                dtype=pl.DT_FP8E4M3FN,
                target_memory=pl.MemorySpace.Vec,
                layout=pl.NZ,
            ),
            addrs=[W4_UB_W4_CV0, W4_UB_W4_CV2],
            mutex_ids=[8, 9],
        )
        # Producer views of the decoded rings (the Cube owns the ZN views).
        w4_prod1 = pl.make_tile_group(
            type=pl.TileType(
                shape=[W4_BN_B, W4_K0],
                dtype=pl.DT_FP8E4M3FN,
                target_memory=pl.MemorySpace.Mat,
                layout=pl.NZ,
                valid_shape=[-1, -1],
                compact=1,
            ),
            addrs=[W4_L1_W4A8_RING1 + s * W4_L0_SLOT for s in range(W4_WQB_W4_SLOTS)],
            mutex_ids=[16, 17, 18],
        )
        w4_prod2 = pl.make_tile_group(
            type=pl.TileType(
                shape=[W4_BN_B, W4_K0],
                dtype=pl.DT_FP8E4M3FN,
                target_memory=pl.MemorySpace.Mat,
                layout=pl.NZ,
                valid_shape=[-1, -1],
                compact=1,
            ),
            addrs=[W4_L1_W4A8_RING2 + s * W4_L0_SLOT for s in range(W4_WQB_W4_SLOTS)],
            mutex_ids=[19, 20, 21],
        )

        # rK (L2): gamma_qr/gamma_kv are kernel INPUTS (no A1 dependency) — load
        # them BEFORE barrier1 so the GM reads overlap the barrier wait instead of
        # sitting on A2's critical path.
        pl.set_validshape(gamma_qr.current(), [1, W4_R])
        pl.load(gamma_qr.current(), gamma_qr_gm, [0, 0])
        pl.set_validshape(gamma_kv.current(), [1, W4_D])
        pl.load(gamma_kv.current(), gamma_kv_gm, [0, 0])

        worker = core_id * pl.get_subblock_num() + sub
        n_aiv = num_cores * pl.get_subblock_num()
        # P1: first KV task id of this AIV's stripe (tasks ascend; QR == task <
        # t_live, so every stripe is [QR..., KV...] and kv0 is the first KV hit).
        kv0 = worker + ((t_live - worker + n_aiv - 1) // n_aiv) * n_aiv

        # P1: preload the cos/sin rows of the first KV_PRE KV tasks while Cube
        # still runs A1 (Vector idle window before barrier1).  Gate == the A2
        # task-split arm below (SK gate OFF and n_tiles<=2), so SK/prefill are
        # untouched.  Slot k holds row kv0 + k*n_aiv - t_live; the consumer's
        # `task < 2*t_live` guard matches the `prow < t_live` load guard, so an
        # unloaded slot is never read.
        if n_tiles * W4_NA1 * 2 > num_cores and n_tiles <= 2:
            for k in pl.range(W4_KV_PRE):
                prow = kv0 + k * n_aiv - t_live
                if prow < t_live:
                    pl.set_validshape(cos_pre[k], [1, W4_DR])
                    pl.load(cos_pre[k], rope_cos, [prow, 0])
                    pl.set_validshape(sin_pre[k], [1, W4_DR])
                    pl.load(sin_pre[k], rope_sin, [prow, 0])

        # ---------------- barrier1 ----------------
        pl.system.sync_all(core_type=pl.SyncCoreType.MIX)

        # ---------------- Stage A2: RMSNorm / quant / scatter ----------------
        if n_tiles * W4_NA1 * 2 <= num_cores:
            # ---- L1 split-K merge (SK=2): band1 lives at row n_tiles*BASE_M+row ----
            # One FP32 add per element: for exactly 2 partials this is byte-identical
            # to a Kahan merge (compensation starts at 0 => corrected == part,
            # total == fl(b0+b1)); KV uses plain summation.  Gate is byte-identical
            # to the A1 SK branch and the wrapper's ws allocation; qr/descale_qr/kv
            # outputs are byte-identical to the unsplit path on every decode case.
            for task in pl.range(worker, t_live, n_aiv):
                # ---- QR (merged) ----
                pl.set_validshape(qa_row.current(), [1, W4_R])
                pl.load(qa_row.current(), ws_qa, [task, 0])
                pl.set_validshape(qa_row2.current(), [1, W4_R])
                pl.load(qa_row2.current(), ws_qa, [n_tiles * W4_BASE_M + task, 0])
                pl.add(qa_row2.current(), qa_row.current(), qa_row2.current())
                pl.set_validshape(qr_payload.current(), [1, W4_R])
                _w4_original_qr_row_vf(
                    qa_row2.current(),
                    gamma_qr.current(),
                    qr_payload.current(),
                    qr_norm_tile.current(),
                    QrNorm,
                    exp_tile.current(),
                    scale_u8.current(),
                    tiling.norm_eps,
                )
                pl.set_validshape(qr_payload.current(), [1, W4_R])
                pl.store(qr_u8, qr_payload.current(), [task, 0])
                if QrNorm == 1:
                    pl.set_validshape(qr_norm_tile.current(), [1, W4_R])
                    pl.store(qr_norm_gm, qr_norm_tile.current(), [task, 0])
                pl.set_validshape(scale_u8.current(), [1, W4_QR_GROUPS])
                pl.store(dqr_u8, scale_u8.current(), [task, 0])
            # QR prefix release: KV compression below overlaps Cube B.
            pl.system.bar_all()
            pl.system.set_cross_core(pipe=pl.PipeType.MTE3, event_id=15)
            for task in pl.range(kv0, 2 * t_live, n_aiv):
                # ---- KV (merged) ----
                row = task - t_live
                pl.set_validshape(kv_row.current(), [1, W4_D])
                pl.load(kv_row.current(), ws_kv, [row, 0])
                pl.set_validshape(kv_row2.current(), [1, W4_D])
                pl.load(kv_row2.current(), ws_kv, [n_tiles * W4_BASE_M + row, 0])
                pl.add(kv_row2.current(), kv_row.current(), kv_row2.current())
                pl.set_validshape(cos_row.current(), [1, W4_DR])
                pl.load(cos_row.current(), rope_cos, [row, 0])
                pl.set_validshape(sin_row.current(), [1, W4_DR])
                pl.load(sin_row.current(), rope_sin, [row, 0])
                _w4_original_kv_row_vf(
                    kv_row2.current(),
                    gamma_kv.current(),
                    cos_row.current(),
                    sin_row.current(),
                    kv_bf16_2.current(),
                    tiling.norm_eps,
                )
                _w4_original_kv_compress_row_vf(
                    kv_bf16_2.current(), kvb.current(), kvb_scale.current()
                )
                slot = pl.getval(cache_index, row)
                if slot >= 0 and slot < cache_rows:
                    pl.set_validshape(kvb.current(), [1, W4_KV_RECORD_BYTES])
                    page = slot // block_size
                    row_offset = (slot % block_size) * row_stride
                    pl.store(kv_cache_pages, kvb.current(), [page, row_offset])
        elif n_tiles <= 2:
            # rK (decode): split the striped row loop into independent QR / KV
            # tasks (task < t_live -> QR of row `task`; else KV of row
            # `task - t_live`).  Per-row math byte-identical (same VFs, same
            # single-writer stores); only the worker->work mapping changes.  At
            # T<=32 the old loop left half the AIVs idle and serialized QR+KV on
            # one AIV per row; the split runs them on distinct AIVs (exposed A2
            # wall ~halved; measured -0.5..-1.1us at T=32/72).
            # P1: task ids ascend and the QR/KV threshold is fixed, so each
            # stripe is [QR tasks..., KV tasks...] — splitting the one striped
            # loop into a QR loop then KV loops preserves the per-AIV task set
            # AND order exactly.  The first KV_PRE KV tasks consume the cos/sin
            # rows preloaded before barrier1 (slot k <-> task kv0+k*n_aiv); the
            # tail loop streams any remainder from GM (<=4 KV tasks/AIV in this
            # domain, so it is a zero-trip safety net at T<=256).
            for task in pl.range(worker, t_live, n_aiv):
                # ---- QR ----
                pl.set_validshape(qa_row.current(), [1, W4_R])
                pl.load(qa_row.current(), ws_qa, [task, 0])
                pl.set_validshape(qr_payload.current(), [1, W4_R])
                _w4_original_qr_row_vf(
                    qa_row.current(),
                    gamma_qr.current(),
                    qr_payload.current(),
                    qr_norm_tile.current(),
                    QrNorm,
                    exp_tile.current(),
                    scale_u8.current(),
                    tiling.norm_eps,
                )
                pl.set_validshape(qr_payload.current(), [1, W4_R])
                pl.store(qr_u8, qr_payload.current(), [task, 0])
                if QrNorm == 1:
                    pl.set_validshape(qr_norm_tile.current(), [1, W4_R])
                    pl.store(qr_norm_gm, qr_norm_tile.current(), [task, 0])
                pl.set_validshape(scale_u8.current(), [1, W4_QR_GROUPS])
                pl.store(dqr_u8, scale_u8.current(), [task, 0])
            # QR prefix release: KV compression below overlaps Cube B.
            pl.system.bar_all()
            pl.system.set_cross_core(pipe=pl.PipeType.MTE3, event_id=15)
            for k in pl.range(W4_KV_PRE):
                task = kv0 + k * n_aiv
                if task < 2 * t_live:
                    # ---- KV (preloaded cos/sin) ----
                    row = task - t_live
                    pl.set_validshape(kv_row.current(), [1, W4_D])
                    pl.load(kv_row.current(), ws_kv, [row, 0])
                    _w4_original_kv_row_vf(
                        kv_row.current(),
                        gamma_kv.current(),
                        cos_pre[k],
                        sin_pre[k],
                        kv_bf16.current(),
                        tiling.norm_eps,
                    )
                    _w4_original_kv_compress_row_vf(
                        kv_bf16.current(), kvb.current(), kvb_scale.current()
                    )
                    slot = pl.getval(cache_index, row)
                    if slot >= 0 and slot < cache_rows:
                        pl.set_validshape(kvb.current(), [1, W4_KV_RECORD_BYTES])
                        page = slot // block_size
                        row_offset = (slot % block_size) * row_stride
                        pl.store(kv_cache_pages, kvb.current(), [page, row_offset])
            for task in pl.range(kv0 + W4_KV_PRE * n_aiv, 2 * t_live, n_aiv):
                # ---- KV (streamed cos/sin) ----
                row = task - t_live
                pl.set_validshape(kv_row.current(), [1, W4_D])
                pl.load(kv_row.current(), ws_kv, [row, 0])
                pl.set_validshape(cos_row.current(), [1, W4_DR])
                pl.load(cos_row.current(), rope_cos, [row, 0])
                pl.set_validshape(sin_row.current(), [1, W4_DR])
                pl.load(sin_row.current(), rope_sin, [row, 0])
                _w4_original_kv_row_vf(
                    kv_row.current(),
                    gamma_kv.current(),
                    cos_row.current(),
                    sin_row.current(),
                    kv_bf16.current(),
                    tiling.norm_eps,
                )
                _w4_original_kv_compress_row_vf(
                    kv_bf16.current(), kvb.current(), kvb_scale.current()
                )
                slot = pl.getval(cache_index, row)
                if slot >= 0 and slot < cache_rows:
                    pl.set_validshape(kvb.current(), [1, W4_KV_RECORD_BYTES])
                    page = slot // block_size
                    row_offset = (slot % block_size) * row_stride
                    pl.store(kv_cache_pages, kvb.current(), [page, row_offset])
        else:
            # rK-gate: prefill (n_tiles>=3) keeps the ORIGINAL row-serial loop —
            # the task split measurably cost +3% at T=1024/4096 (ungated rK),
            # so big-T keeps the byte-identical old path.
            for row in pl.range(worker, t_live, n_aiv):
                # ---- QR ----
                pl.set_validshape(qa_row.current(), [1, W4_R])
                pl.load(qa_row.current(), ws_qa, [row, 0])
                pl.set_validshape(qr_payload.current(), [1, W4_R])
                _w4_original_qr_row_vf(
                    qa_row.current(),
                    gamma_qr.current(),
                    qr_payload.current(),
                    qr_norm_tile.current(),
                    QrNorm,
                    exp_tile.current(),
                    scale_u8.current(),
                    tiling.norm_eps,
                )
                pl.set_validshape(qr_payload.current(), [1, W4_R])
                pl.store(qr_u8, qr_payload.current(), [row, 0])
                if QrNorm == 1:
                    pl.set_validshape(qr_norm_tile.current(), [1, W4_R])
                    pl.store(qr_norm_gm, qr_norm_tile.current(), [row, 0])
                pl.set_validshape(scale_u8.current(), [1, W4_QR_GROUPS])
                pl.store(dqr_u8, scale_u8.current(), [row, 0])
                # ---- KV ----
                pl.set_validshape(kv_row.current(), [1, W4_D])
                pl.load(kv_row.current(), ws_kv, [row, 0])
                pl.set_validshape(cos_row.current(), [1, W4_DR])
                pl.load(cos_row.current(), rope_cos, [row, 0])
                pl.set_validshape(sin_row.current(), [1, W4_DR])
                pl.load(sin_row.current(), rope_sin, [row, 0])
                _w4_original_kv_row_vf(
                    kv_row.current(),
                    gamma_kv.current(),
                    cos_row.current(),
                    sin_row.current(),
                    kv_bf16.current(),
                    tiling.norm_eps,
                )
                _w4_original_kv_compress_row_vf(
                    kv_bf16.current(), kvb.current(), kvb_scale.current()
                )
                slot = pl.getval(cache_index, row)
                if slot >= 0 and slot < cache_rows:
                    pl.set_validshape(kvb.current(), [1, W4_KV_RECORD_BYTES])
                    page = slot // block_size
                    row_offset = (slot % block_size) * row_stride
                    pl.store(kv_cache_pages, kvb.current(), [page, row_offset])

        # ---------------- barrier2 (big T only) ----------------
        if n_tiles > 2:
            pl.system.sync_all(core_type=pl.SyncCoreType.MIX)
        else:
            # Small T released B early; still serialize this AIV's KV loop
            # against the B-epi buffers (they alias the A2 dead zone).
            pl.system.bar_all()

        # ---------------- Stage B-epi: RoPE / BF16 -> q ----------------
        # Mirrors the Cube B distribution exactly so per-core beats line up.
        if split_t:
            if WqbW4:  # noqa: F821
                # Pre-decode beat 0 of this core's first tile, then one beat ahead.
                _w4_original_qb_w4_produce_hb(
                    wqb_w4, w4_pk, w4_pkz, w4_cv, w4_prod1, 0, 0, sub
                )
            for tile in pl.range(core_id, n_tiles, num_cores):
                tile_row = tile * W4_BASE_M
                rows_full = pl.min(W4_BASE_M, t_live - tile_row)
                rows_vec = ((rows_full + 31) // 32 * 32) // 2
                ro = tile_row + sub * rows_vec
                store_rows = pl.min(rows_vec, pl.max(t_live - ro, 0))
                beat0 = (tile // num_cores) * W4_BEATS_PER_TILE
                pl.set_validshape(cos_ub.current(), [store_rows, W4_DR])
                pl.set_validshape(sin_ub.current(), [store_rows, W4_DR])
                pl.load(cos_ub.current(), rope_cos, [ro, 0])
                pl.load(sin_ub.current(), rope_sin, [ro, 0])
                for head in pl.range(W4_N):
                    for block in pl.range(W4_HEAD_BLOCKS - 1):
                        if WqbW4:  # noqa: F821
                            nxt = head * W4_HEAD_BLOCKS + block + 1
                            if nxt < W4_BEATS_PER_TILE or (tile + num_cores) < n_tiles:
                                _w4_original_qb_w4_produce_hb(
                                    wqb_w4,
                                    w4_pk,
                                    w4_pkz,
                                    w4_cv,
                                    w4_prod1,
                                    nxt % W4_BEATS_PER_TILE,
                                    (beat0 + nxt) * W4_NK_B,
                                    sub,
                                )
                        _w4_original_q_epi_beat(
                            cv_ub,
                            q_bf16,
                            q2d,
                            cos_ub,
                            sin_ub,
                            ro,
                            store_rows,
                            rows_vec,
                            head * W4_D + block * W4_BN_B,
                            beat0 + head * W4_HEAD_BLOCKS + block,
                            False,
                        )
                    if WqbW4:  # noqa: F821
                        nxt = (head + 1) * W4_HEAD_BLOCKS
                        if nxt < W4_BEATS_PER_TILE or (tile + num_cores) < n_tiles:
                            _w4_original_qb_w4_produce_hb(
                                wqb_w4,
                                w4_pk,
                                w4_pkz,
                                w4_cv,
                                w4_prod1,
                                nxt % W4_BEATS_PER_TILE,
                                (beat0 + nxt) * W4_NK_B,
                                sub,
                            )
                    _w4_original_q_epi_beat(
                        cv_ub,
                        q_bf16,
                        q2d,
                        cos_ub,
                        sin_ub,
                        ro,
                        store_rows,
                        rows_vec,
                        head * W4_D + (W4_HEAD_BLOCKS - 1) * W4_BN_B,
                        beat0 + head * W4_HEAD_BLOCKS + (W4_HEAD_BLOCKS - 1),
                        True,
                    )
        else:
            if n_tiles == 1:
                # Mirror of the cube-side (tile,head,block) unit-stride order —
                # one _q_epi_beat per unit, is_tail = last block of the head (runtime
                # branch; VF calls under a runtime if follow the FA-sample precedent).
                # cos/sin RoPE tables depend only on the row offset ro (tile, sub):
                # reload only on this core's first unit or on a tile change (vector
                # mirror of the cube-side qr hoist).  Numerically inert; frees vector
                # MTE2 bytes and removes a per-unit WAR stall on single-slot cos/sin_ub.
                if WqbW4:  # noqa: F821
                    _w4_original_qb_w4_produce_hb(
                        wqb_w4,
                        w4_pk,
                        w4_pkz,
                        w4_cv,
                        w4_prod1,
                        core_id % (W4_N * W4_HEAD_BLOCKS),
                        0,
                        sub,
                    )
                for wu in pl.range(core_id, n_tiles * W4_N * W4_HEAD_BLOCKS, num_cores):
                    klocal = (wu - core_id) // num_cores
                    tile = wu // (W4_N * W4_HEAD_BLOCKS)
                    hb = wu % (W4_N * W4_HEAD_BLOCKS)
                    head = hb // W4_HEAD_BLOCKS
                    blk = hb % W4_HEAD_BLOCKS
                    tile_row = tile * W4_BASE_M
                    rows_full = pl.min(W4_BASE_M, t_live - tile_row)
                    rows_vec = ((rows_full + 31) // 32 * 32) // 2
                    ro = tile_row + sub * rows_vec
                    store_rows = pl.min(rows_vec, pl.max(t_live - ro, 0))
                    prev_tile = (wu - num_cores) // (W4_N * W4_HEAD_BLOCKS)
                    if WqbW4:  # noqa: F821
                        nxt = wu + num_cores
                        if nxt < n_tiles * W4_N * W4_HEAD_BLOCKS:
                            _w4_original_qb_w4_produce_hb(
                                wqb_w4,
                                w4_pk,
                                w4_pkz,
                                w4_cv,
                                w4_prod1,
                                nxt % (W4_N * W4_HEAD_BLOCKS),
                                ((nxt - core_id) // num_cores) * W4_NK_B,
                                sub,
                            )
                    if klocal == 0 or tile != prev_tile:
                        pl.set_validshape(cos_ub.current(), [store_rows, W4_DR])
                        pl.set_validshape(sin_ub.current(), [store_rows, W4_DR])
                        pl.load(cos_ub.current(), rope_cos, [ro, 0])
                        pl.load(sin_ub.current(), rope_sin, [ro, 0])
                    _w4_original_q_epi_beat(
                        cv_ub,
                        q_bf16,
                        q2d,
                        cos_ub,
                        sin_ub,
                        ro,
                        store_rows,
                        rows_vec,
                        head * W4_D + blk * W4_BN_B,
                        klocal,
                        blk == W4_HEAD_BLOCKS - 1,
                    )
            elif n_tiles == 2:
                n_pairs = (n_tiles + 1) // 2
                max_units = (W4_N * W4_HEAD_BLOCKS + num_cores - 1) // num_cores
                if WqbW4:  # noqa: F821
                    _w4_original_qb_w4_produce_hb(
                        wqb_w4,
                        w4_pk,
                        w4_pkz,
                        w4_cv,
                        w4_prod2,
                        core_id % (W4_N * W4_HEAD_BLOCKS),
                        0,
                        sub,
                    )
                for pair in pl.range(0, n_pairs):
                    tile0 = pair * 2
                    tile_row0 = tile0 * W4_BASE_M
                    rows_full0 = pl.min(W4_BASE_M, t_live - tile_row0)
                    rows_vec0 = ((rows_full0 + 31) // 32 * 32) // 2
                    ro0 = tile_row0 + sub * rows_vec0
                    store_rows0 = pl.min(rows_vec0, pl.max(t_live - ro0, 0))
                    pl.set_validshape(cos_ub.current(), [store_rows0, W4_DR])
                    pl.set_validshape(sin_ub.current(), [store_rows0, W4_DR])
                    pl.load(cos_ub.current(), rope_cos, [ro0, 0])
                    pl.load(sin_ub.current(), rope_sin, [ro0, 0])
                    tile1 = tile0 + 1
                    tile_row1 = tile1 * W4_BASE_M
                    rows_full1 = pl.min(W4_BASE_M, t_live - tile_row1)
                    rows_vec1 = ((rows_full1 + 31) // 32 * 32) // 2
                    ro1 = tile_row1 + sub * rows_vec1
                    store_rows1 = pl.min(rows_vec1, pl.max(t_live - ro1, 0))
                    if tile1 < n_tiles:
                        pl.set_validshape(cos_ub2.current(), [store_rows1, W4_DR])
                        pl.set_validshape(sin_ub2.current(), [store_rows1, W4_DR])
                        pl.load(cos_ub2.current(), rope_cos, [ro1, 0])
                        pl.load(sin_ub2.current(), rope_sin, [ro1, 0])
                    for hb in pl.range(core_id, W4_N * W4_HEAD_BLOCKS, num_cores):
                        head = hb // W4_HEAD_BLOCKS
                        blk = hb % W4_HEAD_BLOCKS
                        col0 = head * W4_D + blk * W4_BN_B
                        hb_local = (hb - core_id) // num_cores
                        beat = 2 * (pair * max_units + hb_local)
                        if WqbW4:  # noqa: F821
                            nxt = hb + num_cores
                            if nxt < W4_N * W4_HEAD_BLOCKS:
                                _w4_original_qb_w4_produce_hb(
                                    wqb_w4,
                                    w4_pk,
                                    w4_pkz,
                                    w4_cv,
                                    w4_prod2,
                                    nxt,
                                    ((nxt - core_id) // num_cores) * W4_NK_B,
                                    sub,
                                )
                        _w4_original_q_epi_beat(
                            cv_ub,
                            q_bf16,
                            q2d,
                            cos_ub,
                            sin_ub,
                            ro0,
                            store_rows0,
                            rows_vec0,
                            col0,
                            beat,
                            blk == W4_HEAD_BLOCKS - 1,
                        )
                        if tile1 < n_tiles:
                            _w4_original_q_epi_beat(
                                cv_ub,
                                q_bf16,
                                q2d,
                                cos_ub2,
                                sin_ub2,
                                ro1,
                                store_rows1,
                                rows_vec1,
                                col0,
                                beat + 1,
                                blk == W4_HEAD_BLOCKS - 1,
                            )

            else:
                # Mirror of the cube-side (tile,head,block) unit-stride order —
                # one _q_epi_beat per unit, is_tail = last block of the head (runtime
                # branch; VF calls under a runtime if follow the FA-sample precedent).
                # cos/sin RoPE tables depend only on the row offset ro (tile, sub):
                # reload only on this core's first unit or on a tile change (vector
                # mirror of the cube-side qr hoist).  Numerically inert; frees vector
                # MTE2 bytes and removes a per-unit WAR stall on single-slot cos/sin_ub.
                if WqbW4:  # noqa: F821
                    _w4_original_qb_w4_produce_hb(
                        wqb_w4,
                        w4_pk,
                        w4_pkz,
                        w4_cv,
                        w4_prod1,
                        core_id % (W4_N * W4_HEAD_BLOCKS),
                        0,
                        sub,
                    )
                for wu in pl.range(core_id, n_tiles * W4_N * W4_HEAD_BLOCKS, num_cores):
                    klocal = (wu - core_id) // num_cores
                    tile = wu // (W4_N * W4_HEAD_BLOCKS)
                    hb = wu % (W4_N * W4_HEAD_BLOCKS)
                    head = hb // W4_HEAD_BLOCKS
                    blk = hb % W4_HEAD_BLOCKS
                    tile_row = tile * W4_BASE_M
                    rows_full = pl.min(W4_BASE_M, t_live - tile_row)
                    rows_vec = ((rows_full + 31) // 32 * 32) // 2
                    ro = tile_row + sub * rows_vec
                    store_rows = pl.min(rows_vec, pl.max(t_live - ro, 0))
                    prev_tile = (wu - num_cores) // (W4_N * W4_HEAD_BLOCKS)
                    if WqbW4:  # noqa: F821
                        nxt = wu + num_cores
                        if nxt < n_tiles * W4_N * W4_HEAD_BLOCKS:
                            _w4_original_qb_w4_produce_hb(
                                wqb_w4,
                                w4_pk,
                                w4_pkz,
                                w4_cv,
                                w4_prod1,
                                nxt % (W4_N * W4_HEAD_BLOCKS),
                                ((nxt - core_id) // num_cores) * W4_NK_B,
                                sub,
                            )
                    if klocal == 0 or tile != prev_tile:
                        pl.set_validshape(cos_ub.current(), [store_rows, W4_DR])
                        pl.set_validshape(sin_ub.current(), [store_rows, W4_DR])
                        pl.load(cos_ub.current(), rope_cos, [ro, 0])
                        pl.load(sin_ub.current(), rope_sin, [ro, 0])
                    _w4_original_q_epi_beat(
                        cv_ub,
                        q_bf16,
                        q2d,
                        cos_ub,
                        sin_ub,
                        ro,
                        store_rows,
                        rows_vec,
                        head * W4_D + blk * W4_BN_B,
                        klocal,
                        blk == W4_HEAD_BLOCKS - 1,
                    )


_w4_original_check_constants()


def _load_a1_scale(tile, scale, column):
    if PackedA1 == 1:
        raw = pl.reinterpret(
            tile,
            dtype=pl.DT_UINT64,
            shape=[1, W4_SQ_ALL_A * W4_BN_A // 8],
            layout=pl.ND,
        )
        pl.set_validshape(raw, [1, W4_SQ_ALL_A * W4_BN_A // 8])
        packed = pl.make_tensor(
            scale, [1, scale.shape[0] * W4_SQ_ALL_A // 8], dtype=pl.DT_UINT64
        )
        pl.load(raw, packed, [0, column * W4_SQ_ALL_A // 8])
    else:
        pl.load(tile, scale, [column, 0, 0], order=[1, 0])


def _attn_prologue_w8_impl(
    x_ptr: pl.Ptr[pl.DT_FP8E4M3FN],
    wqa_ptr: pl.Ptr[pl.DT_FP8E4M3FN],
    wqb_ptr: pl.Ptr[pl.DT_UINT8],
    wkv_ptr: pl.Ptr[pl.DT_FP8E4M3FN],
    descale_x_ptr: pl.Ptr[pl.DT_FP8E8M0],
    descale_wqa_ptr: pl.Ptr[pl.DT_FP8E8M0],
    descale_wqb_ptr: pl.Ptr[pl.DT_FP8E8M0],
    descale_wkv_ptr: pl.Ptr[pl.DT_FP8E8M0],
    norm_weight_qr_ptr: pl.Ptr[pl.DT_FP32],
    norm_weight_kv_ptr: pl.Ptr[pl.DT_FP32],
    rope_sin_ptr: pl.Ptr[pl.DT_FP32],
    rope_cos_ptr: pl.Ptr[pl.DT_FP32],
    cache_index_ptr: pl.Ptr[pl.DT_INT64],
    kv_cache_ptr: pl.Ptr[pl.DT_UINT8],
    qr_norm_ptr: pl.Ptr[pl.DT_BF16],
    q_ptr: pl.Ptr[pl.DT_BF16],
    qr_ptr: pl.Ptr[pl.DT_FP8E4M3FN],
    descale_qr_ptr: pl.Ptr[pl.DT_FP8E8M0],
    workspace: pl.Ptr[pl.DT_UINT8],
    tiling: AttnProloguePyptoTiling,
):
    """Fused attn_prologue_pypto MIX kernel; see the module docstring for the contract."""
    t_live = tiling.t
    # Recover logical views from host tiling; the entry ABI carries only pointers.
    x = pl.make_tensor(x_ptr, [t_live, H], dtype=pl.DT_FP8E4M3FN)
    wqa = pl.make_tensor(wqa_ptr, [R, H], dtype=pl.DT_FP8E4M3FN, layout=pl.NZ)
    wkv = pl.make_tensor(wkv_ptr, [D, H], dtype=pl.DT_FP8E4M3FN, layout=pl.NZ)
    descale_x = pl.make_tensor(descale_x_ptr, [t_live, H // 64, 2], dtype=pl.DT_FP8E8M0)
    descale_wqa = pl.make_tensor(descale_wqa_ptr, [R, H // 64, 2], dtype=pl.DT_FP8E8M0)
    descale_wqb = pl.make_tensor(
        descale_wqb_ptr, [N * D, R // 64, 2], dtype=pl.DT_FP8E8M0
    )
    descale_wkv = pl.make_tensor(descale_wkv_ptr, [D, H // 64, 2], dtype=pl.DT_FP8E8M0)
    rope_sin = pl.make_tensor(rope_sin_ptr, [t_live, DR], dtype=pl.DT_FP32)
    rope_cos = pl.make_tensor(rope_cos_ptr, [t_live, DR], dtype=pl.DT_FP32)
    cache_index = pl.make_tensor(cache_index_ptr, [t_live], dtype=pl.DT_INT64)
    qr = pl.make_tensor(qr_ptr, [t_live, R], dtype=pl.DT_FP8E4M3FN)
    descale_qr = pl.make_tensor(
        descale_qr_ptr, [t_live, R // 64, 2], dtype=pl.DT_FP8E8M0
    )
    if WqbW4:
        wqb = pl.make_tensor(wqb_ptr, [R // 32, N * D * 16], dtype=pl.DT_UINT8)
    else:
        wqb = pl.make_tensor(
            pl.make_ptr(wqb_ptr, dtype=pl.DT_FP8E4M3FN),
            [N * D, R],
            dtype=pl.DT_FP8E4M3FN,
            layout=pl.NZ,
        )
    # A1 row tile: 96 rows by default; the MidM variant (96 < T <= 128) uses
    # a single 128-row tile, mirroring the DSL's single-pass A1 and avoiding a
    # second 9 MB Wqa/Wkv weight stream.
    # T > 128: one tall tile of up to 256 valid rows per wave (one wave through
    # T = 256), the same engine with 64 KB X panels and two 32 KB L0A slots.
    tall = BigM == 1 or WideM == 1
    a1_m = 128 if MidM else A1_M
    a1_tile = 256 if tall else a1_m
    n_tiles = (t_live + a1_tile - 1) // a1_tile
    # QB row tile: 96 rows by default, 128 for the MidM variant (96 < T <= 128)
    # so that range runs one N256 QB tile instead of two.
    qb_m = 128 if MidM else 96
    qb_tiles = (t_live + qb_m - 1) // qb_m
    hrows = 64 if MidM else HANDOFF_ROWS
    hdepth = 2 if MidM else HANDOFF_DEPTH
    hslot = hrows * HANDOFF_WIDTH * 4
    cos_base = hdepth * hslot
    sin_base = cos_base + hrows * DR * 4
    num_cores = pl.get_block_num()
    core_id = pl.get_block_idx() // pl.get_subblock_num()
    # Weight L2 policy is a tiling-key constant (see AttnProloguePyptoTilingKey):
    # single-tile decode streams weights with NotAllocKeep so they do not evict
    # dirty L2 lines; multi-tile prefill keeps the default policy so the shared
    # weights stay resident across tiles.
    # Split-T relies on one core owning whole tiles. On a 28-core device a
    # 32-tile workload is badly imbalanced; use distributed-B until the tile
    # count is a multiple of the grid or large enough to amortize the tail.
    split_t = (n_tiles >= SPLIT_T_TILES) and (  # noqa: F841
        n_tiles % num_cores == 0 or n_tiles >= 4 * num_cores
    )
    cache_rows = tiling.cache_rows
    block_size = tiling.block_size
    block_stride = tiling.block_stride
    row_stride = tiling.row_stride
    ws_qa = pl.make_tensor(workspace, [tiling.ws_rows, R], dtype=pl.DT_FP32)
    ws_kv = pl.make_tensor(
        pl.addptr(workspace, tiling.ws_rows * R * 4),
        [tiling.ws_rows, D],
        dtype=pl.DT_FP32,
    )

    # 2-D views of higher-rank GM tensors (no data moved)
    q2d = pl.make_tensor(q_ptr, [t_live, N * D])
    qr_u8 = pl.make_tensor(qr_ptr, [t_live, R], dtype=pl.DT_UINT8)
    qr_norm_gm = pl.make_tensor(qr_norm_ptr, [t_live, R], dtype=pl.DT_BF16)
    dqr_u8 = pl.make_tensor(descale_qr_ptr, [t_live, QR_GROUPS], dtype=pl.DT_UINT8)
    kv_cache_pages = pl.make_tensor(
        kv_cache_ptr, [cache_rows // block_size, block_stride], dtype=pl.DT_UINT8
    )
    gamma_qr_gm = pl.make_tensor(norm_weight_qr_ptr, [1, R])
    gamma_kv_gm = pl.make_tensor(norm_weight_kv_ptr, [1, D])

    cv_ub = pl.make_tile_group(
        type=pl.TileType(
            shape=[hrows, HANDOFF_WIDTH],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Vec,
            valid_shape=[-1, -1],
        ),
        addrs=[i * hslot for i in range(hdepth)],
        mutex_ids=HANDOFF_MUTEX[:hdepth],
    )
    cv_hi = pl.make_tile_group(
        type=pl.TileType(
            shape=[hrows, HANDOFF_WIDTH],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Vec,
            valid_shape=[-1, -1],
        ),
        addrs=[i * hslot + BN_B * 4 for i in range(hdepth)],
        mutex_ids=HANDOFF_MUTEX[:hdepth],
    )
    q_out = pl.make_tile_group(
        type=pl.TileType(
            shape=[hrows, HANDOFF_WIDTH],
            dtype=pl.DT_BF16,
            target_memory=pl.MemorySpace.Vec,
            valid_shape=[-1, -1],
        ),
        addrs=[i * hslot for i in range(hdepth)],
        mutex_ids=HANDOFF_MUTEX[:hdepth],
    )

    # =================== CUBE SECTION ===================
    with pl.section_cube():
        bfull_w = pl.make_tile_group(
            type=pl.TileType(
                shape=[BN_B, K0],
                dtype=pl.DT_FP8E4M3FN,
                target_memory=pl.MemorySpace.Mat,
                layout=pl.NZ,
                valid_shape=[-1, -1],
                compact=1,
            ),
            addrs=[
                0,
                32768,
                65536,
                98304,
                131072,
                163840,
                196608,
                229376,
                262144,
                294912,
            ],
            mutex_ids=[3, 4, 22, 23, 29, 0, 1, 5, 25, 30],
        )

        bfull_r = pl.make_tile_group(
            type=pl.TileType(
                shape=[K0, BN_B],
                dtype=pl.DT_FP8E4M3FN,
                target_memory=pl.MemorySpace.Mat,
                layout=pl.ZN,
                valid_shape=[-1, -1],
                compact=1,
            ),
            addrs=[
                0,
                32768,
                65536,
                98304,
                131072,
                163840,
                196608,
                229376,
                262144,
                294912,
            ],
            mutex_ids=[3, 4, 22, 23, 29, 0, 1, 5, 25, 30],
        )

        a256_w = pl.make_tile_group(
            type=pl.TileType(
                shape=[a1_m, 256],
                dtype=pl.DT_FP8E4M3FN,
                target_memory=pl.MemorySpace.Mat,
                layout=pl.NZ,
                valid_shape=[-1, -1],
                compact=1,
            ),
            addrs=[0, 32768, 65536, 98304, 131072],
            mutex_ids=[0, 1, 6, 7, 8],
        )

        a256_r = pl.make_tile_group(
            type=pl.TileType(
                shape=[a1_m, 256],
                dtype=pl.DT_FP8E4M3FN,
                target_memory=pl.MemorySpace.Mat,
                layout=pl.NZ,
                valid_shape=[-1, -1],
                compact=1,
            ),
            addrs=[0, 32768, 65536, 98304, 131072],
            mutex_ids=[0, 1, 6, 7, 8],
        )

        b256_w = pl.make_tile_group(
            type=pl.TileType(
                shape=[A1_N, 256],
                dtype=pl.DT_FP8E4M3FN,
                target_memory=pl.MemorySpace.Mat,
                layout=pl.NZ,
                valid_shape=[-1, -1],
                compact=1,
            ),
            addrs=[163840, 196608, 229376, 262144, 294912],
            mutex_ids=[3, 4, 22, 23, 29],
        )

        b256_r = pl.make_tile_group(
            type=pl.TileType(
                shape=[256, A1_N],
                dtype=pl.DT_FP8E4M3FN,
                target_memory=pl.MemorySpace.Mat,
                layout=pl.ZN,
                valid_shape=[-1, -1],
                compact=1,
            ),
            addrs=[163840, 196608, 229376, 262144, 294912],
            mutex_ids=[3, 4, 22, 23, 29],
        )

        a0deep = pl.make_tile_group(
            type=pl.TileType(
                shape=[a1_m, K0],
                dtype=pl.DT_FP8E4M3FN,
                target_memory=pl.MemorySpace.Left,
                layout=pl.NZ,
                valid_shape=[-1, -1],
            ),
            addrs=[0, 16384, 32768, 49152],
            mutex_ids=[9, 10, 30, 31],
        )

        b0deep = pl.make_tile_group(
            type=pl.TileType(
                shape=[K0, A1_N],
                dtype=pl.DT_FP8E4M3FN,
                target_memory=pl.MemorySpace.Right,
                layout=pl.ZN,
                valid_shape=[-1, -1],
            ),
            addrs=[0, 8192, 16384, 24576],
            mutex_ids=[11, 12, 26, 28],
        )

        sa0deep = pl.make_tile_group(
            type=pl.TileType(
                shape=[a1_m, SK0],
                dtype=pl.DT_FP8E8M0,
                target_memory=pl.MemorySpace.ScaleLeft,
                layout=pl.ZZ,
                valid_shape=[-1, -1],
            ),
            addrs=[0, 1024, 2048, 3072],
            mutex_ids=[13, 16, 19, 24],
        )

        sb0deep = pl.make_tile_group(
            type=pl.TileType(
                shape=[SK0, A1_N],
                dtype=pl.DT_FP8E8M0,
                target_memory=pl.MemorySpace.ScaleRight,
                layout=pl.NN,
                valid_shape=[-1, -1],
            ),
            addrs=[0, 512, 1024, 1536],
            mutex_ids=[17, 18, 20, 21],
        )

        # ---- L1 tiles ----
        a_l1 = pl.make_tile_group(  # noqa: F841
            type=pl.TileType(
                shape=[BASE_M, K0],
                dtype=pl.DT_FP8E4M3FN,
                target_memory=pl.MemorySpace.Mat,
                layout=pl.NZ,
                valid_shape=[-1, -1],
                compact=1,
            ),
            addrs=[L1_A_L1, L1_A_L1 + L0_SLOT],
            mutex_ids=[0, 1],
        )
        sa_l1 = pl.make_tile_group(
            type=pl.TileType(
                shape=[a1_m, SQ_ALL_A],
                dtype=pl.DT_FP8E8M0,
                target_memory=pl.MemorySpace.Mat,
                layout=pl.ZZ,
                valid_shape=[-1, -1],
            ),
            addrs=L1_SA_L1,
            mutex_ids=[2],
        )
        b_nz_a = pl.make_tile_group(  # noqa: F841
            type=pl.TileType(
                shape=[BN_A, K0],
                dtype=pl.DT_FP8E4M3FN,
                target_memory=pl.MemorySpace.Mat,
                layout=pl.NZ,
                valid_shape=[-1, -1],
                compact=1,
            ),
            addrs=[L1_B_NZ, L1_B_NZ + L0_SLOT, L1_B_NZ2, L1_B_NZ2 + L0_SLOT],
            mutex_ids=[3, 4, 22, 23],
        )
        b_nz = pl.make_tile_group(
            type=pl.TileType(
                shape=[BN_B, K0],
                dtype=pl.DT_FP8E4M3FN,
                target_memory=pl.MemorySpace.Mat,
                layout=pl.NZ,
                valid_shape=[-1, -1],
                compact=1,
            ),
            addrs=[L1_B_NZ, L1_B_NZ + L0_SLOT, L1_B_NZ2, L1_B_NZ2 + L0_SLOT],
            mutex_ids=[3, 4, 22, 23],
        )
        b_zn_a = pl.make_tile_group(  # noqa: F841
            type=pl.TileType(
                shape=[K0, BN_A],
                dtype=pl.DT_FP8E4M3FN,
                target_memory=pl.MemorySpace.Mat,
                layout=pl.ZN,
                valid_shape=[-1, -1],
                compact=1,
            ),
            addrs=[L1_B_NZ, L1_B_NZ + L0_SLOT, L1_B_NZ2, L1_B_NZ2 + L0_SLOT],
            mutex_ids=[3, 4, 22, 23],
        )
        b_zn = pl.make_tile_group(
            type=pl.TileType(
                shape=[K0, BN_B],
                dtype=pl.DT_FP8E4M3FN,
                target_memory=pl.MemorySpace.Mat,
                layout=pl.ZN,
                valid_shape=[-1, -1],
                compact=1,
            ),
            addrs=[L1_B_NZ, L1_B_NZ + L0_SLOT, L1_B_NZ2, L1_B_NZ2 + L0_SLOT],
            mutex_ids=[3, 4, 22, 23],
        )
        sb_l1 = pl.make_tile_group(
            type=pl.TileType(
                shape=[SQ_ALL_A, A1_N],
                dtype=pl.DT_FP8E8M0,
                target_memory=pl.MemorySpace.Mat,
                layout=pl.NN,
                valid_shape=[-1, -1],
            ),
            addrs=L1_SB_L1,
            mutex_ids=[5],
        )
        qr_l1 = pl.make_tile_group(
            type=pl.TileType(
                shape=[BASE_M, R],
                dtype=pl.DT_FP8E4M3FN,
                target_memory=pl.MemorySpace.Mat,
                layout=pl.NZ,
                valid_shape=[-1, -1],
            ),
            addrs=327680,
            mutex_ids=[6],
        )
        sq_k = pl.make_tile_group(
            type=pl.TileType(
                shape=[BASE_M, SQ_ALL_B],
                dtype=pl.DT_FP8E8M0,
                target_memory=pl.MemorySpace.Mat,
                layout=pl.ZZ,
                valid_shape=[-1, -1],
            ),
            addrs=[491520, 491520],
            mutex_ids=[7, 28],
        )
        sw_k = pl.make_tile_group(
            type=pl.TileType(
                shape=[SQ_ALL_B, BN_B],
                dtype=pl.DT_FP8E8M0,
                target_memory=pl.MemorySpace.Mat,
                layout=pl.NN,
                valid_shape=[-1, -1],
            ),
            addrs=[496640, 506880],
            mutex_ids=[8, 26],
        )
        # B 2-tile pair: full (head,block) Wqb block resident in L1.  Overlaid on
        # the A1 L1 region; A1 is complete before barrier2, B starts after it.
        qr_pair = pl.make_tile_group(  # noqa: F841
            type=pl.TileType(
                shape=[BASE_M, R],
                dtype=pl.DT_FP8E4M3FN,
                target_memory=pl.MemorySpace.Mat,
                layout=pl.NZ,
                valid_shape=[-1, -1],
            ),
            addrs=[L1_QR_L1, L1_QR1],
            mutex_ids=[6, 31],
        )
        sqk0 = pl.make_tile_group(  # noqa: F841
            type=pl.TileType(
                shape=[BASE_M, SQ_ALL_B],
                dtype=pl.DT_FP8E8M0,
                target_memory=pl.MemorySpace.Mat,
                layout=pl.ZZ,
                valid_shape=[-1, -1],
            ),
            addrs=L1_SQK0,
            mutex_ids=[7],
        )
        sqk1 = pl.make_tile_group(  # noqa: F841
            type=pl.TileType(
                shape=[BASE_M, SQ_ALL_B],
                dtype=pl.DT_FP8E8M0,
                target_memory=pl.MemorySpace.Mat,
                layout=pl.ZZ,
                valid_shape=[-1, -1],
            ),
            addrs=L1_SQK1,
            mutex_ids=[28],
        )
        wb5 = pl.make_tile_group(  # noqa: F841
            type=pl.TileType(
                shape=[BN_B, K0],
                dtype=pl.DT_FP8E4M3FN,
                target_memory=pl.MemorySpace.Mat,
                layout=pl.NZ,
                valid_shape=[-1, -1],
            ),
            addrs=[L1_WBLK, L1_WBLK + L0_SLOT, L1_WBLK + 2 * L0_SLOT, 0x68000, 0x70000],
            mutex_ids=[3, 4, 22, 23, 29],
        )
        wb5_zn = pl.make_tile_group(  # noqa: F841
            type=pl.TileType(
                shape=[K0, BN_B],
                dtype=pl.DT_FP8E4M3FN,
                target_memory=pl.MemorySpace.Mat,
                layout=pl.ZN,
                valid_shape=[-1, -1],
            ),
            addrs=[L1_WBLK, L1_WBLK + L0_SLOT, L1_WBLK + 2 * L0_SLOT, 0x68000, 0x70000],
            mutex_ids=[3, 4, 22, 23, 29],
        )
        swblk = pl.make_tile_group(  # noqa: F841
            type=pl.TileType(
                shape=[SQ_ALL_B, BN_B],
                dtype=pl.DT_FP8E8M0,
                target_memory=pl.MemorySpace.Mat,
                layout=pl.NN,
                valid_shape=[-1, -1],
            ),
            addrs=L1_SWBLK,
            mutex_ids=[8],
        )
        # ---- L0 tiles (shared by A1 and B: identical shapes) ----
        l0a = pl.make_tile_group(
            type=pl.TileType(
                shape=[BASE_M, K0],
                dtype=pl.DT_FP8E4M3FN,
                target_memory=pl.MemorySpace.Left,
                layout=pl.NZ,
            ),
            addrs=[L0A_BASE, L0A_BASE + L0_SLOT],
            mutex_ids=[9, 10],
        )
        l0b_a = pl.make_tile_group(
            type=pl.TileType(
                shape=[K0, BN_A],
                dtype=pl.DT_FP8E4M3FN,
                target_memory=pl.MemorySpace.Right,
                layout=pl.ZN,
            ),
            addrs=[L0B_BASE, L0B_BASE + L0_SLOT],
            mutex_ids=[11, 12],
        )
        l0b = pl.make_tile_group(
            type=pl.TileType(
                shape=[K0, BN_B],
                dtype=pl.DT_FP8E4M3FN,
                target_memory=pl.MemorySpace.Right,
                layout=pl.ZN,
            ),
            addrs=[L0B_BASE, L0B_BASE + L0_SLOT],
            mutex_ids=[11, 12],
        )
        scale_a_l0 = pl.make_tile_group(
            type=pl.TileType(
                shape=[BASE_M, SK0],
                dtype=pl.DT_FP8E8M0,
                target_memory=pl.MemorySpace.ScaleLeft,
                layout=pl.ZZ,
            ),
            addrs=[L0MX_BASE, L0MX_BASE + (L0_SLOT >> 4)],
            mutex_ids=[13, 16],
        )
        scale_b_l0_a = pl.make_tile_group(
            type=pl.TileType(
                shape=[SK0, BN_A],
                dtype=pl.DT_FP8E8M0,
                target_memory=pl.MemorySpace.ScaleRight,
                layout=pl.NN,
            ),
            addrs=[L0MX_BASE, L0MX_BASE + (L0_SLOT >> 4)],
            mutex_ids=[17, 18],
        )
        scale_b_l0 = pl.make_tile_group(
            type=pl.TileType(
                shape=[SK0, BN_B],
                dtype=pl.DT_FP8E8M0,
                target_memory=pl.MemorySpace.ScaleRight,
                layout=pl.NN,
            ),
            addrs=[L0MX_BASE, L0MX_BASE + (L0_SLOT >> 4)],
            mutex_ids=[17, 18],
        )
        # ---- L0C accumulators ----
        a1_acc = pl.make_tile_group(
            type=pl.TileType(
                shape=[a1_m, A1_N],
                dtype=pl.DT_FP32,
                target_memory=pl.MemorySpace.Acc,
                layout=pl.NZ,
                fractal=1024,
            ),
            addrs=L0C_A1_ACC,
            mutex_ids=[19],
        )
        q_acc = pl.make_tile_group(
            type=pl.TileType(
                shape=[BASE_M, BN_B],
                dtype=pl.DT_FP32,
                target_memory=pl.MemorySpace.Acc,
                layout=pl.NZ,
                fractal=1024,
            ),
            addrs=[L0C_Q_ACC, L0C_Q_ACC + BASE_M * BN_B * 4],
            mutex_ids=[20, 21],
        )

        # Tall A1 buffers overlay storage that is dead during A1: X ring
        # 5 x 64 KB at 0x00000..0x4FFFF, X scale [256,SQ_ALL_A] at 327680, W
        # scale at 368640, W ring 5 x 16 KB at 0x60000..0x73FFF.
        if tall:
            xw = pl.make_tile_group(
                type=pl.TileType(
                    shape=[256, 256],
                    dtype=pl.DT_FP8E4M3FN,
                    target_memory=pl.MemorySpace.Mat,
                    layout=pl.NZ,
                    valid_shape=[-1, -1],
                    compact=1,
                ),
                addrs=[0, 65536, 131072, 196608, 262144],
                mutex_ids=[0, 1, 6, 7, 8],
            )
            xr = pl.make_tile_group(
                type=pl.TileType(
                    shape=[256, 256],
                    dtype=pl.DT_FP8E4M3FN,
                    target_memory=pl.MemorySpace.Mat,
                    layout=pl.NZ,
                    valid_shape=[-1, -1],
                    compact=1,
                ),
                addrs=[0, 65536, 131072, 196608, 262144],
                mutex_ids=[0, 1, 6, 7, 8],
            )
            ww = pl.make_tile_group(
                type=pl.TileType(
                    shape=[A1_N, 256],
                    dtype=pl.DT_FP8E4M3FN,
                    target_memory=pl.MemorySpace.Mat,
                    layout=pl.NZ,
                    valid_shape=[-1, -1],
                    compact=1,
                ),
                addrs=[0x60000, 0x64000, 0x68000, 0x6C000, 0x70000],
                mutex_ids=[3, 4, 22, 23, 29],
            )
            wr = pl.make_tile_group(
                type=pl.TileType(
                    shape=[256, A1_N],
                    dtype=pl.DT_FP8E4M3FN,
                    target_memory=pl.MemorySpace.Mat,
                    layout=pl.ZN,
                    valid_shape=[-1, -1],
                    compact=1,
                ),
                addrs=[0x60000, 0x64000, 0x68000, 0x6C000, 0x70000],
                mutex_ids=[3, 4, 22, 23, 29],
            )
            la2 = pl.make_tile_group(
                type=pl.TileType(
                    shape=[256, K0],
                    dtype=pl.DT_FP8E4M3FN,
                    target_memory=pl.MemorySpace.Left,
                    layout=pl.NZ,
                    valid_shape=[-1, -1],
                ),
                addrs=[0, 32768],
                mutex_ids=[9, 10],
            )
            sa2 = pl.make_tile_group(
                type=pl.TileType(
                    shape=[256, SK0],
                    dtype=pl.DT_FP8E8M0,
                    target_memory=pl.MemorySpace.ScaleLeft,
                    layout=pl.ZZ,
                    valid_shape=[-1, -1],
                ),
                addrs=[0, 2048],
                mutex_ids=[13, 16],
            )
            lb4 = pl.make_tile_group(
                type=pl.TileType(
                    shape=[K0, A1_N],
                    dtype=pl.DT_FP8E4M3FN,
                    target_memory=pl.MemorySpace.Right,
                    layout=pl.ZN,
                    valid_shape=[-1, -1],
                ),
                addrs=[0, 8192, 16384, 24576],
                mutex_ids=[11, 12, 26, 28],
            )
            sb4 = pl.make_tile_group(
                type=pl.TileType(
                    shape=[SK0, A1_N],
                    dtype=pl.DT_FP8E8M0,
                    target_memory=pl.MemorySpace.ScaleRight,
                    layout=pl.NN,
                    valid_shape=[-1, -1],
                ),
                addrs=[0, 512, 1024, 1536],
                mutex_ids=[17, 18, 20, 21],
            )
            acc2 = pl.make_tile_group(
                type=pl.TileType(
                    shape=[256, A1_N],
                    dtype=pl.DT_FP32,
                    target_memory=pl.MemorySpace.Acc,
                    layout=pl.NZ,
                    fractal=1024,
                ),
                addrs=L0C_A1_ACC,
                mutex_ids=[19],
            )
            sa_t = pl.make_tile_group(
                type=pl.TileType(
                    shape=[256, SQ_ALL_A],
                    dtype=pl.DT_FP8E8M0,
                    target_memory=pl.MemorySpace.Mat,
                    layout=pl.ZZ,
                    valid_shape=[-1, -1],
                ),
                addrs=327680,
                mutex_ids=[2],
            )
            sb_t = pl.make_tile_group(
                type=pl.TileType(
                    shape=[SQ_ALL_A, A1_N],
                    dtype=pl.DT_FP8E8M0,
                    target_memory=pl.MemorySpace.Mat,
                    layout=pl.NN,
                    valid_shape=[-1, -1],
                ),
                addrs=368640,
                mutex_ids=[5],
            )
        # One full-K N64 work item for every (row tile, QA/KV column).
        a1_columns = (R + D) // A1_N
        for work in pl.range(core_id, n_tiles * a1_columns, num_cores):
            tile_row = (work // a1_columns) * a1_tile
            rows = pl.min(a1_tile, t_live - tile_row)
            column = work % a1_columns
            if tall:
                sal = sa_t.next()
                pl.set_validshape(sal, [rows, SQ_ALL_A])
                pl.load(sal, descale_x, [tile_row, 0, 0], order=[0, 1])
                if column < R // A1_N:
                    _a1_block_full_deep(
                        x,
                        wqa,
                        descale_wqa,
                        ws_qa,
                        sa_t,
                        sb_t,
                        xw,
                        xr,
                        ww,
                        wr,
                        l0a,
                        l0b_a,
                        scale_a_l0,
                        scale_b_l0_a,
                        la2,
                        lb4,
                        sa2,
                        sb4,
                        acc2,
                        tile_row,
                        rows,
                        column * A1_N,
                        n_tiles <= 3,
                    )
                else:
                    _a1_block_full_deep(
                        x,
                        wkv,
                        descale_wkv,
                        ws_kv,
                        sa_t,
                        sb_t,
                        xw,
                        xr,
                        ww,
                        wr,
                        l0a,
                        l0b_a,
                        scale_a_l0,
                        scale_b_l0_a,
                        la2,
                        lb4,
                        sa2,
                        sb4,
                        acc2,
                        tile_row,
                        rows,
                        (column - R // A1_N) * A1_N,
                        n_tiles <= 3,
                    )
            else:
                sal = sa_l1.next()
                pl.set_validshape(sal, [rows, SQ_ALL_A])
                pl.load(sal, descale_x, [tile_row, 0, 0], order=[0, 1])
                if column < R // A1_N:
                    _a1_block_full_deep(
                        x,
                        wqa,
                        descale_wqa,
                        ws_qa,
                        sa_l1,
                        sb_l1,
                        a256_w,
                        a256_r,
                        b256_w,
                        b256_r,
                        l0a,
                        l0b_a,
                        scale_a_l0,
                        scale_b_l0_a,
                        a0deep,
                        b0deep,
                        sa0deep,
                        sb0deep,
                        a1_acc,
                        tile_row,
                        rows,
                        column * A1_N,
                        n_tiles <= 3,
                    )
                else:
                    _a1_block_full_deep(
                        x,
                        wkv,
                        descale_wkv,
                        ws_kv,
                        sa_l1,
                        sb_l1,
                        a256_w,
                        a256_r,
                        b256_w,
                        b256_r,
                        l0a,
                        l0b_a,
                        scale_a_l0,
                        scale_b_l0_a,
                        a0deep,
                        b0deep,
                        sa0deep,
                        sb0deep,
                        a1_acc,
                        tile_row,
                        rows,
                        (column - R // A1_N) * A1_N,
                        n_tiles <= 3,
                    )
        # DSL onchip_rewind has no native allocator equivalent: drain before aliases.
        pl.system.bar_all()
        # P2: Cube is idle between the barriers while Vector runs A2 (~4us at
        # T=192).  Prefetch the first distributed-B unit's descale_wqb + Wqb
        # windows kk=0..NK_B-2 into the EXACT slots the unit's first beat rotates
        # onto; that beat consumes them (pre=True) and skips those GM loads.
        # Slot bookkeeping (rotation counters stay deterministic):
        #  * sw_k: next()+load puts the descale in slot (q+1)%2; the bare next()
        #    restores parity so the first beat's next() re-hits the same slot.
        #  * b_nz: exactly depth(4) advances => counter stays congruent (mod 4)
        #    with b_zn (A1 pairs them 1:1) and the first beat's kk=0..3 next()
        #    land on the kk=0..3 prefetched windows in order; kk=NK_B-1 loads as
        #    usual into the slot whose kk=0 window the beat already consumed
        #    (mutex-ordered).  Both advances are 0 mod depth, so the split-T
        #    path's slot sequence is unchanged even though this branch traces.
        # Round H showed the NON-consuming warmup was a no-op; this variant
        # removes the first beat's 4x32KB + 5KB of load latency from B's exposed
        # critical path.  Gate == the distributed B branch below.
        if BigM == 1:
            _qb_big_cube(qr, descale_qr, wqb, descale_wqb, t_live, core_id, num_cores)
        elif WideM == 1 or WqbW4 == 1:
            _qb_wide_cube(qr, descale_qr, wqb, descale_wqb, t_live, core_id, num_cores)
        else:
            hb0 = _qb_head_block(0, core_id, num_cores)
            col00 = hb0 * BN_B
            for kk in pl.range(5, 10):
                bw = bfull_w[kk]
                pl.set_validshape(bw, [BN_B, K0])
                pl.load(
                    bw, wqb, [col00, kk * K0], l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep
                )
            pl.set_validshape(sw_k[0], [SQ_ALL_B, BN_B])
            pl.load(
                sw_k[0],
                descale_wqb,
                [col00, 0, 0],
                order=[1, 0],
                l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep,
            )
            pl.system.wait_cross_core(pipe=pl.PipeType.S, event_id=9)
            pl.system.set_cross_core(
                pipe=pl.PipeType.FIX,
                event_id=14,
                sync_mode=pl.CrossCoreSyncMode.INTER_BLOCK,
            )
            pl.system.wait_cross_core(
                pipe=pl.PipeType.S,
                event_id=14,
                sync_mode=pl.CrossCoreSyncMode.INTER_BLOCK,
            )
            pl.system.set_cross_core(pipe=pl.PipeType.MTE3, event_id=15)
            for kk in pl.range(5):
                bw = bfull_w[kk]
                pl.set_validshape(bw, [BN_B, K0])
                pl.load(
                    bw, wqb, [col00, kk * K0], l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep
                )
            pl.system.wait_cross_core(pipe=pl.PipeType.S, event_id=7)
            pl.system.set_cross_core(
                pipe=pl.PipeType.FIX,
                event_id=8,
                sync_mode=pl.CrossCoreSyncMode.INTER_BLOCK,
            )
            pl.system.wait_cross_core(
                pipe=pl.PipeType.S,
                event_id=8,
                sync_mode=pl.CrossCoreSyncMode.INTER_BLOCK,
            )
            beat_count = (
                2 * (N // num_cores)
                + (2 * (N % num_cores) + num_cores - 1 - core_id) // num_cores
            )
            for tile in pl.range(qb_tiles):
                tile_row = tile * qb_m
                rows_full = pl.min(qb_m, t_live - tile_row)
                pl.set_validshape(qr_l1.current(), [rows_full, R])
                pl.load(qr_l1.current(), qr, [tile_row, 0])
                sqk = sq_k.next()
                pl.set_validshape(sqk, [rows_full, SQ_ALL_B])
                pl.load(sqk, descale_qr, [tile_row, 0, 0], order=[0, 1])
                for klocal in pl.range(beat_count):
                    beat = tile * beat_count + klocal
                    hb = _qb_head_block(klocal, core_id, num_cores)
                    _qb_beat(
                        qr_l1,
                        sq_k,
                        b_nz,
                        b_zn,
                        sw_k,
                        l0a,
                        l0b,
                        scale_a_l0,
                        scale_b_l0,
                        q_acc,
                        cv_ub,
                        cv_hi,
                        bfull_w,
                        bfull_r,
                        descale_wqb,
                        wqb,
                        hb * BN_B,
                        beat,
                        klocal,
                        beat_count,
                        qb_tiles,
                        rows_full,
                        hdepth,
                    )

    with pl.section_vector():
        sub = pl.get_subblock_idx()
        # ---- A2 UB tiles ----
        qa_row = pl.make_tile_group(
            type=pl.TileType(
                shape=[1, QR_PAD], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
            ),
            addrs=UB_QA_ROW,
            mutex_ids=[0],
        )
        gamma_qr = pl.make_tile_group(
            type=pl.TileType(
                shape=[1, QR_PAD], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
            ),
            addrs=UB_GAMMA_QR,
            mutex_ids=[1],
        )
        qr_payload = pl.make_tile_group(
            type=pl.TileType(
                shape=[1, R], dtype=pl.DT_UINT8, target_memory=pl.MemorySpace.Vec
            ),
            addrs=UB_QR_PAYLOAD,
            mutex_ids=[2],
        )
        qr_norm_tile = pl.make_tile_group(
            type=pl.TileType(
                shape=[1, R], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Vec
            ),
            addrs=UB_QR_NORM,
            mutex_ids=[18],
        )
        exp_tile = pl.make_tile_group(
            type=pl.TileType(
                shape=[1, VL], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec
            ),
            addrs=UB_EXP,
            mutex_ids=[3],
        )
        scale_u8 = pl.make_tile_group(
            type=pl.TileType(
                shape=[1, VL], dtype=pl.DT_UINT8, target_memory=pl.MemorySpace.Vec
            ),
            addrs=UB_SCALE_U8,
            mutex_ids=[4],
        )
        kv_row = pl.make_tile_group(
            type=pl.TileType(
                shape=[1, D], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
            ),
            addrs=UB_KV_ROW,
            mutex_ids=[5],
        )
        kv_bf16 = pl.make_tile_group(
            type=pl.TileType(
                shape=[1, D], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Vec
            ),
            addrs=UB_KV_ROW,
            mutex_ids=[5],
        )
        gamma_kv = pl.make_tile_group(
            type=pl.TileType(
                shape=[1, D], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
            ),
            addrs=UB_GAMMA_KV,
            mutex_ids=[6],
        )
        kvb = pl.make_tile_group(
            type=pl.TileType(
                shape=[1, KV_RECORD_BYTES],
                dtype=pl.DT_UINT8,
                target_memory=pl.MemorySpace.Vec,
            ),
            addrs=UB_KVB,
            mutex_ids=[7],
        )
        kvb_scale = pl.make_tile_group(
            type=pl.TileType(
                shape=[1, KV_QUANT_GROUPS],
                dtype=pl.DT_BF16,
                target_memory=pl.MemorySpace.Vec,
            ),
            addrs=UB_KVB + D,
            mutex_ids=[7],
        )
        cos_row = pl.make_tile_group(
            type=pl.TileType(
                shape=[1, DR], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
            ),
            addrs=UB_COS_ROW,
            mutex_ids=[8],
        )
        sin_row = pl.make_tile_group(
            type=pl.TileType(
                shape=[1, DR], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
            ),
            addrs=UB_SIN_ROW,
            mutex_ids=[9],
        )
        # ---- B-epi UB tiles ----
        cos_ub = pl.make_tile_group(
            type=pl.TileType(
                shape=[ROWS_VEC, DR], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
            ),
            addrs=cos_base,
            mutex_ids=[12],
        )
        sin_ub = pl.make_tile_group(
            type=pl.TileType(
                shape=[ROWS_VEC, DR], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
            ),
            addrs=sin_base,
            mutex_ids=[13],
        )
        cos_ub2 = pl.make_tile_group(  # noqa: F841
            type=pl.TileType(
                shape=[ROWS_VEC, DR], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
            ),
            addrs=UB_COS_UB2,
            mutex_ids=[14],
        )
        sin_ub2 = pl.make_tile_group(  # noqa: F841
            type=pl.TileType(
                shape=[ROWS_VEC, DR], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
            ),
            addrs=UB_SIN_UB2,
            mutex_ids=[15],
        )
        # ---- L1 split-K merge tiles (decode-only gate) ----
        qa_row2 = pl.make_tile_group(  # noqa: F841
            type=pl.TileType(
                shape=[1, QR_PAD], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
            ),
            addrs=UB_QA_ROW2,
            mutex_ids=[16],
        )
        kv_row2 = pl.make_tile_group(  # noqa: F841
            type=pl.TileType(
                shape=[1, D], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
            ),
            addrs=UB_KV_ROW2,
            mutex_ids=[17],
        )
        kv_bf16_2 = pl.make_tile_group(  # noqa: F841
            type=pl.TileType(
                shape=[1, D], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Vec
            ),
            addrs=UB_KV_ROW2,
            mutex_ids=[17],
        )
        # ---- P1: preloaded A2 cos/sin rows (decode task-split domain only) ----
        cos_pre = pl.make_tile_group(
            type=pl.TileType(
                shape=[1, DR], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
            ),
            addrs=[UB_COS_PRE + k * UB_PRE_STRIDE for k in range(KV_PRE)],
            mutex_ids=list(COS_PRE_MUTEX),
        )
        sin_pre = pl.make_tile_group(
            type=pl.TileType(
                shape=[1, DR], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
            ),
            addrs=[UB_SIN_PRE + k * UB_PRE_STRIDE for k in range(KV_PRE)],
            mutex_ids=list(SIN_PRE_MUTEX),
        )

        # rK (L2): gamma_qr/gamma_kv are kernel INPUTS (no A1 dependency) — load
        # them BEFORE barrier1 so the GM reads overlap the barrier wait instead of
        # sitting on A2's critical path.
        pl.set_validshape(gamma_qr.current(), [1, R])
        pl.load(gamma_qr.current(), gamma_qr_gm, [0, 0])
        pl.set_validshape(gamma_kv.current(), [1, D])
        pl.load(gamma_kv.current(), gamma_kv_gm, [0, 0])

        worker = core_id * pl.get_subblock_num() + sub
        n_aiv = num_cores * pl.get_subblock_num()
        # P1: first KV task id of this AIV's stripe (tasks ascend; QR == task <
        # t_live, so every stripe is [QR..., KV...] and kv0 is the first KV hit).
        kv0 = worker + ((t_live - worker + n_aiv - 1) // n_aiv) * n_aiv

        # P1: preload the cos/sin rows of the first KV_PRE KV tasks while Cube
        # still runs A1 (Vector idle window before barrier1).  Gate == the A2
        # task-split arm below (SK gate OFF and n_tiles<=2), so SK/prefill are
        # untouched.  Slot k holds row kv0 + k*n_aiv - t_live; the consumer's
        # `task < 2*t_live` guard matches the `prow < t_live` load guard, so an
        # unloaded slot is never read.
        if n_tiles <= 2:
            for k in pl.range(KV_PRE):
                prow = kv0 + k * n_aiv - t_live
                if prow < t_live:
                    pl.set_validshape(cos_pre[k], [1, DR])
                    pl.load(cos_pre[k], rope_cos, [prow, 0])
                    pl.set_validshape(sin_pre[k], [1, DR])
                    pl.load(sin_pre[k], rope_sin, [prow, 0])

        # ---------------- barrier1 ----------------
        pl.system.bar_all()
        pl.system.set_cross_core(pipe=pl.PipeType.MTE3, event_id=9)
        pl.system.wait_cross_core(pipe=pl.PipeType.S, event_id=15)

        # All shapes publish QR, then overlap KV with QB.
        for row in pl.range(worker, t_live, n_aiv):
            # ---- QR ----
            pl.set_validshape(qa_row.current(), [1, R])
            pl.load(qa_row.current(), ws_qa, [row, 0])
            pl.set_validshape(qr_payload.current(), [1, R])
            qr_row_vf(
                qa_row.current(),
                gamma_qr.current(),
                qr_payload.current(),
                qr_norm_tile.current(),
                QrNorm,
                exp_tile.current(),
                scale_u8.current(),
                tiling.norm_eps,
            )
            pl.set_validshape(qr_payload.current(), [1, R])
            pl.store(qr_u8, qr_payload.current(), [row, 0])
            if QrNorm == 1:
                pl.set_validshape(qr_norm_tile.current(), [1, R])
                pl.store(qr_norm_gm, qr_norm_tile.current(), [row, 0])
            pl.set_validshape(scale_u8.current(), [1, QR_GROUPS])
            pl.store(dqr_u8, scale_u8.current(), [row, 0])
        pl.system.bar_all()
        pl.system.set_cross_core(pipe=pl.PipeType.MTE3, event_id=7)
        if n_tiles <= 2:
            for k in pl.range(KV_PRE):
                task = kv0 + k * n_aiv
                if task < 2 * t_live:
                    # ---- KV (preloaded cos/sin) ----
                    row = task - t_live
                    pl.set_validshape(kv_row.current(), [1, D])
                    pl.load(kv_row.current(), ws_kv, [row, 0])
                    kv_row_vf(
                        kv_row.current(),
                        gamma_kv.current(),
                        cos_pre[k],
                        sin_pre[k],
                        kv_bf16.current(),
                        tiling.norm_eps,
                    )
                    kv_compress_row_vf(
                        kv_bf16.current(), kvb.current(), kvb_scale.current()
                    )
                    slot = pl.getval(cache_index, row)
                    if slot >= 0 and slot < cache_rows:
                        pl.set_validshape(kvb.current(), [1, KV_RECORD_BYTES])
                        page = slot // block_size
                        row_offset = (slot % block_size) * row_stride
                        pl.store(kv_cache_pages, kvb.current(), [page, row_offset])
            for task in pl.range(kv0 + KV_PRE * n_aiv, 2 * t_live, n_aiv):
                # ---- KV (streamed cos/sin) ----
                row = task - t_live
                pl.set_validshape(kv_row.current(), [1, D])
                pl.load(kv_row.current(), ws_kv, [row, 0])
                pl.set_validshape(cos_row.current(), [1, DR])
                pl.load(cos_row.current(), rope_cos, [row, 0])
                pl.set_validshape(sin_row.current(), [1, DR])
                pl.load(sin_row.current(), rope_sin, [row, 0])
                kv_row_vf(
                    kv_row.current(),
                    gamma_kv.current(),
                    cos_row.current(),
                    sin_row.current(),
                    kv_bf16.current(),
                    tiling.norm_eps,
                )
                kv_compress_row_vf(
                    kv_bf16.current(), kvb.current(), kvb_scale.current()
                )
                slot = pl.getval(cache_index, row)
                if slot >= 0 and slot < cache_rows:
                    pl.set_validshape(kvb.current(), [1, KV_RECORD_BYTES])
                    page = slot // block_size
                    row_offset = (slot % block_size) * row_stride
                    pl.store(kv_cache_pages, kvb.current(), [page, row_offset])
        else:
            for row in pl.range(worker, t_live, n_aiv):
                # ---- KV ----
                pl.set_validshape(kv_row.current(), [1, D])
                pl.load(kv_row.current(), ws_kv, [row, 0])
                pl.set_validshape(cos_row.current(), [1, DR])
                pl.load(cos_row.current(), rope_cos, [row, 0])
                pl.set_validshape(sin_row.current(), [1, DR])
                pl.load(sin_row.current(), rope_sin, [row, 0])
                kv_row_vf(
                    kv_row.current(),
                    gamma_kv.current(),
                    cos_row.current(),
                    sin_row.current(),
                    kv_bf16.current(),
                    tiling.norm_eps,
                )
                kv_compress_row_vf(
                    kv_bf16.current(), kvb.current(), kvb_scale.current()
                )
                slot = pl.getval(cache_index, row)
                if slot >= 0 and slot < cache_rows:
                    pl.set_validshape(kvb.current(), [1, KV_RECORD_BYTES])
                    page = slot // block_size
                    row_offset = (slot % block_size) * row_stride
                    pl.store(kv_cache_pages, kvb.current(), [page, row_offset])

        pl.system.bar_all()

        # A2 aliases the last FP32 slot: release FIX only after A2 retires.
        pl.system.set_cross_core(pipe=pl.PipeType.MTE3, event_id=EV_HEAD_READY)
        if BigM == 1:
            _qb_big_vector(q2d, rope_cos, rope_sin, t_live, core_id, num_cores, sub)
        elif WideM == 1 or WqbW4 == 1:
            _qb_wide_vector(
                q2d, rope_cos, rope_sin, t_live, core_id, num_cores, sub, wqb
            )
        else:
            beat_count = (
                2 * (N // num_cores)
                + (2 * (N % num_cores) + num_cores - 1 - core_id) // num_cores
            )
            handoff_count = qb_tiles * beat_count
            for tile in pl.range(qb_tiles):
                rows_full = pl.min(qb_m, t_live - tile * qb_m)
                half = (rows_full + 31) // 32 * 16
                rows = pl.max(0, pl.min(half, rows_full - sub * half))
                ro = tile * qb_m + sub * half
                if rows > 0:
                    pl.set_validshape(cos_ub.current(), [rows, DR])
                    pl.set_validshape(sin_ub.current(), [rows, DR])
                    pl.load(cos_ub.current(), rope_cos, [ro, 0])
                    pl.load(sin_ub.current(), rope_sin, [ro, 0])
                for beat in pl.range(beat_count):
                    hi = tile * beat_count + beat
                    ring_slot = hi % hdepth
                    slot = cv_ub[ring_slot]
                    qt = q_out[ring_slot]
                    hb = _qb_head_block(beat, core_id, num_cores)
                    pl.set_validshape(slot, [rows, BN_B])
                    pl.set_validshape(qt, [rows, BN_B])
                    pl.system.wait_cross_core(
                        pipe=pl.PipeType.V, event_id=EV_READY + ring_slot
                    )
                    if rows > 0:
                        if hb % HEAD_BLOCKS == 1:
                            q_rope_bf16_vf(
                                slot, qt, cos_ub.current(), sin_ub.current(), rows
                            )
                        else:
                            q_bf16_vf(slot, qt, rows)
                        pl.store(q2d, qt, [ro, hb * BN_B])
                    if hi + hdepth < handoff_count:
                        pl.system.set_cross_core(
                            pipe=pl.PipeType.V, event_id=EV_FREE + ring_slot
                        )


# ---- fused B (T <= 128 single tile): 10-slot ring, 2-task lookahead ----
W4_FUSED_SLOTS = 5
W4_FUSED_RING_SLOTS = (0x16000, 0x1E000, 0x26000, 0x2E000, 0x36000)


def _w4_fused_produce_hb(wqb, pk, pkz, cv, ring, hb, slice0, sub):
    """Decode one (head,block) band's NK_B K0 slices into the shared L1 ring.

    Runs on both AIV subcores of the block, one beat ahead of the Cube consumer.
    Each subcore decodes half of every K0 slice (sub0: chunks c=0,1 i.e. K32
    rows 0..3; sub1: c=2,3 i.e. rows 4..7), so its four K32 rows are contiguous
    in the grid and arrive in one 8 KB descriptor, and the Cube's single
    INTRA_BLOCK wait only fires when both halves have landed.  ``buf`` rotates
    the WQB_W4_PK_DEPTH pk slots per slice so up to three loads queue ahead
    of the decodes.  The first WQB_W4_SLOTS slices of the whole task are written without a FREE
    wait (the ring starts empty); later slices wait for the Cube's release.
    """
    k_row = _w4_original_wqb_w4_col0(hb)
    grid = pl.make_tensor(
        pl.make_ptr(wqb, dtype=pl.DT_UINT8),
        [W4_WQB_W4_GRID_ROWS, W4_WQB_W4_GRID_PITCH],
        dtype=pl.DT_UINT8,
    )
    # Software pipeline: keep PK_DEPTH-1 packed slices in flight so the MTE2
    # latency of slice i+pref hides behind the decodes of i..i+pref-1.  The
    # in-place chunk-1 expansion reuses slice i's slot only after its decode,
    # and pref uses a different modulo slot, so the prefetch never races it.
    pref = W4_WQB_W4_PK_DEPTH - 1
    for kk in pl.range(pref):
        if sub == 0 and slice0 == 0 and kk == 2:
            pl.system.sync_dst(
                set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.MTE2, event_id=3
            )
        _w4_original_qb_w4_load_slice(
            grid, pk, k_row, kk, sub, (slice0 + kk) % W4_WQB_W4_PK_DEPTH
        )
    for kk in pl.range(W4_NK_B):
        idx = slice0 + kk
        slot = idx % W4_FUSED_SLOTS
        if idx >= W4_FUSED_SLOTS:
            pl.system.wait_cross_core(pipe=pl.PipeType.MTE3, event_id=W4_WQB_W4_EV_FREE)
        _w4_original_qb_w4_extract_slice(
            pk, pkz, cv, ring, slot, kk, sub, idx % W4_WQB_W4_PK_DEPTH
        )
        pl.system.set_cross_core(pipe=pl.PipeType.MTE3, event_id=W4_WQB_W4_EV_READY)
        if kk + pref < W4_NK_B:
            _w4_original_qb_w4_load_slice(
                grid, pk, k_row, kk + pref, sub, (idx + pref) % W4_WQB_W4_PK_DEPTH
            )


def _w4_fused_beat_w4(
    qr_l1,
    sq_k,
    sw_k,
    l0a,
    l0b,
    scale_a_l0,
    scale_b_l0,
    q_acc,
    cv_ub,
    descale_wqb,
    ring_zn,
    col0,
    beat,
    rows_full,
    slice0,
):
    """One QB (head,col-block) output from L1-decoded W4A8 weights.

    Same MXFP8 K-loop and CV hand-off as ``_qb_beat``; only the B window source
    differs: the slot is produced by the Vector section (both AIVs) and gated by
    a per-slot READY/FREE pair instead of a GM load.
    """
    rows_r = (rows_full + 31) // 32 * 32
    swk = sw_k.next()
    pl.set_validshape(swk, [W4_SQ_ALL_B, W4_BN_B])
    pl.load(swk, descale_wqb, [col0, 0, 0], order=[1, 0])
    for kk in pl.range(W4_NK_B):
        slot = (slice0 + kk) % W4_FUSED_SLOTS
        pl.system.wait_cross_core(pipe=pl.PipeType.MTE1, event_id=W4_WQB_W4_EV_READY)
        la = l0a.next()
        pl.set_validshape(la, [rows_r, W4_K0])
        pl.move(la, qr_l1.current(), offset=[0, kk * W4_K0])
        lb = l0b.next()
        pl.move(lb, ring_zn[slot])
        pl.system.set_cross_core(pipe=pl.PipeType.MTE1, event_id=W4_WQB_W4_EV_FREE)
        sa = scale_a_l0.next()
        pl.move(sa, sq_k.current(), offset=[0, kk * W4_SK0])
        sb = scale_b_l0.next()
        pl.move(sb, swk, offset=[kk * W4_SK0, 0])
        if kk == 0:
            pl.matmul_mx(q_acc[beat % 2], la, lb, sa, sb)
        else:
            pl.matmul_mx_acc(q_acc[beat % 2], q_acc[beat % 2], la, lb, sa, sb)
    pl.set_validshape(q_acc[beat % 2], [rows_r, W4_BN_B])
    if beat >= 2:
        pl.system.wait_cross_core(pipe=pl.PipeType.FIX, event_id=W4_EV_FREE + beat % 2)
    slot = cv_ub[beat % 2]
    pl.set_validshape(slot, [rows_r // 2, W4_BN_B])
    pl.move(slot, q_acc[beat % 2], acc_to_vec_mode=pl.AccToVecMode.DualModeSplitM)
    pl.system.set_cross_core(pipe=pl.PipeType.FIX, event_id=W4_EV_READY + beat % 2)


def _w4_fused_beat_step(
    qr_l1,
    sq_k,
    sw_k,
    l0a,
    l0b,
    scale_a_l0,
    scale_b_l0,
    q_acc,
    cv_ub,
    descale_wqb,
    ring,
    qr,
    descale_qr,
    wu,
    core_id,
    num_cores,
    t_live,
):
    klocal = (wu - core_id) // num_cores
    hb = wu % (W4_N * W4_HEAD_BLOCKS)
    col0 = (hb // W4_HEAD_BLOCKS) * W4_D + (hb % W4_HEAD_BLOCKS) * W4_BN_B
    tile = wu // (W4_N * W4_HEAD_BLOCKS)
    tile_row = tile * W4_BASE_M
    rows_full = pl.min(W4_BASE_M, t_live - tile_row)
    prev_tile = (wu - num_cores) // (W4_N * W4_HEAD_BLOCKS)
    if klocal == 0 or tile != prev_tile:
        pl.set_validshape(qr_l1.current(), [rows_full, W4_R])
        pl.load(qr_l1.current(), qr, [tile_row, 0])
        sq1 = sq_k.next()
        pl.set_validshape(sq1, [rows_full, W4_SQ_ALL_B])
        pl.load(sq1, descale_qr, [tile_row, 0, 0], order=[0, 1])
    _w4_fused_beat_w4(
        qr_l1,
        sq_k,
        sw_k,
        l0a,
        l0b,
        scale_a_l0,
        scale_b_l0,
        q_acc,
        cv_ub,
        descale_wqb,
        ring,
        col0,
        klocal,
        rows_full,
        klocal * W4_NK_B,
    )


def _w4_fused_epi_produce_step(
    wqb,
    pk,
    pkz,
    cv,
    prod,
    cv_ub,
    q_bf16,
    q2d,
    cos_ub,
    sin_ub,
    rope_cos,
    rope_sin,
    wu,
    core_id,
    num_cores,
    t_live,
    n_tiles,
):
    sub = pl.get_subblock_idx()
    klocal = (wu - core_id) // num_cores
    hb = wu % (W4_N * W4_HEAD_BLOCKS)
    col0 = (hb // W4_HEAD_BLOCKS) * W4_D + (hb % W4_HEAD_BLOCKS) * W4_BN_B
    tile = wu // (W4_N * W4_HEAD_BLOCKS)
    tile_row = tile * W4_BASE_M
    rows_full = pl.min(W4_BASE_M, t_live - tile_row)
    rows_vec = ((rows_full + 31) // 32 * 32) // 2
    ro = tile_row + sub * rows_vec
    store_rows = pl.min(rows_vec, pl.max(t_live - ro, 0))
    prev_tile = (wu - num_cores) // (W4_N * W4_HEAD_BLOCKS)
    total = W4_N * W4_HEAD_BLOCKS
    if klocal == 0:
        _w4_fused_produce_hb(wqb, pk, pkz, cv, prod, core_id % total, 0, sub)

    nxt = wu + num_cores
    if nxt < n_tiles * total:
        _w4_fused_produce_hb(
            wqb,
            pk,
            pkz,
            cv,
            prod,
            nxt % total,
            ((nxt - core_id) // num_cores) * W4_NK_B,
            sub,
        )
    if klocal == 0 or tile != prev_tile:
        pl.set_validshape(cos_ub.current(), [store_rows, W4_DR])
        pl.set_validshape(sin_ub.current(), [store_rows, W4_DR])
        pl.load(cos_ub.current(), rope_cos, [ro, 0])
        pl.load(sin_ub.current(), rope_sin, [ro, 0])
    _w4_original_q_epi_beat(
        cv_ub,
        q_bf16,
        q2d,
        cos_ub,
        sin_ub,
        ro,
        store_rows,
        rows_vec,
        col0,
        klocal,
        (wu % W4_HEAD_BLOCKS) == W4_HEAD_BLOCKS - 1,
    )


def _attn_prologue_w4_fused_impl(
    x_ptr: pl.Ptr[pl.DT_FP8E4M3FN],
    wqa_ptr: pl.Ptr[pl.DT_FP8E4M3FN],
    wqb_ptr: pl.Ptr[pl.DT_UINT8],
    wkv_ptr: pl.Ptr[pl.DT_FP8E4M3FN],
    descale_x_ptr: pl.Ptr[pl.DT_FP8E8M0],
    descale_wqa_ptr: pl.Ptr[pl.DT_FP8E8M0],
    descale_wqb_ptr: pl.Ptr[pl.DT_FP8E8M0],
    descale_wkv_ptr: pl.Ptr[pl.DT_FP8E8M0],
    norm_weight_qr_ptr: pl.Ptr[pl.DT_FP32],
    norm_weight_kv_ptr: pl.Ptr[pl.DT_FP32],
    rope_sin_ptr: pl.Ptr[pl.DT_FP32],
    rope_cos_ptr: pl.Ptr[pl.DT_FP32],
    cache_index_ptr: pl.Ptr[pl.DT_INT64],
    kv_cache_ptr: pl.Ptr[pl.DT_UINT8],
    qr_norm_ptr: pl.Ptr[pl.DT_BF16],
    q_ptr: pl.Ptr[pl.DT_BF16],
    qr_ptr: pl.Ptr[pl.DT_FP8E4M3FN],
    descale_qr_ptr: pl.Ptr[pl.DT_FP8E8M0],
    workspace: pl.Ptr[pl.DT_UINT8],
    tiling: AttnProloguePyptoTiling,
):
    """Fused W4 path for one 128-row tile; selected by the W4Fused key bit.

    In B the Cube consumes decoded weight slices from an L1 ring that the two
    AIVs of the block produce, one unit ahead, through READY/FREE credits.
    """
    t_live = tiling.t
    n_tiles = (t_live + W4_BASE_M - 1) // W4_BASE_M
    num_cores = pl.get_block_num()
    core_id = pl.get_block_idx() // pl.get_subblock_num()
    # Weight L2 policy is a tiling-key constant (see AttnProloguePyptoTilingKey):
    # W8 keeps the one-tile boundary; W4 extends it to the two-tile QB pair.
    # Split-T relies on one core owning whole tiles. On a 28-core device a
    # 32-tile workload is badly imbalanced; use distributed-B until the tile
    # count is a multiple of the grid or large enough to amortize the tail.
    split_t = (n_tiles >= W4_SPLIT_T_TILES) and (
        n_tiles % num_cores == 0 or n_tiles >= 4 * num_cores
    )
    cache_rows = tiling.cache_rows
    block_size = tiling.block_size
    block_stride = tiling.block_stride
    row_stride = tiling.row_stride
    ws_qa = pl.make_tensor(workspace, [tiling.ws_rows, W4_R], dtype=pl.DT_FP32)
    ws_kv = pl.make_tensor(
        pl.addptr(workspace, tiling.ws_rows * W4_R * 4),
        [tiling.ws_rows, W4_D],
        dtype=pl.DT_FP32,
    )

    # GM operands arrive as raw pointers (epilogue house style); wrap them into
    # the typed views the body consumes.  The local names match the old typed
    # parameter declarations, so every load/store below stays unchanged.  The
    # NZ weights pass their physical layout to make_tensor; everything else is
    # a plain row-major view.
    x = pl.make_tensor(x_ptr, [t_live, W4_H], dtype=pl.DT_FP8E4M3FN)
    wqa = pl.make_tensor(
        wqa_ptr, [W4_R, W4_H], dtype=pl.DT_FP8E4M3FN, layout=pl.NZ
    )
    wkv = pl.make_tensor(
        wkv_ptr, [W4_D, W4_H], dtype=pl.DT_FP8E4M3FN, layout=pl.NZ
    )
    descale_x = pl.make_tensor(
        descale_x_ptr, [t_live, W4_H // 64, 2], dtype=pl.DT_FP8E8M0
    )
    descale_wqa = pl.make_tensor(
        descale_wqa_ptr, [W4_R, W4_H // 64, 2], dtype=pl.DT_FP8E8M0
    )
    descale_wqb = pl.make_tensor(
        descale_wqb_ptr, [W4_N * W4_D, W4_R // 64, 2], dtype=pl.DT_FP8E8M0
    )
    descale_wkv = pl.make_tensor(
        descale_wkv_ptr, [W4_D, W4_H // 64, 2], dtype=pl.DT_FP8E8M0
    )
    rope_sin = pl.make_tensor(rope_sin_ptr, [t_live, W4_DR], dtype=pl.DT_FP32)
    rope_cos = pl.make_tensor(rope_cos_ptr, [t_live, W4_DR], dtype=pl.DT_FP32)
    cache_index = pl.make_tensor(cache_index_ptr, [t_live], dtype=pl.DT_INT64)
    qr = pl.make_tensor(qr_ptr, [t_live, W4_R], dtype=pl.DT_FP8E4M3FN)
    descale_qr = pl.make_tensor(
        descale_qr_ptr, [t_live, W4_R // 64, 2], dtype=pl.DT_FP8E8M0
    )
    # 2-D views of higher-rank GM tensors (no data moved)
    q2d = pl.make_tensor(q_ptr, [t_live, W4_N * W4_D])
    qr_u8 = pl.make_tensor(qr_ptr, [t_live, W4_R], dtype=pl.DT_UINT8)
    qr_norm_gm = pl.make_tensor(qr_norm_ptr, [t_live, W4_R], dtype=pl.DT_BF16)
    dqr_u8 = pl.make_tensor(descale_qr_ptr, [t_live, W4_QR_GROUPS], dtype=pl.DT_UINT8)
    kv_cache_pages = pl.make_tensor(
        kv_cache_ptr, [cache_rows // block_size, block_stride], dtype=pl.DT_UINT8
    )
    gamma_qr_gm = pl.make_tensor(norm_weight_qr_ptr, [1, W4_R])
    gamma_kv_gm = pl.make_tensor(norm_weight_kv_ptr, [1, W4_D])
    # wqb arrives as an untyped carrier: the tiling key picks the view.
    # W8A8: FP8 E4M3 NZ weight [N*D,R].  W4A8: the packed-grid UINT8 carrier is
    # read through raw byte addresses by the Vector producer, so the FP8 view
    # below is simply unused (WqbW4==1 folds the W8 branches away).
    wqb_fp8 = pl.make_tensor(
        wqb_ptr, [W4_N * W4_D, W4_R], dtype=pl.DT_FP8E4M3FN, layout=pl.NZ
    )
    wqb_w4 = wqb_ptr  # noqa: F841  raw W4 grid carrier [R/32, N*D*16] (W8 uses wqb_fp8)
    w4_grid = pl.make_tensor(
        wqb_ptr, [W4_WQB_W4_GRID_ROWS, W4_WQB_W4_GRID_PITCH], dtype=pl.DT_UINT8
    )

    # cross-section handoff buffer (touched by BOTH sections) -> declared outside
    cv_ub = pl.make_tile_group(
        type=pl.TileType(
            shape=[W4_ROWS_VEC, W4_BN_B],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Vec,
        ),
        addrs=[W4_UB_CV0, W4_UB_CV1],
        mutex_ids=[14, 15],
    )

    # =================== CUBE SECTION ===================
    with pl.section_cube():
        # ---- L1 tiles ----
        a_l1 = pl.make_tile_group(
            type=pl.TileType(
                shape=[W4_BASE_M, W4_K0],
                dtype=pl.DT_FP8E4M3FN,
                target_memory=pl.MemorySpace.Mat,
                layout=pl.NZ,
                valid_shape=[-1, -1],
                compact=1,
            ),
            addrs=[W4_L1_A_L1, W4_L1_A_L1 + W4_L0_SLOT],
            mutex_ids=[0, 1],
        )
        sa_l1 = pl.make_tile_group(
            type=pl.TileType(
                shape=[W4_BASE_M, W4_SQ_ALL_A],
                dtype=pl.DT_FP8E8M0,
                target_memory=pl.MemorySpace.Mat,
                layout=pl.ZZ,
                valid_shape=[-1, -1],
            ),
            addrs=[W4_L1_SA_L1, W4_L1_SA_L1_2],
            mutex_ids=[2, 27],
        )
        b_nz = pl.make_tile_group(
            type=pl.TileType(
                shape=[W4_BN_A, W4_K0],
                dtype=pl.DT_FP8E4M3FN,
                target_memory=pl.MemorySpace.Mat,
                layout=pl.NZ,
                valid_shape=[-1, -1],
                compact=1,
            ),
            addrs=[
                W4_L1_B_NZ,
                W4_L1_B_NZ + W4_L0_SLOT,
                W4_L1_B_NZ2,
                W4_L1_B_NZ2 + W4_L0_SLOT,
            ],
            mutex_ids=[3, 4, 22, 23],
        )
        b_zn = pl.make_tile_group(
            type=pl.TileType(
                shape=[W4_K0, W4_BN_A],
                dtype=pl.DT_FP8E4M3FN,
                target_memory=pl.MemorySpace.Mat,
                layout=pl.ZN,
                valid_shape=[-1, -1],
                compact=1,
            ),
            addrs=[
                W4_L1_B_NZ,
                W4_L1_B_NZ + W4_L0_SLOT,
                W4_L1_B_NZ2,
                W4_L1_B_NZ2 + W4_L0_SLOT,
            ],
            mutex_ids=[3, 4, 22, 23],
        )
        sb_l1 = pl.make_tile_group(
            type=pl.TileType(
                shape=[W4_SQ_ALL_A, W4_BN_A],
                dtype=pl.DT_FP8E8M0,
                target_memory=pl.MemorySpace.Mat,
                layout=pl.NN,
                valid_shape=[-1, -1],
            ),
            addrs=[W4_L1_SB_L1, W4_L1_SB_L1 + W4_SQ_ALL_A * W4_BN_A],
            mutex_ids=[5, 25],
        )
        qr_l1 = pl.make_tile_group(
            type=pl.TileType(
                shape=[W4_BASE_M, W4_R],
                dtype=pl.DT_FP8E4M3FN,
                target_memory=pl.MemorySpace.Mat,
                layout=pl.NZ,
                valid_shape=[-1, -1],
            ),
            addrs=W4_L1_QR_L1,
            mutex_ids=[6],
        )
        sq_k = pl.make_tile_group(
            type=pl.TileType(
                shape=[W4_BASE_M, W4_SQ_ALL_B],
                dtype=pl.DT_FP8E8M0,
                target_memory=pl.MemorySpace.Mat,
                layout=pl.ZZ,
                valid_shape=[-1, -1],
            ),
            addrs=[W4_L1_SQ_K, W4_L1_SQ_K2],
            mutex_ids=[7, 28],
        )
        sw_k = pl.make_tile_group(
            type=pl.TileType(
                shape=[W4_SQ_ALL_B, W4_BN_B],
                dtype=pl.DT_FP8E8M0,
                target_memory=pl.MemorySpace.Mat,
                layout=pl.NN,
                valid_shape=[-1, -1],
            ),
            addrs=[W4_L1_SW_K, W4_L1_SW_K2],
            mutex_ids=[8, 26],
        )
        # B 2-tile pair: full (head,block) Wqb block resident in L1.  Overlaid on
        # the A1 L1 region; A1 is complete before barrier2, B starts after it.
        qr_pair = pl.make_tile_group(  # noqa: F841
            type=pl.TileType(
                shape=[W4_BASE_M, W4_R],
                dtype=pl.DT_FP8E4M3FN,
                target_memory=pl.MemorySpace.Mat,
                layout=pl.NZ,
                valid_shape=[-1, -1],
            ),
            addrs=[W4_L1_QR_L1, W4_L1_QR1],
            mutex_ids=[6, 31],
        )
        sqk0 = pl.make_tile_group(  # noqa: F841
            type=pl.TileType(
                shape=[W4_BASE_M, W4_SQ_ALL_B],
                dtype=pl.DT_FP8E8M0,
                target_memory=pl.MemorySpace.Mat,
                layout=pl.ZZ,
                valid_shape=[-1, -1],
            ),
            addrs=W4_L1_SQK0,
            mutex_ids=[7],
        )
        sqk1 = pl.make_tile_group(  # noqa: F841
            type=pl.TileType(
                shape=[W4_BASE_M, W4_SQ_ALL_B],
                dtype=pl.DT_FP8E8M0,
                target_memory=pl.MemorySpace.Mat,
                layout=pl.ZZ,
                valid_shape=[-1, -1],
            ),
            addrs=W4_L1_SQK1,
            mutex_ids=[28],
        )
        wb5 = pl.make_tile_group(  # noqa: F841
            type=pl.TileType(
                shape=[W4_BN_B, W4_K0],
                dtype=pl.DT_FP8E4M3FN,
                target_memory=pl.MemorySpace.Mat,
                layout=pl.NZ,
                valid_shape=[-1, -1],
            ),
            addrs=[
                W4_L1_WBLK,
                W4_L1_WBLK + W4_L0_SLOT,
                W4_L1_WBLK + 2 * W4_L0_SLOT,
                0x68000,
                0x70000,
            ],
            mutex_ids=[3, 4, 22, 23, 29],
        )
        wb5_zn = pl.make_tile_group(  # noqa: F841
            type=pl.TileType(
                shape=[W4_K0, W4_BN_B],
                dtype=pl.DT_FP8E4M3FN,
                target_memory=pl.MemorySpace.Mat,
                layout=pl.ZN,
                valid_shape=[-1, -1],
            ),
            addrs=[
                W4_L1_WBLK,
                W4_L1_WBLK + W4_L0_SLOT,
                W4_L1_WBLK + 2 * W4_L0_SLOT,
                0x68000,
                0x70000,
            ],
            mutex_ids=[3, 4, 22, 23, 29],
        )
        swblk = pl.make_tile_group(  # noqa: F841
            type=pl.TileType(
                shape=[W4_SQ_ALL_B, W4_BN_B],
                dtype=pl.DT_FP8E8M0,
                target_memory=pl.MemorySpace.Mat,
                layout=pl.NN,
                valid_shape=[-1, -1],
            ),
            addrs=W4_L1_SWBLK,
            mutex_ids=[8],
        )
        # ---- L0 tiles (shared by A1 and B: identical shapes) ----
        l0a = pl.make_tile_group(
            type=pl.TileType(
                shape=[W4_BASE_M, W4_K0],
                dtype=pl.DT_FP8E4M3FN,
                target_memory=pl.MemorySpace.Left,
                layout=pl.NZ,
            ),
            addrs=W4_L0A_BASE,
            mutex_ids=[9, 10],
        )
        l0b = pl.make_tile_group(
            type=pl.TileType(
                shape=[W4_K0, W4_BN_A],
                dtype=pl.DT_FP8E4M3FN,
                target_memory=pl.MemorySpace.Right,
                layout=pl.ZN,
            ),
            addrs=W4_L0B_BASE,
            mutex_ids=[11, 12],
        )
        scale_a_l0 = pl.make_tile_group(
            type=pl.TileType(
                shape=[W4_BASE_M, W4_SK0],
                dtype=pl.DT_FP8E8M0,
                target_memory=pl.MemorySpace.ScaleLeft,
                layout=pl.ZZ,
            ),
            addrs=[W4_L0MX_BASE, W4_L0MX_BASE + (W4_L0_SLOT >> 4)],
            mutex_ids=[13, 16],
        )
        scale_b_l0 = pl.make_tile_group(
            type=pl.TileType(
                shape=[W4_SK0, W4_BN_A],
                dtype=pl.DT_FP8E8M0,
                target_memory=pl.MemorySpace.ScaleRight,
                layout=pl.NN,
            ),
            addrs=[W4_L0MX_BASE, W4_L0MX_BASE + (W4_L0_SLOT >> 4)],
            mutex_ids=[17, 18],
        )
        # ---- L0C accumulators ----
        a1_acc = pl.make_tile_group(
            type=pl.TileType(
                shape=[W4_BASE_M, W4_BN_A],
                dtype=pl.DT_FP32,
                target_memory=pl.MemorySpace.Acc,
                layout=pl.NZ,
                fractal=1024,
            ),
            addrs=[W4_L0C_A1_ACC, W4_L0C_A1_ACC + W4_BASE_M * W4_BN_A * 4],
            mutex_ids=[19, 24],
        )
        q_acc = pl.make_tile_group(
            type=pl.TileType(
                shape=[W4_BASE_M, W4_BN_B],
                dtype=pl.DT_FP32,
                target_memory=pl.MemorySpace.Acc,
                layout=pl.NZ,
                fractal=1024,
            ),
            addrs=[W4_L0C_Q_ACC, W4_L0C_Q_ACC + W4_BASE_M * W4_BN_B * 4],
            mutex_ids=[20, 21],
        )
        # ---- WQB W4A8 decoded K0-slice rings ----
        # Cube-side ZN views of the Vector-produced rings; ring1 overlays the
        # dead A1 weight slots, ring2 the dead first three wb5 slots.
        w4_ring1_zn = pl.make_tile_group(
            type=pl.TileType(
                shape=[W4_K0, W4_BN_B],
                dtype=pl.DT_FP8E4M3FN,
                target_memory=pl.MemorySpace.Mat,
                layout=pl.ZN,
                valid_shape=[-1, -1],
                compact=1,
            ),
            addrs=list(W4_FUSED_RING_SLOTS),
            mutex_ids=[0, 1, 2, 30, 31],
        )
        w4_ring2_zn = pl.make_tile_group(  # noqa: F841
            type=pl.TileType(
                shape=[W4_K0, W4_BN_B],
                dtype=pl.DT_FP8E4M3FN,
                target_memory=pl.MemorySpace.Mat,
                layout=pl.ZN,
                valid_shape=[-1, -1],
                compact=1,
            ),
            addrs=[W4_L1_W4A8_RING2 + s * W4_L0_SLOT for s in range(W4_WQB_W4_SLOTS)],
            mutex_ids=[3, 4, 5],
        )

        # ---------------- Stage A1: QA + KV projections -> GM workspace --------
        # ADAPTIVE A1 distribution (mirrors the B split-T/distributed gate).
        #  * grouped (enough tiles to fill cores, n_tiles*NA1G >= num_cores): the
        #    (tile, GROUP) units, A1_GRP=2 col-blocks SHARE one X K-window load per
        #    kk -> X L2->L1 traffic halves.  Best for prefill (X-reload dominated).
        #  * ungrouped (few tiles = decode): (tile, block) units, 14 blocks/tile
        #    engage up to 14 cores (vs 7 for groups); A1 is weight-bandwidth-bound
        #    at decode so more cores issuing MTE2 finishes sooner.  Protects decode.
        # Both branches are traced (only one runs); the rotation counters merge like
        # the proven B split-T/distributed gate.
        if n_tiles * W4_NA1G >= num_cores:
            for ua in pl.range(core_id, n_tiles * W4_NA1G, num_cores):
                tile = ua // W4_NA1G
                grp = ua % W4_NA1G
                tile_row = tile * W4_BASE_M
                rows_full = pl.min(W4_BASE_M, t_live - tile_row)
                # stage X's A-scale (descale_x) for this tile (shared by both blocks)
                sal = sa_l1.next()  # depth-2 rotation, kills the unit-edge WAR
                pl.set_validshape(sal, [rows_full, W4_SQ_ALL_A])
                pl.load(sal, descale_x, [tile_row, 0, 0], order=[0, 1])
                if grp < W4_QA_GROUPS:
                    _w4_original_a1_group(
                        x,
                        wqa,
                        descale_wqa,
                        ws_qa,
                        sa_l1,
                        sb_l1,
                        a_l1,
                        b_nz,
                        b_zn,
                        l0a,
                        l0b,
                        scale_a_l0,
                        scale_b_l0,
                        a1_acc,
                        tile_row,
                        rows_full,
                        (2 * grp) * W4_BN_A,
                        (2 * grp + 1) * W4_BN_A,
                    )
                else:
                    kgrp = grp - W4_QA_GROUPS
                    _w4_original_a1_group(
                        x,
                        wkv,
                        descale_wkv,
                        ws_kv,
                        sa_l1,
                        sb_l1,
                        a_l1,
                        b_nz,
                        b_zn,
                        l0a,
                        l0b,
                        scale_a_l0,
                        scale_b_l0,
                        a1_acc,
                        tile_row,
                        rows_full,
                        (2 * kgrp) * W4_BN_A,
                        (2 * kgrp + 1) * W4_BN_A,
                    )
        else:
            if n_tiles * W4_NA1 * 2 <= num_cores:
                # ---- L1 split-K (decode-only): SK=2 K-halves per col-block ----
                # 28 (blk,ks) units engage 28 cores instead of 14; A1 is per-core
                # MTE2-bound (~85 GB/s/core, below the ~1.5 TB/s aggregate stream
                # floor), so doubling the issuers shortens the A1 wall.  Unit
                # order ua = ks*NA1 + blk keeps adjacent cores on adjacent
                # 128-col bands within each K-half (band locality).  Gate is
                # BYTE-IDENTICAL to the
                # wrapper's ws-band allocation gate and to the A2 merge gate below
                # (fires only at n_tiles==1 on a 32-core grid).
                for ua in pl.range(core_id, n_tiles * W4_NA1 * 2, num_cores):
                    blk = ua % W4_NA1
                    ks = ua // W4_NA1
                    rows_full = pl.min(W4_BASE_M, t_live)
                    sal = sa_l1.next()
                    pl.set_validshape(sal, [rows_full, W4_SQ_ALL_A])
                    pl.load(sal, descale_x, [0, 0, 0], order=[0, 1])
                    kk_lo = ks * (W4_NK_A // 2)
                    if blk < W4_QA_BLOCKS:
                        _w4_original_a1_block_sk(
                            x,
                            wqa,
                            descale_wqa,
                            ws_qa,
                            sa_l1,
                            sb_l1,
                            a_l1,
                            b_nz,
                            b_zn,
                            l0a,
                            l0b,
                            scale_a_l0,
                            scale_b_l0,
                            a1_acc,
                            ks * n_tiles * W4_BASE_M,
                            rows_full,
                            blk * W4_BN_A,
                            kk_lo,
                            kk_lo + W4_NK_A // 2,
                        )
                    else:
                        bn = blk - W4_QA_BLOCKS
                        _w4_original_a1_block_sk(
                            x,
                            wkv,
                            descale_wkv,
                            ws_kv,
                            sa_l1,
                            sb_l1,
                            a_l1,
                            b_nz,
                            b_zn,
                            l0a,
                            l0b,
                            scale_a_l0,
                            scale_b_l0,
                            a1_acc,
                            ks * n_tiles * W4_BASE_M,
                            rows_full,
                            bn * W4_BN_A,
                            kk_lo,
                            kk_lo + W4_NK_A // 2,
                        )
            else:
                for ua in pl.range(core_id, n_tiles * W4_NA1, num_cores):
                    tile = ua // W4_NA1
                    blk = ua % W4_NA1
                    tile_row = tile * W4_BASE_M
                    rows_full = pl.min(W4_BASE_M, t_live - tile_row)
                    sal = sa_l1.next()  # depth-2 rotation, kills the unit-edge WAR
                    pl.set_validshape(sal, [rows_full, W4_SQ_ALL_A])
                    pl.load(sal, descale_x, [tile_row, 0, 0], order=[0, 1])
                    if blk < W4_QA_BLOCKS:
                        _w4_original_a1_block(
                            x,
                            wqa,
                            descale_wqa,
                            ws_qa,
                            sa_l1,
                            sb_l1,
                            a_l1,
                            b_nz,
                            b_zn,
                            l0a,
                            l0b,
                            scale_a_l0,
                            scale_b_l0,
                            a1_acc,
                            tile_row,
                            rows_full,
                            blk * W4_BN_A,
                        )
                    else:
                        bn = blk - W4_QA_BLOCKS
                        _w4_original_a1_block(
                            x,
                            wkv,
                            descale_wkv,
                            ws_kv,
                            sa_l1,
                            sb_l1,
                            a_l1,
                            b_nz,
                            b_zn,
                            l0a,
                            l0b,
                            scale_a_l0,
                            scale_b_l0,
                            a1_acc,
                            tile_row,
                            rows_full,
                            bn * W4_BN_A,
                        )

        # ---------------- barrier1: A1 results visible to Vector ----------------
        pl.system.sync_all(core_type=pl.SyncCoreType.MIX)
        # P2: Cube is idle between the barriers while Vector runs A2 (~4us at
        # T=192).  Prefetch the first distributed-B unit's descale_wqb + Wqb
        # windows kk=0..NK_B-2 into the EXACT slots the unit's first beat rotates
        # onto; that beat consumes them (pre=True) and skips those GM loads.
        # Slot bookkeeping (rotation counters stay deterministic):
        #  * sw_k: next()+load puts the descale in slot (q+1)%2; the bare next()
        #    restores parity so the first beat's next() re-hits the same slot.
        #  * b_nz: exactly depth(4) advances => counter stays congruent (mod 4)
        #    with b_zn (A1 pairs them 1:1) and the first beat's kk=0..3 next()
        #    land on the kk=0..3 prefetched windows in order; kk=NK_B-1 loads as
        #    usual into the slot whose kk=0 window the beat already consumed
        #    (mutex-ordered).  Both advances are 0 mod depth, so the split-T
        #    path's slot sequence is unchanged even though this branch traces.
        # Round H showed the NON-consuming warmup was a no-op; this variant
        # removes the first beat's 4x32KB + 5KB of load latency from B's exposed
        # critical path.  Gate == the distributed B branch below.
        if not split_t:
            if n_tiles != 2 and not WqbW4:  # noqa: F821
                hb0 = core_id % (W4_N * W4_HEAD_BLOCKS)
                col00 = (hb0 // W4_HEAD_BLOCKS) * W4_D + (
                    hb0 % W4_HEAD_BLOCKS
                ) * W4_BN_B
                swk = sw_k.next()
                pl.set_validshape(swk, [W4_SQ_ALL_B, W4_BN_B])
                pl.load(swk, descale_wqb, [col00, 0, 0], order=[1, 0])
                sw_k.next()  # parity restore (no load): first beat re-hits swk
                for kk in pl.range(W4_NK_B - 1):
                    wqn = b_nz.next()
                    pl.set_validshape(wqn, [W4_BN_B, W4_K0])
                    if Profile == 0:  # noqa: F821
                        pl.load(
                            wqn,
                            wqb_fp8,
                            [col00, kk * W4_K0],
                            l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep,
                        )
                    else:
                        pl.load(wqn, wqb_fp8, [col00, kk * W4_K0])
        # ---------------- barrier2: QR prefix visible to Cube ----------------
        if n_tiles <= 2:
            pl.system.wait_cross_core(pipe=pl.PipeType.S, event_id=15)
            # Grid-wide Cube rendezvous: every block has seen its own AIV's
            # QR-prefix event, so all QR stores are complete before B loads.
            # Event 14 is unused by the W4 path; 7..9 belong to the W4 decode
            # FREE ring and must not be touched here.
            pl.system.set_cross_core(
                pipe=pl.PipeType.FIX,
                event_id=14,
                sync_mode=pl.CrossCoreSyncMode.INTER_BLOCK,
            )
            pl.system.wait_cross_core(
                pipe=pl.PipeType.S,
                event_id=14,
                sync_mode=pl.CrossCoreSyncMode.INTER_BLOCK,
            )
        else:
            pl.system.sync_all(core_type=pl.SyncCoreType.MIX)

    # =================== VECTOR SECTION ===================
    with pl.section_vector():
        sub = pl.get_subblock_idx()
        # ---- A2 UB tiles ----
        qa_row = pl.make_tile_group(
            type=pl.TileType(
                shape=[1, W4_QR_PAD], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
            ),
            addrs=W4_UB_QA_ROW,
            mutex_ids=[0],
        )
        gamma_qr = pl.make_tile_group(
            type=pl.TileType(
                shape=[1, W4_QR_PAD], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
            ),
            addrs=W4_UB_GAMMA_QR,
            mutex_ids=[1],
        )
        qr_payload = pl.make_tile_group(
            type=pl.TileType(
                shape=[1, W4_R], dtype=pl.DT_UINT8, target_memory=pl.MemorySpace.Vec
            ),
            addrs=W4_UB_QR_PAYLOAD,
            mutex_ids=[2],
        )
        qr_norm_tile = pl.make_tile_group(
            type=pl.TileType(
                shape=[1, W4_R], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Vec
            ),
            addrs=W4_UB_QR_NORM,
            mutex_ids=[18],
        )
        exp_tile = pl.make_tile_group(
            type=pl.TileType(
                shape=[1, W4_VL], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec
            ),
            addrs=W4_UB_EXP,
            mutex_ids=[3],
        )
        scale_u8 = pl.make_tile_group(
            type=pl.TileType(
                shape=[1, W4_VL], dtype=pl.DT_UINT8, target_memory=pl.MemorySpace.Vec
            ),
            addrs=W4_UB_SCALE_U8,
            mutex_ids=[4],
        )
        kv_row = pl.make_tile_group(
            type=pl.TileType(
                shape=[1, W4_D], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
            ),
            addrs=W4_UB_KV_ROW,
            mutex_ids=[5],
        )
        kv_bf16 = pl.make_tile_group(
            type=pl.TileType(
                shape=[1, W4_D], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Vec
            ),
            addrs=W4_UB_KV_ROW,
            mutex_ids=[5],
        )
        gamma_kv = pl.make_tile_group(
            type=pl.TileType(
                shape=[1, W4_D], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
            ),
            addrs=W4_UB_GAMMA_KV,
            mutex_ids=[6],
        )
        kvb = pl.make_tile_group(
            type=pl.TileType(
                shape=[1, W4_KV_RECORD_BYTES],
                dtype=pl.DT_UINT8,
                target_memory=pl.MemorySpace.Vec,
            ),
            addrs=W4_UB_KVB,
            mutex_ids=[7],
        )
        kvb_scale = pl.make_tile_group(
            type=pl.TileType(
                shape=[1, W4_KV_QUANT_GROUPS],
                dtype=pl.DT_BF16,
                target_memory=pl.MemorySpace.Vec,
            ),
            addrs=W4_UB_KVB + W4_D,
            mutex_ids=[7],
        )
        cos_row = pl.make_tile_group(
            type=pl.TileType(
                shape=[1, W4_DR], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
            ),
            addrs=W4_UB_COS_ROW,
            mutex_ids=[8],
        )
        sin_row = pl.make_tile_group(
            type=pl.TileType(
                shape=[1, W4_DR], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
            ),
            addrs=W4_UB_SIN_ROW,
            mutex_ids=[9],
        )
        # ---- B-epi UB tiles ----
        q_bf16 = pl.make_tile_group(
            type=pl.TileType(
                shape=[W4_ROWS_VEC, W4_BN_B],
                dtype=pl.DT_BF16,
                target_memory=pl.MemorySpace.Vec,
            ),
            addrs=[W4_UB_Q_BF16_0, W4_UB_Q_BF16_1],
            mutex_ids=[10, 11],
        )
        cos_ub = pl.make_tile_group(
            type=pl.TileType(
                shape=[W4_ROWS_VEC, W4_DR],
                dtype=pl.DT_FP32,
                target_memory=pl.MemorySpace.Vec,
            ),
            addrs=W4_UB_COS_UB,
            mutex_ids=[12],
        )
        sin_ub = pl.make_tile_group(
            type=pl.TileType(
                shape=[W4_ROWS_VEC, W4_DR],
                dtype=pl.DT_FP32,
                target_memory=pl.MemorySpace.Vec,
            ),
            addrs=W4_UB_SIN_UB,
            mutex_ids=[13],
        )
        cos_ub2 = pl.make_tile_group(  # noqa: F841
            type=pl.TileType(
                shape=[W4_ROWS_VEC, W4_DR],
                dtype=pl.DT_FP32,
                target_memory=pl.MemorySpace.Vec,
            ),
            addrs=W4_UB_COS_UB2,
            mutex_ids=[14],
        )
        sin_ub2 = pl.make_tile_group(  # noqa: F841
            type=pl.TileType(
                shape=[W4_ROWS_VEC, W4_DR],
                dtype=pl.DT_FP32,
                target_memory=pl.MemorySpace.Vec,
            ),
            addrs=W4_UB_SIN_UB2,
            mutex_ids=[15],
        )
        # ---- L1 split-K merge tiles (decode-only gate) ----
        qa_row2 = pl.make_tile_group(
            type=pl.TileType(
                shape=[1, W4_QR_PAD], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
            ),
            addrs=W4_UB_QA_ROW2,
            mutex_ids=[16],
        )
        kv_row2 = pl.make_tile_group(
            type=pl.TileType(
                shape=[1, W4_D], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
            ),
            addrs=W4_UB_KV_ROW2,
            mutex_ids=[17],
        )
        kv_bf16_2 = pl.make_tile_group(
            type=pl.TileType(
                shape=[1, W4_D], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Vec
            ),
            addrs=W4_UB_KV_ROW2,
            mutex_ids=[17],
        )
        # ---- P1: preloaded A2 cos/sin rows (decode task-split domain only) ----
        cos_pre = pl.make_tile_group(
            type=pl.TileType(
                shape=[1, W4_DR], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
            ),
            addrs=[W4_UB_COS_PRE + k * W4_UB_PRE_STRIDE for k in range(W4_KV_PRE)],
            mutex_ids=list(W4_COS_PRE_MUTEX),
        )
        sin_pre = pl.make_tile_group(
            type=pl.TileType(
                shape=[1, W4_DR], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
            ),
            addrs=[W4_UB_SIN_PRE + k * W4_UB_PRE_STRIDE for k in range(W4_KV_PRE)],
            mutex_ids=list(W4_SIN_PRE_MUTEX),
        )
        # ---- WQB W4A8 decode scratch (depth-2 per AIV) + producer ring views ----
        # Distinct mutex ids per group and slot let the MTE2 loads of the
        # next three slices overlap the VF expand of slice i and the inserts
        # before it.  Ids 0..7 belong to A2-only groups (dead in B), so the
        # packed groups reuse all eight; cv takes 8/9.  pk slots are indexed
        # sub*WQB_W4_PK_DEPTH + depth (one declaration serves both AIVs,
        # depth-4 per AIV).
        w4_pk = pl.make_tile_group(
            type=pl.TileType(
                shape=[W4_WQB_W4_PK_TILE_ROWS, W4_WQB_W4_PK_TILE_COLS],
                dtype=pl.DT_UINT8,
                target_memory=pl.MemorySpace.Vec,
            ),
            addrs=[
                W4_UB_W4_PKA0,
                W4_UB_W4_PKA1,
                W4_UB_W4_PKA4,
                W4_UB_W4_PKA6,
                W4_UB_W4_PKA2,
                W4_UB_W4_PKA3,
                W4_UB_W4_PKA5,
                W4_UB_W4_PKA7,
            ],
            mutex_ids=[0, 1, 2, 3, 4, 5, 6, 7],
        )
        # NZ-alias view of the pk slots: chunk 1's decoded output lands in the
        # pk slot itself, and pl.insert reads it through this NZ-declared group
        # (same addresses, same mutex ids, so the aliasing accesses serialize).
        w4_pkz = pl.make_tile_group(
            type=pl.TileType(
                shape=[W4_WQB_W4_CHUNK_N, W4_WQB_W4_CHUNK_K],
                dtype=pl.DT_FP8E4M3FN,
                target_memory=pl.MemorySpace.Vec,
                layout=pl.NZ,
            ),
            addrs=[
                W4_UB_W4_PKA0,
                W4_UB_W4_PKA1,
                W4_UB_W4_PKA4,
                W4_UB_W4_PKA6,
                W4_UB_W4_PKA2,
                W4_UB_W4_PKA3,
                W4_UB_W4_PKA5,
                W4_UB_W4_PKA7,
            ],
            mutex_ids=[0, 1, 2, 3, 4, 5, 6, 7],
        )
        w4_cv = pl.make_tile_group(
            type=pl.TileType(
                shape=[W4_WQB_W4_CHUNK_N, W4_WQB_W4_CHUNK_K],
                dtype=pl.DT_FP8E4M3FN,
                target_memory=pl.MemorySpace.Vec,
                layout=pl.NZ,
            ),
            addrs=[W4_UB_W4_CV0, W4_UB_W4_CV2],
            mutex_ids=[8, 9],
        )
        # Producer views of the decoded rings (the Cube owns the ZN views).
        w4_prod1 = pl.make_tile_group(
            type=pl.TileType(
                shape=[W4_BN_B, W4_K0],
                dtype=pl.DT_FP8E4M3FN,
                target_memory=pl.MemorySpace.Mat,
                layout=pl.NZ,
                valid_shape=[-1, -1],
                compact=1,
            ),
            addrs=list(W4_FUSED_RING_SLOTS),
            mutex_ids=[16, 17, 18, 19, 20],
        )
        w4_prod2 = pl.make_tile_group(  # noqa: F841
            type=pl.TileType(
                shape=[W4_BN_B, W4_K0],
                dtype=pl.DT_FP8E4M3FN,
                target_memory=pl.MemorySpace.Mat,
                layout=pl.NZ,
                valid_shape=[-1, -1],
                compact=1,
            ),
            addrs=[W4_L1_W4A8_RING2 + s * W4_L0_SLOT for s in range(W4_WQB_W4_SLOTS)],
            mutex_ids=[19, 20, 21],
        )

        # rK (L2): gamma_qr/gamma_kv are kernel INPUTS (no A1 dependency) — load
        # them BEFORE barrier1 so the GM reads overlap the barrier wait instead of
        # sitting on A2's critical path.
        pl.set_validshape(gamma_qr.current(), [1, W4_R])
        pl.load(gamma_qr.current(), gamma_qr_gm, [0, 0])
        pl.set_validshape(gamma_kv.current(), [1, W4_D])
        pl.load(gamma_kv.current(), gamma_kv_gm, [0, 0])

        worker = core_id * pl.get_subblock_num() + sub
        n_aiv = num_cores * pl.get_subblock_num()
        # P1: first KV task id of this AIV's stripe (tasks ascend; QR == task <
        # t_live, so every stripe is [QR..., KV...] and kv0 is the first KV hit).
        kv0 = worker + ((t_live - worker + n_aiv - 1) // n_aiv) * n_aiv

        # P1: preload the cos/sin rows of the first KV_PRE KV tasks while Cube
        # still runs A1 (Vector idle window before barrier1).  Gate == the A2
        # task-split arm below (SK gate OFF and n_tiles<=2), so SK/prefill are
        # untouched.  Slot k holds row kv0 + k*n_aiv - t_live; the consumer's
        # `task < 2*t_live` guard matches the `prow < t_live` load guard, so an
        # unloaded slot is never read.
        if n_tiles * W4_NA1 * 2 > num_cores and n_tiles <= 2:
            for k in pl.range(W4_KV_PRE):
                prow = kv0 + k * n_aiv - t_live
                if prow < t_live:
                    pl.set_validshape(cos_pre[k], [1, W4_DR])
                    pl.load(cos_pre[k], rope_cos, [prow, 0])
                    pl.set_validshape(sin_pre[k], [1, W4_DR])
                    pl.load(sin_pre[k], rope_sin, [prow, 0])

        # ---------------- barrier1 ----------------
        pl.system.sync_all(core_type=pl.SyncCoreType.MIX)

        # ---------------- Stage A2: RMSNorm / quant / scatter ----------------
        if n_tiles * W4_NA1 * 2 <= num_cores:
            # ---- L1 split-K merge (SK=2): band1 lives at row n_tiles*BASE_M+row ----
            # One FP32 add per element: for exactly 2 partials this is byte-identical
            # to a Kahan merge (compensation starts at 0 => corrected == part,
            # total == fl(b0+b1)); KV uses plain summation.  Gate is byte-identical
            # to the A1 SK branch and the wrapper's ws allocation; qr/descale_qr/kv
            # outputs are byte-identical to the unsplit path on every decode case.
            for task in pl.range(worker, t_live, n_aiv):
                # ---- QR (merged) ----
                pl.set_validshape(qa_row.current(), [1, W4_R])
                pl.load(qa_row.current(), ws_qa, [task, 0])
                pl.set_validshape(qa_row2.current(), [1, W4_R])
                pl.load(qa_row2.current(), ws_qa, [n_tiles * W4_BASE_M + task, 0])
                pl.add(qa_row2.current(), qa_row.current(), qa_row2.current())
                pl.set_validshape(qr_payload.current(), [1, W4_R])
                _w4_original_qr_row_vf(
                    qa_row2.current(),
                    gamma_qr.current(),
                    qr_payload.current(),
                    qr_norm_tile.current(),
                    QrNorm,
                    exp_tile.current(),
                    scale_u8.current(),
                    tiling.norm_eps,
                )
                pl.set_validshape(qr_payload.current(), [1, W4_R])
                pl.store(qr_u8, qr_payload.current(), [task, 0])
                if QrNorm == 1:
                    pl.set_validshape(qr_norm_tile.current(), [1, W4_R])
                    pl.store(qr_norm_gm, qr_norm_tile.current(), [task, 0])
                pl.set_validshape(scale_u8.current(), [1, W4_QR_GROUPS])
                pl.store(dqr_u8, scale_u8.current(), [task, 0])
            # QR prefix release: KV compression below overlaps Cube B.
            pl.system.bar_all()
            pl.system.set_cross_core(pipe=pl.PipeType.MTE3, event_id=15)
            for task in pl.range(kv0, 2 * t_live, n_aiv):
                # ---- KV (merged) ----
                row = task - t_live
                pl.set_validshape(kv_row.current(), [1, W4_D])
                pl.load(kv_row.current(), ws_kv, [row, 0])
                pl.set_validshape(kv_row2.current(), [1, W4_D])
                pl.load(kv_row2.current(), ws_kv, [n_tiles * W4_BASE_M + row, 0])
                pl.add(kv_row2.current(), kv_row.current(), kv_row2.current())
                pl.set_validshape(cos_row.current(), [1, W4_DR])
                pl.load(cos_row.current(), rope_cos, [row, 0])
                pl.set_validshape(sin_row.current(), [1, W4_DR])
                pl.load(sin_row.current(), rope_sin, [row, 0])
                _w4_original_kv_row_vf(
                    kv_row2.current(),
                    gamma_kv.current(),
                    cos_row.current(),
                    sin_row.current(),
                    kv_bf16_2.current(),
                    tiling.norm_eps,
                )
                _w4_original_kv_compress_row_vf(
                    kv_bf16_2.current(), kvb.current(), kvb_scale.current()
                )
                slot = pl.getval(cache_index, row)
                if slot >= 0 and slot < cache_rows:
                    pl.set_validshape(kvb.current(), [1, W4_KV_RECORD_BYTES])
                    page = slot // block_size
                    row_offset = (slot % block_size) * row_stride
                    pl.store(kv_cache_pages, kvb.current(), [page, row_offset])
        elif n_tiles <= 2:
            # rK (decode): split the striped row loop into independent QR / KV
            # tasks (task < t_live -> QR of row `task`; else KV of row
            # `task - t_live`).  Per-row math byte-identical (same VFs, same
            # single-writer stores); only the worker->work mapping changes.  At
            # T<=32 the old loop left half the AIVs idle and serialized QR+KV on
            # one AIV per row; the split runs them on distinct AIVs (exposed A2
            # wall ~halved; measured -0.5..-1.1us at T=32/72).
            # P1: task ids ascend and the QR/KV threshold is fixed, so each
            # stripe is [QR tasks..., KV tasks...] — splitting the one striped
            # loop into a QR loop then KV loops preserves the per-AIV task set
            # AND order exactly.  The first KV_PRE KV tasks consume the cos/sin
            # rows preloaded before barrier1 (slot k <-> task kv0+k*n_aiv); the
            # tail loop streams any remainder from GM (<=4 KV tasks/AIV in this
            # domain, so it is a zero-trip safety net at T<=256).
            for task in pl.range(worker, t_live, n_aiv):
                # ---- QR ----
                pl.set_validshape(qa_row.current(), [1, W4_R])
                pl.load(qa_row.current(), ws_qa, [task, 0])
                pl.set_validshape(qr_payload.current(), [1, W4_R])
                _w4_original_qr_row_vf(
                    qa_row.current(),
                    gamma_qr.current(),
                    qr_payload.current(),
                    qr_norm_tile.current(),
                    QrNorm,
                    exp_tile.current(),
                    scale_u8.current(),
                    tiling.norm_eps,
                )
                pl.set_validshape(qr_payload.current(), [1, W4_R])
                pl.store(qr_u8, qr_payload.current(), [task, 0])
                if QrNorm == 1:
                    pl.set_validshape(qr_norm_tile.current(), [1, W4_R])
                    pl.store(qr_norm_gm, qr_norm_tile.current(), [task, 0])
                pl.set_validshape(scale_u8.current(), [1, W4_QR_GROUPS])
                pl.store(dqr_u8, scale_u8.current(), [task, 0])
            # QR prefix release: KV compression below overlaps Cube B.
            pl.system.bar_all()
            pl.system.set_cross_core(pipe=pl.PipeType.MTE3, event_id=15)
            for k in pl.range(W4_KV_PRE):
                task = kv0 + k * n_aiv
                if task < 2 * t_live:
                    # ---- KV (preloaded cos/sin) ----
                    row = task - t_live
                    pl.set_validshape(kv_row.current(), [1, W4_D])
                    pl.load(kv_row.current(), ws_kv, [row, 0])
                    _w4_original_kv_row_vf(
                        kv_row.current(),
                        gamma_kv.current(),
                        cos_pre[k],
                        sin_pre[k],
                        kv_bf16.current(),
                        tiling.norm_eps,
                    )
                    _w4_original_kv_compress_row_vf(
                        kv_bf16.current(), kvb.current(), kvb_scale.current()
                    )
                    slot = pl.getval(cache_index, row)
                    if slot >= 0 and slot < cache_rows:
                        pl.set_validshape(kvb.current(), [1, W4_KV_RECORD_BYTES])
                        page = slot // block_size
                        row_offset = (slot % block_size) * row_stride
                        pl.store(kv_cache_pages, kvb.current(), [page, row_offset])
            for task in pl.range(kv0 + W4_KV_PRE * n_aiv, 2 * t_live, n_aiv):
                # ---- KV (streamed cos/sin) ----
                row = task - t_live
                pl.set_validshape(kv_row.current(), [1, W4_D])
                pl.load(kv_row.current(), ws_kv, [row, 0])
                pl.set_validshape(cos_row.current(), [1, W4_DR])
                pl.load(cos_row.current(), rope_cos, [row, 0])
                pl.set_validshape(sin_row.current(), [1, W4_DR])
                pl.load(sin_row.current(), rope_sin, [row, 0])
                _w4_original_kv_row_vf(
                    kv_row.current(),
                    gamma_kv.current(),
                    cos_row.current(),
                    sin_row.current(),
                    kv_bf16.current(),
                    tiling.norm_eps,
                )
                _w4_original_kv_compress_row_vf(
                    kv_bf16.current(), kvb.current(), kvb_scale.current()
                )
                slot = pl.getval(cache_index, row)
                if slot >= 0 and slot < cache_rows:
                    pl.set_validshape(kvb.current(), [1, W4_KV_RECORD_BYTES])
                    page = slot // block_size
                    row_offset = (slot % block_size) * row_stride
                    pl.store(kv_cache_pages, kvb.current(), [page, row_offset])
        else:
            # rK-gate: prefill (n_tiles>=3) keeps the ORIGINAL row-serial loop —
            # the task split measurably cost +3% at T=1024/4096 (ungated rK),
            # so big-T keeps the byte-identical old path.
            for row in pl.range(worker, t_live, n_aiv):
                # ---- QR ----
                pl.set_validshape(qa_row.current(), [1, W4_R])
                pl.load(qa_row.current(), ws_qa, [row, 0])
                pl.set_validshape(qr_payload.current(), [1, W4_R])
                _w4_original_qr_row_vf(
                    qa_row.current(),
                    gamma_qr.current(),
                    qr_payload.current(),
                    qr_norm_tile.current(),
                    QrNorm,
                    exp_tile.current(),
                    scale_u8.current(),
                    tiling.norm_eps,
                )
                pl.set_validshape(qr_payload.current(), [1, W4_R])
                pl.store(qr_u8, qr_payload.current(), [row, 0])
                if QrNorm == 1:
                    pl.set_validshape(qr_norm_tile.current(), [1, W4_R])
                    pl.store(qr_norm_gm, qr_norm_tile.current(), [row, 0])
                pl.set_validshape(scale_u8.current(), [1, W4_QR_GROUPS])
                pl.store(dqr_u8, scale_u8.current(), [row, 0])
                # ---- KV ----
                pl.set_validshape(kv_row.current(), [1, W4_D])
                pl.load(kv_row.current(), ws_kv, [row, 0])
                pl.set_validshape(cos_row.current(), [1, W4_DR])
                pl.load(cos_row.current(), rope_cos, [row, 0])
                pl.set_validshape(sin_row.current(), [1, W4_DR])
                pl.load(sin_row.current(), rope_sin, [row, 0])
                _w4_original_kv_row_vf(
                    kv_row.current(),
                    gamma_kv.current(),
                    cos_row.current(),
                    sin_row.current(),
                    kv_bf16.current(),
                    tiling.norm_eps,
                )
                _w4_original_kv_compress_row_vf(
                    kv_bf16.current(), kvb.current(), kvb_scale.current()
                )
                slot = pl.getval(cache_index, row)
                if slot >= 0 and slot < cache_rows:
                    pl.set_validshape(kvb.current(), [1, W4_KV_RECORD_BYTES])
                    page = slot // block_size
                    row_offset = (slot % block_size) * row_stride
                    pl.store(kv_cache_pages, kvb.current(), [page, row_offset])

        # ---------------- barrier2 (big T only) ----------------
        if n_tiles > 2:
            pl.system.sync_all(core_type=pl.SyncCoreType.MIX)
        else:
            # Small T released B early.  B's first MTE2 loads (pk slots) overwrite
            # A2 row buffers that alias them.  All of those but one are consumed
            # before the QR rows are released: the exception lies in pk slot 2
            # (UB 0x25000), i.e. the KV rows' second workspace row (split-K path)
            # or their first preloaded cos row.  Publish the end of this AIV's V
            # work; the one load into pk slot 2 waits for it (see
            # _w4_fused_produce_hb), the other loads start right away.
            pl.system.sync_src(
                set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.MTE2, event_id=3
            )

    # =================== FUSED B ===================
    # The Cube and the Vector side each run their own loop over the work units.
    # They proceed independently; the READY/FREE credits of the weight ring and of
    # the CV hand-off inside the steps order the two sides.
    with pl.section_cube():
        for wu in pl.range(core_id, n_tiles * W4_N * W4_HEAD_BLOCKS, num_cores):
            _w4_fused_beat_step(
                qr_l1,
                sq_k,
                sw_k,
                l0a,
                l0b,
                scale_a_l0,
                scale_b_l0,
                q_acc,
                cv_ub,
                descale_wqb,
                w4_ring1_zn,
                qr,
                descale_qr,
                wu,
                core_id,
                num_cores,
                t_live,
            )
    with pl.section_vector():
        for wu in pl.range(core_id, n_tiles * W4_N * W4_HEAD_BLOCKS, num_cores):
            _w4_fused_epi_produce_step(
                w4_grid,
                w4_pk,
                w4_pkz,
                w4_cv,
                w4_prod1,
                cv_ub,
                q_bf16,
                q2d,
                cos_ub,
                sin_ub,
                rope_cos,
                rope_sin,
                wu,
                core_id,
                num_cores,
                t_live,
                n_tiles,
            )


@pl.jit(
    arch="3510",
    auto_mutex=True,
    compile_timeout=300,
    tiling_key=AttnProloguePyptoTilingKey,
)
def attn_prologue_pypto_kernel(
    x_ptr: pl.Ptr[pl.DT_FP8E4M3FN],
    wqa_ptr: pl.Ptr[pl.DT_FP8E4M3FN],
    wqb_ptr: pl.Ptr[pl.DT_UINT8],
    wkv_ptr: pl.Ptr[pl.DT_FP8E4M3FN],
    descale_x_ptr: pl.Ptr[pl.DT_FP8E8M0],
    descale_wqa_ptr: pl.Ptr[pl.DT_FP8E8M0],
    descale_wqb_ptr: pl.Ptr[pl.DT_FP8E8M0],
    descale_wkv_ptr: pl.Ptr[pl.DT_FP8E8M0],
    norm_weight_qr_ptr: pl.Ptr[pl.DT_FP32],
    norm_weight_kv_ptr: pl.Ptr[pl.DT_FP32],
    rope_sin_ptr: pl.Ptr[pl.DT_FP32],
    rope_cos_ptr: pl.Ptr[pl.DT_FP32],
    cache_index_ptr: pl.Ptr[pl.DT_INT64],
    kv_cache_ptr: pl.Ptr[pl.DT_UINT8],
    qr_norm_ptr: pl.Ptr[pl.DT_BF16],
    q_ptr: pl.Ptr[pl.DT_BF16],
    qr_ptr: pl.Ptr[pl.DT_FP8E4M3FN],
    descale_qr_ptr: pl.Ptr[pl.DT_FP8E8M0],
    workspace: pl.Ptr[pl.DT_UINT8],
    tiling: AttnProloguePyptoTiling,
):
    """Route the tiling key to the implementations in this file (one MIX kernel).

    W4Fused: the fused W4 path for a single 128-row tile. WqbW4: the
    W4 path for the other shapes, with the full original A1/A2/QB/epilogue
    pipeline and private resources. Otherwise W8. Tensor geometry and cache
    strides are recovered from tiling inside each path.
    """
    if W4Fused == 1:
        _attn_prologue_w4_fused_impl(
            x_ptr,
            wqa_ptr,
            wqb_ptr,
            wkv_ptr,
            descale_x_ptr,
            descale_wqa_ptr,
            descale_wqb_ptr,
            descale_wkv_ptr,
            norm_weight_qr_ptr,
            norm_weight_kv_ptr,
            rope_sin_ptr,
            rope_cos_ptr,
            cache_index_ptr,
            kv_cache_ptr,
            qr_norm_ptr,
            q_ptr,
            qr_ptr,
            descale_qr_ptr,
            workspace,
            tiling,
        )
    elif WqbW4 == 1:
        _attn_prologue_w4_impl(
            x_ptr,
            wqa_ptr,
            wqb_ptr,
            wkv_ptr,
            descale_x_ptr,
            descale_wqa_ptr,
            descale_wqb_ptr,
            descale_wkv_ptr,
            norm_weight_qr_ptr,
            norm_weight_kv_ptr,
            rope_sin_ptr,
            rope_cos_ptr,
            cache_index_ptr,
            kv_cache_ptr,
            qr_norm_ptr,
            q_ptr,
            qr_ptr,
            descale_qr_ptr,
            workspace,
            tiling,
        )
    else:
        _attn_prologue_w8_impl(
            x_ptr,
            wqa_ptr,
            wqb_ptr,
            wkv_ptr,
            descale_x_ptr,
            descale_wqa_ptr,
            descale_wqb_ptr,
            descale_wkv_ptr,
            norm_weight_qr_ptr,
            norm_weight_kv_ptr,
            rope_sin_ptr,
            rope_cos_ptr,
            cache_index_ptr,
            kv_cache_ptr,
            qr_norm_ptr,
            q_ptr,
            qr_ptr,
            descale_qr_ptr,
            workspace,
            tiling,
        )


# ---------------------------------------------------------------------------
# Public wrapper: validate + allocate + exactly one launch
# ---------------------------------------------------------------------------
def to_nz(weight: torch.Tensor) -> torch.Tensor:
    """Convert one ND device weight to FRACTAL_NZ (call once at weight-load time)."""
    if weight.device.type != "npu":
        raise ValueError("to_nz requires an NPU tensor")
    return torch_npu.npu_format_cast(weight.contiguous(), FRACTAL_NZ)


_E4M3_DTYPES = (torch.uint8, torch.int8, torch.float8_e4m3fn)
_E8M0_DTYPES = (torch.uint8, torch.int8, torch.float8_e8m0fnu)
_W4_CARRIER_DTYPES = (torch.uint8, torch.int8)
WQB_W4_CARRIER_BYTES = W4_WQB_W4_CARRIER_BYTES


def _validate_metadata(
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
    wqa_dtype="w8a8",
    wqb_dtype="w8a8",
):
    """Cheap host assertions; returns the runtime T, cache geometry and wqb mode."""
    if x.dim() != 2 or x.shape[1] != H or x.dtype not in _E4M3_DTYPES:
        raise ValueError(f"x must be [T,{H}] E4M3, got {tuple(x.shape)} {x.dtype}")
    t = x.shape[0]
    if not 1 <= t <= T_MAX:
        raise ValueError(f"T={t} outside supported range [1,{T_MAX}]")
    if tuple(wqa.shape) != (R, H) or wqa.dtype not in _E4M3_DTYPES:
        raise ValueError(
            f"wqa must be [{R},{H}] E4M3, got {tuple(wqa.shape)} {wqa.dtype}"
        )
    for name, value in (("wqa_dtype", wqa_dtype), ("wqb_dtype", wqb_dtype)):
        if not isinstance(value, str) or value not in ("w8a8", "w4a8"):
            raise ValueError(f'{name} must be "w8a8" or "w4a8", got {value!r}')
    if wqa_dtype != "w8a8":
        raise ValueError("wqa_dtype=w4a8 is not supported by this kernel; use w8a8")
    wqb_w4 = int(wqb_dtype == "w4a8")
    if wqb_w4:
        if (
            wqb.dtype not in _W4_CARRIER_DTYPES
            or tuple(wqb.shape) != (R // 32, N * D * 16)
            or not wqb.is_contiguous()
        ):
            raise ValueError(
                "wqb_dtype=w4a8 requires a contiguous packed MXFP4 "
                "byte grid [R/32, N*D*16]"
            )
        # Packed-grid weight [R/32, N*D*16] ND (two E2M1 codes per byte, low
        # nibble = even K).  Only the backing size matters here.
        carrier_bytes = (
            wqb.untyped_storage().nbytes() - wqb.storage_offset() * wqb.element_size()
        )
        if carrier_bytes < WQB_W4_CARRIER_BYTES:
            raise ValueError(
                f"wqb W4 carrier storage {carrier_bytes} < packed grid "
                f"{WQB_W4_CARRIER_BYTES} bytes"
            )
    elif tuple(wqb.shape) != (N * D, R) or wqb.dtype not in _E4M3_DTYPES:
        raise ValueError(
            f"wqb_dtype=w8a8 requires [{N * D},{R}] E4M3, "
            f"got {tuple(wqb.shape)} {wqb.dtype}"
        )
    if tuple(wkv.shape) != (D, H) or wkv.dtype not in _E4M3_DTYPES:
        raise ValueError(
            f"wkv must be [{D},{H}] E4M3, got {tuple(wkv.shape)} {wkv.dtype}"
        )
    if tuple(descale_x.shape) != (t, H // 64, 2) or descale_x.dtype not in _E8M0_DTYPES:
        raise ValueError(f"descale_x must be [{t},{H // 64},2] E8M0")
    if (
        tuple(descale_wqa.shape) != (R, H // 64, 2)
        or descale_wqa.dtype not in _E8M0_DTYPES
    ):
        raise ValueError(f"descale_wqa must be [{R},{H // 64},2] E8M0")
    if (
        tuple(descale_wqb.shape) != (N * D, R // 64, 2)
        or descale_wqb.dtype not in _E8M0_DTYPES
    ):
        raise ValueError(f"descale_wqb must be [{N * D},{R // 64},2] E8M0")
    if (
        tuple(descale_wkv.shape) != (D, H // 64, 2)
        or descale_wkv.dtype not in _E8M0_DTYPES
    ):
        raise ValueError(f"descale_wkv must be [{D},{H // 64},2] E8M0")
    if tuple(norm_weight_qr.shape) != (R,) or norm_weight_qr.dtype != torch.float32:
        raise ValueError(f"norm_weight_qr must be [{R}] float32")
    if tuple(norm_weight_kv.shape) != (D,) or norm_weight_kv.dtype != torch.float32:
        raise ValueError(f"norm_weight_kv must be [{D}] float32")
    if tuple(rope_sin.shape) != (t, DR) or rope_sin.dtype != torch.float32:
        raise ValueError(f"rope_sin must be [{t},{DR}] float32")
    if tuple(rope_cos.shape) != (t, DR) or rope_cos.dtype != torch.float32:
        raise ValueError(f"rope_cos must be [{t},{DR}] float32")
    if (
        tuple(cache_index.shape) != (t,)
        or cache_index.dtype != torch.int64
        or not cache_index.is_contiguous()
    ):
        raise ValueError(f"cache_index must be contiguous [{t}] int64")
    if (
        kv_cache.dim() != 4
        or kv_cache.shape[2] != 1
        or kv_cache.shape[3] < KV_RECORD_BYTES
    ):
        raise ValueError(
            f"kv_cache must be [P,BS,1,C>= {KV_RECORD_BYTES}] uint8, "
            f"got {tuple(kv_cache.shape)}"
        )
    if kv_cache.dtype != torch.uint8:
        raise ValueError(f"kv_cache must be uint8, got {kv_cache.dtype}")
    if int(kv_cache.stride(3)) != 1:
        raise ValueError(f"kv_cache last stride must be 1, got {kv_cache.stride(3)}")
    pages, block_size = int(kv_cache.shape[0]), int(kv_cache.shape[1])
    cache_rows = pages * block_size
    if block_size <= 0 or cache_rows <= 0:
        raise ValueError("kv_cache P/BS must be positive")
    row_stride = int(kv_cache.stride(1))
    page_stride = int(kv_cache.stride(0))
    if row_stride < KV_RECORD_BYTES or row_stride % 32:
        raise ValueError(
            f"row_stride must be >= {KV_RECORD_BYTES} and 32B aligned, got {row_stride}"
        )
    if page_stride < block_size * row_stride or page_stride % 32:
        raise ValueError(
            f"page_stride must be >= BS*row_stride ({block_size * row_stride}) "
            f"and 32B aligned, got {page_stride}"
        )
    needed = (pages - 1) * page_stride + (block_size - 1) * row_stride + KV_RECORD_BYTES
    storage_bytes = (
        kv_cache.untyped_storage().nbytes()
        - kv_cache.storage_offset() * kv_cache.element_size()
    )
    if storage_bytes < needed:
        raise ValueError(
            f"kv_cache backing storage {storage_bytes} < physical write range {needed}"
        )
    # Storage gate: W8 E4M3 weights are NZ; the W4 carrier is the plain ND
    # packed grid (no format cast, no permutation).
    for name, w in (("wqa", wqa), ("wkv", wkv)):
        if torch_npu.get_npu_format(w) != FRACTAL_NZ:
            raise ValueError(
                f"{name} must be FRACTAL_NZ (call to_nz() once at load time)"
            )
    if wqb_w4 and torch_npu.get_npu_format(wqb) == FRACTAL_NZ:
        raise ValueError("wqb W4 must stay the plain ND packed grid (no to_nz())")
    return t, block_size, cache_rows, page_stride, row_stride, storage_bytes, wqb_w4


def _fused_grid():
    """MIX kernel grid: each block = 1 AIC + 2 AIV, so blocks <= min(cube, vector//2)."""
    try:
        info = get_platform_info()
        cube = int(info.cube_core_num)
        vector = int(info.vector_core_num)
    except Exception:  # noqa: BLE001
        cube, vector = 32, 64
    if cube <= 0 or vector < cube:
        cube, vector = 32, 64
    return max(1, min(cube, vector // 2))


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
    """Public entry: validate metadata, allocate outputs+workspace, launch once.

    Returns ``(q bf16[T,N,D], qr e4m3[T,R], descale_qr int8[T,R/64,2])``;
    ``kv_cache`` is updated in place. ``wqb_dtype`` explicitly selects
    MXFP8 ("w8a8", default) or MXFP4 ("w4a8"); ``wqa_dtype`` supports W8 only.
    The wrapper does no device compute.
    """
    (t, block_size, cache_rows, page_stride, row_stride, _storage_bytes, wqb_w4) = (
        _validate_metadata(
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
            wqa_dtype,
            wqb_dtype,
        )
    )
    dev = x.device
    if qr_norm is None:
        qr_norm = torch.empty((1, R), dtype=torch.bfloat16, device=dev)
        emit_qr_norm = 0
    else:
        if (
            tuple(qr_norm.shape) != (t, R)
            or qr_norm.dtype != torch.bfloat16
            or not qr_norm.is_contiguous()
        ):
            raise ValueError(f"qr_norm must be contiguous bf16 [{t},{R}]")
        emit_qr_norm = 1
    grid = _fused_grid()
    n_tiles_w4 = (t + W4_BASE_M - 1) // W4_BASE_M
    split_k_w4 = wqb_w4 and n_tiles_w4 * W4_NA1 * 2 <= grid
    ws_rows = 2 * n_tiles_w4 * W4_BASE_M if split_k_w4 else t
    q = torch.empty((t, N, D), dtype=torch.bfloat16, device=dev)
    qr = torch.empty((t, R), dtype=torch.float8_e4m3fn, device=dev)
    descale_qr = torch.empty((t, R // 64, 2), dtype=torch.float8_e8m0fnu, device=dev)
    workspace = torch.empty((ws_rows * (R + D) * 4,), dtype=torch.uint8, device=dev)
    tiling = AttnProloguePyptoTiling(
        t=t,
        cache_rows=cache_rows,
        block_size=block_size,
        block_stride=page_stride,
        row_stride=row_stride,
        ws_rows=ws_rows,
        norm_eps=float(norm_eps),
        emit_qr_norm=emit_qr_norm,
    )
    profile_max_t = W4_W4_WEIGHT_L2_STREAM_MAX_T if wqb_w4 else BASE_M
    profile = 0 if t <= profile_max_t else 1
    # The kernel's logical record width is fixed at 544. This view preserves
    # the physical page/row strides and backing storage for padded caches.
    kernel_cache = kv_cache[..., :KV_RECORD_BYTES]
    attn_prologue_pypto_kernel[
        None,
        grid,
        {
            "Profile": profile,
            "QrNorm": emit_qr_norm,
            "PackedA1": 0,
            "WqbW4": wqb_w4,
            "W4Fused": int(wqb_w4 and n_tiles_w4 == 1),
            "WideM": int((not wqb_w4) and t > 256),
            "MidM": int((not wqb_w4) and 96 < t <= 128),
            "BigM": int((not wqb_w4) and 128 < t <= 256),
        },
    ](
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
        kernel_cache,
        qr_norm,
        q,
        qr,
        descale_qr,
        workspace,
        tiling,
    )
    return q, qr, descale_qr.view(torch.int8)
