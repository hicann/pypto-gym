#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ruff: noqa: F821
"""Shared Vector/pipeline helpers for the MegaMhcPypto kernel.

Kept in a separate module so the batch16 and batch8 specializations share one
implementation. Only plain compile-time constants live here; Width/BlockJobs are
injected into the kernel module and stay in mega_mhc_pypto.py.
"""

import pypto_pro.language as pl
from pypto_pro.language import Vf as vf

F32 = pl.DT_FP32
B16 = pl.DT_BF16
CHUNK = 256
SLOW_BATCH = 1
SLOW_CHUNK = 512
SLOW_PLANE = 8


@pl.vector_function
def _slow_dot_first(r0, r1, r2, r3, w, partial, scores, route):
    p = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=F32)
    for output in pl.range(0, 24, SLOW_PLANE):
        if SLOW_BATCH > 0:
            if SLOW_PLANE > 0:
                a0_0 = vf.full(0.0, p, dtype=F32)
                if False:
                    a0_0 = vf.load_align(partial, [0 + output + 0, 0])
            if SLOW_PLANE > 1:
                a0_1 = vf.full(0.0, p, dtype=F32)
                if False:
                    a0_1 = vf.load_align(partial, [0 + output + 1, 0])
            if SLOW_PLANE > 2:
                a0_2 = vf.full(0.0, p, dtype=F32)
                if False:
                    a0_2 = vf.load_align(partial, [0 + output + 2, 0])
            if SLOW_PLANE > 3:
                a0_3 = vf.full(0.0, p, dtype=F32)
                if False:
                    a0_3 = vf.load_align(partial, [0 + output + 3, 0])
            if SLOW_PLANE > 4:
                a0_4 = vf.full(0.0, p, dtype=F32)
                if False:
                    a0_4 = vf.load_align(partial, [0 + output + 4, 0])
            if SLOW_PLANE > 5:
                a0_5 = vf.full(0.0, p, dtype=F32)
                if False:
                    a0_5 = vf.load_align(partial, [0 + output + 5, 0])
            if SLOW_PLANE > 6:
                a0_6 = vf.full(0.0, p, dtype=F32)
                if False:
                    a0_6 = vf.load_align(partial, [0 + output + 6, 0])
            if SLOW_PLANE > 7:
                a0_7 = vf.full(0.0, p, dtype=F32)
                if False:
                    a0_7 = vf.load_align(partial, [0 + output + 7, 0])
        if SLOW_BATCH > 1:
            if SLOW_PLANE > 0:
                a1_0 = vf.full(0.0, p, dtype=F32)
                if False:
                    a1_0 = vf.load_align(partial, [24 + output + 0, 0])
            if SLOW_PLANE > 1:
                a1_1 = vf.full(0.0, p, dtype=F32)
                if False:
                    a1_1 = vf.load_align(partial, [24 + output + 1, 0])
            if SLOW_PLANE > 2:
                a1_2 = vf.full(0.0, p, dtype=F32)
                if False:
                    a1_2 = vf.load_align(partial, [24 + output + 2, 0])
            if SLOW_PLANE > 3:
                a1_3 = vf.full(0.0, p, dtype=F32)
                if False:
                    a1_3 = vf.load_align(partial, [24 + output + 3, 0])
            if SLOW_PLANE > 4:
                a1_4 = vf.full(0.0, p, dtype=F32)
                if False:
                    a1_4 = vf.load_align(partial, [24 + output + 4, 0])
            if SLOW_PLANE > 5:
                a1_5 = vf.full(0.0, p, dtype=F32)
                if False:
                    a1_5 = vf.load_align(partial, [24 + output + 5, 0])
            if SLOW_PLANE > 6:
                a1_6 = vf.full(0.0, p, dtype=F32)
                if False:
                    a1_6 = vf.load_align(partial, [24 + output + 6, 0])
            if SLOW_PLANE > 7:
                a1_7 = vf.full(0.0, p, dtype=F32)
                if False:
                    a1_7 = vf.load_align(partial, [24 + output + 7, 0])
        if SLOW_BATCH > 2:
            if SLOW_PLANE > 0:
                a2_0 = vf.full(0.0, p, dtype=F32)
                if False:
                    a2_0 = vf.load_align(partial, [48 + output + 0, 0])
            if SLOW_PLANE > 1:
                a2_1 = vf.full(0.0, p, dtype=F32)
                if False:
                    a2_1 = vf.load_align(partial, [48 + output + 1, 0])
            if SLOW_PLANE > 2:
                a2_2 = vf.full(0.0, p, dtype=F32)
                if False:
                    a2_2 = vf.load_align(partial, [48 + output + 2, 0])
            if SLOW_PLANE > 3:
                a2_3 = vf.full(0.0, p, dtype=F32)
                if False:
                    a2_3 = vf.load_align(partial, [48 + output + 3, 0])
            if SLOW_PLANE > 4:
                a2_4 = vf.full(0.0, p, dtype=F32)
                if False:
                    a2_4 = vf.load_align(partial, [48 + output + 4, 0])
            if SLOW_PLANE > 5:
                a2_5 = vf.full(0.0, p, dtype=F32)
                if False:
                    a2_5 = vf.load_align(partial, [48 + output + 5, 0])
            if SLOW_PLANE > 6:
                a2_6 = vf.full(0.0, p, dtype=F32)
                if False:
                    a2_6 = vf.load_align(partial, [48 + output + 6, 0])
            if SLOW_PLANE > 7:
                a2_7 = vf.full(0.0, p, dtype=F32)
                if False:
                    a2_7 = vf.load_align(partial, [48 + output + 7, 0])
        if SLOW_BATCH > 3:
            if SLOW_PLANE > 0:
                a3_0 = vf.full(0.0, p, dtype=F32)
                if False:
                    a3_0 = vf.load_align(partial, [72 + output + 0, 0])
            if SLOW_PLANE > 1:
                a3_1 = vf.full(0.0, p, dtype=F32)
                if False:
                    a3_1 = vf.load_align(partial, [72 + output + 1, 0])
            if SLOW_PLANE > 2:
                a3_2 = vf.full(0.0, p, dtype=F32)
                if False:
                    a3_2 = vf.load_align(partial, [72 + output + 2, 0])
            if SLOW_PLANE > 3:
                a3_3 = vf.full(0.0, p, dtype=F32)
                if False:
                    a3_3 = vf.load_align(partial, [72 + output + 3, 0])
            if SLOW_PLANE > 4:
                a3_4 = vf.full(0.0, p, dtype=F32)
                if False:
                    a3_4 = vf.load_align(partial, [72 + output + 4, 0])
            if SLOW_PLANE > 5:
                a3_5 = vf.full(0.0, p, dtype=F32)
                if False:
                    a3_5 = vf.load_align(partial, [72 + output + 5, 0])
            if SLOW_PLANE > 6:
                a3_6 = vf.full(0.0, p, dtype=F32)
                if False:
                    a3_6 = vf.load_align(partial, [72 + output + 6, 0])
            if SLOW_PLANE > 7:
                a3_7 = vf.full(0.0, p, dtype=F32)
                if False:
                    a3_7 = vf.load_align(partial, [72 + output + 7, 0])
        for col in pl.range(0, SLOW_CHUNK, 64):
            if SLOW_BATCH > 0:
                rv0 = vf.load_align(r0, [route, col])
            if SLOW_BATCH > 1:
                rv1 = vf.load_align(r1, [route, col])
            if SLOW_BATCH > 2:
                rv2 = vf.load_align(r2, [route, col])
            if SLOW_BATCH > 3:
                rv3 = vf.load_align(r3, [route, col])
            if SLOW_PLANE > 0:
                wv0 = vf.load_align(w, [output + 0, col])
            if SLOW_PLANE > 1:
                wv1 = vf.load_align(w, [output + 1, col])
            if SLOW_PLANE > 2:
                wv2 = vf.load_align(w, [output + 2, col])
            if SLOW_PLANE > 3:
                wv3 = vf.load_align(w, [output + 3, col])
            if SLOW_PLANE > 0:
                if SLOW_BATCH > 0:
                    a0_0 = vf.mul_add_dst(rv0, wv0, p)
                if SLOW_BATCH > 1:
                    a1_0 = vf.mul_add_dst(rv1, wv0, p)
                if SLOW_BATCH > 2:
                    a2_0 = vf.mul_add_dst(rv2, wv0, p)
                if SLOW_BATCH > 3:
                    a3_0 = vf.mul_add_dst(rv3, wv0, p)
            if SLOW_PLANE > 1:
                if SLOW_BATCH > 0:
                    a0_1 = vf.mul_add_dst(rv0, wv1, p)
                if SLOW_BATCH > 1:
                    a1_1 = vf.mul_add_dst(rv1, wv1, p)
                if SLOW_BATCH > 2:
                    a2_1 = vf.mul_add_dst(rv2, wv1, p)
                if SLOW_BATCH > 3:
                    a3_1 = vf.mul_add_dst(rv3, wv1, p)
            if SLOW_PLANE > 2:
                if SLOW_BATCH > 0:
                    a0_2 = vf.mul_add_dst(rv0, wv2, p)
                if SLOW_BATCH > 1:
                    a1_2 = vf.mul_add_dst(rv1, wv2, p)
                if SLOW_BATCH > 2:
                    a2_2 = vf.mul_add_dst(rv2, wv2, p)
                if SLOW_BATCH > 3:
                    a3_2 = vf.mul_add_dst(rv3, wv2, p)
            if SLOW_PLANE > 3:
                if SLOW_BATCH > 0:
                    a0_3 = vf.mul_add_dst(rv0, wv3, p)
                if SLOW_BATCH > 1:
                    a1_3 = vf.mul_add_dst(rv1, wv3, p)
                if SLOW_BATCH > 2:
                    a2_3 = vf.mul_add_dst(rv2, wv3, p)
                if SLOW_BATCH > 3:
                    a3_3 = vf.mul_add_dst(rv3, wv3, p)
            if SLOW_PLANE > 4:
                wv0 = vf.load_align(w, [output + 4, col])
            if SLOW_PLANE > 5:
                wv1 = vf.load_align(w, [output + 5, col])
            if SLOW_PLANE > 6:
                wv2 = vf.load_align(w, [output + 6, col])
            if SLOW_PLANE > 7:
                wv3 = vf.load_align(w, [output + 7, col])
            if SLOW_PLANE > 4:
                if SLOW_BATCH > 0:
                    a0_4 = vf.mul_add_dst(rv0, wv0, p)
                if SLOW_BATCH > 1:
                    a1_4 = vf.mul_add_dst(rv1, wv0, p)
                if SLOW_BATCH > 2:
                    a2_4 = vf.mul_add_dst(rv2, wv0, p)
                if SLOW_BATCH > 3:
                    a3_4 = vf.mul_add_dst(rv3, wv0, p)
            if SLOW_PLANE > 5:
                if SLOW_BATCH > 0:
                    a0_5 = vf.mul_add_dst(rv0, wv1, p)
                if SLOW_BATCH > 1:
                    a1_5 = vf.mul_add_dst(rv1, wv1, p)
                if SLOW_BATCH > 2:
                    a2_5 = vf.mul_add_dst(rv2, wv1, p)
                if SLOW_BATCH > 3:
                    a3_5 = vf.mul_add_dst(rv3, wv1, p)
            if SLOW_PLANE > 6:
                if SLOW_BATCH > 0:
                    a0_6 = vf.mul_add_dst(rv0, wv2, p)
                if SLOW_BATCH > 1:
                    a1_6 = vf.mul_add_dst(rv1, wv2, p)
                if SLOW_BATCH > 2:
                    a2_6 = vf.mul_add_dst(rv2, wv2, p)
                if SLOW_BATCH > 3:
                    a3_6 = vf.mul_add_dst(rv3, wv2, p)
            if SLOW_PLANE > 7:
                if SLOW_BATCH > 0:
                    a0_7 = vf.mul_add_dst(rv0, wv3, p)
                if SLOW_BATCH > 1:
                    a1_7 = vf.mul_add_dst(rv1, wv3, p)
                if SLOW_BATCH > 2:
                    a2_7 = vf.mul_add_dst(rv2, wv3, p)
                if SLOW_BATCH > 3:
                    a3_7 = vf.mul_add_dst(rv3, wv3, p)
        if SLOW_BATCH > 0:
            if SLOW_PLANE > 0:
                if False:
                    value = vf.reduce_sum(a0_0, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        0 + output + 0,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a0_0, p, [0 + output + 0, 0])
            if SLOW_PLANE > 1:
                if False:
                    value = vf.reduce_sum(a0_1, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        0 + output + 1,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a0_1, p, [0 + output + 1, 0])
            if SLOW_PLANE > 2:
                if False:
                    value = vf.reduce_sum(a0_2, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        0 + output + 2,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a0_2, p, [0 + output + 2, 0])
            if SLOW_PLANE > 3:
                if False:
                    value = vf.reduce_sum(a0_3, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        0 + output + 3,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a0_3, p, [0 + output + 3, 0])
            if SLOW_PLANE > 4:
                if False:
                    value = vf.reduce_sum(a0_4, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        0 + output + 4,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a0_4, p, [0 + output + 4, 0])
            if SLOW_PLANE > 5:
                if False:
                    value = vf.reduce_sum(a0_5, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        0 + output + 5,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a0_5, p, [0 + output + 5, 0])
            if SLOW_PLANE > 6:
                if False:
                    value = vf.reduce_sum(a0_6, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        0 + output + 6,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a0_6, p, [0 + output + 6, 0])
            if SLOW_PLANE > 7:
                if False:
                    value = vf.reduce_sum(a0_7, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        0 + output + 7,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a0_7, p, [0 + output + 7, 0])
        if SLOW_BATCH > 1:
            if SLOW_PLANE > 0:
                if False:
                    value = vf.reduce_sum(a1_0, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        64 + output + 0,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a1_0, p, [24 + output + 0, 0])
            if SLOW_PLANE > 1:
                if False:
                    value = vf.reduce_sum(a1_1, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        64 + output + 1,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a1_1, p, [24 + output + 1, 0])
            if SLOW_PLANE > 2:
                if False:
                    value = vf.reduce_sum(a1_2, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        64 + output + 2,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a1_2, p, [24 + output + 2, 0])
            if SLOW_PLANE > 3:
                if False:
                    value = vf.reduce_sum(a1_3, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        64 + output + 3,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a1_3, p, [24 + output + 3, 0])
            if SLOW_PLANE > 4:
                if False:
                    value = vf.reduce_sum(a1_4, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        64 + output + 4,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a1_4, p, [24 + output + 4, 0])
            if SLOW_PLANE > 5:
                if False:
                    value = vf.reduce_sum(a1_5, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        64 + output + 5,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a1_5, p, [24 + output + 5, 0])
            if SLOW_PLANE > 6:
                if False:
                    value = vf.reduce_sum(a1_6, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        64 + output + 6,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a1_6, p, [24 + output + 6, 0])
            if SLOW_PLANE > 7:
                if False:
                    value = vf.reduce_sum(a1_7, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        64 + output + 7,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a1_7, p, [24 + output + 7, 0])
        if SLOW_BATCH > 2:
            if SLOW_PLANE > 0:
                if False:
                    value = vf.reduce_sum(a2_0, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        128 + output + 0,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a2_0, p, [48 + output + 0, 0])
            if SLOW_PLANE > 1:
                if False:
                    value = vf.reduce_sum(a2_1, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        128 + output + 1,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a2_1, p, [48 + output + 1, 0])
            if SLOW_PLANE > 2:
                if False:
                    value = vf.reduce_sum(a2_2, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        128 + output + 2,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a2_2, p, [48 + output + 2, 0])
            if SLOW_PLANE > 3:
                if False:
                    value = vf.reduce_sum(a2_3, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        128 + output + 3,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a2_3, p, [48 + output + 3, 0])
            if SLOW_PLANE > 4:
                if False:
                    value = vf.reduce_sum(a2_4, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        128 + output + 4,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a2_4, p, [48 + output + 4, 0])
            if SLOW_PLANE > 5:
                if False:
                    value = vf.reduce_sum(a2_5, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        128 + output + 5,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a2_5, p, [48 + output + 5, 0])
            if SLOW_PLANE > 6:
                if False:
                    value = vf.reduce_sum(a2_6, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        128 + output + 6,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a2_6, p, [48 + output + 6, 0])
            if SLOW_PLANE > 7:
                if False:
                    value = vf.reduce_sum(a2_7, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        128 + output + 7,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a2_7, p, [48 + output + 7, 0])
        if SLOW_BATCH > 3:
            if SLOW_PLANE > 0:
                if False:
                    value = vf.reduce_sum(a3_0, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        192 + output + 0,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a3_0, p, [72 + output + 0, 0])
            if SLOW_PLANE > 1:
                if False:
                    value = vf.reduce_sum(a3_1, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        192 + output + 1,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a3_1, p, [72 + output + 1, 0])
            if SLOW_PLANE > 2:
                if False:
                    value = vf.reduce_sum(a3_2, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        192 + output + 2,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a3_2, p, [72 + output + 2, 0])
            if SLOW_PLANE > 3:
                if False:
                    value = vf.reduce_sum(a3_3, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        192 + output + 3,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a3_3, p, [72 + output + 3, 0])
            if SLOW_PLANE > 4:
                if False:
                    value = vf.reduce_sum(a3_4, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        192 + output + 4,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a3_4, p, [72 + output + 4, 0])
            if SLOW_PLANE > 5:
                if False:
                    value = vf.reduce_sum(a3_5, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        192 + output + 5,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a3_5, p, [72 + output + 5, 0])
            if SLOW_PLANE > 6:
                if False:
                    value = vf.reduce_sum(a3_6, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        192 + output + 6,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a3_6, p, [72 + output + 6, 0])
            if SLOW_PLANE > 7:
                if False:
                    value = vf.reduce_sum(a3_7, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        192 + output + 7,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a3_7, p, [72 + output + 7, 0])


@pl.vector_function
def _slow_dot_accum(r0, r1, r2, r3, w, partial, scores, route):
    p = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=F32)
    for output in pl.range(0, 24, SLOW_PLANE):
        if SLOW_BATCH > 0:
            if SLOW_PLANE > 0:
                a0_0 = vf.full(0.0, p, dtype=F32)
                if True:
                    a0_0 = vf.load_align(partial, [0 + output + 0, 0])
            if SLOW_PLANE > 1:
                a0_1 = vf.full(0.0, p, dtype=F32)
                if True:
                    a0_1 = vf.load_align(partial, [0 + output + 1, 0])
            if SLOW_PLANE > 2:
                a0_2 = vf.full(0.0, p, dtype=F32)
                if True:
                    a0_2 = vf.load_align(partial, [0 + output + 2, 0])
            if SLOW_PLANE > 3:
                a0_3 = vf.full(0.0, p, dtype=F32)
                if True:
                    a0_3 = vf.load_align(partial, [0 + output + 3, 0])
            if SLOW_PLANE > 4:
                a0_4 = vf.full(0.0, p, dtype=F32)
                if True:
                    a0_4 = vf.load_align(partial, [0 + output + 4, 0])
            if SLOW_PLANE > 5:
                a0_5 = vf.full(0.0, p, dtype=F32)
                if True:
                    a0_5 = vf.load_align(partial, [0 + output + 5, 0])
            if SLOW_PLANE > 6:
                a0_6 = vf.full(0.0, p, dtype=F32)
                if True:
                    a0_6 = vf.load_align(partial, [0 + output + 6, 0])
            if SLOW_PLANE > 7:
                a0_7 = vf.full(0.0, p, dtype=F32)
                if True:
                    a0_7 = vf.load_align(partial, [0 + output + 7, 0])
        if SLOW_BATCH > 1:
            if SLOW_PLANE > 0:
                a1_0 = vf.full(0.0, p, dtype=F32)
                if True:
                    a1_0 = vf.load_align(partial, [24 + output + 0, 0])
            if SLOW_PLANE > 1:
                a1_1 = vf.full(0.0, p, dtype=F32)
                if True:
                    a1_1 = vf.load_align(partial, [24 + output + 1, 0])
            if SLOW_PLANE > 2:
                a1_2 = vf.full(0.0, p, dtype=F32)
                if True:
                    a1_2 = vf.load_align(partial, [24 + output + 2, 0])
            if SLOW_PLANE > 3:
                a1_3 = vf.full(0.0, p, dtype=F32)
                if True:
                    a1_3 = vf.load_align(partial, [24 + output + 3, 0])
            if SLOW_PLANE > 4:
                a1_4 = vf.full(0.0, p, dtype=F32)
                if True:
                    a1_4 = vf.load_align(partial, [24 + output + 4, 0])
            if SLOW_PLANE > 5:
                a1_5 = vf.full(0.0, p, dtype=F32)
                if True:
                    a1_5 = vf.load_align(partial, [24 + output + 5, 0])
            if SLOW_PLANE > 6:
                a1_6 = vf.full(0.0, p, dtype=F32)
                if True:
                    a1_6 = vf.load_align(partial, [24 + output + 6, 0])
            if SLOW_PLANE > 7:
                a1_7 = vf.full(0.0, p, dtype=F32)
                if True:
                    a1_7 = vf.load_align(partial, [24 + output + 7, 0])
        if SLOW_BATCH > 2:
            if SLOW_PLANE > 0:
                a2_0 = vf.full(0.0, p, dtype=F32)
                if True:
                    a2_0 = vf.load_align(partial, [48 + output + 0, 0])
            if SLOW_PLANE > 1:
                a2_1 = vf.full(0.0, p, dtype=F32)
                if True:
                    a2_1 = vf.load_align(partial, [48 + output + 1, 0])
            if SLOW_PLANE > 2:
                a2_2 = vf.full(0.0, p, dtype=F32)
                if True:
                    a2_2 = vf.load_align(partial, [48 + output + 2, 0])
            if SLOW_PLANE > 3:
                a2_3 = vf.full(0.0, p, dtype=F32)
                if True:
                    a2_3 = vf.load_align(partial, [48 + output + 3, 0])
            if SLOW_PLANE > 4:
                a2_4 = vf.full(0.0, p, dtype=F32)
                if True:
                    a2_4 = vf.load_align(partial, [48 + output + 4, 0])
            if SLOW_PLANE > 5:
                a2_5 = vf.full(0.0, p, dtype=F32)
                if True:
                    a2_5 = vf.load_align(partial, [48 + output + 5, 0])
            if SLOW_PLANE > 6:
                a2_6 = vf.full(0.0, p, dtype=F32)
                if True:
                    a2_6 = vf.load_align(partial, [48 + output + 6, 0])
            if SLOW_PLANE > 7:
                a2_7 = vf.full(0.0, p, dtype=F32)
                if True:
                    a2_7 = vf.load_align(partial, [48 + output + 7, 0])
        if SLOW_BATCH > 3:
            if SLOW_PLANE > 0:
                a3_0 = vf.full(0.0, p, dtype=F32)
                if True:
                    a3_0 = vf.load_align(partial, [72 + output + 0, 0])
            if SLOW_PLANE > 1:
                a3_1 = vf.full(0.0, p, dtype=F32)
                if True:
                    a3_1 = vf.load_align(partial, [72 + output + 1, 0])
            if SLOW_PLANE > 2:
                a3_2 = vf.full(0.0, p, dtype=F32)
                if True:
                    a3_2 = vf.load_align(partial, [72 + output + 2, 0])
            if SLOW_PLANE > 3:
                a3_3 = vf.full(0.0, p, dtype=F32)
                if True:
                    a3_3 = vf.load_align(partial, [72 + output + 3, 0])
            if SLOW_PLANE > 4:
                a3_4 = vf.full(0.0, p, dtype=F32)
                if True:
                    a3_4 = vf.load_align(partial, [72 + output + 4, 0])
            if SLOW_PLANE > 5:
                a3_5 = vf.full(0.0, p, dtype=F32)
                if True:
                    a3_5 = vf.load_align(partial, [72 + output + 5, 0])
            if SLOW_PLANE > 6:
                a3_6 = vf.full(0.0, p, dtype=F32)
                if True:
                    a3_6 = vf.load_align(partial, [72 + output + 6, 0])
            if SLOW_PLANE > 7:
                a3_7 = vf.full(0.0, p, dtype=F32)
                if True:
                    a3_7 = vf.load_align(partial, [72 + output + 7, 0])
        for col in pl.range(0, SLOW_CHUNK, 64):
            if SLOW_BATCH > 0:
                rv0 = vf.load_align(r0, [route, col])
            if SLOW_BATCH > 1:
                rv1 = vf.load_align(r1, [route, col])
            if SLOW_BATCH > 2:
                rv2 = vf.load_align(r2, [route, col])
            if SLOW_BATCH > 3:
                rv3 = vf.load_align(r3, [route, col])
            if SLOW_PLANE > 0:
                wv0 = vf.load_align(w, [output + 0, col])
            if SLOW_PLANE > 1:
                wv1 = vf.load_align(w, [output + 1, col])
            if SLOW_PLANE > 2:
                wv2 = vf.load_align(w, [output + 2, col])
            if SLOW_PLANE > 3:
                wv3 = vf.load_align(w, [output + 3, col])
            if SLOW_PLANE > 0:
                if SLOW_BATCH > 0:
                    a0_0 = vf.mul_add_dst(rv0, wv0, p)
                if SLOW_BATCH > 1:
                    a1_0 = vf.mul_add_dst(rv1, wv0, p)
                if SLOW_BATCH > 2:
                    a2_0 = vf.mul_add_dst(rv2, wv0, p)
                if SLOW_BATCH > 3:
                    a3_0 = vf.mul_add_dst(rv3, wv0, p)
            if SLOW_PLANE > 1:
                if SLOW_BATCH > 0:
                    a0_1 = vf.mul_add_dst(rv0, wv1, p)
                if SLOW_BATCH > 1:
                    a1_1 = vf.mul_add_dst(rv1, wv1, p)
                if SLOW_BATCH > 2:
                    a2_1 = vf.mul_add_dst(rv2, wv1, p)
                if SLOW_BATCH > 3:
                    a3_1 = vf.mul_add_dst(rv3, wv1, p)
            if SLOW_PLANE > 2:
                if SLOW_BATCH > 0:
                    a0_2 = vf.mul_add_dst(rv0, wv2, p)
                if SLOW_BATCH > 1:
                    a1_2 = vf.mul_add_dst(rv1, wv2, p)
                if SLOW_BATCH > 2:
                    a2_2 = vf.mul_add_dst(rv2, wv2, p)
                if SLOW_BATCH > 3:
                    a3_2 = vf.mul_add_dst(rv3, wv2, p)
            if SLOW_PLANE > 3:
                if SLOW_BATCH > 0:
                    a0_3 = vf.mul_add_dst(rv0, wv3, p)
                if SLOW_BATCH > 1:
                    a1_3 = vf.mul_add_dst(rv1, wv3, p)
                if SLOW_BATCH > 2:
                    a2_3 = vf.mul_add_dst(rv2, wv3, p)
                if SLOW_BATCH > 3:
                    a3_3 = vf.mul_add_dst(rv3, wv3, p)
            if SLOW_PLANE > 4:
                wv0 = vf.load_align(w, [output + 4, col])
            if SLOW_PLANE > 5:
                wv1 = vf.load_align(w, [output + 5, col])
            if SLOW_PLANE > 6:
                wv2 = vf.load_align(w, [output + 6, col])
            if SLOW_PLANE > 7:
                wv3 = vf.load_align(w, [output + 7, col])
            if SLOW_PLANE > 4:
                if SLOW_BATCH > 0:
                    a0_4 = vf.mul_add_dst(rv0, wv0, p)
                if SLOW_BATCH > 1:
                    a1_4 = vf.mul_add_dst(rv1, wv0, p)
                if SLOW_BATCH > 2:
                    a2_4 = vf.mul_add_dst(rv2, wv0, p)
                if SLOW_BATCH > 3:
                    a3_4 = vf.mul_add_dst(rv3, wv0, p)
            if SLOW_PLANE > 5:
                if SLOW_BATCH > 0:
                    a0_5 = vf.mul_add_dst(rv0, wv1, p)
                if SLOW_BATCH > 1:
                    a1_5 = vf.mul_add_dst(rv1, wv1, p)
                if SLOW_BATCH > 2:
                    a2_5 = vf.mul_add_dst(rv2, wv1, p)
                if SLOW_BATCH > 3:
                    a3_5 = vf.mul_add_dst(rv3, wv1, p)
            if SLOW_PLANE > 6:
                if SLOW_BATCH > 0:
                    a0_6 = vf.mul_add_dst(rv0, wv2, p)
                if SLOW_BATCH > 1:
                    a1_6 = vf.mul_add_dst(rv1, wv2, p)
                if SLOW_BATCH > 2:
                    a2_6 = vf.mul_add_dst(rv2, wv2, p)
                if SLOW_BATCH > 3:
                    a3_6 = vf.mul_add_dst(rv3, wv2, p)
            if SLOW_PLANE > 7:
                if SLOW_BATCH > 0:
                    a0_7 = vf.mul_add_dst(rv0, wv3, p)
                if SLOW_BATCH > 1:
                    a1_7 = vf.mul_add_dst(rv1, wv3, p)
                if SLOW_BATCH > 2:
                    a2_7 = vf.mul_add_dst(rv2, wv3, p)
                if SLOW_BATCH > 3:
                    a3_7 = vf.mul_add_dst(rv3, wv3, p)
        if SLOW_BATCH > 0:
            if SLOW_PLANE > 0:
                if False:
                    value = vf.reduce_sum(a0_0, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        0 + output + 0,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a0_0, p, [0 + output + 0, 0])
            if SLOW_PLANE > 1:
                if False:
                    value = vf.reduce_sum(a0_1, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        0 + output + 1,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a0_1, p, [0 + output + 1, 0])
            if SLOW_PLANE > 2:
                if False:
                    value = vf.reduce_sum(a0_2, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        0 + output + 2,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a0_2, p, [0 + output + 2, 0])
            if SLOW_PLANE > 3:
                if False:
                    value = vf.reduce_sum(a0_3, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        0 + output + 3,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a0_3, p, [0 + output + 3, 0])
            if SLOW_PLANE > 4:
                if False:
                    value = vf.reduce_sum(a0_4, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        0 + output + 4,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a0_4, p, [0 + output + 4, 0])
            if SLOW_PLANE > 5:
                if False:
                    value = vf.reduce_sum(a0_5, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        0 + output + 5,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a0_5, p, [0 + output + 5, 0])
            if SLOW_PLANE > 6:
                if False:
                    value = vf.reduce_sum(a0_6, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        0 + output + 6,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a0_6, p, [0 + output + 6, 0])
            if SLOW_PLANE > 7:
                if False:
                    value = vf.reduce_sum(a0_7, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        0 + output + 7,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a0_7, p, [0 + output + 7, 0])
        if SLOW_BATCH > 1:
            if SLOW_PLANE > 0:
                if False:
                    value = vf.reduce_sum(a1_0, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        64 + output + 0,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a1_0, p, [24 + output + 0, 0])
            if SLOW_PLANE > 1:
                if False:
                    value = vf.reduce_sum(a1_1, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        64 + output + 1,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a1_1, p, [24 + output + 1, 0])
            if SLOW_PLANE > 2:
                if False:
                    value = vf.reduce_sum(a1_2, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        64 + output + 2,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a1_2, p, [24 + output + 2, 0])
            if SLOW_PLANE > 3:
                if False:
                    value = vf.reduce_sum(a1_3, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        64 + output + 3,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a1_3, p, [24 + output + 3, 0])
            if SLOW_PLANE > 4:
                if False:
                    value = vf.reduce_sum(a1_4, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        64 + output + 4,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a1_4, p, [24 + output + 4, 0])
            if SLOW_PLANE > 5:
                if False:
                    value = vf.reduce_sum(a1_5, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        64 + output + 5,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a1_5, p, [24 + output + 5, 0])
            if SLOW_PLANE > 6:
                if False:
                    value = vf.reduce_sum(a1_6, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        64 + output + 6,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a1_6, p, [24 + output + 6, 0])
            if SLOW_PLANE > 7:
                if False:
                    value = vf.reduce_sum(a1_7, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        64 + output + 7,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a1_7, p, [24 + output + 7, 0])
        if SLOW_BATCH > 2:
            if SLOW_PLANE > 0:
                if False:
                    value = vf.reduce_sum(a2_0, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        128 + output + 0,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a2_0, p, [48 + output + 0, 0])
            if SLOW_PLANE > 1:
                if False:
                    value = vf.reduce_sum(a2_1, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        128 + output + 1,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a2_1, p, [48 + output + 1, 0])
            if SLOW_PLANE > 2:
                if False:
                    value = vf.reduce_sum(a2_2, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        128 + output + 2,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a2_2, p, [48 + output + 2, 0])
            if SLOW_PLANE > 3:
                if False:
                    value = vf.reduce_sum(a2_3, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        128 + output + 3,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a2_3, p, [48 + output + 3, 0])
            if SLOW_PLANE > 4:
                if False:
                    value = vf.reduce_sum(a2_4, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        128 + output + 4,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a2_4, p, [48 + output + 4, 0])
            if SLOW_PLANE > 5:
                if False:
                    value = vf.reduce_sum(a2_5, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        128 + output + 5,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a2_5, p, [48 + output + 5, 0])
            if SLOW_PLANE > 6:
                if False:
                    value = vf.reduce_sum(a2_6, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        128 + output + 6,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a2_6, p, [48 + output + 6, 0])
            if SLOW_PLANE > 7:
                if False:
                    value = vf.reduce_sum(a2_7, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        128 + output + 7,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a2_7, p, [48 + output + 7, 0])
        if SLOW_BATCH > 3:
            if SLOW_PLANE > 0:
                if False:
                    value = vf.reduce_sum(a3_0, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        192 + output + 0,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a3_0, p, [72 + output + 0, 0])
            if SLOW_PLANE > 1:
                if False:
                    value = vf.reduce_sum(a3_1, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        192 + output + 1,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a3_1, p, [72 + output + 1, 0])
            if SLOW_PLANE > 2:
                if False:
                    value = vf.reduce_sum(a3_2, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        192 + output + 2,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a3_2, p, [72 + output + 2, 0])
            if SLOW_PLANE > 3:
                if False:
                    value = vf.reduce_sum(a3_3, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        192 + output + 3,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a3_3, p, [72 + output + 3, 0])
            if SLOW_PLANE > 4:
                if False:
                    value = vf.reduce_sum(a3_4, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        192 + output + 4,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a3_4, p, [72 + output + 4, 0])
            if SLOW_PLANE > 5:
                if False:
                    value = vf.reduce_sum(a3_5, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        192 + output + 5,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a3_5, p, [72 + output + 5, 0])
            if SLOW_PLANE > 6:
                if False:
                    value = vf.reduce_sum(a3_6, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        192 + output + 6,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a3_6, p, [72 + output + 6, 0])
            if SLOW_PLANE > 7:
                if False:
                    value = vf.reduce_sum(a3_7, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        192 + output + 7,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a3_7, p, [72 + output + 7, 0])


@pl.vector_function
def _slow_dot_last(r0, r1, r2, r3, w, partial, scores, route):
    p = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=F32)
    for output in pl.range(0, 24, SLOW_PLANE):
        if SLOW_BATCH > 0:
            if SLOW_PLANE > 0:
                a0_0 = vf.full(0.0, p, dtype=F32)
                if True:
                    a0_0 = vf.load_align(partial, [0 + output + 0, 0])
            if SLOW_PLANE > 1:
                a0_1 = vf.full(0.0, p, dtype=F32)
                if True:
                    a0_1 = vf.load_align(partial, [0 + output + 1, 0])
            if SLOW_PLANE > 2:
                a0_2 = vf.full(0.0, p, dtype=F32)
                if True:
                    a0_2 = vf.load_align(partial, [0 + output + 2, 0])
            if SLOW_PLANE > 3:
                a0_3 = vf.full(0.0, p, dtype=F32)
                if True:
                    a0_3 = vf.load_align(partial, [0 + output + 3, 0])
            if SLOW_PLANE > 4:
                a0_4 = vf.full(0.0, p, dtype=F32)
                if True:
                    a0_4 = vf.load_align(partial, [0 + output + 4, 0])
            if SLOW_PLANE > 5:
                a0_5 = vf.full(0.0, p, dtype=F32)
                if True:
                    a0_5 = vf.load_align(partial, [0 + output + 5, 0])
            if SLOW_PLANE > 6:
                a0_6 = vf.full(0.0, p, dtype=F32)
                if True:
                    a0_6 = vf.load_align(partial, [0 + output + 6, 0])
            if SLOW_PLANE > 7:
                a0_7 = vf.full(0.0, p, dtype=F32)
                if True:
                    a0_7 = vf.load_align(partial, [0 + output + 7, 0])
        if SLOW_BATCH > 1:
            if SLOW_PLANE > 0:
                a1_0 = vf.full(0.0, p, dtype=F32)
                if True:
                    a1_0 = vf.load_align(partial, [24 + output + 0, 0])
            if SLOW_PLANE > 1:
                a1_1 = vf.full(0.0, p, dtype=F32)
                if True:
                    a1_1 = vf.load_align(partial, [24 + output + 1, 0])
            if SLOW_PLANE > 2:
                a1_2 = vf.full(0.0, p, dtype=F32)
                if True:
                    a1_2 = vf.load_align(partial, [24 + output + 2, 0])
            if SLOW_PLANE > 3:
                a1_3 = vf.full(0.0, p, dtype=F32)
                if True:
                    a1_3 = vf.load_align(partial, [24 + output + 3, 0])
            if SLOW_PLANE > 4:
                a1_4 = vf.full(0.0, p, dtype=F32)
                if True:
                    a1_4 = vf.load_align(partial, [24 + output + 4, 0])
            if SLOW_PLANE > 5:
                a1_5 = vf.full(0.0, p, dtype=F32)
                if True:
                    a1_5 = vf.load_align(partial, [24 + output + 5, 0])
            if SLOW_PLANE > 6:
                a1_6 = vf.full(0.0, p, dtype=F32)
                if True:
                    a1_6 = vf.load_align(partial, [24 + output + 6, 0])
            if SLOW_PLANE > 7:
                a1_7 = vf.full(0.0, p, dtype=F32)
                if True:
                    a1_7 = vf.load_align(partial, [24 + output + 7, 0])
        if SLOW_BATCH > 2:
            if SLOW_PLANE > 0:
                a2_0 = vf.full(0.0, p, dtype=F32)
                if True:
                    a2_0 = vf.load_align(partial, [48 + output + 0, 0])
            if SLOW_PLANE > 1:
                a2_1 = vf.full(0.0, p, dtype=F32)
                if True:
                    a2_1 = vf.load_align(partial, [48 + output + 1, 0])
            if SLOW_PLANE > 2:
                a2_2 = vf.full(0.0, p, dtype=F32)
                if True:
                    a2_2 = vf.load_align(partial, [48 + output + 2, 0])
            if SLOW_PLANE > 3:
                a2_3 = vf.full(0.0, p, dtype=F32)
                if True:
                    a2_3 = vf.load_align(partial, [48 + output + 3, 0])
            if SLOW_PLANE > 4:
                a2_4 = vf.full(0.0, p, dtype=F32)
                if True:
                    a2_4 = vf.load_align(partial, [48 + output + 4, 0])
            if SLOW_PLANE > 5:
                a2_5 = vf.full(0.0, p, dtype=F32)
                if True:
                    a2_5 = vf.load_align(partial, [48 + output + 5, 0])
            if SLOW_PLANE > 6:
                a2_6 = vf.full(0.0, p, dtype=F32)
                if True:
                    a2_6 = vf.load_align(partial, [48 + output + 6, 0])
            if SLOW_PLANE > 7:
                a2_7 = vf.full(0.0, p, dtype=F32)
                if True:
                    a2_7 = vf.load_align(partial, [48 + output + 7, 0])
        if SLOW_BATCH > 3:
            if SLOW_PLANE > 0:
                a3_0 = vf.full(0.0, p, dtype=F32)
                if True:
                    a3_0 = vf.load_align(partial, [72 + output + 0, 0])
            if SLOW_PLANE > 1:
                a3_1 = vf.full(0.0, p, dtype=F32)
                if True:
                    a3_1 = vf.load_align(partial, [72 + output + 1, 0])
            if SLOW_PLANE > 2:
                a3_2 = vf.full(0.0, p, dtype=F32)
                if True:
                    a3_2 = vf.load_align(partial, [72 + output + 2, 0])
            if SLOW_PLANE > 3:
                a3_3 = vf.full(0.0, p, dtype=F32)
                if True:
                    a3_3 = vf.load_align(partial, [72 + output + 3, 0])
            if SLOW_PLANE > 4:
                a3_4 = vf.full(0.0, p, dtype=F32)
                if True:
                    a3_4 = vf.load_align(partial, [72 + output + 4, 0])
            if SLOW_PLANE > 5:
                a3_5 = vf.full(0.0, p, dtype=F32)
                if True:
                    a3_5 = vf.load_align(partial, [72 + output + 5, 0])
            if SLOW_PLANE > 6:
                a3_6 = vf.full(0.0, p, dtype=F32)
                if True:
                    a3_6 = vf.load_align(partial, [72 + output + 6, 0])
            if SLOW_PLANE > 7:
                a3_7 = vf.full(0.0, p, dtype=F32)
                if True:
                    a3_7 = vf.load_align(partial, [72 + output + 7, 0])
        for col in pl.range(0, SLOW_CHUNK, 64):
            if SLOW_BATCH > 0:
                rv0 = vf.load_align(r0, [route, col])
            if SLOW_BATCH > 1:
                rv1 = vf.load_align(r1, [route, col])
            if SLOW_BATCH > 2:
                rv2 = vf.load_align(r2, [route, col])
            if SLOW_BATCH > 3:
                rv3 = vf.load_align(r3, [route, col])
            if SLOW_PLANE > 0:
                wv0 = vf.load_align(w, [output + 0, col])
            if SLOW_PLANE > 1:
                wv1 = vf.load_align(w, [output + 1, col])
            if SLOW_PLANE > 2:
                wv2 = vf.load_align(w, [output + 2, col])
            if SLOW_PLANE > 3:
                wv3 = vf.load_align(w, [output + 3, col])
            if SLOW_PLANE > 0:
                if SLOW_BATCH > 0:
                    a0_0 = vf.mul_add_dst(rv0, wv0, p)
                if SLOW_BATCH > 1:
                    a1_0 = vf.mul_add_dst(rv1, wv0, p)
                if SLOW_BATCH > 2:
                    a2_0 = vf.mul_add_dst(rv2, wv0, p)
                if SLOW_BATCH > 3:
                    a3_0 = vf.mul_add_dst(rv3, wv0, p)
            if SLOW_PLANE > 1:
                if SLOW_BATCH > 0:
                    a0_1 = vf.mul_add_dst(rv0, wv1, p)
                if SLOW_BATCH > 1:
                    a1_1 = vf.mul_add_dst(rv1, wv1, p)
                if SLOW_BATCH > 2:
                    a2_1 = vf.mul_add_dst(rv2, wv1, p)
                if SLOW_BATCH > 3:
                    a3_1 = vf.mul_add_dst(rv3, wv1, p)
            if SLOW_PLANE > 2:
                if SLOW_BATCH > 0:
                    a0_2 = vf.mul_add_dst(rv0, wv2, p)
                if SLOW_BATCH > 1:
                    a1_2 = vf.mul_add_dst(rv1, wv2, p)
                if SLOW_BATCH > 2:
                    a2_2 = vf.mul_add_dst(rv2, wv2, p)
                if SLOW_BATCH > 3:
                    a3_2 = vf.mul_add_dst(rv3, wv2, p)
            if SLOW_PLANE > 3:
                if SLOW_BATCH > 0:
                    a0_3 = vf.mul_add_dst(rv0, wv3, p)
                if SLOW_BATCH > 1:
                    a1_3 = vf.mul_add_dst(rv1, wv3, p)
                if SLOW_BATCH > 2:
                    a2_3 = vf.mul_add_dst(rv2, wv3, p)
                if SLOW_BATCH > 3:
                    a3_3 = vf.mul_add_dst(rv3, wv3, p)
            if SLOW_PLANE > 4:
                wv0 = vf.load_align(w, [output + 4, col])
            if SLOW_PLANE > 5:
                wv1 = vf.load_align(w, [output + 5, col])
            if SLOW_PLANE > 6:
                wv2 = vf.load_align(w, [output + 6, col])
            if SLOW_PLANE > 7:
                wv3 = vf.load_align(w, [output + 7, col])
            if SLOW_PLANE > 4:
                if SLOW_BATCH > 0:
                    a0_4 = vf.mul_add_dst(rv0, wv0, p)
                if SLOW_BATCH > 1:
                    a1_4 = vf.mul_add_dst(rv1, wv0, p)
                if SLOW_BATCH > 2:
                    a2_4 = vf.mul_add_dst(rv2, wv0, p)
                if SLOW_BATCH > 3:
                    a3_4 = vf.mul_add_dst(rv3, wv0, p)
            if SLOW_PLANE > 5:
                if SLOW_BATCH > 0:
                    a0_5 = vf.mul_add_dst(rv0, wv1, p)
                if SLOW_BATCH > 1:
                    a1_5 = vf.mul_add_dst(rv1, wv1, p)
                if SLOW_BATCH > 2:
                    a2_5 = vf.mul_add_dst(rv2, wv1, p)
                if SLOW_BATCH > 3:
                    a3_5 = vf.mul_add_dst(rv3, wv1, p)
            if SLOW_PLANE > 6:
                if SLOW_BATCH > 0:
                    a0_6 = vf.mul_add_dst(rv0, wv2, p)
                if SLOW_BATCH > 1:
                    a1_6 = vf.mul_add_dst(rv1, wv2, p)
                if SLOW_BATCH > 2:
                    a2_6 = vf.mul_add_dst(rv2, wv2, p)
                if SLOW_BATCH > 3:
                    a3_6 = vf.mul_add_dst(rv3, wv2, p)
            if SLOW_PLANE > 7:
                if SLOW_BATCH > 0:
                    a0_7 = vf.mul_add_dst(rv0, wv3, p)
                if SLOW_BATCH > 1:
                    a1_7 = vf.mul_add_dst(rv1, wv3, p)
                if SLOW_BATCH > 2:
                    a2_7 = vf.mul_add_dst(rv2, wv3, p)
                if SLOW_BATCH > 3:
                    a3_7 = vf.mul_add_dst(rv3, wv3, p)
        if SLOW_BATCH > 0:
            if SLOW_PLANE > 0:
                if True:
                    value = vf.reduce_sum(a0_0, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        0 + output + 0,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a0_0, p, [0 + output + 0, 0])
            if SLOW_PLANE > 1:
                if True:
                    value = vf.reduce_sum(a0_1, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        0 + output + 1,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a0_1, p, [0 + output + 1, 0])
            if SLOW_PLANE > 2:
                if True:
                    value = vf.reduce_sum(a0_2, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        0 + output + 2,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a0_2, p, [0 + output + 2, 0])
            if SLOW_PLANE > 3:
                if True:
                    value = vf.reduce_sum(a0_3, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        0 + output + 3,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a0_3, p, [0 + output + 3, 0])
            if SLOW_PLANE > 4:
                if True:
                    value = vf.reduce_sum(a0_4, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        0 + output + 4,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a0_4, p, [0 + output + 4, 0])
            if SLOW_PLANE > 5:
                if True:
                    value = vf.reduce_sum(a0_5, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        0 + output + 5,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a0_5, p, [0 + output + 5, 0])
            if SLOW_PLANE > 6:
                if True:
                    value = vf.reduce_sum(a0_6, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        0 + output + 6,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a0_6, p, [0 + output + 6, 0])
            if SLOW_PLANE > 7:
                if True:
                    value = vf.reduce_sum(a0_7, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        0 + output + 7,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a0_7, p, [0 + output + 7, 0])
        if SLOW_BATCH > 1:
            if SLOW_PLANE > 0:
                if True:
                    value = vf.reduce_sum(a1_0, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        64 + output + 0,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a1_0, p, [24 + output + 0, 0])
            if SLOW_PLANE > 1:
                if True:
                    value = vf.reduce_sum(a1_1, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        64 + output + 1,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a1_1, p, [24 + output + 1, 0])
            if SLOW_PLANE > 2:
                if True:
                    value = vf.reduce_sum(a1_2, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        64 + output + 2,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a1_2, p, [24 + output + 2, 0])
            if SLOW_PLANE > 3:
                if True:
                    value = vf.reduce_sum(a1_3, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        64 + output + 3,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a1_3, p, [24 + output + 3, 0])
            if SLOW_PLANE > 4:
                if True:
                    value = vf.reduce_sum(a1_4, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        64 + output + 4,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a1_4, p, [24 + output + 4, 0])
            if SLOW_PLANE > 5:
                if True:
                    value = vf.reduce_sum(a1_5, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        64 + output + 5,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a1_5, p, [24 + output + 5, 0])
            if SLOW_PLANE > 6:
                if True:
                    value = vf.reduce_sum(a1_6, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        64 + output + 6,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a1_6, p, [24 + output + 6, 0])
            if SLOW_PLANE > 7:
                if True:
                    value = vf.reduce_sum(a1_7, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        64 + output + 7,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a1_7, p, [24 + output + 7, 0])
        if SLOW_BATCH > 2:
            if SLOW_PLANE > 0:
                if True:
                    value = vf.reduce_sum(a2_0, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        128 + output + 0,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a2_0, p, [48 + output + 0, 0])
            if SLOW_PLANE > 1:
                if True:
                    value = vf.reduce_sum(a2_1, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        128 + output + 1,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a2_1, p, [48 + output + 1, 0])
            if SLOW_PLANE > 2:
                if True:
                    value = vf.reduce_sum(a2_2, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        128 + output + 2,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a2_2, p, [48 + output + 2, 0])
            if SLOW_PLANE > 3:
                if True:
                    value = vf.reduce_sum(a2_3, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        128 + output + 3,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a2_3, p, [48 + output + 3, 0])
            if SLOW_PLANE > 4:
                if True:
                    value = vf.reduce_sum(a2_4, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        128 + output + 4,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a2_4, p, [48 + output + 4, 0])
            if SLOW_PLANE > 5:
                if True:
                    value = vf.reduce_sum(a2_5, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        128 + output + 5,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a2_5, p, [48 + output + 5, 0])
            if SLOW_PLANE > 6:
                if True:
                    value = vf.reduce_sum(a2_6, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        128 + output + 6,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a2_6, p, [48 + output + 6, 0])
            if SLOW_PLANE > 7:
                if True:
                    value = vf.reduce_sum(a2_7, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        128 + output + 7,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a2_7, p, [48 + output + 7, 0])
        if SLOW_BATCH > 3:
            if SLOW_PLANE > 0:
                if True:
                    value = vf.reduce_sum(a3_0, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        192 + output + 0,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a3_0, p, [72 + output + 0, 0])
            if SLOW_PLANE > 1:
                if True:
                    value = vf.reduce_sum(a3_1, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        192 + output + 1,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a3_1, p, [72 + output + 1, 0])
            if SLOW_PLANE > 2:
                if True:
                    value = vf.reduce_sum(a3_2, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        192 + output + 2,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a3_2, p, [72 + output + 2, 0])
            if SLOW_PLANE > 3:
                if True:
                    value = vf.reduce_sum(a3_3, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        192 + output + 3,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a3_3, p, [72 + output + 3, 0])
            if SLOW_PLANE > 4:
                if True:
                    value = vf.reduce_sum(a3_4, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        192 + output + 4,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a3_4, p, [72 + output + 4, 0])
            if SLOW_PLANE > 5:
                if True:
                    value = vf.reduce_sum(a3_5, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        192 + output + 5,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a3_5, p, [72 + output + 5, 0])
            if SLOW_PLANE > 6:
                if True:
                    value = vf.reduce_sum(a3_6, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        192 + output + 6,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a3_6, p, [72 + output + 6, 0])
            if SLOW_PLANE > 7:
                if True:
                    value = vf.reduce_sum(a3_7, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        192 + output + 7,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a3_7, p, [72 + output + 7, 0])


@pl.vector_function
def _slow_finish_pair(
    scores,
    stats,
    scales,
    bases,
    prev,
    post,
    comb,
    pre_eps,
    post_scale,
    repeat,
    eps,
    count,
):
    pall = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=F32)
    pu = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    ids = vf.arange(0, dtype=pl.DT_UINT32)
    c4 = vf.full(4, pu, dtype=pl.DT_UINT32)
    c8 = vf.full(8, pu, dtype=pl.DT_UINT32)
    c24 = vf.full(24, pu, dtype=pl.DT_UINT32)
    c31 = vf.full(31, pu, dtype=pl.DT_UINT32)
    c32 = vf.full(32, pu, dtype=pl.DT_UINT32)
    c7 = vf.full(7, pu, dtype=pl.DT_UINT32)
    uthree = vf.full(3, pu, dtype=pl.DT_UINT32)
    uone = vf.full(1, pu, dtype=pl.DT_UINT32)
    localid = vf.and_(ids, c31, pu)
    tokenbase = vf.and_(ids, c32, pu)
    first = vf.lt(ids, c32, pu)
    pcount = vf.update_mask(count * 32, dtype=F32)
    p24 = vf.lt(localid, c24, pcount)
    p8 = vf.lt(localid, c8, pcount)
    lt4 = vf.lt(localid, c4, pu)
    lt8 = vf.lt(localid, c8, pu)
    s0 = vf.load_align(scales, 0, dist=pl.LoadDist.BRC_B32)
    s1 = vf.load_align(scales, 1, dist=pl.LoadDist.BRC_B32)
    s2 = vf.load_align(scales, 2, dist=pl.LoadDist.BRC_B32)
    scale01 = vf.select(s0, s1, lt4)
    scale = vf.select(scale01, s2, lt8)
    rawbase = vf.load_align(bases, 0)
    base = vf.gather(rawbase, localid)
    q0 = vf.load_align(scores, 0)
    q1 = vf.load_align(scores, 64)
    q0 = vf.gather(q0, localid)
    q1 = vf.gather(q1, localid)
    q = vf.select(q0, q1, first)
    inv0 = vf.load_align(stats, 0, dist=pl.LoadDist.BRC_B32)
    inv1 = vf.load_align(stats, 8, dist=pl.LoadDist.BRC_B32)
    inv = vf.select(inv0, inv1, first)
    value = vf.mul(q, inv, p24)
    value = vf.mul(value, scale, p24)
    value = vf.add(value, base, p24)
    one = vf.full(1.0, pall, dtype=F32)
    neg = vf.muls(value, -1.0, p8)
    expv = vf.exp(neg, p8)
    den = vf.adds(expv, 1.0, p8)
    sig = vf.div(one, den, p8)
    cols = vf.and_(ids, c7, pu)
    row = vf.shift_right(ids, 3, pu)
    row01 = vf.and_(row, uone, pu)
    idx = vf.shift_left(row01, 5, pu)
    idx = vf.add(idx, cols, pu)
    pv = vf.gather(sig, idx)
    pv = vf.adds(pv, pre_eps, pall)
    pstore = vf.update_mask(count * 8, dtype=F32)
    pstore = vf.lt(cols, c4, pstore)
    vf.store_align(prev, pv, pstore, 0)
    postidx = vf.adds(idx, 4, pu)
    pp = vf.gather(sig, postidx)
    pp = vf.muls(pp, post_scale, pall)
    vf.store_align(post, pp, pstore, 0)
    active = vf.lt(cols, c4, pcount)
    matrixrow = vf.and_(row, uthree, pu)
    qidx = vf.shift_left(matrixrow, 2, pu)
    qidx = vf.add(qidx, cols, pu)
    qidx = vf.add(qidx, tokenbase, pu)
    qidx = vf.adds(qidx, 8, pu)
    v = vf.gather(value, qidx)
    mx = vf.reduce_max(v, active, datablock=True)
    mb = vf.gather(mx, row)
    v = vf.sub(v, mb, active)
    v = vf.exp(v, active)
    sums = vf.reduce_sum(v, active, datablock=True)
    sb = vf.gather(sums, row)
    v = vf.div(v, sb, active)
    v = vf.adds(v, eps, active)
    colidx = vf.add(tokenbase, cols, pu)
    i1 = vf.adds(colidx, 8, pu)
    i2 = vf.adds(colidx, 16, pu)
    i3 = vf.adds(colidx, 24, pu)
    c0 = vf.gather(v, colidx)
    c1 = vf.gather(v, i1)
    c2 = vf.gather(v, i2)
    c3 = vf.gather(v, i3)
    cs = vf.add(c0, c1, active)
    cs = vf.add(cs, c2, active)
    cs = vf.add(cs, c3, active)
    cs = vf.adds(cs, eps, active)
    v = vf.div(v, cs, active)
    for _ in pl.range(repeat - 1):
        sums = vf.reduce_sum(v, active, datablock=True)
        sb = vf.gather(sums, row)
        sb = vf.adds(sb, eps, active)
        v = vf.div(v, sb, active)
        c0 = vf.gather(v, colidx)
        c1 = vf.gather(v, i1)
        c2 = vf.gather(v, i2)
        c3 = vf.gather(v, i3)
        cs = vf.add(c0, c1, active)
        cs = vf.add(cs, c2, active)
        cs = vf.add(cs, c3, active)
        cs = vf.adds(cs, eps, active)
        v = vf.div(v, cs, active)
    vf.store_align(comb, v, active, 0)


@pl.vector_function
def _slow_dot_last_finish_single(
    r0,
    r1,
    r2,
    r3,
    w,
    partial,
    scores,
    route,
    stats,
    scales,
    bases,
    prev,
    post,
    comb,
    pre_eps,
    post_scale,
    repeat,
    eps,
    count,
):
    p = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=F32)
    for output in pl.range(0, 24, SLOW_PLANE):
        if SLOW_BATCH > 0:
            if SLOW_PLANE > 0:
                a0_0 = vf.full(0.0, p, dtype=F32)
                if True:
                    a0_0 = vf.load_align(partial, [0 + output + 0, 0])
            if SLOW_PLANE > 1:
                a0_1 = vf.full(0.0, p, dtype=F32)
                if True:
                    a0_1 = vf.load_align(partial, [0 + output + 1, 0])
            if SLOW_PLANE > 2:
                a0_2 = vf.full(0.0, p, dtype=F32)
                if True:
                    a0_2 = vf.load_align(partial, [0 + output + 2, 0])
            if SLOW_PLANE > 3:
                a0_3 = vf.full(0.0, p, dtype=F32)
                if True:
                    a0_3 = vf.load_align(partial, [0 + output + 3, 0])
            if SLOW_PLANE > 4:
                a0_4 = vf.full(0.0, p, dtype=F32)
                if True:
                    a0_4 = vf.load_align(partial, [0 + output + 4, 0])
            if SLOW_PLANE > 5:
                a0_5 = vf.full(0.0, p, dtype=F32)
                if True:
                    a0_5 = vf.load_align(partial, [0 + output + 5, 0])
            if SLOW_PLANE > 6:
                a0_6 = vf.full(0.0, p, dtype=F32)
                if True:
                    a0_6 = vf.load_align(partial, [0 + output + 6, 0])
            if SLOW_PLANE > 7:
                a0_7 = vf.full(0.0, p, dtype=F32)
                if True:
                    a0_7 = vf.load_align(partial, [0 + output + 7, 0])
        if SLOW_BATCH > 1:
            if SLOW_PLANE > 0:
                a1_0 = vf.full(0.0, p, dtype=F32)
                if True:
                    a1_0 = vf.load_align(partial, [24 + output + 0, 0])
            if SLOW_PLANE > 1:
                a1_1 = vf.full(0.0, p, dtype=F32)
                if True:
                    a1_1 = vf.load_align(partial, [24 + output + 1, 0])
            if SLOW_PLANE > 2:
                a1_2 = vf.full(0.0, p, dtype=F32)
                if True:
                    a1_2 = vf.load_align(partial, [24 + output + 2, 0])
            if SLOW_PLANE > 3:
                a1_3 = vf.full(0.0, p, dtype=F32)
                if True:
                    a1_3 = vf.load_align(partial, [24 + output + 3, 0])
            if SLOW_PLANE > 4:
                a1_4 = vf.full(0.0, p, dtype=F32)
                if True:
                    a1_4 = vf.load_align(partial, [24 + output + 4, 0])
            if SLOW_PLANE > 5:
                a1_5 = vf.full(0.0, p, dtype=F32)
                if True:
                    a1_5 = vf.load_align(partial, [24 + output + 5, 0])
            if SLOW_PLANE > 6:
                a1_6 = vf.full(0.0, p, dtype=F32)
                if True:
                    a1_6 = vf.load_align(partial, [24 + output + 6, 0])
            if SLOW_PLANE > 7:
                a1_7 = vf.full(0.0, p, dtype=F32)
                if True:
                    a1_7 = vf.load_align(partial, [24 + output + 7, 0])
        if SLOW_BATCH > 2:
            if SLOW_PLANE > 0:
                a2_0 = vf.full(0.0, p, dtype=F32)
                if True:
                    a2_0 = vf.load_align(partial, [48 + output + 0, 0])
            if SLOW_PLANE > 1:
                a2_1 = vf.full(0.0, p, dtype=F32)
                if True:
                    a2_1 = vf.load_align(partial, [48 + output + 1, 0])
            if SLOW_PLANE > 2:
                a2_2 = vf.full(0.0, p, dtype=F32)
                if True:
                    a2_2 = vf.load_align(partial, [48 + output + 2, 0])
            if SLOW_PLANE > 3:
                a2_3 = vf.full(0.0, p, dtype=F32)
                if True:
                    a2_3 = vf.load_align(partial, [48 + output + 3, 0])
            if SLOW_PLANE > 4:
                a2_4 = vf.full(0.0, p, dtype=F32)
                if True:
                    a2_4 = vf.load_align(partial, [48 + output + 4, 0])
            if SLOW_PLANE > 5:
                a2_5 = vf.full(0.0, p, dtype=F32)
                if True:
                    a2_5 = vf.load_align(partial, [48 + output + 5, 0])
            if SLOW_PLANE > 6:
                a2_6 = vf.full(0.0, p, dtype=F32)
                if True:
                    a2_6 = vf.load_align(partial, [48 + output + 6, 0])
            if SLOW_PLANE > 7:
                a2_7 = vf.full(0.0, p, dtype=F32)
                if True:
                    a2_7 = vf.load_align(partial, [48 + output + 7, 0])
        if SLOW_BATCH > 3:
            if SLOW_PLANE > 0:
                a3_0 = vf.full(0.0, p, dtype=F32)
                if True:
                    a3_0 = vf.load_align(partial, [72 + output + 0, 0])
            if SLOW_PLANE > 1:
                a3_1 = vf.full(0.0, p, dtype=F32)
                if True:
                    a3_1 = vf.load_align(partial, [72 + output + 1, 0])
            if SLOW_PLANE > 2:
                a3_2 = vf.full(0.0, p, dtype=F32)
                if True:
                    a3_2 = vf.load_align(partial, [72 + output + 2, 0])
            if SLOW_PLANE > 3:
                a3_3 = vf.full(0.0, p, dtype=F32)
                if True:
                    a3_3 = vf.load_align(partial, [72 + output + 3, 0])
            if SLOW_PLANE > 4:
                a3_4 = vf.full(0.0, p, dtype=F32)
                if True:
                    a3_4 = vf.load_align(partial, [72 + output + 4, 0])
            if SLOW_PLANE > 5:
                a3_5 = vf.full(0.0, p, dtype=F32)
                if True:
                    a3_5 = vf.load_align(partial, [72 + output + 5, 0])
            if SLOW_PLANE > 6:
                a3_6 = vf.full(0.0, p, dtype=F32)
                if True:
                    a3_6 = vf.load_align(partial, [72 + output + 6, 0])
            if SLOW_PLANE > 7:
                a3_7 = vf.full(0.0, p, dtype=F32)
                if True:
                    a3_7 = vf.load_align(partial, [72 + output + 7, 0])
        for col in pl.range(0, SLOW_CHUNK, 64):
            if SLOW_BATCH > 0:
                rv0 = vf.load_align(r0, [route, col])
            if SLOW_BATCH > 1:
                rv1 = vf.load_align(r1, [route, col])
            if SLOW_BATCH > 2:
                rv2 = vf.load_align(r2, [route, col])
            if SLOW_BATCH > 3:
                rv3 = vf.load_align(r3, [route, col])
            if SLOW_PLANE > 0:
                wv0 = vf.load_align(w, [output + 0, col])
            if SLOW_PLANE > 1:
                wv1 = vf.load_align(w, [output + 1, col])
            if SLOW_PLANE > 2:
                wv2 = vf.load_align(w, [output + 2, col])
            if SLOW_PLANE > 3:
                wv3 = vf.load_align(w, [output + 3, col])
            if SLOW_PLANE > 0:
                if SLOW_BATCH > 0:
                    a0_0 = vf.mul_add_dst(rv0, wv0, p)
                if SLOW_BATCH > 1:
                    a1_0 = vf.mul_add_dst(rv1, wv0, p)
                if SLOW_BATCH > 2:
                    a2_0 = vf.mul_add_dst(rv2, wv0, p)
                if SLOW_BATCH > 3:
                    a3_0 = vf.mul_add_dst(rv3, wv0, p)
            if SLOW_PLANE > 1:
                if SLOW_BATCH > 0:
                    a0_1 = vf.mul_add_dst(rv0, wv1, p)
                if SLOW_BATCH > 1:
                    a1_1 = vf.mul_add_dst(rv1, wv1, p)
                if SLOW_BATCH > 2:
                    a2_1 = vf.mul_add_dst(rv2, wv1, p)
                if SLOW_BATCH > 3:
                    a3_1 = vf.mul_add_dst(rv3, wv1, p)
            if SLOW_PLANE > 2:
                if SLOW_BATCH > 0:
                    a0_2 = vf.mul_add_dst(rv0, wv2, p)
                if SLOW_BATCH > 1:
                    a1_2 = vf.mul_add_dst(rv1, wv2, p)
                if SLOW_BATCH > 2:
                    a2_2 = vf.mul_add_dst(rv2, wv2, p)
                if SLOW_BATCH > 3:
                    a3_2 = vf.mul_add_dst(rv3, wv2, p)
            if SLOW_PLANE > 3:
                if SLOW_BATCH > 0:
                    a0_3 = vf.mul_add_dst(rv0, wv3, p)
                if SLOW_BATCH > 1:
                    a1_3 = vf.mul_add_dst(rv1, wv3, p)
                if SLOW_BATCH > 2:
                    a2_3 = vf.mul_add_dst(rv2, wv3, p)
                if SLOW_BATCH > 3:
                    a3_3 = vf.mul_add_dst(rv3, wv3, p)
            if SLOW_PLANE > 4:
                wv0 = vf.load_align(w, [output + 4, col])
            if SLOW_PLANE > 5:
                wv1 = vf.load_align(w, [output + 5, col])
            if SLOW_PLANE > 6:
                wv2 = vf.load_align(w, [output + 6, col])
            if SLOW_PLANE > 7:
                wv3 = vf.load_align(w, [output + 7, col])
            if SLOW_PLANE > 4:
                if SLOW_BATCH > 0:
                    a0_4 = vf.mul_add_dst(rv0, wv0, p)
                if SLOW_BATCH > 1:
                    a1_4 = vf.mul_add_dst(rv1, wv0, p)
                if SLOW_BATCH > 2:
                    a2_4 = vf.mul_add_dst(rv2, wv0, p)
                if SLOW_BATCH > 3:
                    a3_4 = vf.mul_add_dst(rv3, wv0, p)
            if SLOW_PLANE > 5:
                if SLOW_BATCH > 0:
                    a0_5 = vf.mul_add_dst(rv0, wv1, p)
                if SLOW_BATCH > 1:
                    a1_5 = vf.mul_add_dst(rv1, wv1, p)
                if SLOW_BATCH > 2:
                    a2_5 = vf.mul_add_dst(rv2, wv1, p)
                if SLOW_BATCH > 3:
                    a3_5 = vf.mul_add_dst(rv3, wv1, p)
            if SLOW_PLANE > 6:
                if SLOW_BATCH > 0:
                    a0_6 = vf.mul_add_dst(rv0, wv2, p)
                if SLOW_BATCH > 1:
                    a1_6 = vf.mul_add_dst(rv1, wv2, p)
                if SLOW_BATCH > 2:
                    a2_6 = vf.mul_add_dst(rv2, wv2, p)
                if SLOW_BATCH > 3:
                    a3_6 = vf.mul_add_dst(rv3, wv2, p)
            if SLOW_PLANE > 7:
                if SLOW_BATCH > 0:
                    a0_7 = vf.mul_add_dst(rv0, wv3, p)
                if SLOW_BATCH > 1:
                    a1_7 = vf.mul_add_dst(rv1, wv3, p)
                if SLOW_BATCH > 2:
                    a2_7 = vf.mul_add_dst(rv2, wv3, p)
                if SLOW_BATCH > 3:
                    a3_7 = vf.mul_add_dst(rv3, wv3, p)
        if SLOW_BATCH > 0:
            if SLOW_PLANE > 0:
                if True:
                    value = vf.reduce_sum(a0_0, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        0 + output + 0,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a0_0, p, [0 + output + 0, 0])
            if SLOW_PLANE > 1:
                if True:
                    value = vf.reduce_sum(a0_1, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        0 + output + 1,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a0_1, p, [0 + output + 1, 0])
            if SLOW_PLANE > 2:
                if True:
                    value = vf.reduce_sum(a0_2, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        0 + output + 2,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a0_2, p, [0 + output + 2, 0])
            if SLOW_PLANE > 3:
                if True:
                    value = vf.reduce_sum(a0_3, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        0 + output + 3,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a0_3, p, [0 + output + 3, 0])
            if SLOW_PLANE > 4:
                if True:
                    value = vf.reduce_sum(a0_4, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        0 + output + 4,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a0_4, p, [0 + output + 4, 0])
            if SLOW_PLANE > 5:
                if True:
                    value = vf.reduce_sum(a0_5, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        0 + output + 5,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a0_5, p, [0 + output + 5, 0])
            if SLOW_PLANE > 6:
                if True:
                    value = vf.reduce_sum(a0_6, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        0 + output + 6,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a0_6, p, [0 + output + 6, 0])
            if SLOW_PLANE > 7:
                if True:
                    value = vf.reduce_sum(a0_7, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        0 + output + 7,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a0_7, p, [0 + output + 7, 0])
        if SLOW_BATCH > 1:
            if SLOW_PLANE > 0:
                if True:
                    value = vf.reduce_sum(a1_0, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        64 + output + 0,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a1_0, p, [24 + output + 0, 0])
            if SLOW_PLANE > 1:
                if True:
                    value = vf.reduce_sum(a1_1, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        64 + output + 1,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a1_1, p, [24 + output + 1, 0])
            if SLOW_PLANE > 2:
                if True:
                    value = vf.reduce_sum(a1_2, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        64 + output + 2,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a1_2, p, [24 + output + 2, 0])
            if SLOW_PLANE > 3:
                if True:
                    value = vf.reduce_sum(a1_3, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        64 + output + 3,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a1_3, p, [24 + output + 3, 0])
            if SLOW_PLANE > 4:
                if True:
                    value = vf.reduce_sum(a1_4, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        64 + output + 4,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a1_4, p, [24 + output + 4, 0])
            if SLOW_PLANE > 5:
                if True:
                    value = vf.reduce_sum(a1_5, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        64 + output + 5,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a1_5, p, [24 + output + 5, 0])
            if SLOW_PLANE > 6:
                if True:
                    value = vf.reduce_sum(a1_6, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        64 + output + 6,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a1_6, p, [24 + output + 6, 0])
            if SLOW_PLANE > 7:
                if True:
                    value = vf.reduce_sum(a1_7, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        64 + output + 7,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a1_7, p, [24 + output + 7, 0])
        if SLOW_BATCH > 2:
            if SLOW_PLANE > 0:
                if True:
                    value = vf.reduce_sum(a2_0, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        128 + output + 0,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a2_0, p, [48 + output + 0, 0])
            if SLOW_PLANE > 1:
                if True:
                    value = vf.reduce_sum(a2_1, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        128 + output + 1,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a2_1, p, [48 + output + 1, 0])
            if SLOW_PLANE > 2:
                if True:
                    value = vf.reduce_sum(a2_2, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        128 + output + 2,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a2_2, p, [48 + output + 2, 0])
            if SLOW_PLANE > 3:
                if True:
                    value = vf.reduce_sum(a2_3, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        128 + output + 3,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a2_3, p, [48 + output + 3, 0])
            if SLOW_PLANE > 4:
                if True:
                    value = vf.reduce_sum(a2_4, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        128 + output + 4,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a2_4, p, [48 + output + 4, 0])
            if SLOW_PLANE > 5:
                if True:
                    value = vf.reduce_sum(a2_5, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        128 + output + 5,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a2_5, p, [48 + output + 5, 0])
            if SLOW_PLANE > 6:
                if True:
                    value = vf.reduce_sum(a2_6, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        128 + output + 6,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a2_6, p, [48 + output + 6, 0])
            if SLOW_PLANE > 7:
                if True:
                    value = vf.reduce_sum(a2_7, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        128 + output + 7,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a2_7, p, [48 + output + 7, 0])
        if SLOW_BATCH > 3:
            if SLOW_PLANE > 0:
                if True:
                    value = vf.reduce_sum(a3_0, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        192 + output + 0,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a3_0, p, [72 + output + 0, 0])
            if SLOW_PLANE > 1:
                if True:
                    value = vf.reduce_sum(a3_1, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        192 + output + 1,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a3_1, p, [72 + output + 1, 0])
            if SLOW_PLANE > 2:
                if True:
                    value = vf.reduce_sum(a3_2, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        192 + output + 2,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a3_2, p, [72 + output + 2, 0])
            if SLOW_PLANE > 3:
                if True:
                    value = vf.reduce_sum(a3_3, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        192 + output + 3,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a3_3, p, [72 + output + 3, 0])
            if SLOW_PLANE > 4:
                if True:
                    value = vf.reduce_sum(a3_4, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        192 + output + 4,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a3_4, p, [72 + output + 4, 0])
            if SLOW_PLANE > 5:
                if True:
                    value = vf.reduce_sum(a3_5, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        192 + output + 5,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a3_5, p, [72 + output + 5, 0])
            if SLOW_PLANE > 6:
                if True:
                    value = vf.reduce_sum(a3_6, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        192 + output + 6,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a3_6, p, [72 + output + 6, 0])
            if SLOW_PLANE > 7:
                if True:
                    value = vf.reduce_sum(a3_7, p)
                    vf.store_align(
                        scores,
                        value,
                        p,
                        192 + output + 7,
                        dist=pl.StoreDist.FIRST_ELEMENT_B32,
                    )
                else:
                    vf.store_align(partial, a3_7, p, [72 + output + 7, 0])
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
    pall = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=F32)
    pu = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    p24 = vf.update_mask(24, dtype=F32)
    p8 = vf.update_mask(8, dtype=F32)
    p4 = vf.update_mask(4, dtype=F32)
    p32 = vf.update_mask(32, dtype=pl.DT_UINT32)
    ids = vf.arange(0, dtype=pl.DT_UINT32)
    four = vf.full(4, pu, dtype=pl.DT_UINT32)
    eight = vf.full(8, pu, dtype=pl.DT_UINT32)
    lt4 = vf.lt(ids, four, pu)
    lt8 = vf.lt(ids, eight, pu)
    s0 = vf.load_align(scales, 0, dist=pl.LoadDist.BRC_B32)
    s1 = vf.load_align(scales, 1, dist=pl.LoadDist.BRC_B32)
    s2 = vf.load_align(scales, 2, dist=pl.LoadDist.BRC_B32)
    scale01 = vf.select(s0, s1, lt4)
    scale = vf.select(scale01, s2, lt8)
    one = vf.full(1.0, pall, dtype=F32)
    base = vf.load_align(bases, 0)
    idx4 = vf.adds(ids, 4, pu)
    seven = vf.full(7, pu, dtype=pl.DT_UINT32)
    cols = vf.and_(ids, seven, pu)
    rows = vf.shift_right(ids, 3, pu)
    active = vf.lt(cols, four, p32)
    r4 = vf.shift_left(rows, 2, pu)
    qidx = vf.add(r4, cols, pu)
    qidx = vf.adds(qidx, 8, pu)
    i1 = vf.adds(cols, 8, pu)
    i2 = vf.adds(cols, 16, pu)
    i3 = vf.adds(cols, 24, pu)
    inv = vf.load_align(stats, 0, dist=pl.LoadDist.BRC_B32)
    q = vf.load_align(scores, 0)
    value = vf.mul(q, inv, p24)
    value = vf.mul(value, scale, p24)
    value = vf.add(value, base, p24)
    neg = vf.muls(value, -1.0, p8)
    expv = vf.exp(neg, p8)
    den = vf.adds(expv, 1.0, p8)
    sig = vf.div(one, den, p8)
    sigpost = vf.gather(sig, idx4)
    pp = vf.muls(sigpost, post_scale, p4)
    vf.store_align(post, pp, p4, 0)
    pv = vf.adds(sig, pre_eps, p4)
    vf.store_align(prev, pv, p4, 0)
    v = vf.gather(value, qidx)
    mx = vf.reduce_max(v, active, datablock=True)
    mb = vf.gather(mx, rows)
    v = vf.sub(v, mb, active)
    v = vf.exp(v, active)
    sums = vf.reduce_sum(v, active, datablock=True)
    sb = vf.gather(sums, rows)
    v = vf.div(v, sb, active)
    v = vf.adds(v, eps, active)
    c0 = vf.gather(v, cols)
    c1 = vf.gather(v, i1)
    c2 = vf.gather(v, i2)
    c3 = vf.gather(v, i3)
    cs = vf.add(c0, c1, active)
    cs = vf.add(cs, c2, active)
    cs = vf.add(cs, c3, active)
    cs = vf.adds(cs, eps, active)
    v = vf.div(v, cs, active)
    for _ in pl.range(repeat - 1):
        sums = vf.reduce_sum(v, active, datablock=True)
        sb = vf.gather(sums, rows)
        sb = vf.adds(sb, eps, active)
        v = vf.div(v, sb, active)
        c0 = vf.gather(v, cols)
        c1 = vf.gather(v, i1)
        c2 = vf.gather(v, i2)
        c3 = vf.gather(v, i3)
        cs = vf.add(c0, c1, active)
        cs = vf.add(cs, c2, active)
        cs = vf.add(cs, c3, active)
        cs = vf.adds(cs, eps, active)
        v = vf.div(v, cs, active)
    vf.store_align(comb, v, active, 0)


@pl.vector_function
def range_init(scales, stats):
    p = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=F32)
    pu = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    p3 = vf.update_mask(3, dtype=F32)
    sv = vf.load_align(scales, [0, 0])
    bits = vf.bit_cast(sv, dtype=pl.DT_UINT32)
    signless = vf.full(2147483647, pu, dtype=pl.DT_UINT32)
    absolute = vf.and_(bits, signless, pu)
    exponent = vf.shift_right(absolute, 23, pu)
    ei = vf.bit_cast(exponent, dtype=pl.DT_INT32)
    ef = vf.astype(ei, p, dtype=F32)
    peak = vf.reduce_max(ef, p3)
    peak = vf.full(peak, p)
    threshold = vf.full(131.0, p, dtype=F32)
    unsafe = vf.ge(peak, threshold, p)
    one = vf.full(1.0, p, dtype=F32)
    zero = vf.full(0.0, p, dtype=F32)
    bad = vf.select(one, zero, unsafe)
    minimum = vf.full(255.0, p, dtype=F32)
    maximum = vf.full(0.0, p, dtype=F32)
    vf.store_align(stats, minimum, p, [0, 0])
    vf.store_align(stats, maximum, p, [1, 0])
    vf.store_align(stats, bad, p, [2, 0])


@pl.vector_function
def range_panel(w, stats, rows):
    p = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=F32)
    pu = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    signless = vf.full(2147483647, pu, dtype=pl.DT_UINT32)
    zero = vf.full(0, pu, dtype=pl.DT_UINT32)
    empty = vf.full(255.0, p, dtype=F32)
    minimum = vf.load_align(stats, [0, 0])
    maximum = vf.load_align(stats, [1, 0])
    for row in pl.range(rows):
        for col in pl.range(0, 256, 64):
            value = vf.load_align(w, [row, col])
            bits = vf.bit_cast(value, dtype=pl.DT_UINT32)
            absolute = vf.and_(bits, signless, pu)
            exponent = vf.shift_right(absolute, 23, pu)
            ei = vf.bit_cast(exponent, dtype=pl.DT_INT32)
            ef = vf.astype(ei, p, dtype=F32)
            nonzero = vf.ne(absolute, zero, pu)
            nonzero_exp = vf.select(ef, empty, nonzero)
            minimum = vf.min(minimum, nonzero_exp, p)
            maximum = vf.max(maximum, ef, p)
    vf.store_align(stats, minimum, p, [0, 0])
    vf.store_align(stats, maximum, p, [1, 0])


@pl.vector_function
def range_record(stats, out):
    p = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=F32)
    pu = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    pi = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_INT32)
    p8 = vf.update_mask(8, dtype=pl.DT_INT32)
    minimum = vf.load_align(stats, [0, 0])
    maximum = vf.load_align(stats, [1, 0])
    bad = vf.load_align(stats, [2, 0])
    minimum = vf.reduce_min(minimum, p)
    maximum = vf.reduce_max(maximum, p)
    minimum = vf.full(minimum, p)
    maximum = vf.full(maximum, p)
    zero = vf.full(0.0, p, dtype=F32)
    ids = vf.arange(0, dtype=pl.DT_UINT32)
    c0 = vf.full(0, pu, dtype=pl.DT_UINT32)
    c1 = vf.full(1, pu, dtype=pl.DT_UINT32)
    c2 = vf.full(2, pu, dtype=pl.DT_UINT32)
    m0 = vf.eq(ids, c0, pu)
    m1 = vf.eq(ids, c1, pu)
    m2 = vf.eq(ids, c2, pu)
    record = vf.select(bad, zero, m0)
    record = vf.select(minimum, record, m1)
    record = vf.select(maximum, record, m2)
    integer = vf.astype(record, pi, dtype=pl.DT_INT32)
    vf.store_align(out, integer, p8, [0, 0])


@pl.vector_function
def range_merge(records, out, shards):
    p = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=F32)
    pu = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    pi = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_INT32)
    p16 = vf.update_mask(16, dtype=pl.DT_INT32)
    minimum = vf.full(255.0, p, dtype=F32)
    maximum = vf.full(0.0, p, dtype=F32)
    bad = vf.full(0.0, p, dtype=F32)
    zero = vf.full(0.0, p, dtype=F32)  # noqa: F841
    one = vf.full(1.0, p, dtype=F32)
    low_bound = vf.full(32.0, p, dtype=F32)
    high_bound = vf.full(222.0, p, dtype=F32)
    span_bound = vf.full(64.0, p, dtype=F32)
    for shard in pl.range(shards):
        raw = vf.load_align(records, [shard // 4 * 4, 0])
        values = vf.astype(raw, p, dtype=F32)
        for sub in pl.range(2):
            i0 = vf.full(shard % 4 * 16 + sub * 8, pu, dtype=pl.DT_UINT32)
            i1 = vf.full(shard % 4 * 16 + sub * 8 + 1, pu, dtype=pl.DT_UINT32)
            i2 = vf.full(shard % 4 * 16 + sub * 8 + 2, pu, dtype=pl.DT_UINT32)
            b = vf.gather(values, i0)
            lo = vf.gather(values, i1)
            hi = vf.gather(values, i2)
            bad = vf.max(bad, b, p)
            minimum = vf.min(minimum, lo, p)
            maximum = vf.max(maximum, hi, p)
    low = vf.lt(minimum, low_bound, p)
    high = vf.gt(maximum, high_bound, p)
    span = vf.sub(maximum, minimum, p)
    wide = vf.gt(span, span_bound, p)
    bad = vf.select(one, bad, low)
    bad = vf.select(one, bad, high)
    bad = vf.select(one, bad, wide)
    integer = vf.astype(bad, pi, dtype=pl.DT_INT32)
    vf.store_align(out, integer, p16, [0, 0])


@pl.vector_function
def _post128_pack_first(
    r, x, u, post, comb, prev, partial, z0, z1, z2, z3, basecol, count, batch
):
    p = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=F32)
    ph = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=B16)
    pu = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    for row in pl.range(count):
        ss = vf.full(0.0, p, dtype=F32)
        us = vf.full(0.0, p, dtype=F32)
        xb_lo = vf.load_align(x, [row, basecol + 0], dist=pl.LoadDist.UNPK_B16)
        xv_lo = vf.astype(xb_lo, p, dtype=F32)
        rb = vf.load_align(r, [row * 4 + 0, basecol + 0], dist=pl.LoadDist.UNPK_B16)
        r0_lo = vf.astype(rb, p, dtype=F32)
        rb = vf.load_align(r, [row * 4 + 1, basecol + 0], dist=pl.LoadDist.UNPK_B16)
        r1_lo = vf.astype(rb, p, dtype=F32)
        rb = vf.load_align(r, [row * 4 + 2, basecol + 0], dist=pl.LoadDist.UNPK_B16)
        r2_lo = vf.astype(rb, p, dtype=F32)
        rb = vf.load_align(r, [row * 4 + 3, basecol + 0], dist=pl.LoadDist.UNPK_B16)
        r3_lo = vf.astype(rb, p, dtype=F32)
        xb_hi = vf.load_align(x, [row, basecol + 64], dist=pl.LoadDist.UNPK_B16)
        xv_hi = vf.astype(xb_hi, p, dtype=F32)
        rb = vf.load_align(r, [row * 4 + 0, basecol + 64], dist=pl.LoadDist.UNPK_B16)
        r0_hi = vf.astype(rb, p, dtype=F32)
        rb = vf.load_align(r, [row * 4 + 1, basecol + 64], dist=pl.LoadDist.UNPK_B16)
        r1_hi = vf.astype(rb, p, dtype=F32)
        rb = vf.load_align(r, [row * 4 + 2, basecol + 64], dist=pl.LoadDist.UNPK_B16)
        r2_hi = vf.astype(rb, p, dtype=F32)
        rb = vf.load_align(r, [row * 4 + 3, basecol + 64], dist=pl.LoadDist.UNPK_B16)
        r3_hi = vf.astype(rb, p, dtype=F32)
        c = vf.load_align(comb, [row, 0], dist=pl.LoadDist.BRC_B32)
        v_lo = vf.mul(r0_lo, c, p)
        v0_hi = vf.mul(r0_hi, c, p)
        c = vf.load_align(comb, [row, 4], dist=pl.LoadDist.BRC_B32)
        v_lo = vf.mul_add_dst(r1_lo, c, p)
        v0_hi = vf.mul_add_dst(r1_hi, c, p)
        c = vf.load_align(comb, [row, 8], dist=pl.LoadDist.BRC_B32)
        v_lo = vf.mul_add_dst(r2_lo, c, p)
        v0_hi = vf.mul_add_dst(r2_hi, c, p)
        c = vf.load_align(comb, [row, 12], dist=pl.LoadDist.BRC_B32)
        v_lo = vf.mul_add_dst(r3_lo, c, p)
        v0_hi = vf.mul_add_dst(r3_hi, c, p)
        pv = vf.load_align(post, [row, 0], dist=pl.LoadDist.BRC_B32)
        xp = vf.mul(xv_lo, pv, p)
        v_lo = vf.add(v_lo, xp, p)
        xp = vf.mul(xv_hi, pv, p)
        v0_hi = vf.add(v0_hi, xp, p)
        b_lo = vf.astype(v_lo, ph, dtype=B16, round_mode=pl.VFRoundMode.CAST_RINT)
        b_hi = vf.astype(v0_hi, ph, dtype=B16, round_mode=pl.VFRoundMode.CAST_RINT)
        v_lo = vf.astype(b_lo, p, dtype=F32)
        v0_hi = vf.astype(b_hi, p, dtype=F32)
        packed = vf.bit_cast(b_lo, dtype=pl.DT_UINT32)
        vf.store_align(
            r, packed, pu, [row * 4 + 0, basecol + 0], dist=pl.StoreDist.PACK
        )
        packed = vf.bit_cast(b_hi, dtype=pl.DT_UINT32)
        vf.store_align(
            r, packed, pu, [row * 4 + 0, basecol + 64], dist=pl.StoreDist.PACK
        )
        dense, unused = vf.de_interleave(b_lo, b_hi)
        vf.store_align(
            z0,
            dense,
            ph,
            data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
            block_stride=batch + 1,
            repeat_stride=1,
            post_update=True,
        )
        ss = vf.mul_add_dst(v_lo, v_lo, p)
        av = vf.load_align(prev, [row, 0], dist=pl.LoadDist.BRC_B32)
        uv_lo = vf.mul(v_lo, av, p)
        uv_hi = vf.mul(v0_hi, av, p)
        c = vf.load_align(comb, [row, 1], dist=pl.LoadDist.BRC_B32)
        v_lo = vf.mul(r0_lo, c, p)
        v1_hi = vf.mul(r0_hi, c, p)
        c = vf.load_align(comb, [row, 5], dist=pl.LoadDist.BRC_B32)
        v_lo = vf.mul_add_dst(r1_lo, c, p)
        v1_hi = vf.mul_add_dst(r1_hi, c, p)
        c = vf.load_align(comb, [row, 9], dist=pl.LoadDist.BRC_B32)
        v_lo = vf.mul_add_dst(r2_lo, c, p)
        v1_hi = vf.mul_add_dst(r2_hi, c, p)
        c = vf.load_align(comb, [row, 13], dist=pl.LoadDist.BRC_B32)
        v_lo = vf.mul_add_dst(r3_lo, c, p)
        v1_hi = vf.mul_add_dst(r3_hi, c, p)
        pv = vf.load_align(post, [row, 1], dist=pl.LoadDist.BRC_B32)
        xp = vf.mul(xv_lo, pv, p)
        v_lo = vf.add(v_lo, xp, p)
        xp = vf.mul(xv_hi, pv, p)
        v1_hi = vf.add(v1_hi, xp, p)
        b_lo = vf.astype(v_lo, ph, dtype=B16, round_mode=pl.VFRoundMode.CAST_RINT)
        b_hi = vf.astype(v1_hi, ph, dtype=B16, round_mode=pl.VFRoundMode.CAST_RINT)
        v_lo = vf.astype(b_lo, p, dtype=F32)
        v1_hi = vf.astype(b_hi, p, dtype=F32)
        packed = vf.bit_cast(b_lo, dtype=pl.DT_UINT32)
        vf.store_align(
            r, packed, pu, [row * 4 + 1, basecol + 0], dist=pl.StoreDist.PACK
        )
        packed = vf.bit_cast(b_hi, dtype=pl.DT_UINT32)
        vf.store_align(
            r, packed, pu, [row * 4 + 1, basecol + 64], dist=pl.StoreDist.PACK
        )
        dense, unused = vf.de_interleave(b_lo, b_hi)
        vf.store_align(
            z1,
            dense,
            ph,
            data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
            block_stride=batch + 1,
            repeat_stride=1,
            post_update=True,
        )
        ss = vf.mul_add_dst(v_lo, v_lo, p)
        av = vf.load_align(prev, [row, 1], dist=pl.LoadDist.BRC_B32)
        q = vf.mul(v_lo, av, p)
        uv_lo = vf.add(uv_lo, q, p)
        q = vf.mul(v1_hi, av, p)
        uv_hi = vf.add(uv_hi, q, p)
        c = vf.load_align(comb, [row, 2], dist=pl.LoadDist.BRC_B32)
        v_lo = vf.mul(r0_lo, c, p)
        v2_hi = vf.mul(r0_hi, c, p)
        c = vf.load_align(comb, [row, 6], dist=pl.LoadDist.BRC_B32)
        v_lo = vf.mul_add_dst(r1_lo, c, p)
        v2_hi = vf.mul_add_dst(r1_hi, c, p)
        c = vf.load_align(comb, [row, 10], dist=pl.LoadDist.BRC_B32)
        v_lo = vf.mul_add_dst(r2_lo, c, p)
        v2_hi = vf.mul_add_dst(r2_hi, c, p)
        c = vf.load_align(comb, [row, 14], dist=pl.LoadDist.BRC_B32)
        v_lo = vf.mul_add_dst(r3_lo, c, p)
        v2_hi = vf.mul_add_dst(r3_hi, c, p)
        pv = vf.load_align(post, [row, 2], dist=pl.LoadDist.BRC_B32)
        xp = vf.mul(xv_lo, pv, p)
        v_lo = vf.add(v_lo, xp, p)
        xp = vf.mul(xv_hi, pv, p)
        v2_hi = vf.add(v2_hi, xp, p)
        b_lo = vf.astype(v_lo, ph, dtype=B16, round_mode=pl.VFRoundMode.CAST_RINT)
        b_hi = vf.astype(v2_hi, ph, dtype=B16, round_mode=pl.VFRoundMode.CAST_RINT)
        v_lo = vf.astype(b_lo, p, dtype=F32)
        v2_hi = vf.astype(b_hi, p, dtype=F32)
        packed = vf.bit_cast(b_lo, dtype=pl.DT_UINT32)
        vf.store_align(
            r, packed, pu, [row * 4 + 2, basecol + 0], dist=pl.StoreDist.PACK
        )
        packed = vf.bit_cast(b_hi, dtype=pl.DT_UINT32)
        vf.store_align(
            r, packed, pu, [row * 4 + 2, basecol + 64], dist=pl.StoreDist.PACK
        )
        dense, unused = vf.de_interleave(b_lo, b_hi)
        vf.store_align(
            z2,
            dense,
            ph,
            data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
            block_stride=batch + 1,
            repeat_stride=1,
            post_update=True,
        )
        ss = vf.mul_add_dst(v_lo, v_lo, p)
        av = vf.load_align(prev, [row, 2], dist=pl.LoadDist.BRC_B32)
        q = vf.mul(v_lo, av, p)
        uv_lo = vf.add(uv_lo, q, p)
        q = vf.mul(v2_hi, av, p)
        uv_hi = vf.add(uv_hi, q, p)
        c = vf.load_align(comb, [row, 3], dist=pl.LoadDist.BRC_B32)
        v_lo = vf.mul(r0_lo, c, p)
        v3_hi = vf.mul(r0_hi, c, p)
        c = vf.load_align(comb, [row, 7], dist=pl.LoadDist.BRC_B32)
        v_lo = vf.mul_add_dst(r1_lo, c, p)
        v3_hi = vf.mul_add_dst(r1_hi, c, p)
        c = vf.load_align(comb, [row, 11], dist=pl.LoadDist.BRC_B32)
        v_lo = vf.mul_add_dst(r2_lo, c, p)
        v3_hi = vf.mul_add_dst(r2_hi, c, p)
        c = vf.load_align(comb, [row, 15], dist=pl.LoadDist.BRC_B32)
        v_lo = vf.mul_add_dst(r3_lo, c, p)
        v3_hi = vf.mul_add_dst(r3_hi, c, p)
        pv = vf.load_align(post, [row, 3], dist=pl.LoadDist.BRC_B32)
        xp = vf.mul(xv_lo, pv, p)
        v_lo = vf.add(v_lo, xp, p)
        xp = vf.mul(xv_hi, pv, p)
        v3_hi = vf.add(v3_hi, xp, p)
        b_lo = vf.astype(v_lo, ph, dtype=B16, round_mode=pl.VFRoundMode.CAST_RINT)
        b_hi = vf.astype(v3_hi, ph, dtype=B16, round_mode=pl.VFRoundMode.CAST_RINT)
        v_lo = vf.astype(b_lo, p, dtype=F32)
        v3_hi = vf.astype(b_hi, p, dtype=F32)
        packed = vf.bit_cast(b_lo, dtype=pl.DT_UINT32)
        vf.store_align(
            r, packed, pu, [row * 4 + 3, basecol + 0], dist=pl.StoreDist.PACK
        )
        packed = vf.bit_cast(b_hi, dtype=pl.DT_UINT32)
        vf.store_align(
            r, packed, pu, [row * 4 + 3, basecol + 64], dist=pl.StoreDist.PACK
        )
        dense, unused = vf.de_interleave(b_lo, b_hi)
        vf.store_align(
            z3,
            dense,
            ph,
            data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
            block_stride=batch + 1,
            repeat_stride=1,
            post_update=True,
        )
        ss = vf.mul_add_dst(v_lo, v_lo, p)
        av = vf.load_align(prev, [row, 3], dist=pl.LoadDist.BRC_B32)
        q = vf.mul(v_lo, av, p)
        uv_lo = vf.add(uv_lo, q, p)
        q = vf.mul(v3_hi, av, p)
        uv_hi = vf.add(uv_hi, q, p)
        ss = vf.mul_add_dst(v0_hi, v0_hi, p)
        ss = vf.mul_add_dst(v1_hi, v1_hi, p)
        ss = vf.mul_add_dst(v2_hi, v2_hi, p)
        ss = vf.mul_add_dst(v3_hi, v3_hi, p)
        ub = vf.astype(uv_lo, ph, dtype=B16, round_mode=pl.VFRoundMode.CAST_RINT)
        ur = vf.astype(ub, p, dtype=F32)
        us = vf.mul_add_dst(ur, ur, p)
        packed = vf.bit_cast(ub, dtype=pl.DT_UINT32)
        vf.store_align(u, packed, pu, [row, 0 + (basecol + 0)], dist=pl.StoreDist.PACK)
        ub = vf.astype(uv_hi, ph, dtype=B16, round_mode=pl.VFRoundMode.CAST_RINT)
        ur = vf.astype(ub, p, dtype=F32)
        us = vf.mul_add_dst(ur, ur, p)
        packed = vf.bit_cast(ub, dtype=pl.DT_UINT32)
        vf.store_align(u, packed, pu, [row, 0 + (basecol + 64)], dist=pl.StoreDist.PACK)
        vf.store_align(partial, ss, p, [row * 2, 0])
        vf.store_align(partial, us, p, [row * 2 + 1, 0])
    zero = vf.full(0.0, ph, dtype=B16)
    for _ in pl.range(count, batch):
        vf.store_align(
            z0,
            zero,
            ph,
            data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
            block_stride=batch + 1,
            repeat_stride=1,
            post_update=True,
        )
        vf.store_align(
            z1,
            zero,
            ph,
            data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
            block_stride=batch + 1,
            repeat_stride=1,
            post_update=True,
        )
        vf.store_align(
            z2,
            zero,
            ph,
            data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
            block_stride=batch + 1,
            repeat_stride=1,
            post_update=True,
        )
        vf.store_align(
            z3,
            zero,
            ph,
            data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
            block_stride=batch + 1,
            repeat_stride=1,
            post_update=True,
        )


@pl.vector_function
def _post128_pack_next(
    r, x, u, post, comb, prev, partial, z0, z1, z2, z3, basecol, count, batch
):
    p = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=F32)
    ph = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=B16)
    pu = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    for row in pl.range(count):
        ss = vf.load_align(partial, [row * 2, 0])
        us = vf.load_align(partial, [row * 2 + 1, 0])
        xb_lo = vf.load_align(x, [row, basecol + 0], dist=pl.LoadDist.UNPK_B16)
        xv_lo = vf.astype(xb_lo, p, dtype=F32)
        rb = vf.load_align(r, [row * 4 + 0, basecol + 0], dist=pl.LoadDist.UNPK_B16)
        r0_lo = vf.astype(rb, p, dtype=F32)
        rb = vf.load_align(r, [row * 4 + 1, basecol + 0], dist=pl.LoadDist.UNPK_B16)
        r1_lo = vf.astype(rb, p, dtype=F32)
        rb = vf.load_align(r, [row * 4 + 2, basecol + 0], dist=pl.LoadDist.UNPK_B16)
        r2_lo = vf.astype(rb, p, dtype=F32)
        rb = vf.load_align(r, [row * 4 + 3, basecol + 0], dist=pl.LoadDist.UNPK_B16)
        r3_lo = vf.astype(rb, p, dtype=F32)
        xb_hi = vf.load_align(x, [row, basecol + 64], dist=pl.LoadDist.UNPK_B16)
        xv_hi = vf.astype(xb_hi, p, dtype=F32)
        rb = vf.load_align(r, [row * 4 + 0, basecol + 64], dist=pl.LoadDist.UNPK_B16)
        r0_hi = vf.astype(rb, p, dtype=F32)
        rb = vf.load_align(r, [row * 4 + 1, basecol + 64], dist=pl.LoadDist.UNPK_B16)
        r1_hi = vf.astype(rb, p, dtype=F32)
        rb = vf.load_align(r, [row * 4 + 2, basecol + 64], dist=pl.LoadDist.UNPK_B16)
        r2_hi = vf.astype(rb, p, dtype=F32)
        rb = vf.load_align(r, [row * 4 + 3, basecol + 64], dist=pl.LoadDist.UNPK_B16)
        r3_hi = vf.astype(rb, p, dtype=F32)
        c = vf.load_align(comb, [row, 0], dist=pl.LoadDist.BRC_B32)
        v_lo = vf.mul(r0_lo, c, p)
        v0_hi = vf.mul(r0_hi, c, p)
        c = vf.load_align(comb, [row, 4], dist=pl.LoadDist.BRC_B32)
        v_lo = vf.mul_add_dst(r1_lo, c, p)
        v0_hi = vf.mul_add_dst(r1_hi, c, p)
        c = vf.load_align(comb, [row, 8], dist=pl.LoadDist.BRC_B32)
        v_lo = vf.mul_add_dst(r2_lo, c, p)
        v0_hi = vf.mul_add_dst(r2_hi, c, p)
        c = vf.load_align(comb, [row, 12], dist=pl.LoadDist.BRC_B32)
        v_lo = vf.mul_add_dst(r3_lo, c, p)
        v0_hi = vf.mul_add_dst(r3_hi, c, p)
        pv = vf.load_align(post, [row, 0], dist=pl.LoadDist.BRC_B32)
        xp = vf.mul(xv_lo, pv, p)
        v_lo = vf.add(v_lo, xp, p)
        xp = vf.mul(xv_hi, pv, p)
        v0_hi = vf.add(v0_hi, xp, p)
        b_lo = vf.astype(v_lo, ph, dtype=B16, round_mode=pl.VFRoundMode.CAST_RINT)
        b_hi = vf.astype(v0_hi, ph, dtype=B16, round_mode=pl.VFRoundMode.CAST_RINT)
        v_lo = vf.astype(b_lo, p, dtype=F32)
        v0_hi = vf.astype(b_hi, p, dtype=F32)
        packed = vf.bit_cast(b_lo, dtype=pl.DT_UINT32)
        vf.store_align(
            r, packed, pu, [row * 4 + 0, basecol + 0], dist=pl.StoreDist.PACK
        )
        packed = vf.bit_cast(b_hi, dtype=pl.DT_UINT32)
        vf.store_align(
            r, packed, pu, [row * 4 + 0, basecol + 64], dist=pl.StoreDist.PACK
        )
        dense, unused = vf.de_interleave(b_lo, b_hi)
        vf.store_align(
            z0,
            dense,
            ph,
            data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
            block_stride=batch + 1,
            repeat_stride=1,
            post_update=True,
        )
        ss = vf.mul_add_dst(v_lo, v_lo, p)
        av = vf.load_align(prev, [row, 0], dist=pl.LoadDist.BRC_B32)
        uv_lo = vf.mul(v_lo, av, p)
        uv_hi = vf.mul(v0_hi, av, p)
        c = vf.load_align(comb, [row, 1], dist=pl.LoadDist.BRC_B32)
        v_lo = vf.mul(r0_lo, c, p)
        v1_hi = vf.mul(r0_hi, c, p)
        c = vf.load_align(comb, [row, 5], dist=pl.LoadDist.BRC_B32)
        v_lo = vf.mul_add_dst(r1_lo, c, p)
        v1_hi = vf.mul_add_dst(r1_hi, c, p)
        c = vf.load_align(comb, [row, 9], dist=pl.LoadDist.BRC_B32)
        v_lo = vf.mul_add_dst(r2_lo, c, p)
        v1_hi = vf.mul_add_dst(r2_hi, c, p)
        c = vf.load_align(comb, [row, 13], dist=pl.LoadDist.BRC_B32)
        v_lo = vf.mul_add_dst(r3_lo, c, p)
        v1_hi = vf.mul_add_dst(r3_hi, c, p)
        pv = vf.load_align(post, [row, 1], dist=pl.LoadDist.BRC_B32)
        xp = vf.mul(xv_lo, pv, p)
        v_lo = vf.add(v_lo, xp, p)
        xp = vf.mul(xv_hi, pv, p)
        v1_hi = vf.add(v1_hi, xp, p)
        b_lo = vf.astype(v_lo, ph, dtype=B16, round_mode=pl.VFRoundMode.CAST_RINT)
        b_hi = vf.astype(v1_hi, ph, dtype=B16, round_mode=pl.VFRoundMode.CAST_RINT)
        v_lo = vf.astype(b_lo, p, dtype=F32)
        v1_hi = vf.astype(b_hi, p, dtype=F32)
        packed = vf.bit_cast(b_lo, dtype=pl.DT_UINT32)
        vf.store_align(
            r, packed, pu, [row * 4 + 1, basecol + 0], dist=pl.StoreDist.PACK
        )
        packed = vf.bit_cast(b_hi, dtype=pl.DT_UINT32)
        vf.store_align(
            r, packed, pu, [row * 4 + 1, basecol + 64], dist=pl.StoreDist.PACK
        )
        dense, unused = vf.de_interleave(b_lo, b_hi)
        vf.store_align(
            z1,
            dense,
            ph,
            data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
            block_stride=batch + 1,
            repeat_stride=1,
            post_update=True,
        )
        ss = vf.mul_add_dst(v_lo, v_lo, p)
        av = vf.load_align(prev, [row, 1], dist=pl.LoadDist.BRC_B32)
        q = vf.mul(v_lo, av, p)
        uv_lo = vf.add(uv_lo, q, p)
        q = vf.mul(v1_hi, av, p)
        uv_hi = vf.add(uv_hi, q, p)
        c = vf.load_align(comb, [row, 2], dist=pl.LoadDist.BRC_B32)
        v_lo = vf.mul(r0_lo, c, p)
        v2_hi = vf.mul(r0_hi, c, p)
        c = vf.load_align(comb, [row, 6], dist=pl.LoadDist.BRC_B32)
        v_lo = vf.mul_add_dst(r1_lo, c, p)
        v2_hi = vf.mul_add_dst(r1_hi, c, p)
        c = vf.load_align(comb, [row, 10], dist=pl.LoadDist.BRC_B32)
        v_lo = vf.mul_add_dst(r2_lo, c, p)
        v2_hi = vf.mul_add_dst(r2_hi, c, p)
        c = vf.load_align(comb, [row, 14], dist=pl.LoadDist.BRC_B32)
        v_lo = vf.mul_add_dst(r3_lo, c, p)
        v2_hi = vf.mul_add_dst(r3_hi, c, p)
        pv = vf.load_align(post, [row, 2], dist=pl.LoadDist.BRC_B32)
        xp = vf.mul(xv_lo, pv, p)
        v_lo = vf.add(v_lo, xp, p)
        xp = vf.mul(xv_hi, pv, p)
        v2_hi = vf.add(v2_hi, xp, p)
        b_lo = vf.astype(v_lo, ph, dtype=B16, round_mode=pl.VFRoundMode.CAST_RINT)
        b_hi = vf.astype(v2_hi, ph, dtype=B16, round_mode=pl.VFRoundMode.CAST_RINT)
        v_lo = vf.astype(b_lo, p, dtype=F32)
        v2_hi = vf.astype(b_hi, p, dtype=F32)
        packed = vf.bit_cast(b_lo, dtype=pl.DT_UINT32)
        vf.store_align(
            r, packed, pu, [row * 4 + 2, basecol + 0], dist=pl.StoreDist.PACK
        )
        packed = vf.bit_cast(b_hi, dtype=pl.DT_UINT32)
        vf.store_align(
            r, packed, pu, [row * 4 + 2, basecol + 64], dist=pl.StoreDist.PACK
        )
        dense, unused = vf.de_interleave(b_lo, b_hi)
        vf.store_align(
            z2,
            dense,
            ph,
            data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
            block_stride=batch + 1,
            repeat_stride=1,
            post_update=True,
        )
        ss = vf.mul_add_dst(v_lo, v_lo, p)
        av = vf.load_align(prev, [row, 2], dist=pl.LoadDist.BRC_B32)
        q = vf.mul(v_lo, av, p)
        uv_lo = vf.add(uv_lo, q, p)
        q = vf.mul(v2_hi, av, p)
        uv_hi = vf.add(uv_hi, q, p)
        c = vf.load_align(comb, [row, 3], dist=pl.LoadDist.BRC_B32)
        v_lo = vf.mul(r0_lo, c, p)
        v3_hi = vf.mul(r0_hi, c, p)
        c = vf.load_align(comb, [row, 7], dist=pl.LoadDist.BRC_B32)
        v_lo = vf.mul_add_dst(r1_lo, c, p)
        v3_hi = vf.mul_add_dst(r1_hi, c, p)
        c = vf.load_align(comb, [row, 11], dist=pl.LoadDist.BRC_B32)
        v_lo = vf.mul_add_dst(r2_lo, c, p)
        v3_hi = vf.mul_add_dst(r2_hi, c, p)
        c = vf.load_align(comb, [row, 15], dist=pl.LoadDist.BRC_B32)
        v_lo = vf.mul_add_dst(r3_lo, c, p)
        v3_hi = vf.mul_add_dst(r3_hi, c, p)
        pv = vf.load_align(post, [row, 3], dist=pl.LoadDist.BRC_B32)
        xp = vf.mul(xv_lo, pv, p)
        v_lo = vf.add(v_lo, xp, p)
        xp = vf.mul(xv_hi, pv, p)
        v3_hi = vf.add(v3_hi, xp, p)
        b_lo = vf.astype(v_lo, ph, dtype=B16, round_mode=pl.VFRoundMode.CAST_RINT)
        b_hi = vf.astype(v3_hi, ph, dtype=B16, round_mode=pl.VFRoundMode.CAST_RINT)
        v_lo = vf.astype(b_lo, p, dtype=F32)
        v3_hi = vf.astype(b_hi, p, dtype=F32)
        packed = vf.bit_cast(b_lo, dtype=pl.DT_UINT32)
        vf.store_align(
            r, packed, pu, [row * 4 + 3, basecol + 0], dist=pl.StoreDist.PACK
        )
        packed = vf.bit_cast(b_hi, dtype=pl.DT_UINT32)
        vf.store_align(
            r, packed, pu, [row * 4 + 3, basecol + 64], dist=pl.StoreDist.PACK
        )
        dense, unused = vf.de_interleave(b_lo, b_hi)
        vf.store_align(
            z3,
            dense,
            ph,
            data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
            block_stride=batch + 1,
            repeat_stride=1,
            post_update=True,
        )
        ss = vf.mul_add_dst(v_lo, v_lo, p)
        av = vf.load_align(prev, [row, 3], dist=pl.LoadDist.BRC_B32)
        q = vf.mul(v_lo, av, p)
        uv_lo = vf.add(uv_lo, q, p)
        q = vf.mul(v3_hi, av, p)
        uv_hi = vf.add(uv_hi, q, p)
        ss = vf.mul_add_dst(v0_hi, v0_hi, p)
        ss = vf.mul_add_dst(v1_hi, v1_hi, p)
        ss = vf.mul_add_dst(v2_hi, v2_hi, p)
        ss = vf.mul_add_dst(v3_hi, v3_hi, p)
        ub = vf.astype(uv_lo, ph, dtype=B16, round_mode=pl.VFRoundMode.CAST_RINT)
        ur = vf.astype(ub, p, dtype=F32)
        us = vf.mul_add_dst(ur, ur, p)
        packed = vf.bit_cast(ub, dtype=pl.DT_UINT32)
        vf.store_align(u, packed, pu, [row, 0 + (basecol + 0)], dist=pl.StoreDist.PACK)
        ub = vf.astype(uv_hi, ph, dtype=B16, round_mode=pl.VFRoundMode.CAST_RINT)
        ur = vf.astype(ub, p, dtype=F32)
        us = vf.mul_add_dst(ur, ur, p)
        packed = vf.bit_cast(ub, dtype=pl.DT_UINT32)
        vf.store_align(u, packed, pu, [row, 0 + (basecol + 64)], dist=pl.StoreDist.PACK)
        vf.store_align(partial, ss, p, [row * 2, 0])
        vf.store_align(partial, us, p, [row * 2 + 1, 0])
    zero = vf.full(0.0, ph, dtype=B16)
    for _ in pl.range(count, batch):
        vf.store_align(
            z0,
            zero,
            ph,
            data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
            block_stride=batch + 1,
            repeat_stride=1,
            post_update=True,
        )
        vf.store_align(
            z1,
            zero,
            ph,
            data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
            block_stride=batch + 1,
            repeat_stride=1,
            post_update=True,
        )
        vf.store_align(
            z2,
            zero,
            ph,
            data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
            block_stride=batch + 1,
            repeat_stride=1,
            post_update=True,
        )
        vf.store_align(
            z3,
            zero,
            ph,
            data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
            block_stride=batch + 1,
            repeat_stride=1,
            post_update=True,
        )


@pl.vector_function
def pack_fn_bf2_128(w, hi, lo, rows, offset):
    p = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    ph = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_BF16)
    for row in pl.range(rows):
        a = vf.load_align(w, [row, offset])
        b = vf.load_align(w, [row, offset + 64])
        ah = vf.astype(a, ph, dtype=pl.DT_BF16, round_mode=pl.VFRoundMode.CAST_RINT)
        bh = vf.astype(b, ph, dtype=pl.DT_BF16, round_mode=pl.VFRoundMode.CAST_RINT)
        av = vf.astype(ah, p, dtype=pl.DT_FP32)
        bv = vf.astype(bh, p, dtype=pl.DT_FP32)
        da = vf.sub(a, av, p)
        db = vf.sub(b, bv, p)
        al = vf.astype(da, ph, dtype=pl.DT_BF16, round_mode=pl.VFRoundMode.CAST_RINT)
        bl = vf.astype(db, ph, dtype=pl.DT_BF16, round_mode=pl.VFRoundMode.CAST_RINT)
        hdense, hodd = vf.de_interleave(ah, bh)
        ldense, lodd = vf.de_interleave(al, bl)
        vf.store_align(
            hi,
            hdense,
            ph,
            data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
            block_stride=17,
            repeat_stride=1,
            post_update=True,
        )
        vf.store_align(
            lo,
            ldense,
            ph,
            data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
            block_stride=17,
            repeat_stride=1,
            post_update=True,
        )
    zero = vf.full(0.0, ph, dtype=pl.DT_BF16)
    for _ in pl.range(rows, 16):
        vf.store_align(
            hi,
            zero,
            ph,
            data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
            block_stride=17,
            repeat_stride=1,
            post_update=True,
        )
        vf.store_align(
            lo,
            zero,
            ph,
            data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
            block_stride=17,
            repeat_stride=1,
            post_update=True,
        )


@pl.vector_function
def _partial_record(scores, partial, record, count):
    p = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=F32)
    pu = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    p24 = vf.update_mask(24, dtype=F32)
    p32 = vf.update_mask(32, dtype=F32)
    ids = vf.arange(0, dtype=pl.DT_UINT32)
    i24 = vf.full(24, pu, dtype=pl.DT_UINT32)
    i25 = vf.full(25, pu, dtype=pl.DT_UINT32)
    m24 = vf.eq(ids, i24, pu)
    m25 = vf.eq(ids, i25, pu)
    zero = vf.full(0.0, p, dtype=F32)
    for row in pl.range(count):
        pair = vf.load_align(scores, [row // 2 * 2, 0])
        row_mask = vf.full(31, pu, dtype=pl.DT_UINT32)
        row_index = vf.and_(ids, row_mask, pu)
        row_offset = vf.full(row % 2 * 32, pu, dtype=pl.DT_UINT32)
        row_index = vf.add(row_index, row_offset, pu)
        q = vf.gather(pair, row_index)
        ss = vf.load_align(partial, [row * 2, 0])
        su = vf.load_align(partial, [row * 2 + 1, 0])
        ss = vf.reduce_sum(ss, p)
        su = vf.reduce_sum(su, p)
        ss = vf.full(ss, p)
        su = vf.full(su, p)
        value = vf.select(q, zero, p24)
        value = vf.select(ss, value, m24)
        value = vf.select(su, value, m25)
        vf.store_align(record, value, p32, [row, 0])


@pl.pipeline.stage
def _prefetch_produce(
    job,
    shard,
    tokens,
    x,
    residual,
    prev,
    post,
    comb,
    rout,
    rg,
    xg,
    pg,
    cg,
    vg,
    ug,
    partialg,
    a0g,
    a1g,
    a2g,
    a3g,
    gz00,
    gz01,
    gz10,
    gz11,
    gz20,
    gz21,
    gz30,
    gz31,
    batch,
    u_slots,
):
    sub = pl.get_subblock_idx()
    start = job * (2 * batch) + sub * batch
    count = pl.max(0, pl.min(batch, tokens - start))
    future_start = (job + 1) * (2 * batch) + sub * batch
    future_count = pl.max(0, pl.min(batch, tokens - future_start))
    future_rb = rg[(job + 1) % 2]
    future_xb = xg[(job + 1) % 2]
    future_pp = pg[(job + 1) % 2]
    future_cc = cg[(job + 1) % 2]
    future_vv = vg[(job + 1) % 2]
    pl.set_validshape(future_rb, [future_count * 4, CHUNK])
    pl.set_validshape(future_xb, [future_count, CHUNK])
    pl.set_validshape(future_pp, [future_count, 4])
    pl.set_validshape(future_cc, [future_count, 16])
    pl.set_validshape(future_vv, [future_count, 4])
    if future_count > 0:
        pl.load(future_rb, residual, [future_start * 4, shard * CHUNK])
        pl.load(future_xb, x, [future_start, shard * CHUNK])
        pl.load(future_pp, post, [future_start, 0])
        pl.load(future_cc, comb, [future_start, 0])
        pl.load(future_vv, prev, [future_start, 0])
    rb = rg[job % 2]
    xb = xg[job % 2]
    pp = pg[job % 2]
    cc = cg[job % 2]
    vv = vg[job % 2]
    uu = ug[job % u_slots]
    partial = partialg[job % 2]
    pl.set_validshape(rb, [count * 4, CHUNK])
    pl.set_validshape(xb, [count, CHUNK])
    pl.set_validshape(pp, [count, 4])
    pl.set_validshape(cc, [count, 16])
    pl.set_validshape(vv, [count, 4])
    z00 = gz00.next()
    z01 = gz01.next()
    z10 = gz10.next()
    z11 = gz11.next()
    z20 = gz20.next()
    z21 = gz21.next()
    z30 = gz30.next()
    z31 = gz31.next()
    _post128_pack_first(
        rb, xb, uu, pp, cc, vv, partial, z00, z10, z20, z30, 0, count, batch
    )
    _post128_pack_next(
        rb, xb, uu, pp, cc, vv, partial, z01, z11, z21, z31, 128, count, batch
    )
    if count > 0:
        pl.store(rout, rb, [start * 4, shard * CHUNK])
        pl.set_validshape(uu, [count, CHUNK])
    aa0 = a0g.next()
    pl.set_validshape(z00, [batch, 128])
    pl.set_validshape(z01, [batch, 128])
    pl.insert(aa0, z00, [sub * batch, 0])
    pl.insert(aa0, z01, [sub * batch, 128])
    aa1 = a1g.next()
    pl.set_validshape(z10, [batch, 128])
    pl.set_validshape(z11, [batch, 128])
    pl.insert(aa1, z10, [sub * batch, 0])
    pl.insert(aa1, z11, [sub * batch, 128])
    aa2 = a2g.next()
    pl.set_validshape(z20, [batch, 128])
    pl.set_validshape(z21, [batch, 128])
    pl.insert(aa2, z20, [sub * batch, 0])
    pl.insert(aa2, z21, [sub * batch, 128])
    aa3 = a3g.next()
    pl.set_validshape(z30, [batch, 128])
    pl.set_validshape(z31, [batch, 128])
    pl.insert(aa3, z30, [sub * batch, 0])
    pl.insert(aa3, z31, [sub * batch, 128])


@pl.pipeline.stage
def _overlap_project(
    job,
    a0g,
    a1g,
    a2g,
    a3g,
    b0hg,
    b0lg,
    b1hg,
    b1lg,
    b2hg,
    b2lg,
    b3hg,
    b3lg,
    la,
    lb,
    accg,
    scoreg,
    batch,
):
    aa0 = a0g.next()
    aa1 = a1g.next()
    aa2 = a2g.next()
    aa3 = a3g.next()
    acc = accg.current()
    weight0h = b0hg.current()
    pl.gemm(
        acc,
        aa0,
        weight0h,
        l0a=la,
        l0b=lb,
        trans_b=True,
        m=2 * batch,
        n=24,
        k=CHUNK,
        init=True,
    )
    weight0l = b0lg.current()
    pl.gemm(
        acc,
        aa0,
        weight0l,
        l0a=la,
        l0b=lb,
        trans_b=True,
        m=2 * batch,
        n=24,
        k=CHUNK,
        init=False,
    )
    weight1h = b1hg.current()
    pl.gemm(
        acc,
        aa1,
        weight1h,
        l0a=la,
        l0b=lb,
        trans_b=True,
        m=2 * batch,
        n=24,
        k=CHUNK,
        init=False,
    )
    weight1l = b1lg.current()
    pl.gemm(
        acc,
        aa1,
        weight1l,
        l0a=la,
        l0b=lb,
        trans_b=True,
        m=2 * batch,
        n=24,
        k=CHUNK,
        init=False,
    )
    weight2h = b2hg.current()
    pl.gemm(
        acc,
        aa2,
        weight2h,
        l0a=la,
        l0b=lb,
        trans_b=True,
        m=2 * batch,
        n=24,
        k=CHUNK,
        init=False,
    )
    weight2l = b2lg.current()
    pl.gemm(
        acc,
        aa2,
        weight2l,
        l0a=la,
        l0b=lb,
        trans_b=True,
        m=2 * batch,
        n=24,
        k=CHUNK,
        init=False,
    )
    weight3h = b3hg.current()
    pl.gemm(
        acc,
        aa3,
        weight3h,
        l0a=la,
        l0b=lb,
        trans_b=True,
        m=2 * batch,
        n=24,
        k=CHUNK,
        init=False,
    )
    weight3l = b3lg.current()
    pl.gemm(
        acc,
        aa3,
        weight3l,
        l0a=la,
        l0b=lb,
        trans_b=True,
        m=2 * batch,
        n=24,
        k=CHUNK,
        init=False,
    )
    scores = scoreg.next()
    pl.move(scores, acc, acc_to_vec_mode=pl.AccToVecMode.DualModeSplitM)


@pl.vector_function
def _norm_chunk_rows(u, gamma, inverse, count):
    p = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=F32)
    ph = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=B16)
    pu = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    for token in pl.range(count):
        ur = vf.load_align(inverse, [token, 0], dist=pl.LoadDist.BRC_B32)
        for col in pl.range(0, CHUNK, 64):
            ub = vf.load_align(u, [token, col], dist=pl.LoadDist.UNPK_B16)
            gb = vf.load_align(gamma, col, dist=pl.LoadDist.UNPK_B16)
            uv = vf.astype(ub, p, dtype=F32)
            gv = vf.astype(gb, p, dtype=F32)
            y = vf.mul(uv, ur, p)
            y = vf.mul(y, gv, p)
            yb = vf.astype(y, ph, dtype=B16, round_mode=pl.VFRoundMode.CAST_RINT)
            packed = vf.bit_cast(yb, dtype=pl.DT_UINT32)
            vf.store_align(u, packed, pu, [token, col], dist=pl.StoreDist.PACK)


FP8 = pl.DT_FP8E4M3FN
E8 = pl.DT_FP8E8M0


@pl.vector_function
def _mx_block_scales(x, reciprocal, count: pl.DT_INT64):
    """Per-32-value OCP MX reciprocal for the FP8 payload."""
    p16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT16)
    short16 = vf.create_mask(pattern=pl.MaskPattern.VL16, dtype=pl.DT_UINT16)
    em = vf.full(0x7F80, dtype=pl.DT_UINT16)
    eight = vf.full(8, dtype=pl.DT_UINT16)
    c262 = vf.full(262, dtype=pl.DT_UINT16)
    zero = vf.full(0, dtype=pl.DT_UINT16)
    for chunk in pl.range(count // 256):
        x0, x1 = vf.load_align(x, chunk * 256, dist=pl.LoadDist.DINTLV_B16)
        bits0 = vf.bit_cast(x0, dtype=pl.DT_UINT16)
        bits1 = vf.bit_cast(x1, dtype=pl.DT_UINT16)
        a0 = vf.and_(bits0, em, p16)
        a1 = vf.and_(bits1, em, p16)
        both = vf.max(a0, a1, p16)
        gm = vf.reduce_max(both, p16, datablock=True)
        exponent = vf.shift_right(gm, 7, p16)
        e = vf.maxs(exponent, 8, p16)
        reverse = vf.sub(c262, e, p16)
        rev = vf.shift_left(reverse, 7, p16)
        tiny = vf.eq(e, eight, p16)
        rev = vf.select(zero, rev, tiny)
        dup, unused = vf.interleave(rev, rev)
        vf.store_align(reciprocal, dup, short16, chunk * 16)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)


@pl.vector_function
def _mx_scales_from_y(x, s, count: pl.DT_INT64):
    """Emit compact E8M0 scale bytes for the y_scale output."""
    p16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT16)
    p8 = vf.create_mask(pattern=pl.MaskPattern.VL16, dtype=pl.DT_UINT8)
    em = vf.full(0x7F80, dtype=pl.DT_UINT16)
    eight = vf.full(8, dtype=pl.DT_UINT16)
    idx = vf.arange(0, dtype=pl.DT_UINT8)
    one = vf.full(1, dtype=pl.DT_UINT8)
    parity = vf.and_(idx, one, p8)
    choose = vf.eq(parity, 0, p8)
    vf.clear_spr()
    ar = vf.unalign_reg_for_store()
    for chunk in pl.range(count // 256):
        x0, x1 = vf.load_align(x, chunk * 256, dist=pl.LoadDist.DINTLV_B16)
        quant_bits0 = vf.bit_cast(x0, dtype=pl.DT_UINT16)
        a0 = vf.and_(quant_bits0, em, p16)
        quant_bits1 = vf.bit_cast(x1, dtype=pl.DT_UINT16)
        a1 = vf.and_(quant_bits1, em, p16)
        quant_max = vf.max(a0, a1, p16)
        gm = vf.reduce_max(quant_max, p16, datablock=True)
        exponent = vf.shift_right(gm, 7, p16)
        e = vf.maxs(exponent, 8, p16)
        sb = vf.sub(e, eight, p16)
        sb8 = vf.astype(sb, p16, dtype=pl.DT_UINT8)
        dense = vf.squeeze(sb8, choose, gather_mode=pl.SqueezeMode.STORE_REG)
        vf.squeeze_store_unalign(s, dense, ar)
    vf.squeeze_store_unalign_post(s, ar)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)


@pl.vector_function
def _mx_quant_payload(x, q, reciprocal, even, odd, count: pl.DT_INT64):
    """Quantize BF16 values to FP8E4M3 with the reciprocals from _mx_block_scales."""
    p16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT16)
    p32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    p8 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT8)
    for chunk in pl.range(count // 256):
        for half in pl.range(2):
            off = chunk * 256 + half * 128
            xv = vf.load_align(x, off)
            rs = vf.load_align(
                reciprocal, chunk * 16 + half * 8, dist=pl.LoadDist.E2B_B16
            )
            reciprocal_bf = vf.bit_cast(rs, dtype=pl.DT_BF16)
            y = vf.mul(xv, reciprocal_bf, p16)
            yz = vf.astype(y, p16, dtype=pl.DT_FP32, layout=pl.CastLayout.ZERO)
            yo = vf.astype(y, p16, dtype=pl.DT_FP32, layout=pl.CastLayout.ONE)
            yz = vf.maxs(yz, -448.0, p32)
            yz = vf.mins(yz, 448.0, p32)
            yo = vf.maxs(yo, -448.0, p32)
            yo = vf.mins(yo, 448.0, p32)
            qz = vf.astype(yz, p32, dtype=FP8, saturate=pl.SaturateMode.ON)
            qo = vf.astype(yo, p32, dtype=FP8, saturate=pl.SaturateMode.ON)
            vf.store_align(
                even, qz, p32, chunk * 128 + half * 64, dist=pl.StoreDist.PACK4_B32
            )
            vf.store_align(
                odd, qo, p32, chunk * 128 + half * 64, dist=pl.StoreDist.PACK4_B32
            )
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
    for chunk in pl.range(count // 256):
        for half in pl.range(2):
            a = vf.load_align(even, chunk * 128 + half * 64)
            b = vf.load_align(odd, chunk * 128 + half * 64)
            vf.store_align(
                q + chunk * 256 + half * 128, a, b, p8, dist=pl.StoreDist.INTLV_B8
            )
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)


# Packed FP32 projection and full-row RMSNorm helpers.
PROJECT_COLS = 192


@pl.vector_function
def _packed_partial_record(scores, partial, record, count):
    p = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=F32)
    pu = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    p32 = vf.update_mask(32, dtype=F32)
    ids = vf.arange(0, dtype=pl.DT_UINT32)
    mask31 = vf.full(31, pu, dtype=pl.DT_UINT32)
    low = vf.and_(ids, mask31, pu)
    i24 = vf.full(24, pu, dtype=pl.DT_UINT32)
    projected = vf.lt(low, i24, pu)
    is_rss = vf.eq(low, i24, pu)
    zero = vf.full(0.0, p, dtype=F32)
    for pair in pl.range((count + 1) // 2):
        row = 2 * pair
        q = vf.load_align(scores, [row, 0])
        rss0 = vf.load_align(partial, [row * 2, 0], dist=pl.LoadDist.BRC_B32)
        rss1 = vf.load_align(partial, [(row + 1) * 2, 0], dist=pl.LoadDist.BRC_B32)
        rss = vf.select(rss0, rss1, p32)
        value = vf.select(q, zero, projected)
        value = vf.select(rss, value, is_rss)
        vf.store_align(record, value, p, [row, 0])


@pl.vector_function
def _packed_post_pack192(
    r, x, u, post, comb, prev, partial, z0, z1, z2, z3, count, cols, batch, first_row
):
    pall = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=F32)
    ph = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=B16)
    pu = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    p0 = vf.update_mask(pl.min(64, pl.max(0, cols - 0)), dtype=F32)
    p1 = vf.update_mask(pl.min(64, pl.max(0, cols - 64)), dtype=F32)
    p2 = vf.update_mask(pl.min(64, pl.max(0, cols - 128)), dtype=F32)
    for row in pl.range(first_row, first_row + count):
        ss = vf.full(0.0, pall, dtype=F32)
        xb0 = vf.load_align(x, [row, 0], dist=pl.LoadDist.UNPK_B16)
        xv0 = vf.astype(xb0, pall, dtype=F32)
        rb0_0 = vf.load_align(r, [row * 4 + 0, 0], dist=pl.LoadDist.UNPK_B16)
        rv0_0 = vf.astype(rb0_0, pall, dtype=F32)
        rb1_0 = vf.load_align(r, [row * 4 + 1, 0], dist=pl.LoadDist.UNPK_B16)
        rv1_0 = vf.astype(rb1_0, pall, dtype=F32)
        rb2_0 = vf.load_align(r, [row * 4 + 2, 0], dist=pl.LoadDist.UNPK_B16)
        rv2_0 = vf.astype(rb2_0, pall, dtype=F32)
        rb3_0 = vf.load_align(r, [row * 4 + 3, 0], dist=pl.LoadDist.UNPK_B16)
        rv3_0 = vf.astype(rb3_0, pall, dtype=F32)
        xb1 = vf.load_align(x, [row, 64], dist=pl.LoadDist.UNPK_B16)
        xv1 = vf.astype(xb1, pall, dtype=F32)
        rb0_1 = vf.load_align(r, [row * 4 + 0, 64], dist=pl.LoadDist.UNPK_B16)
        rv0_1 = vf.astype(rb0_1, pall, dtype=F32)
        rb1_1 = vf.load_align(r, [row * 4 + 1, 64], dist=pl.LoadDist.UNPK_B16)
        rv1_1 = vf.astype(rb1_1, pall, dtype=F32)
        rb2_1 = vf.load_align(r, [row * 4 + 2, 64], dist=pl.LoadDist.UNPK_B16)
        rv2_1 = vf.astype(rb2_1, pall, dtype=F32)
        rb3_1 = vf.load_align(r, [row * 4 + 3, 64], dist=pl.LoadDist.UNPK_B16)
        rv3_1 = vf.astype(rb3_1, pall, dtype=F32)
        xb2 = vf.load_align(x, [row, 128], dist=pl.LoadDist.UNPK_B16)
        xv2 = vf.astype(xb2, pall, dtype=F32)
        rb0_2 = vf.load_align(r, [row * 4 + 0, 128], dist=pl.LoadDist.UNPK_B16)
        rv0_2 = vf.astype(rb0_2, pall, dtype=F32)
        rb1_2 = vf.load_align(r, [row * 4 + 1, 128], dist=pl.LoadDist.UNPK_B16)
        rv1_2 = vf.astype(rb1_2, pall, dtype=F32)
        rb2_2 = vf.load_align(r, [row * 4 + 2, 128], dist=pl.LoadDist.UNPK_B16)
        rv2_2 = vf.astype(rb2_2, pall, dtype=F32)
        rb3_2 = vf.load_align(r, [row * 4 + 3, 128], dist=pl.LoadDist.UNPK_B16)
        rv3_2 = vf.astype(rb3_2, pall, dtype=F32)
        c0 = vf.load_align(comb, [row, 0], dist=pl.LoadDist.BRC_B32)
        c1 = vf.load_align(comb, [row, 4], dist=pl.LoadDist.BRC_B32)
        c2 = vf.load_align(comb, [row, 8], dist=pl.LoadDist.BRC_B32)
        c3 = vf.load_align(comb, [row, 12], dist=pl.LoadDist.BRC_B32)
        pp = vf.load_align(post, [row, 0], dist=pl.LoadDist.BRC_B32)
        av = vf.load_align(prev, [row, 0], dist=pl.LoadDist.BRC_B32)
        v0 = vf.mul(rv0_0, c0, p0)
        v0 = vf.mul_add_dst(rv1_0, c1, p0)
        v0 = vf.mul_add_dst(rv2_0, c2, p0)
        v0 = vf.mul_add_dst(rv3_0, c3, p0)
        xp0 = vf.mul(xv0, pp, p0)
        v0 = vf.add(v0, xp0, p0)
        b0 = vf.astype(v0, ph, dtype=B16, round_mode=pl.VFRoundMode.CAST_RINT)
        v0 = vf.astype(b0, pall, dtype=F32)
        packed0 = vf.bit_cast(b0, dtype=pl.DT_UINT32)
        vf.store_align(r, packed0, pu, [row * 4 + 0, 0], dist=pl.StoreDist.PACK)
        vf.store_align(
            z0 + (0 * (batch + 1) + row * 8),
            v0,
            pall,
            data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
            block_stride=batch + 1,
            repeat_stride=0,
        )
        ss = vf.mul_add_dst(v0, v0, pall)
        uv0 = vf.mul(v0, av, pall)
        v1 = vf.mul(rv0_1, c0, p1)
        v1 = vf.mul_add_dst(rv1_1, c1, p1)
        v1 = vf.mul_add_dst(rv2_1, c2, p1)
        v1 = vf.mul_add_dst(rv3_1, c3, p1)
        xp1 = vf.mul(xv1, pp, p1)
        v1 = vf.add(v1, xp1, p1)
        b1 = vf.astype(v1, ph, dtype=B16, round_mode=pl.VFRoundMode.CAST_RINT)
        v1 = vf.astype(b1, pall, dtype=F32)
        packed1 = vf.bit_cast(b1, dtype=pl.DT_UINT32)
        vf.store_align(r, packed1, pu, [row * 4 + 0, 64], dist=pl.StoreDist.PACK)
        vf.store_align(
            z0 + (64 * (batch + 1) + row * 8),
            v1,
            pall,
            data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
            block_stride=batch + 1,
            repeat_stride=0,
        )
        ss = vf.mul_add_dst(v1, v1, pall)
        uv1 = vf.mul(v1, av, pall)
        v2 = vf.mul(rv0_2, c0, p2)
        v2 = vf.mul_add_dst(rv1_2, c1, p2)
        v2 = vf.mul_add_dst(rv2_2, c2, p2)
        v2 = vf.mul_add_dst(rv3_2, c3, p2)
        xp2 = vf.mul(xv2, pp, p2)
        v2 = vf.add(v2, xp2, p2)
        b2 = vf.astype(v2, ph, dtype=B16, round_mode=pl.VFRoundMode.CAST_RINT)
        v2 = vf.astype(b2, pall, dtype=F32)
        packed2 = vf.bit_cast(b2, dtype=pl.DT_UINT32)
        vf.store_align(r, packed2, pu, [row * 4 + 0, 128], dist=pl.StoreDist.PACK)
        vf.store_align(
            z0 + (128 * (batch + 1) + row * 8),
            v2,
            pall,
            data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
            block_stride=batch + 1,
            repeat_stride=0,
        )
        ss = vf.mul_add_dst(v2, v2, pall)
        uv2 = vf.mul(v2, av, pall)
        c0 = vf.load_align(comb, [row, 1], dist=pl.LoadDist.BRC_B32)
        c1 = vf.load_align(comb, [row, 5], dist=pl.LoadDist.BRC_B32)
        c2 = vf.load_align(comb, [row, 9], dist=pl.LoadDist.BRC_B32)
        c3 = vf.load_align(comb, [row, 13], dist=pl.LoadDist.BRC_B32)
        pp = vf.load_align(post, [row, 1], dist=pl.LoadDist.BRC_B32)
        av = vf.load_align(prev, [row, 1], dist=pl.LoadDist.BRC_B32)
        v0 = vf.mul(rv0_0, c0, p0)
        v0 = vf.mul_add_dst(rv1_0, c1, p0)
        v0 = vf.mul_add_dst(rv2_0, c2, p0)
        v0 = vf.mul_add_dst(rv3_0, c3, p0)
        xp0 = vf.mul(xv0, pp, p0)
        v0 = vf.add(v0, xp0, p0)
        b0 = vf.astype(v0, ph, dtype=B16, round_mode=pl.VFRoundMode.CAST_RINT)
        v0 = vf.astype(b0, pall, dtype=F32)
        packed0 = vf.bit_cast(b0, dtype=pl.DT_UINT32)
        vf.store_align(r, packed0, pu, [row * 4 + 1, 0], dist=pl.StoreDist.PACK)
        vf.store_align(
            z1 + (0 * (batch + 1) + row * 8),
            v0,
            pall,
            data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
            block_stride=batch + 1,
            repeat_stride=0,
        )
        ss = vf.mul_add_dst(v0, v0, pall)
        q0 = vf.mul(v0, av, pall)
        uv0 = vf.add(uv0, q0, pall)
        v1 = vf.mul(rv0_1, c0, p1)
        v1 = vf.mul_add_dst(rv1_1, c1, p1)
        v1 = vf.mul_add_dst(rv2_1, c2, p1)
        v1 = vf.mul_add_dst(rv3_1, c3, p1)
        xp1 = vf.mul(xv1, pp, p1)
        v1 = vf.add(v1, xp1, p1)
        b1 = vf.astype(v1, ph, dtype=B16, round_mode=pl.VFRoundMode.CAST_RINT)
        v1 = vf.astype(b1, pall, dtype=F32)
        packed1 = vf.bit_cast(b1, dtype=pl.DT_UINT32)
        vf.store_align(r, packed1, pu, [row * 4 + 1, 64], dist=pl.StoreDist.PACK)
        vf.store_align(
            z1 + (64 * (batch + 1) + row * 8),
            v1,
            pall,
            data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
            block_stride=batch + 1,
            repeat_stride=0,
        )
        ss = vf.mul_add_dst(v1, v1, pall)
        q1 = vf.mul(v1, av, pall)
        uv1 = vf.add(uv1, q1, pall)
        v2 = vf.mul(rv0_2, c0, p2)
        v2 = vf.mul_add_dst(rv1_2, c1, p2)
        v2 = vf.mul_add_dst(rv2_2, c2, p2)
        v2 = vf.mul_add_dst(rv3_2, c3, p2)
        xp2 = vf.mul(xv2, pp, p2)
        v2 = vf.add(v2, xp2, p2)
        b2 = vf.astype(v2, ph, dtype=B16, round_mode=pl.VFRoundMode.CAST_RINT)
        v2 = vf.astype(b2, pall, dtype=F32)
        packed2 = vf.bit_cast(b2, dtype=pl.DT_UINT32)
        vf.store_align(r, packed2, pu, [row * 4 + 1, 128], dist=pl.StoreDist.PACK)
        vf.store_align(
            z1 + (128 * (batch + 1) + row * 8),
            v2,
            pall,
            data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
            block_stride=batch + 1,
            repeat_stride=0,
        )
        ss = vf.mul_add_dst(v2, v2, pall)
        q2 = vf.mul(v2, av, pall)
        uv2 = vf.add(uv2, q2, pall)
        c0 = vf.load_align(comb, [row, 2], dist=pl.LoadDist.BRC_B32)
        c1 = vf.load_align(comb, [row, 6], dist=pl.LoadDist.BRC_B32)
        c2 = vf.load_align(comb, [row, 10], dist=pl.LoadDist.BRC_B32)
        c3 = vf.load_align(comb, [row, 14], dist=pl.LoadDist.BRC_B32)
        pp = vf.load_align(post, [row, 2], dist=pl.LoadDist.BRC_B32)
        av = vf.load_align(prev, [row, 2], dist=pl.LoadDist.BRC_B32)
        v0 = vf.mul(rv0_0, c0, p0)
        v0 = vf.mul_add_dst(rv1_0, c1, p0)
        v0 = vf.mul_add_dst(rv2_0, c2, p0)
        v0 = vf.mul_add_dst(rv3_0, c3, p0)
        xp0 = vf.mul(xv0, pp, p0)
        v0 = vf.add(v0, xp0, p0)
        b0 = vf.astype(v0, ph, dtype=B16, round_mode=pl.VFRoundMode.CAST_RINT)
        v0 = vf.astype(b0, pall, dtype=F32)
        packed0 = vf.bit_cast(b0, dtype=pl.DT_UINT32)
        vf.store_align(r, packed0, pu, [row * 4 + 2, 0], dist=pl.StoreDist.PACK)
        vf.store_align(
            z2 + (0 * (batch + 1) + row * 8),
            v0,
            pall,
            data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
            block_stride=batch + 1,
            repeat_stride=0,
        )
        ss = vf.mul_add_dst(v0, v0, pall)
        q0 = vf.mul(v0, av, pall)
        uv0 = vf.add(uv0, q0, pall)
        v1 = vf.mul(rv0_1, c0, p1)
        v1 = vf.mul_add_dst(rv1_1, c1, p1)
        v1 = vf.mul_add_dst(rv2_1, c2, p1)
        v1 = vf.mul_add_dst(rv3_1, c3, p1)
        xp1 = vf.mul(xv1, pp, p1)
        v1 = vf.add(v1, xp1, p1)
        b1 = vf.astype(v1, ph, dtype=B16, round_mode=pl.VFRoundMode.CAST_RINT)
        v1 = vf.astype(b1, pall, dtype=F32)
        packed1 = vf.bit_cast(b1, dtype=pl.DT_UINT32)
        vf.store_align(r, packed1, pu, [row * 4 + 2, 64], dist=pl.StoreDist.PACK)
        vf.store_align(
            z2 + (64 * (batch + 1) + row * 8),
            v1,
            pall,
            data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
            block_stride=batch + 1,
            repeat_stride=0,
        )
        ss = vf.mul_add_dst(v1, v1, pall)
        q1 = vf.mul(v1, av, pall)
        uv1 = vf.add(uv1, q1, pall)
        v2 = vf.mul(rv0_2, c0, p2)
        v2 = vf.mul_add_dst(rv1_2, c1, p2)
        v2 = vf.mul_add_dst(rv2_2, c2, p2)
        v2 = vf.mul_add_dst(rv3_2, c3, p2)
        xp2 = vf.mul(xv2, pp, p2)
        v2 = vf.add(v2, xp2, p2)
        b2 = vf.astype(v2, ph, dtype=B16, round_mode=pl.VFRoundMode.CAST_RINT)
        v2 = vf.astype(b2, pall, dtype=F32)
        packed2 = vf.bit_cast(b2, dtype=pl.DT_UINT32)
        vf.store_align(r, packed2, pu, [row * 4 + 2, 128], dist=pl.StoreDist.PACK)
        vf.store_align(
            z2 + (128 * (batch + 1) + row * 8),
            v2,
            pall,
            data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
            block_stride=batch + 1,
            repeat_stride=0,
        )
        ss = vf.mul_add_dst(v2, v2, pall)
        q2 = vf.mul(v2, av, pall)
        uv2 = vf.add(uv2, q2, pall)
        c0 = vf.load_align(comb, [row, 3], dist=pl.LoadDist.BRC_B32)
        c1 = vf.load_align(comb, [row, 7], dist=pl.LoadDist.BRC_B32)
        c2 = vf.load_align(comb, [row, 11], dist=pl.LoadDist.BRC_B32)
        c3 = vf.load_align(comb, [row, 15], dist=pl.LoadDist.BRC_B32)
        pp = vf.load_align(post, [row, 3], dist=pl.LoadDist.BRC_B32)
        av = vf.load_align(prev, [row, 3], dist=pl.LoadDist.BRC_B32)
        v0 = vf.mul(rv0_0, c0, p0)
        v0 = vf.mul_add_dst(rv1_0, c1, p0)
        v0 = vf.mul_add_dst(rv2_0, c2, p0)
        v0 = vf.mul_add_dst(rv3_0, c3, p0)
        xp0 = vf.mul(xv0, pp, p0)
        v0 = vf.add(v0, xp0, p0)
        b0 = vf.astype(v0, ph, dtype=B16, round_mode=pl.VFRoundMode.CAST_RINT)
        v0 = vf.astype(b0, pall, dtype=F32)
        packed0 = vf.bit_cast(b0, dtype=pl.DT_UINT32)
        vf.store_align(r, packed0, pu, [row * 4 + 3, 0], dist=pl.StoreDist.PACK)
        vf.store_align(
            z3 + (0 * (batch + 1) + row * 8),
            v0,
            pall,
            data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
            block_stride=batch + 1,
            repeat_stride=0,
        )
        ss = vf.mul_add_dst(v0, v0, pall)
        q0 = vf.mul(v0, av, pall)
        uv0 = vf.add(uv0, q0, pall)
        v1 = vf.mul(rv0_1, c0, p1)
        v1 = vf.mul_add_dst(rv1_1, c1, p1)
        v1 = vf.mul_add_dst(rv2_1, c2, p1)
        v1 = vf.mul_add_dst(rv3_1, c3, p1)
        xp1 = vf.mul(xv1, pp, p1)
        v1 = vf.add(v1, xp1, p1)
        b1 = vf.astype(v1, ph, dtype=B16, round_mode=pl.VFRoundMode.CAST_RINT)
        v1 = vf.astype(b1, pall, dtype=F32)
        packed1 = vf.bit_cast(b1, dtype=pl.DT_UINT32)
        vf.store_align(r, packed1, pu, [row * 4 + 3, 64], dist=pl.StoreDist.PACK)
        vf.store_align(
            z3 + (64 * (batch + 1) + row * 8),
            v1,
            pall,
            data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
            block_stride=batch + 1,
            repeat_stride=0,
        )
        ss = vf.mul_add_dst(v1, v1, pall)
        q1 = vf.mul(v1, av, pall)
        uv1 = vf.add(uv1, q1, pall)
        v2 = vf.mul(rv0_2, c0, p2)
        v2 = vf.mul_add_dst(rv1_2, c1, p2)
        v2 = vf.mul_add_dst(rv2_2, c2, p2)
        v2 = vf.mul_add_dst(rv3_2, c3, p2)
        xp2 = vf.mul(xv2, pp, p2)
        v2 = vf.add(v2, xp2, p2)
        b2 = vf.astype(v2, ph, dtype=B16, round_mode=pl.VFRoundMode.CAST_RINT)
        v2 = vf.astype(b2, pall, dtype=F32)
        packed2 = vf.bit_cast(b2, dtype=pl.DT_UINT32)
        vf.store_align(r, packed2, pu, [row * 4 + 3, 128], dist=pl.StoreDist.PACK)
        vf.store_align(
            z3 + (128 * (batch + 1) + row * 8),
            v2,
            pall,
            data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
            block_stride=batch + 1,
            repeat_stride=0,
        )
        ss = vf.mul_add_dst(v2, v2, pall)
        q2 = vf.mul(v2, av, pall)
        uv2 = vf.add(uv2, q2, pall)
        ub0 = vf.astype(uv0, ph, dtype=B16, round_mode=pl.VFRoundMode.CAST_RINT)
        up0 = vf.bit_cast(ub0, dtype=pl.DT_UINT32)
        vf.store_align(u, up0, pu, [row, 0], dist=pl.StoreDist.PACK)
        ub1 = vf.astype(uv1, ph, dtype=B16, round_mode=pl.VFRoundMode.CAST_RINT)
        up1 = vf.bit_cast(ub1, dtype=pl.DT_UINT32)
        vf.store_align(u, up1, pu, [row, 64], dist=pl.StoreDist.PACK)
        ub2 = vf.astype(uv2, ph, dtype=B16, round_mode=pl.VFRoundMode.CAST_RINT)
        up2 = vf.bit_cast(ub2, dtype=pl.DT_UINT32)
        vf.store_align(u, up2, pu, [row, 128], dist=pl.StoreDist.PACK)
        rss_scalar = vf.reduce_sum(ss, pall)
        vf.store_align(
            partial, rss_scalar, pall, [row * 2, 0], dist=pl.StoreDist.FIRST_ELEMENT_B32
        )


@pl.vector_function
def _packed_post_pack192_half(
    r,
    x,
    u,
    post,
    comb,
    prev,
    partial,
    z0,
    z1,
    z2,
    z3,
    count,
    cols,
    batch,
    output_row_offset,
):
    pall = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=F32)
    ph = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=B16)
    pu = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    p0 = vf.update_mask(pl.min(64, pl.max(0, cols - 0)), dtype=F32)
    p1 = vf.update_mask(pl.min(64, pl.max(0, cols - 64)), dtype=F32)
    p2 = vf.update_mask(pl.min(64, pl.max(0, cols - 128)), dtype=F32)
    for row in pl.range(count):
        ss = vf.full(0.0, pall, dtype=F32)
        xb0 = vf.load_align(x, [row, 0], dist=pl.LoadDist.UNPK_B16)
        xv0 = vf.astype(xb0, pall, dtype=F32)
        rb0_0 = vf.load_align(r, [row * 4 + 0, 0], dist=pl.LoadDist.UNPK_B16)
        rv0_0 = vf.astype(rb0_0, pall, dtype=F32)
        rb1_0 = vf.load_align(r, [row * 4 + 1, 0], dist=pl.LoadDist.UNPK_B16)
        rv1_0 = vf.astype(rb1_0, pall, dtype=F32)
        rb2_0 = vf.load_align(r, [row * 4 + 2, 0], dist=pl.LoadDist.UNPK_B16)
        rv2_0 = vf.astype(rb2_0, pall, dtype=F32)
        rb3_0 = vf.load_align(r, [row * 4 + 3, 0], dist=pl.LoadDist.UNPK_B16)
        rv3_0 = vf.astype(rb3_0, pall, dtype=F32)
        xb1 = vf.load_align(x, [row, 64], dist=pl.LoadDist.UNPK_B16)
        xv1 = vf.astype(xb1, pall, dtype=F32)
        rb0_1 = vf.load_align(r, [row * 4 + 0, 64], dist=pl.LoadDist.UNPK_B16)
        rv0_1 = vf.astype(rb0_1, pall, dtype=F32)
        rb1_1 = vf.load_align(r, [row * 4 + 1, 64], dist=pl.LoadDist.UNPK_B16)
        rv1_1 = vf.astype(rb1_1, pall, dtype=F32)
        rb2_1 = vf.load_align(r, [row * 4 + 2, 64], dist=pl.LoadDist.UNPK_B16)
        rv2_1 = vf.astype(rb2_1, pall, dtype=F32)
        rb3_1 = vf.load_align(r, [row * 4 + 3, 64], dist=pl.LoadDist.UNPK_B16)
        rv3_1 = vf.astype(rb3_1, pall, dtype=F32)
        xb2 = vf.load_align(x, [row, 128], dist=pl.LoadDist.UNPK_B16)
        xv2 = vf.astype(xb2, pall, dtype=F32)
        rb0_2 = vf.load_align(r, [row * 4 + 0, 128], dist=pl.LoadDist.UNPK_B16)
        rv0_2 = vf.astype(rb0_2, pall, dtype=F32)
        rb1_2 = vf.load_align(r, [row * 4 + 1, 128], dist=pl.LoadDist.UNPK_B16)
        rv1_2 = vf.astype(rb1_2, pall, dtype=F32)
        rb2_2 = vf.load_align(r, [row * 4 + 2, 128], dist=pl.LoadDist.UNPK_B16)
        rv2_2 = vf.astype(rb2_2, pall, dtype=F32)
        rb3_2 = vf.load_align(r, [row * 4 + 3, 128], dist=pl.LoadDist.UNPK_B16)
        rv3_2 = vf.astype(rb3_2, pall, dtype=F32)
        c0 = vf.load_align(comb, [row, 0], dist=pl.LoadDist.BRC_B32)
        c1 = vf.load_align(comb, [row, 4], dist=pl.LoadDist.BRC_B32)
        c2 = vf.load_align(comb, [row, 8], dist=pl.LoadDist.BRC_B32)
        c3 = vf.load_align(comb, [row, 12], dist=pl.LoadDist.BRC_B32)
        pp = vf.load_align(post, [row, 0], dist=pl.LoadDist.BRC_B32)
        av = vf.load_align(prev, [row, 0], dist=pl.LoadDist.BRC_B32)
        v0 = vf.mul(rv0_0, c0, p0)
        v0 = vf.mul_add_dst(rv1_0, c1, p0)
        v0 = vf.mul_add_dst(rv2_0, c2, p0)
        v0 = vf.mul_add_dst(rv3_0, c3, p0)
        xp0 = vf.mul(xv0, pp, p0)
        v0 = vf.add(v0, xp0, p0)
        b0 = vf.astype(v0, ph, dtype=B16, round_mode=pl.VFRoundMode.CAST_RINT)
        v0 = vf.astype(b0, pall, dtype=F32)
        packed0 = vf.bit_cast(b0, dtype=pl.DT_UINT32)
        vf.store_align(r, packed0, pu, [row * 4 + 0, 0], dist=pl.StoreDist.PACK)
        vf.store_align(
            z0 + (0 * (batch + 1) + (row + output_row_offset) * 8),
            v0,
            pall,
            data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
            block_stride=batch + 1,
            repeat_stride=0,
        )
        ss = vf.mul_add_dst(v0, v0, pall)
        uv0 = vf.mul(v0, av, pall)
        v1 = vf.mul(rv0_1, c0, p1)
        v1 = vf.mul_add_dst(rv1_1, c1, p1)
        v1 = vf.mul_add_dst(rv2_1, c2, p1)
        v1 = vf.mul_add_dst(rv3_1, c3, p1)
        xp1 = vf.mul(xv1, pp, p1)
        v1 = vf.add(v1, xp1, p1)
        b1 = vf.astype(v1, ph, dtype=B16, round_mode=pl.VFRoundMode.CAST_RINT)
        v1 = vf.astype(b1, pall, dtype=F32)
        packed1 = vf.bit_cast(b1, dtype=pl.DT_UINT32)
        vf.store_align(r, packed1, pu, [row * 4 + 0, 64], dist=pl.StoreDist.PACK)
        vf.store_align(
            z0 + (64 * (batch + 1) + (row + output_row_offset) * 8),
            v1,
            pall,
            data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
            block_stride=batch + 1,
            repeat_stride=0,
        )
        ss = vf.mul_add_dst(v1, v1, pall)
        uv1 = vf.mul(v1, av, pall)
        v2 = vf.mul(rv0_2, c0, p2)
        v2 = vf.mul_add_dst(rv1_2, c1, p2)
        v2 = vf.mul_add_dst(rv2_2, c2, p2)
        v2 = vf.mul_add_dst(rv3_2, c3, p2)
        xp2 = vf.mul(xv2, pp, p2)
        v2 = vf.add(v2, xp2, p2)
        b2 = vf.astype(v2, ph, dtype=B16, round_mode=pl.VFRoundMode.CAST_RINT)
        v2 = vf.astype(b2, pall, dtype=F32)
        packed2 = vf.bit_cast(b2, dtype=pl.DT_UINT32)
        vf.store_align(r, packed2, pu, [row * 4 + 0, 128], dist=pl.StoreDist.PACK)
        vf.store_align(
            z0 + (128 * (batch + 1) + (row + output_row_offset) * 8),
            v2,
            pall,
            data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
            block_stride=batch + 1,
            repeat_stride=0,
        )
        ss = vf.mul_add_dst(v2, v2, pall)
        uv2 = vf.mul(v2, av, pall)
        c0 = vf.load_align(comb, [row, 1], dist=pl.LoadDist.BRC_B32)
        c1 = vf.load_align(comb, [row, 5], dist=pl.LoadDist.BRC_B32)
        c2 = vf.load_align(comb, [row, 9], dist=pl.LoadDist.BRC_B32)
        c3 = vf.load_align(comb, [row, 13], dist=pl.LoadDist.BRC_B32)
        pp = vf.load_align(post, [row, 1], dist=pl.LoadDist.BRC_B32)
        av = vf.load_align(prev, [row, 1], dist=pl.LoadDist.BRC_B32)
        v0 = vf.mul(rv0_0, c0, p0)
        v0 = vf.mul_add_dst(rv1_0, c1, p0)
        v0 = vf.mul_add_dst(rv2_0, c2, p0)
        v0 = vf.mul_add_dst(rv3_0, c3, p0)
        xp0 = vf.mul(xv0, pp, p0)
        v0 = vf.add(v0, xp0, p0)
        b0 = vf.astype(v0, ph, dtype=B16, round_mode=pl.VFRoundMode.CAST_RINT)
        v0 = vf.astype(b0, pall, dtype=F32)
        packed0 = vf.bit_cast(b0, dtype=pl.DT_UINT32)
        vf.store_align(r, packed0, pu, [row * 4 + 1, 0], dist=pl.StoreDist.PACK)
        vf.store_align(
            z1 + (0 * (batch + 1) + (row + output_row_offset) * 8),
            v0,
            pall,
            data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
            block_stride=batch + 1,
            repeat_stride=0,
        )
        ss = vf.mul_add_dst(v0, v0, pall)
        q0 = vf.mul(v0, av, pall)
        uv0 = vf.add(uv0, q0, pall)
        v1 = vf.mul(rv0_1, c0, p1)
        v1 = vf.mul_add_dst(rv1_1, c1, p1)
        v1 = vf.mul_add_dst(rv2_1, c2, p1)
        v1 = vf.mul_add_dst(rv3_1, c3, p1)
        xp1 = vf.mul(xv1, pp, p1)
        v1 = vf.add(v1, xp1, p1)
        b1 = vf.astype(v1, ph, dtype=B16, round_mode=pl.VFRoundMode.CAST_RINT)
        v1 = vf.astype(b1, pall, dtype=F32)
        packed1 = vf.bit_cast(b1, dtype=pl.DT_UINT32)
        vf.store_align(r, packed1, pu, [row * 4 + 1, 64], dist=pl.StoreDist.PACK)
        vf.store_align(
            z1 + (64 * (batch + 1) + (row + output_row_offset) * 8),
            v1,
            pall,
            data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
            block_stride=batch + 1,
            repeat_stride=0,
        )
        ss = vf.mul_add_dst(v1, v1, pall)
        q1 = vf.mul(v1, av, pall)
        uv1 = vf.add(uv1, q1, pall)
        v2 = vf.mul(rv0_2, c0, p2)
        v2 = vf.mul_add_dst(rv1_2, c1, p2)
        v2 = vf.mul_add_dst(rv2_2, c2, p2)
        v2 = vf.mul_add_dst(rv3_2, c3, p2)
        xp2 = vf.mul(xv2, pp, p2)
        v2 = vf.add(v2, xp2, p2)
        b2 = vf.astype(v2, ph, dtype=B16, round_mode=pl.VFRoundMode.CAST_RINT)
        v2 = vf.astype(b2, pall, dtype=F32)
        packed2 = vf.bit_cast(b2, dtype=pl.DT_UINT32)
        vf.store_align(r, packed2, pu, [row * 4 + 1, 128], dist=pl.StoreDist.PACK)
        vf.store_align(
            z1 + (128 * (batch + 1) + (row + output_row_offset) * 8),
            v2,
            pall,
            data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
            block_stride=batch + 1,
            repeat_stride=0,
        )
        ss = vf.mul_add_dst(v2, v2, pall)
        q2 = vf.mul(v2, av, pall)
        uv2 = vf.add(uv2, q2, pall)
        c0 = vf.load_align(comb, [row, 2], dist=pl.LoadDist.BRC_B32)
        c1 = vf.load_align(comb, [row, 6], dist=pl.LoadDist.BRC_B32)
        c2 = vf.load_align(comb, [row, 10], dist=pl.LoadDist.BRC_B32)
        c3 = vf.load_align(comb, [row, 14], dist=pl.LoadDist.BRC_B32)
        pp = vf.load_align(post, [row, 2], dist=pl.LoadDist.BRC_B32)
        av = vf.load_align(prev, [row, 2], dist=pl.LoadDist.BRC_B32)
        v0 = vf.mul(rv0_0, c0, p0)
        v0 = vf.mul_add_dst(rv1_0, c1, p0)
        v0 = vf.mul_add_dst(rv2_0, c2, p0)
        v0 = vf.mul_add_dst(rv3_0, c3, p0)
        xp0 = vf.mul(xv0, pp, p0)
        v0 = vf.add(v0, xp0, p0)
        b0 = vf.astype(v0, ph, dtype=B16, round_mode=pl.VFRoundMode.CAST_RINT)
        v0 = vf.astype(b0, pall, dtype=F32)
        packed0 = vf.bit_cast(b0, dtype=pl.DT_UINT32)
        vf.store_align(r, packed0, pu, [row * 4 + 2, 0], dist=pl.StoreDist.PACK)
        vf.store_align(
            z2 + (0 * (batch + 1) + (row + output_row_offset) * 8),
            v0,
            pall,
            data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
            block_stride=batch + 1,
            repeat_stride=0,
        )
        ss = vf.mul_add_dst(v0, v0, pall)
        q0 = vf.mul(v0, av, pall)
        uv0 = vf.add(uv0, q0, pall)
        v1 = vf.mul(rv0_1, c0, p1)
        v1 = vf.mul_add_dst(rv1_1, c1, p1)
        v1 = vf.mul_add_dst(rv2_1, c2, p1)
        v1 = vf.mul_add_dst(rv3_1, c3, p1)
        xp1 = vf.mul(xv1, pp, p1)
        v1 = vf.add(v1, xp1, p1)
        b1 = vf.astype(v1, ph, dtype=B16, round_mode=pl.VFRoundMode.CAST_RINT)
        v1 = vf.astype(b1, pall, dtype=F32)
        packed1 = vf.bit_cast(b1, dtype=pl.DT_UINT32)
        vf.store_align(r, packed1, pu, [row * 4 + 2, 64], dist=pl.StoreDist.PACK)
        vf.store_align(
            z2 + (64 * (batch + 1) + (row + output_row_offset) * 8),
            v1,
            pall,
            data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
            block_stride=batch + 1,
            repeat_stride=0,
        )
        ss = vf.mul_add_dst(v1, v1, pall)
        q1 = vf.mul(v1, av, pall)
        uv1 = vf.add(uv1, q1, pall)
        v2 = vf.mul(rv0_2, c0, p2)
        v2 = vf.mul_add_dst(rv1_2, c1, p2)
        v2 = vf.mul_add_dst(rv2_2, c2, p2)
        v2 = vf.mul_add_dst(rv3_2, c3, p2)
        xp2 = vf.mul(xv2, pp, p2)
        v2 = vf.add(v2, xp2, p2)
        b2 = vf.astype(v2, ph, dtype=B16, round_mode=pl.VFRoundMode.CAST_RINT)
        v2 = vf.astype(b2, pall, dtype=F32)
        packed2 = vf.bit_cast(b2, dtype=pl.DT_UINT32)
        vf.store_align(r, packed2, pu, [row * 4 + 2, 128], dist=pl.StoreDist.PACK)
        vf.store_align(
            z2 + (128 * (batch + 1) + (row + output_row_offset) * 8),
            v2,
            pall,
            data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
            block_stride=batch + 1,
            repeat_stride=0,
        )
        ss = vf.mul_add_dst(v2, v2, pall)
        q2 = vf.mul(v2, av, pall)
        uv2 = vf.add(uv2, q2, pall)
        c0 = vf.load_align(comb, [row, 3], dist=pl.LoadDist.BRC_B32)
        c1 = vf.load_align(comb, [row, 7], dist=pl.LoadDist.BRC_B32)
        c2 = vf.load_align(comb, [row, 11], dist=pl.LoadDist.BRC_B32)
        c3 = vf.load_align(comb, [row, 15], dist=pl.LoadDist.BRC_B32)
        pp = vf.load_align(post, [row, 3], dist=pl.LoadDist.BRC_B32)
        av = vf.load_align(prev, [row, 3], dist=pl.LoadDist.BRC_B32)
        v0 = vf.mul(rv0_0, c0, p0)
        v0 = vf.mul_add_dst(rv1_0, c1, p0)
        v0 = vf.mul_add_dst(rv2_0, c2, p0)
        v0 = vf.mul_add_dst(rv3_0, c3, p0)
        xp0 = vf.mul(xv0, pp, p0)
        v0 = vf.add(v0, xp0, p0)
        b0 = vf.astype(v0, ph, dtype=B16, round_mode=pl.VFRoundMode.CAST_RINT)
        v0 = vf.astype(b0, pall, dtype=F32)
        packed0 = vf.bit_cast(b0, dtype=pl.DT_UINT32)
        vf.store_align(r, packed0, pu, [row * 4 + 3, 0], dist=pl.StoreDist.PACK)
        vf.store_align(
            z3 + (0 * (batch + 1) + (row + output_row_offset) * 8),
            v0,
            pall,
            data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
            block_stride=batch + 1,
            repeat_stride=0,
        )
        ss = vf.mul_add_dst(v0, v0, pall)
        q0 = vf.mul(v0, av, pall)
        uv0 = vf.add(uv0, q0, pall)
        v1 = vf.mul(rv0_1, c0, p1)
        v1 = vf.mul_add_dst(rv1_1, c1, p1)
        v1 = vf.mul_add_dst(rv2_1, c2, p1)
        v1 = vf.mul_add_dst(rv3_1, c3, p1)
        xp1 = vf.mul(xv1, pp, p1)
        v1 = vf.add(v1, xp1, p1)
        b1 = vf.astype(v1, ph, dtype=B16, round_mode=pl.VFRoundMode.CAST_RINT)
        v1 = vf.astype(b1, pall, dtype=F32)
        packed1 = vf.bit_cast(b1, dtype=pl.DT_UINT32)
        vf.store_align(r, packed1, pu, [row * 4 + 3, 64], dist=pl.StoreDist.PACK)
        vf.store_align(
            z3 + (64 * (batch + 1) + (row + output_row_offset) * 8),
            v1,
            pall,
            data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
            block_stride=batch + 1,
            repeat_stride=0,
        )
        ss = vf.mul_add_dst(v1, v1, pall)
        q1 = vf.mul(v1, av, pall)
        uv1 = vf.add(uv1, q1, pall)
        v2 = vf.mul(rv0_2, c0, p2)
        v2 = vf.mul_add_dst(rv1_2, c1, p2)
        v2 = vf.mul_add_dst(rv2_2, c2, p2)
        v2 = vf.mul_add_dst(rv3_2, c3, p2)
        xp2 = vf.mul(xv2, pp, p2)
        v2 = vf.add(v2, xp2, p2)
        b2 = vf.astype(v2, ph, dtype=B16, round_mode=pl.VFRoundMode.CAST_RINT)
        v2 = vf.astype(b2, pall, dtype=F32)
        packed2 = vf.bit_cast(b2, dtype=pl.DT_UINT32)
        vf.store_align(r, packed2, pu, [row * 4 + 3, 128], dist=pl.StoreDist.PACK)
        vf.store_align(
            z3 + (128 * (batch + 1) + (row + output_row_offset) * 8),
            v2,
            pall,
            data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
            block_stride=batch + 1,
            repeat_stride=0,
        )
        ss = vf.mul_add_dst(v2, v2, pall)
        q2 = vf.mul(v2, av, pall)
        uv2 = vf.add(uv2, q2, pall)
        ub0 = vf.astype(uv0, ph, dtype=B16, round_mode=pl.VFRoundMode.CAST_RINT)
        up0 = vf.bit_cast(ub0, dtype=pl.DT_UINT32)
        vf.store_align(u, up0, pu, [row, 0], dist=pl.StoreDist.PACK)
        ub1 = vf.astype(uv1, ph, dtype=B16, round_mode=pl.VFRoundMode.CAST_RINT)
        up1 = vf.bit_cast(ub1, dtype=pl.DT_UINT32)
        vf.store_align(u, up1, pu, [row, 64], dist=pl.StoreDist.PACK)
        ub2 = vf.astype(uv2, ph, dtype=B16, round_mode=pl.VFRoundMode.CAST_RINT)
        up2 = vf.bit_cast(ub2, dtype=pl.DT_UINT32)
        vf.store_align(u, up2, pu, [row, 128], dist=pl.StoreDist.PACK)
        rss_scalar = vf.reduce_sum(ss, pall)
        vf.store_align(
            partial, rss_scalar, pall, [row * 2, 0], dist=pl.StoreDist.FIRST_ELEMENT_B32
        )


@pl.pipeline.stage
def _packed_prefetch_produce_f32(
    job,
    shard,
    tokens,
    token_base,
    x,
    residual,
    prev,
    post,
    comb,
    rout,
    uwork,
    rg,
    xg,
    pg,
    cg,
    vg,
    ug,
    partialg,
    ag,
    zg,
    gz00,
    gz10,
    gz20,
    gz30,
    batch,
    u_slots,
):
    sub = pl.get_subblock_idx()
    cols = pl.min(PROJECT_COLS, Width - shard * PROJECT_COLS)
    start = token_base + job * (2 * batch) + sub * batch
    count = pl.max(0, pl.min(batch, tokens - start))
    rb = rg[job % 2]
    xb = xg[job % 2]
    pp = pg[job % 2]
    cc = cg[job % 2]
    vv = vg[job % 2]
    uu = ug[job % u_slots]
    partial = partialg[job % 3]
    pl.set_validshape(rb, [count * 4, cols])
    pl.set_validshape(xb, [count, cols])
    pl.set_validshape(pp, [count, 4])
    pl.set_validshape(cc, [count, 16])
    pl.set_validshape(vv, [count, 4])
    if count > 0:
        z0 = gz00[job % 2]
        z1 = gz10[job % 2]
        z2 = gz20[job % 2]
        z3 = gz30[job % 2]
        if token_base == 0 and job == 0:
            kick_count = pl.min(8, count)
            rest_count = pl.max(0, count - 8)
            rest_r = pl.make_tile(
                pl.TileType(
                    shape=[32, PROJECT_COLS],
                    dtype=B16,
                    target_memory=pl.MemorySpace.Vec,
                ),
                addr=18432 + 8 * 4 * PROJECT_COLS * 2,
            )
            rest_x = pl.make_tile(
                pl.TileType(
                    shape=[8, PROJECT_COLS], dtype=B16, target_memory=pl.MemorySpace.Vec
                ),
                addr=67584 + 8 * PROJECT_COLS * 2,
            )
            rest_p = pl.make_tile(
                pl.TileType(shape=[8, 8], dtype=F32, target_memory=pl.MemorySpace.Vec),
                addr=184320 + 8 * 8 * 4,
            )
            rest_c = pl.make_tile(
                pl.TileType(shape=[8, 16], dtype=F32, target_memory=pl.MemorySpace.Vec),
                addr=185344 + 8 * 16 * 4,
            )
            rest_v = pl.make_tile(
                pl.TileType(shape=[8, 8], dtype=F32, target_memory=pl.MemorySpace.Vec),
                addr=187392 + 8 * 8 * 4,
            )
            kick_r = pl.make_tile(
                pl.TileType(
                    shape=[32, PROJECT_COLS],
                    dtype=B16,
                    target_memory=pl.MemorySpace.Vec,
                ),
                addr=18432,
            )
            kick_x = pl.make_tile(
                pl.TileType(
                    shape=[8, PROJECT_COLS], dtype=B16, target_memory=pl.MemorySpace.Vec
                ),
                addr=67584,
            )
            kick_p = pl.make_tile(
                pl.TileType(shape=[8, 8], dtype=F32, target_memory=pl.MemorySpace.Vec),
                addr=184320,
            )
            kick_c = pl.make_tile(
                pl.TileType(shape=[8, 16], dtype=F32, target_memory=pl.MemorySpace.Vec),
                addr=185344,
            )
            kick_v = pl.make_tile(
                pl.TileType(shape=[8, 8], dtype=F32, target_memory=pl.MemorySpace.Vec),
                addr=187392,
            )
            kick_u = pl.make_tile(
                pl.TileType(
                    shape=[8, PROJECT_COLS], dtype=B16, target_memory=pl.MemorySpace.Vec
                ),
                addr=190464,
            )
            kick_ss = pl.make_tile(
                pl.TileType(
                    shape=[16, 64], dtype=F32, target_memory=pl.MemorySpace.Vec
                ),
                addr=2048,
            )
            rest_u = pl.make_tile(
                pl.TileType(
                    shape=[8, PROJECT_COLS], dtype=B16, target_memory=pl.MemorySpace.Vec
                ),
                addr=190464 + 8 * PROJECT_COLS * 2,
            )
            rest_ss = pl.make_tile(
                pl.TileType(
                    shape=[16, 64], dtype=F32, target_memory=pl.MemorySpace.Vec
                ),
                addr=2048 + 8 * 2 * 64 * 4,
            )
            pl.system.sync_dst(
                set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.V, event_id=5
            )
            _packed_post_pack192_half(
                kick_r,
                kick_x,
                kick_u,
                kick_p,
                kick_c,
                kick_v,
                kick_ss,
                z0,
                z1,
                z2,
                z3,
                kick_count,
                cols,
                batch,
                0,
            )
            if rest_count > 0:
                pl.set_validshape(rest_r, [rest_count * 4, cols])
                pl.set_validshape(rest_x, [rest_count, cols])
                pl.set_validshape(rest_p, [rest_count, 4])
                pl.set_validshape(rest_c, [rest_count, 16])
                pl.set_validshape(rest_v, [rest_count, 4])
                pl.load(
                    rest_r,
                    residual,
                    [(start + 8) * 4, shard * PROJECT_COLS],
                    l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep,
                )
                pl.load(
                    rest_x,
                    x,
                    [start + 8, shard * PROJECT_COLS],
                    l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep,
                )
                pl.load(rest_p, post, [start + 8, 0])
                pl.load(rest_c, comb, [start + 8, 0])
                pl.load(rest_v, prev, [start + 8, 0])
                pl.system.sync_src(
                    set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.V, event_id=7
                )
            if rest_count > 0:
                pl.system.sync_dst(
                    set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.V, event_id=7
                )
                _packed_post_pack192_half(
                    rest_r,
                    rest_x,
                    rest_u,
                    rest_p,
                    rest_c,
                    rest_v,
                    rest_ss,
                    z0,
                    z1,
                    z2,
                    z3,
                    rest_count,
                    cols,
                    batch,
                    8,
                )
        else:
            _packed_post_pack192(
                rb, xb, uu, pp, cc, vv, partial, z0, z1, z2, z3, count, cols, batch, 0
            )
        pl.system.sync_src(
            set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.MTE3, event_id=0
        )
        pl.system.sync_dst(
            set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.MTE3, event_id=0
        )
        zall = zg[job % 2]
        future_start = token_base + (job + 1) * (2 * batch) + sub * batch
        future_count = pl.max(0, pl.min(batch, tokens - future_start))
        future_rb = rg[(job + 1) % 2]
        future_xb = xg[(job + 1) % 2]
        future_pp = pg[(job + 1) % 2]
        future_cc = cg[(job + 1) % 2]
        future_vv = vg[(job + 1) % 2]
        pl.set_validshape(future_rb, [future_count * 4, cols])
        pl.set_validshape(future_xb, [future_count, cols])
        pl.set_validshape(future_pp, [future_count, 4])
        pl.set_validshape(future_cc, [future_count, 16])
        pl.set_validshape(future_vv, [future_count, 4])
        if future_count > 0:
            pl.load(
                future_rb,
                residual,
                [future_start * 4, shard * PROJECT_COLS],
                l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep,
            )
            pl.load(
                future_xb,
                x,
                [future_start, shard * PROJECT_COLS],
                l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep,
            )
            pl.load(future_pp, post, [future_start, 0])
            pl.load(future_cc, comb, [future_start, 0])
            pl.load(future_vv, prev, [future_start, 0])
        aa = ag[job % 3]
        pl.set_validshape(zall, [batch, 4 * PROJECT_COLS])
        pl.insert(aa, zall, [sub * batch, 0])
        pl.system.set_cross_core(pipe=pl.PipeType.MTE3, event_id=job % 3)
    if count > 0:
        pl.store(rout, rb, [start * 4, shard * PROJECT_COLS])
        pl.set_validshape(uu, [count, cols])
        pl.store(uwork, uu, [start - token_base, shard * PROJECT_COLS])
    else:
        pl.system.set_cross_core(pipe=pl.PipeType.MTE3, event_id=job % 3)


@pl.pipeline.stage
def _packed_overlap_project_f32(job, ag, bg, la, lb, accg, scoreg, batch):
    acc = accg.current()
    aa = ag[job % 3]
    ww = bg.current()
    pl.set_validshape(ww, [24, 4 * PROJECT_COLS])
    pl.gemm(
        acc,
        aa,
        ww,
        l0a=la,
        l0b=lb,
        trans_b=True,
        m=2 * batch,
        n=32,
        k=4 * PROJECT_COLS,
        splitk=PROJECT_COLS,
        init=True,
    )
    pl.system.sync_src(set_pipe=pl.PipeType.M, wait_pipe=pl.PipeType.FIX, event_id=0)
    pl.system.sync_dst(set_pipe=pl.PipeType.M, wait_pipe=pl.PipeType.FIX, event_id=0)
    scores = scoreg.next()
    pl.move(scores, acc, acc_to_vec_mode=pl.AccToVecMode.DualModeSplitM)
    pl.system.sync_src(set_pipe=pl.PipeType.FIX, wait_pipe=pl.PipeType.M, event_id=0)
    pl.system.sync_dst(set_pipe=pl.PipeType.FIX, wait_pipe=pl.PipeType.M, event_id=0)


@pl.pipeline.stage
def _packed_overlap_stash(
    job, shard, tokens, token_base, qwork, scoreg, partialg, recordg, batch
):
    scores = scoreg.next()
    record = recordg.current()
    partial = partialg[job % 3]
    start = token_base + job * (2 * batch) + pl.get_subblock_idx() * batch
    count = pl.max(0, pl.min(batch, tokens - start))
    if count > 0:
        _packed_partial_record(scores, partial, record, count)
        pl.set_validshape(record, [count, 32])
        pl.store(qwork, record, [start - token_base, shard, 0], order=[0, 2])


@pl.vector_function
def _packed_merge_finish_quad_registers(
    records,
    scales,
    bases,
    newpre,
    newpost,
    newcomb,
    invout,
    count,
    invh,
    inv4h,
    hc_eps,
    norm_eps,
    pre_eps,
    post_scale,
    repeat,
    eps,
):
    pall = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=F32)
    pu = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    p1 = vf.update_mask(1, dtype=F32)
    p32 = vf.update_mask(32, dtype=F32)
    ids = vf.arange(0, dtype=pl.DT_UINT32)
    zero_id = vf.full(0, pu, dtype=pl.DT_UINT32)
    lowmask = vf.full(31, pu, dtype=pl.DT_UINT32)
    low = vf.and_(ids, lowmask, pu)
    high_index = vf.adds(low, 32, pu)
    zero = vf.full(0.0, pall, dtype=F32)
    i24 = vf.full(24, pu, dtype=pl.DT_UINT32)
    i25 = vf.full(25, pu, dtype=pl.DT_UINT32)
    mask15 = vf.full(15, pu, dtype=pl.DT_UINT32)
    comb_local = vf.and_(ids, mask15, pu)
    comb_qidx = vf.adds(comb_local, 8, pu)
    mask7 = vf.full(7, pu, dtype=pl.DT_UINT32)
    pp_local = vf.and_(ids, mask7, pu)
    qc = vf.full(0.0, pall, dtype=F32)
    qp = vf.full(0.0, pall, dtype=F32)
    ss = vf.full(0.0, pall, dtype=F32)
    su = vf.full(0.0, pall, dtype=F32)
    for token in pl.range(4):
        total = vf.full(0.0, pall, dtype=F32)
        if token < count:
            for pair_id in pl.range((Width + PROJECT_COLS - 1) // (2 * PROJECT_COLS)):
                value = vf.load_align(records, [token, pair_id * 64])
                total = vf.add(total, value, pall)
            if ((Width + PROJECT_COLS - 1) // PROJECT_COLS) % 2 != 0:
                tail = vf.load_align(
                    records,
                    [token, (Width + PROJECT_COLS - 1) // (2 * PROJECT_COLS) * 64],
                )
                tail = vf.select(tail, zero, p32)
                total = vf.add(total, tail, pall)
        upper = vf.gather(total, high_index)
        total = vf.add(total, upper, p32)
        cq = vf.gather(total, comb_qidx)
        pq = vf.gather(total, pp_local)
        tss = vf.gather(total, i24)
        tsu = vf.gather(total, i25)
        tss = vf.select(tss, zero, p1)
        tsu = vf.select(tsu, zero, p1)
        tss = vf.reduce_sum(tss, pall)
        tsu = vf.reduce_sum(tsu, pall)
        tss = vf.gather(tss, zero_id)
        tsu = vf.gather(tsu, zero_id)
        threshold_c = vf.full(token * 16, pu, dtype=pl.DT_UINT32)
        threshold_p = vf.full(token * 8, pu, dtype=pl.DT_UINT32)
        older_c = vf.lt(ids, threshold_c, pu)
        older_p = vf.lt(ids, threshold_p, pu)
        qc = vf.select(qc, cq, older_c)
        qp = vf.select(qp, pq, older_p)
        ss = vf.select(ss, tss, older_c)
        su = vf.select(su, tsu, older_c)
    inv = vf.muls(ss, inv4h, pall)
    inv = vf.adds(inv, hc_eps, pall)
    inv = vf.sqrt(inv, pall)
    one = vf.full(1.0, pall, dtype=F32)
    inv = vf.div(one, inv, pall)
    ur = vf.muls(su, invh, pall)
    ur = vf.adds(ur, norm_eps, pall)
    ur = vf.sqrt(ur, pall)
    ur = vf.div(one, ur, pall)
    p16 = vf.update_mask(16, dtype=F32)
    for inv_token in pl.range(count):
        ur_index = vf.full(inv_token * 16, pu, dtype=pl.DT_UINT32)
        ur_token = vf.gather(ur, ur_index)
        vf.store_align(invout, ur_token, p16, [inv_token, 0])
    rawbase = vf.load_align(bases, 0)
    basep = vf.gather(rawbase, pp_local)
    basec = vf.gather(rawbase, comb_qidx)
    mask31 = vf.full(31, pu, dtype=pl.DT_UINT32)
    pp_id = vf.and_(ids, mask31, pu)
    pp_inv_index = vf.shift_right(pp_id, 3, pu)
    pp_inv_index = vf.shift_left(pp_inv_index, 4, pu)
    pinv = vf.gather(inv, pp_inv_index)
    pcount_pp = vf.update_mask(count * 8, dtype=F32)
    c4 = vf.full(4, pu, dtype=pl.DT_UINT32)
    pre_lanes = vf.lt(pp_local, c4, pu)
    s0 = vf.load_align(scales, 0, dist=pl.LoadDist.BRC_B32)
    s1 = vf.load_align(scales, 1, dist=pl.LoadDist.BRC_B32)
    scale_pp = vf.select(s0, s1, pre_lanes)
    ppvalue = vf.mul(qp, pinv, pcount_pp)
    ppvalue = vf.mul(ppvalue, scale_pp, pcount_pp)
    ppvalue = vf.add(ppvalue, basep, pcount_pp)
    neg = vf.muls(ppvalue, -1.0, pcount_pp)
    expv = vf.exp(neg, pcount_pp)
    den = vf.adds(expv, 1.0, pcount_pp)
    sig = vf.div(one, den, pcount_pp)
    pstore_pp = vf.lt(pp_local, c4, pcount_pp)
    pre = vf.adds(sig, pre_eps, pall)
    vf.store_align(newpre, pre, pstore_pp, 0)
    post_index = vf.adds(pp_id, 4, pu)
    post = vf.gather(sig, post_index)
    post = vf.muls(post, post_scale, pall)
    vf.store_align(newpost, post, pstore_pp, 0)
    active = vf.update_mask(count * 16, dtype=F32)
    s2 = vf.load_align(scales, 2, dist=pl.LoadDist.BRC_B32)
    v = vf.mul(qc, inv, active)
    v = vf.mul(v, s2, active)
    v = vf.add(v, basec, active)
    mask3 = vf.full(3, pu, dtype=pl.DT_UINT32)
    cols = vf.and_(ids, mask3, pu)
    c1 = vf.full(1, pu, dtype=pl.DT_UINT32)
    ix1 = vf.xor(ids, c1, pu)
    c2 = vf.full(2, pu, dtype=pl.DT_UINT32)
    ix2 = vf.xor(ids, c2, pu)
    c4 = vf.full(4, pu, dtype=pl.DT_UINT32)
    ix4 = vf.xor(ids, c4, pu)
    c8 = vf.full(8, pu, dtype=pl.DT_UINT32)
    ix8 = vf.xor(ids, c8, pu)
    peer = vf.gather(v, ix1)
    mx = vf.max(v, peer, active)
    peer = vf.gather(mx, ix2)
    mx = vf.max(mx, peer, active)
    v = vf.sub(v, mx, active)
    v = vf.exp(v, active)
    peer = vf.gather(v, ix1)
    rs = vf.add(v, peer, active)
    peer = vf.gather(rs, ix2)
    rs = vf.add(rs, peer, active)
    v = vf.div(v, rs, active)
    v = vf.adds(v, eps, active)
    peer = vf.gather(v, ix4)
    cs = vf.add(v, peer, active)
    peer = vf.gather(cs, ix8)
    cs = vf.add(cs, peer, active)
    cs = vf.adds(cs, eps, active)
    v = vf.div(v, cs, active)
    for _ in pl.range(repeat - 1):
        peer = vf.gather(v, ix1)
        rs = vf.add(v, peer, active)
        peer = vf.gather(rs, ix2)
        rs = vf.add(rs, peer, active)
        rs = vf.adds(rs, eps, active)
        v = vf.div(v, rs, active)
        peer = vf.gather(v, ix4)
        cs = vf.add(v, peer, active)
        peer = vf.gather(cs, ix8)
        cs = vf.add(cs, peer, active)
        cs = vf.adds(cs, eps, active)
        v = vf.div(v, cs, active)
    output_row = vf.shift_right(ids, 3, pu)
    output_index = vf.shift_left(output_row, 2, pu)
    output_index = vf.add(output_index, cols, pu)
    comb_first = vf.gather(v, output_index)
    output_index_high = vf.adds(output_index, 32, pu)
    comb_second = vf.gather(v, output_index_high)
    physical_token = vf.shift_right(ids, 5, pu)
    token_count = vf.full(count, pu, dtype=pl.DT_UINT32)
    first_tokens = vf.lt(physical_token, token_count, pu)
    cols8 = vf.and_(ids, mask7, pu)
    first_store = vf.lt(cols8, c4, first_tokens)
    physical_token_high = vf.adds(physical_token, 2, pu)
    second_tokens = vf.lt(physical_token_high, token_count, pu)
    second_store = vf.lt(cols8, c4, second_tokens)
    vf.store_align(newcomb, comb_first, first_store, [0, 0])
    vf.store_align(newcomb, comb_second, second_store, [8, 0])


@pl.vector_function
def _packed_hc_pair8(
    records0,
    records1,
    scales,
    bases,
    pre0,
    pre1,
    post0,
    post1,
    comb0,
    comb1,
    count0,
    count1,
    invh,
    inv4h,
    hc_eps,
    norm_eps,
    pre_eps,
    post_scale,
    repeat,
    eps,
):
    q0_pall = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=F32)
    q0_pu = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    q0_p1 = vf.update_mask(1, dtype=F32)
    q0_p32 = vf.update_mask(32, dtype=F32)
    q0_ids = vf.arange(0, dtype=pl.DT_UINT32)
    q0_zero_id = vf.full(0, q0_pu, dtype=pl.DT_UINT32)
    q0_lowmask = vf.full(31, q0_pu, dtype=pl.DT_UINT32)
    q0_low = vf.and_(q0_ids, q0_lowmask, q0_pu)
    q0_high_index = vf.adds(q0_low, 32, q0_pu)
    q0_zero = vf.full(0.0, q0_pall, dtype=F32)
    q0_i24 = vf.full(24, q0_pu, dtype=pl.DT_UINT32)
    q0_i25 = vf.full(25, q0_pu, dtype=pl.DT_UINT32)  # noqa: F841
    q0_mask15 = vf.full(15, q0_pu, dtype=pl.DT_UINT32)
    q0_comb_local = vf.and_(q0_ids, q0_mask15, q0_pu)
    q0_comb_qidx = vf.adds(q0_comb_local, 8, q0_pu)
    q0_mask7 = vf.full(7, q0_pu, dtype=pl.DT_UINT32)
    q0_pp_local = vf.and_(q0_ids, q0_mask7, q0_pu)
    q0_qc = vf.full(0.0, q0_pall, dtype=F32)
    q0_qp = vf.full(0.0, q0_pall, dtype=F32)
    q0_ss = vf.full(0.0, q0_pall, dtype=F32)
    for q0_token in pl.range(count0):
        q0_total = vf.full(0.0, q0_pall, dtype=F32)
        if q0_token < count0:
            for q0_pair_id in pl.range(
                (Width + PROJECT_COLS - 1) // (2 * PROJECT_COLS)
            ):
                q0_value = vf.load_align(records0, [q0_token, q0_pair_id * 64])
                q0_total = vf.add(q0_total, q0_value, q0_pall)
            if (Width + PROJECT_COLS - 1) // PROJECT_COLS % 2 != 0:
                q0_tail = vf.load_align(
                    records0,
                    [q0_token, (Width + PROJECT_COLS - 1) // (2 * PROJECT_COLS) * 64],
                )
                q0_tail = vf.select(q0_tail, q0_zero, q0_p32)
                q0_total = vf.add(q0_total, q0_tail, q0_pall)
        q0_upper = vf.gather(q0_total, q0_high_index)
        q0_total = vf.add(q0_total, q0_upper, q0_p32)
        q0_cq = vf.gather(q0_total, q0_comb_qidx)
        q0_pq = vf.gather(q0_total, q0_pp_local)
        q0_tss = vf.gather(q0_total, q0_i24)
        q0_tss = vf.select(q0_tss, q0_zero, q0_p1)
        q0_tss = vf.reduce_sum(q0_tss, q0_pall)
        q0_tss = vf.gather(q0_tss, q0_zero_id)
        q0_threshold_c = vf.full(q0_token * 16, q0_pu, dtype=pl.DT_UINT32)
        q0_threshold_p = vf.full(q0_token * 8, q0_pu, dtype=pl.DT_UINT32)
        q0_older_c = vf.lt(q0_ids, q0_threshold_c, q0_pu)
        q0_older_p = vf.lt(q0_ids, q0_threshold_p, q0_pu)
        q0_qc = vf.select(q0_qc, q0_cq, q0_older_c)
        q0_qp = vf.select(q0_qp, q0_pq, q0_older_p)
        q0_ss = vf.select(q0_ss, q0_tss, q0_older_c)
    q0_inv = vf.muls(q0_ss, inv4h, q0_pall)
    q0_inv = vf.adds(q0_inv, hc_eps, q0_pall)
    q0_inv = vf.sqrt(q0_inv, q0_pall)
    q0_one = vf.full(1.0, q0_pall, dtype=F32)
    q0_inv = vf.div(q0_one, q0_inv, q0_pall)
    q0_rawbase = vf.load_align(bases, 0)
    q0_basep = vf.gather(q0_rawbase, q0_pp_local)
    q0_basec = vf.gather(q0_rawbase, q0_comb_qidx)
    q0_mask31 = vf.full(31, q0_pu, dtype=pl.DT_UINT32)
    q0_pp_id = vf.and_(q0_ids, q0_mask31, q0_pu)
    q0_pp_inv_index = vf.shift_right(q0_pp_id, 3, q0_pu)
    q0_pp_inv_index = vf.shift_left(q0_pp_inv_index, 4, q0_pu)
    q0_pinv = vf.gather(q0_inv, q0_pp_inv_index)
    q0_pcount_pp = vf.update_mask(count0 * 8, dtype=F32)
    q0_c4 = vf.full(4, q0_pu, dtype=pl.DT_UINT32)
    q0_pre_lanes = vf.lt(q0_pp_local, q0_c4, q0_pu)
    q0_s0 = vf.load_align(scales, 0, dist=pl.LoadDist.BRC_B32)
    q0_s1 = vf.load_align(scales, 1, dist=pl.LoadDist.BRC_B32)
    q0_scale_pp = vf.select(q0_s0, q0_s1, q0_pre_lanes)
    q0_ppvalue = vf.mul(q0_qp, q0_pinv, q0_pcount_pp)
    q0_ppvalue = vf.mul(q0_ppvalue, q0_scale_pp, q0_pcount_pp)
    q0_ppvalue = vf.add(q0_ppvalue, q0_basep, q0_pcount_pp)
    q0_neg = vf.muls(q0_ppvalue, -1.0, q0_pcount_pp)
    q0_expv = vf.exp(q0_neg, q0_pcount_pp)
    q0_den = vf.adds(q0_expv, 1.0, q0_pcount_pp)
    q0_sig = vf.div(q0_one, q0_den, q0_pcount_pp)
    q0_pstore_pp = vf.lt(q0_pp_local, q0_c4, q0_pcount_pp)
    q0_pre = vf.adds(q0_sig, pre_eps, q0_pall)
    vf.store_align(pre0, q0_pre, q0_pstore_pp, 0)
    q0_post_index = vf.adds(q0_pp_id, 4, q0_pu)
    q0_post = vf.gather(q0_sig, q0_post_index)
    q0_post = vf.muls(q0_post, post_scale, q0_pall)
    vf.store_align(post0, q0_post, q0_pstore_pp, 0)
    q0_active = vf.update_mask(count0 * 16, dtype=F32)
    q0_s2 = vf.load_align(scales, 2, dist=pl.LoadDist.BRC_B32)
    q0_v = vf.mul(q0_qc, q0_inv, q0_active)
    q0_v = vf.mul(q0_v, q0_s2, q0_active)
    q0_v = vf.add(q0_v, q0_basec, q0_active)
    q0_mask3 = vf.full(3, q0_pu, dtype=pl.DT_UINT32)
    q0_cols = vf.and_(q0_ids, q0_mask3, q0_pu)
    q0_c1 = vf.full(1, q0_pu, dtype=pl.DT_UINT32)
    q0_ix1 = vf.xor(q0_ids, q0_c1, q0_pu)
    q0_c2 = vf.full(2, q0_pu, dtype=pl.DT_UINT32)
    q0_ix2 = vf.xor(q0_ids, q0_c2, q0_pu)
    q0_c4 = vf.full(4, q0_pu, dtype=pl.DT_UINT32)
    q0_ix4 = vf.xor(q0_ids, q0_c4, q0_pu)
    q0_c8 = vf.full(8, q0_pu, dtype=pl.DT_UINT32)
    q0_ix8 = vf.xor(q0_ids, q0_c8, q0_pu)
    q0_peer = vf.gather(q0_v, q0_ix1)
    q0_mx = vf.max(q0_v, q0_peer, q0_active)
    q0_peer = vf.gather(q0_mx, q0_ix2)
    q0_mx = vf.max(q0_mx, q0_peer, q0_active)
    q0_v = vf.sub(q0_v, q0_mx, q0_active)
    q0_v = vf.exp(q0_v, q0_active)
    q0_peer = vf.gather(q0_v, q0_ix1)
    q0_rs = vf.add(q0_v, q0_peer, q0_active)
    q0_peer = vf.gather(q0_rs, q0_ix2)
    q0_rs = vf.add(q0_rs, q0_peer, q0_active)
    q0_v = vf.div(q0_v, q0_rs, q0_active)
    q0_v = vf.adds(q0_v, eps, q0_active)
    q0_peer = vf.gather(q0_v, q0_ix4)
    q0_cs = vf.add(q0_v, q0_peer, q0_active)
    q0_peer = vf.gather(q0_cs, q0_ix8)
    q0_cs = vf.add(q0_cs, q0_peer, q0_active)
    q0_cs = vf.adds(q0_cs, eps, q0_active)
    q0_v = vf.div(q0_v, q0_cs, q0_active)
    q1_qc = vf.full(0.0, q0_pall, dtype=F32)
    q1_qp = vf.full(0.0, q0_pall, dtype=F32)
    q1_ss = vf.full(0.0, q0_pall, dtype=F32)
    for q1_token in pl.range(count1):
        q1_total = vf.full(0.0, q0_pall, dtype=F32)
        if q1_token < count1:
            for q1_pair_id in pl.range(
                (Width + PROJECT_COLS - 1) // (2 * PROJECT_COLS)
            ):
                q1_value = vf.load_align(records1, [q1_token, q1_pair_id * 64])
                q1_total = vf.add(q1_total, q1_value, q0_pall)
            if (Width + PROJECT_COLS - 1) // PROJECT_COLS % 2 != 0:
                q1_tail = vf.load_align(
                    records1,
                    [q1_token, (Width + PROJECT_COLS - 1) // (2 * PROJECT_COLS) * 64],
                )
                q1_tail = vf.select(q1_tail, q0_zero, q0_p32)
                q1_total = vf.add(q1_total, q1_tail, q0_pall)
        q1_upper = vf.gather(q1_total, q0_high_index)
        q1_total = vf.add(q1_total, q1_upper, q0_p32)
        q1_cq = vf.gather(q1_total, q0_comb_qidx)
        q1_pq = vf.gather(q1_total, q0_pp_local)
        q1_tss = vf.gather(q1_total, q0_i24)
        q1_tss = vf.select(q1_tss, q0_zero, q0_p1)
        q1_tss = vf.reduce_sum(q1_tss, q0_pall)
        q1_tss = vf.gather(q1_tss, q0_zero_id)
        q1_threshold_c = vf.full(q1_token * 16, q0_pu, dtype=pl.DT_UINT32)
        q1_threshold_p = vf.full(q1_token * 8, q0_pu, dtype=pl.DT_UINT32)
        q1_older_c = vf.lt(q0_ids, q1_threshold_c, q0_pu)
        q1_older_p = vf.lt(q0_ids, q1_threshold_p, q0_pu)
        q1_qc = vf.select(q1_qc, q1_cq, q1_older_c)
        q1_qp = vf.select(q1_qp, q1_pq, q1_older_p)
        q1_ss = vf.select(q1_ss, q1_tss, q1_older_c)
    q1_inv = vf.muls(q1_ss, inv4h, q0_pall)
    q1_inv = vf.adds(q1_inv, hc_eps, q0_pall)
    q1_inv = vf.sqrt(q1_inv, q0_pall)
    q1_one = vf.full(1.0, q0_pall, dtype=F32)
    q1_inv = vf.div(q1_one, q1_inv, q0_pall)
    q1_rawbase = vf.load_align(bases, 0)
    q1_basep = vf.gather(q1_rawbase, q0_pp_local)
    q1_basec = vf.gather(q1_rawbase, q0_comb_qidx)
    q1_mask31 = vf.full(31, q0_pu, dtype=pl.DT_UINT32)
    q1_pp_id = vf.and_(q0_ids, q1_mask31, q0_pu)
    q1_pp_inv_index = vf.shift_right(q1_pp_id, 3, q0_pu)
    q1_pp_inv_index = vf.shift_left(q1_pp_inv_index, 4, q0_pu)
    q1_pinv = vf.gather(q1_inv, q1_pp_inv_index)
    q1_pcount_pp = vf.update_mask(count1 * 8, dtype=F32)
    q1_c4 = vf.full(4, q0_pu, dtype=pl.DT_UINT32)
    q1_pre_lanes = vf.lt(q0_pp_local, q1_c4, q0_pu)
    q1_s0 = vf.load_align(scales, 0, dist=pl.LoadDist.BRC_B32)
    q1_s1 = vf.load_align(scales, 1, dist=pl.LoadDist.BRC_B32)
    q1_scale_pp = vf.select(q1_s0, q1_s1, q1_pre_lanes)
    q1_ppvalue = vf.mul(q1_qp, q1_pinv, q1_pcount_pp)
    q1_ppvalue = vf.mul(q1_ppvalue, q1_scale_pp, q1_pcount_pp)
    q1_ppvalue = vf.add(q1_ppvalue, q1_basep, q1_pcount_pp)
    q1_neg = vf.muls(q1_ppvalue, -1.0, q1_pcount_pp)
    q1_expv = vf.exp(q1_neg, q1_pcount_pp)
    q1_den = vf.adds(q1_expv, 1.0, q1_pcount_pp)
    q1_sig = vf.div(q1_one, q1_den, q1_pcount_pp)
    q1_pstore_pp = vf.lt(q0_pp_local, q1_c4, q1_pcount_pp)
    q1_pre = vf.adds(q1_sig, pre_eps, q0_pall)
    vf.store_align(pre1, q1_pre, q1_pstore_pp, 0)
    q1_post_index = vf.adds(q1_pp_id, 4, q0_pu)
    q1_post = vf.gather(q1_sig, q1_post_index)
    q1_post = vf.muls(q1_post, post_scale, q0_pall)
    vf.store_align(post1, q1_post, q1_pstore_pp, 0)
    q1_active = vf.update_mask(count1 * 16, dtype=F32)
    q1_s2 = vf.load_align(scales, 2, dist=pl.LoadDist.BRC_B32)
    q1_v = vf.mul(q1_qc, q1_inv, q1_active)
    q1_v = vf.mul(q1_v, q1_s2, q1_active)
    q1_v = vf.add(q1_v, q1_basec, q1_active)
    q1_mask3 = vf.full(3, q0_pu, dtype=pl.DT_UINT32)
    q1_cols = vf.and_(q0_ids, q1_mask3, q0_pu)
    q1_c1 = vf.full(1, q0_pu, dtype=pl.DT_UINT32)
    q1_ix1 = vf.xor(q0_ids, q1_c1, q0_pu)
    q1_c2 = vf.full(2, q0_pu, dtype=pl.DT_UINT32)
    q1_ix2 = vf.xor(q0_ids, q1_c2, q0_pu)
    q1_c4 = vf.full(4, q0_pu, dtype=pl.DT_UINT32)
    q1_ix4 = vf.xor(q0_ids, q1_c4, q0_pu)
    q1_c8 = vf.full(8, q0_pu, dtype=pl.DT_UINT32)
    q1_ix8 = vf.xor(q0_ids, q1_c8, q0_pu)
    q1_peer = vf.gather(q1_v, q1_ix1)
    q1_mx = vf.max(q1_v, q1_peer, q1_active)
    q1_peer = vf.gather(q1_mx, q1_ix2)
    q1_mx = vf.max(q1_mx, q1_peer, q1_active)
    q1_v = vf.sub(q1_v, q1_mx, q1_active)
    q1_v = vf.exp(q1_v, q1_active)
    q1_peer = vf.gather(q1_v, q1_ix1)
    q1_rs = vf.add(q1_v, q1_peer, q1_active)
    q1_peer = vf.gather(q1_rs, q1_ix2)
    q1_rs = vf.add(q1_rs, q1_peer, q1_active)
    q1_v = vf.div(q1_v, q1_rs, q1_active)
    q1_v = vf.adds(q1_v, eps, q1_active)
    q1_peer = vf.gather(q1_v, q1_ix4)
    q1_cs = vf.add(q1_v, q1_peer, q1_active)
    q1_peer = vf.gather(q1_cs, q1_ix8)
    q1_cs = vf.add(q1_cs, q1_peer, q1_active)
    q1_cs = vf.adds(q1_cs, eps, q1_active)
    q1_v = vf.div(q1_v, q1_cs, q1_active)
    for _ in pl.range(repeat - 1):
        q0_peer = vf.gather(q0_v, q0_ix1)
        q1_peer = vf.gather(q1_v, q1_ix1)
        q0_rs = vf.add(q0_v, q0_peer, q0_active)
        q1_rs = vf.add(q1_v, q1_peer, q1_active)
        q0_peer = vf.gather(q0_rs, q0_ix2)
        q1_peer = vf.gather(q1_rs, q1_ix2)
        q0_rs = vf.add(q0_rs, q0_peer, q0_active)
        q1_rs = vf.add(q1_rs, q1_peer, q1_active)
        q0_rs = vf.adds(q0_rs, eps, q0_active)
        q1_rs = vf.adds(q1_rs, eps, q1_active)
        q0_v = vf.div(q0_v, q0_rs, q0_active)
        q1_v = vf.div(q1_v, q1_rs, q1_active)
        q0_peer = vf.gather(q0_v, q0_ix4)
        q1_peer = vf.gather(q1_v, q1_ix4)
        q0_cs = vf.add(q0_v, q0_peer, q0_active)
        q1_cs = vf.add(q1_v, q1_peer, q1_active)
        q0_peer = vf.gather(q0_cs, q0_ix8)
        q1_peer = vf.gather(q1_cs, q1_ix8)
        q0_cs = vf.add(q0_cs, q0_peer, q0_active)
        q1_cs = vf.add(q1_cs, q1_peer, q1_active)
        q0_cs = vf.adds(q0_cs, eps, q0_active)
        q1_cs = vf.adds(q1_cs, eps, q1_active)
        q0_v = vf.div(q0_v, q0_cs, q0_active)
        q1_v = vf.div(q1_v, q1_cs, q1_active)
    q0_output_row = vf.shift_right(q0_ids, 3, q0_pu)
    q0_output_index = vf.shift_left(q0_output_row, 2, q0_pu)
    q0_output_index = vf.add(q0_output_index, q0_cols, q0_pu)
    q0_comb_first = vf.gather(q0_v, q0_output_index)
    q0_output_index_high = vf.adds(q0_output_index, 32, q0_pu)
    q0_comb_second = vf.gather(q0_v, q0_output_index_high)
    q0_physical_token = vf.shift_right(q0_ids, 5, q0_pu)
    q0_token_count = vf.full(count0, q0_pu, dtype=pl.DT_UINT32)
    q0_first_tokens = vf.lt(q0_physical_token, q0_token_count, q0_pu)
    q0_cols8 = vf.and_(q0_ids, q0_mask7, q0_pu)
    q0_first_store = vf.lt(q0_cols8, q0_c4, q0_first_tokens)
    q0_physical_token_high = vf.adds(q0_physical_token, 2, q0_pu)
    q0_second_tokens = vf.lt(q0_physical_token_high, q0_token_count, q0_pu)
    q0_second_store = vf.lt(q0_cols8, q0_c4, q0_second_tokens)
    vf.store_align(comb0, q0_comb_first, q0_first_store, [0, 0])
    vf.store_align(comb0, q0_comb_second, q0_second_store, [8, 0])
    q1_output_row = vf.shift_right(q0_ids, 3, q0_pu)
    q1_output_index = vf.shift_left(q1_output_row, 2, q0_pu)
    q1_output_index = vf.add(q1_output_index, q1_cols, q0_pu)
    q1_comb_first = vf.gather(q1_v, q1_output_index)
    q1_output_index_high = vf.adds(q1_output_index, 32, q0_pu)
    q1_comb_second = vf.gather(q1_v, q1_output_index_high)
    q1_physical_token = vf.shift_right(q0_ids, 5, q0_pu)
    q1_token_count = vf.full(count1, q0_pu, dtype=pl.DT_UINT32)
    q1_first_tokens = vf.lt(q1_physical_token, q1_token_count, q0_pu)
    q1_cols8 = vf.and_(q0_ids, q0_mask7, q0_pu)
    q1_first_store = vf.lt(q1_cols8, q1_c4, q1_first_tokens)
    q1_physical_token_high = vf.adds(q1_physical_token, 2, q0_pu)
    q1_second_tokens = vf.lt(q1_physical_token_high, q1_token_count, q0_pu)
    q1_second_store = vf.lt(q1_cols8, q1_c4, q1_second_tokens)
    vf.store_align(comb1, q1_comb_first, q1_first_store, [0, 0])
    vf.store_align(comb1, q1_comb_second, q1_second_store, [8, 0])


@pl.vector_function
def _packed_hc_quad16(
    records0,
    records1,
    records2,
    records3,
    scales,
    bases,
    pre0,
    pre1,
    pre2,
    pre3,
    post0,
    post1,
    post2,
    post3,
    comb0,
    comb1,
    comb2,
    comb3,
    count0,
    count1,
    count2,
    count3,
    invh,
    inv4h,
    hc_eps,
    norm_eps,
    pre_eps,
    post_scale,
    repeat,
    eps,
):
    q0_pall = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=F32)
    q0_pu = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    q0_p1 = vf.update_mask(1, dtype=F32)
    q0_p32 = vf.update_mask(32, dtype=F32)
    q0_ids = vf.arange(0, dtype=pl.DT_UINT32)
    q0_zero_id = vf.full(0, q0_pu, dtype=pl.DT_UINT32)
    q0_lowmask = vf.full(31, q0_pu, dtype=pl.DT_UINT32)
    q0_low = vf.and_(q0_ids, q0_lowmask, q0_pu)
    q0_high_index = vf.adds(q0_low, 32, q0_pu)
    q0_zero = vf.full(0.0, q0_pall, dtype=F32)
    q0_i24 = vf.full(24, q0_pu, dtype=pl.DT_UINT32)
    q0_i25 = vf.full(25, q0_pu, dtype=pl.DT_UINT32)  # noqa: F841
    q0_mask15 = vf.full(15, q0_pu, dtype=pl.DT_UINT32)
    q0_comb_local = vf.and_(q0_ids, q0_mask15, q0_pu)
    q0_comb_qidx = vf.adds(q0_comb_local, 8, q0_pu)
    q0_mask7 = vf.full(7, q0_pu, dtype=pl.DT_UINT32)
    q0_pp_local = vf.and_(q0_ids, q0_mask7, q0_pu)
    q0_qc = vf.full(0.0, q0_pall, dtype=F32)
    q0_qp = vf.full(0.0, q0_pall, dtype=F32)
    q0_ss = vf.full(0.0, q0_pall, dtype=F32)
    for q0_token in pl.range(count0):
        q0_total = vf.full(0.0, q0_pall, dtype=F32)
        if q0_token < count0:
            for q0_pair_id in pl.range(
                (Width + PROJECT_COLS - 1) // (2 * PROJECT_COLS)
            ):
                q0_value = vf.load_align(records0, [q0_token, q0_pair_id * 64])
                q0_total = vf.add(q0_total, q0_value, q0_pall)
            if (Width + PROJECT_COLS - 1) // PROJECT_COLS % 2 != 0:
                q0_tail = vf.load_align(
                    records0,
                    [q0_token, (Width + PROJECT_COLS - 1) // (2 * PROJECT_COLS) * 64],
                )
                q0_tail = vf.select(q0_tail, q0_zero, q0_p32)
                q0_total = vf.add(q0_total, q0_tail, q0_pall)
        q0_upper = vf.gather(q0_total, q0_high_index)
        q0_total = vf.add(q0_total, q0_upper, q0_p32)
        q0_cq = vf.gather(q0_total, q0_comb_qidx)
        q0_pq = vf.gather(q0_total, q0_pp_local)
        q0_tss = vf.gather(q0_total, q0_i24)
        q0_tss = vf.select(q0_tss, q0_zero, q0_p1)
        q0_tss = vf.reduce_sum(q0_tss, q0_pall)
        q0_tss = vf.gather(q0_tss, q0_zero_id)
        q0_threshold_c = vf.full(q0_token * 16, q0_pu, dtype=pl.DT_UINT32)
        q0_threshold_p = vf.full(q0_token * 8, q0_pu, dtype=pl.DT_UINT32)
        q0_older_c = vf.lt(q0_ids, q0_threshold_c, q0_pu)
        q0_older_p = vf.lt(q0_ids, q0_threshold_p, q0_pu)
        q0_qc = vf.select(q0_qc, q0_cq, q0_older_c)
        q0_qp = vf.select(q0_qp, q0_pq, q0_older_p)
        q0_ss = vf.select(q0_ss, q0_tss, q0_older_c)
    q0_inv = vf.muls(q0_ss, inv4h, q0_pall)
    q0_inv = vf.adds(q0_inv, hc_eps, q0_pall)
    q0_inv = vf.sqrt(q0_inv, q0_pall)
    q0_one = vf.full(1.0, q0_pall, dtype=F32)
    q0_inv = vf.div(q0_one, q0_inv, q0_pall)
    q0_rawbase = vf.load_align(bases, 0)
    q0_basep = vf.gather(q0_rawbase, q0_pp_local)
    q0_basec = vf.gather(q0_rawbase, q0_comb_qidx)
    q0_mask31 = vf.full(31, q0_pu, dtype=pl.DT_UINT32)
    q0_pp_id = vf.and_(q0_ids, q0_mask31, q0_pu)
    q0_pp_inv_index = vf.shift_right(q0_pp_id, 3, q0_pu)
    q0_pp_inv_index = vf.shift_left(q0_pp_inv_index, 4, q0_pu)
    q0_pinv = vf.gather(q0_inv, q0_pp_inv_index)
    q0_pcount_pp = vf.update_mask(count0 * 8, dtype=F32)
    q0_c4 = vf.full(4, q0_pu, dtype=pl.DT_UINT32)
    q0_pre_lanes = vf.lt(q0_pp_local, q0_c4, q0_pu)
    q0_s0 = vf.load_align(scales, 0, dist=pl.LoadDist.BRC_B32)
    q0_s1 = vf.load_align(scales, 1, dist=pl.LoadDist.BRC_B32)
    q0_scale_pp = vf.select(q0_s0, q0_s1, q0_pre_lanes)
    q0_ppvalue = vf.mul(q0_qp, q0_pinv, q0_pcount_pp)
    q0_ppvalue = vf.mul(q0_ppvalue, q0_scale_pp, q0_pcount_pp)
    q0_ppvalue = vf.add(q0_ppvalue, q0_basep, q0_pcount_pp)
    q0_neg = vf.muls(q0_ppvalue, -1.0, q0_pcount_pp)
    q0_expv = vf.exp(q0_neg, q0_pcount_pp)
    q0_den = vf.adds(q0_expv, 1.0, q0_pcount_pp)
    q0_sig = vf.div(q0_one, q0_den, q0_pcount_pp)
    q0_pstore_pp = vf.lt(q0_pp_local, q0_c4, q0_pcount_pp)
    q0_pre = vf.adds(q0_sig, pre_eps, q0_pall)
    vf.store_align(pre0, q0_pre, q0_pstore_pp, 0)
    q0_post_index = vf.adds(q0_pp_id, 4, q0_pu)
    q0_post = vf.gather(q0_sig, q0_post_index)
    q0_post = vf.muls(q0_post, post_scale, q0_pall)
    vf.store_align(post0, q0_post, q0_pstore_pp, 0)
    q0_active = vf.update_mask(count0 * 16, dtype=F32)
    q0_s2 = vf.load_align(scales, 2, dist=pl.LoadDist.BRC_B32)
    q0_v = vf.mul(q0_qc, q0_inv, q0_active)
    q0_v = vf.mul(q0_v, q0_s2, q0_active)
    q0_v = vf.add(q0_v, q0_basec, q0_active)
    q0_mask3 = vf.full(3, q0_pu, dtype=pl.DT_UINT32)
    q0_cols = vf.and_(q0_ids, q0_mask3, q0_pu)
    q0_c1 = vf.full(1, q0_pu, dtype=pl.DT_UINT32)
    q0_ix1 = vf.xor(q0_ids, q0_c1, q0_pu)
    q0_c2 = vf.full(2, q0_pu, dtype=pl.DT_UINT32)
    q0_ix2 = vf.xor(q0_ids, q0_c2, q0_pu)
    q0_c4 = vf.full(4, q0_pu, dtype=pl.DT_UINT32)
    q0_ix4 = vf.xor(q0_ids, q0_c4, q0_pu)
    q0_c8 = vf.full(8, q0_pu, dtype=pl.DT_UINT32)
    q0_ix8 = vf.xor(q0_ids, q0_c8, q0_pu)
    q0_peer = vf.gather(q0_v, q0_ix1)
    q0_mx = vf.max(q0_v, q0_peer, q0_active)
    q0_peer = vf.gather(q0_mx, q0_ix2)
    q0_mx = vf.max(q0_mx, q0_peer, q0_active)
    q0_v = vf.sub(q0_v, q0_mx, q0_active)
    q0_v = vf.exp(q0_v, q0_active)
    q0_peer = vf.gather(q0_v, q0_ix1)
    q0_rs = vf.add(q0_v, q0_peer, q0_active)
    q0_peer = vf.gather(q0_rs, q0_ix2)
    q0_rs = vf.add(q0_rs, q0_peer, q0_active)
    q0_v = vf.div(q0_v, q0_rs, q0_active)
    q0_v = vf.adds(q0_v, eps, q0_active)
    q0_peer = vf.gather(q0_v, q0_ix4)
    q0_cs = vf.add(q0_v, q0_peer, q0_active)
    q0_peer = vf.gather(q0_cs, q0_ix8)
    q0_cs = vf.add(q0_cs, q0_peer, q0_active)
    q0_cs = vf.adds(q0_cs, eps, q0_active)
    q0_v = vf.div(q0_v, q0_cs, q0_active)
    q1_qc = vf.full(0.0, q0_pall, dtype=F32)
    q1_qp = vf.full(0.0, q0_pall, dtype=F32)
    q1_ss = vf.full(0.0, q0_pall, dtype=F32)
    for q1_token in pl.range(count1):
        q1_total = vf.full(0.0, q0_pall, dtype=F32)
        if q1_token < count1:
            for q1_pair_id in pl.range(
                (Width + PROJECT_COLS - 1) // (2 * PROJECT_COLS)
            ):
                q1_value = vf.load_align(records1, [q1_token, q1_pair_id * 64])
                q1_total = vf.add(q1_total, q1_value, q0_pall)
            if (Width + PROJECT_COLS - 1) // PROJECT_COLS % 2 != 0:
                q1_tail = vf.load_align(
                    records1,
                    [q1_token, (Width + PROJECT_COLS - 1) // (2 * PROJECT_COLS) * 64],
                )
                q1_tail = vf.select(q1_tail, q0_zero, q0_p32)
                q1_total = vf.add(q1_total, q1_tail, q0_pall)
        q1_upper = vf.gather(q1_total, q0_high_index)
        q1_total = vf.add(q1_total, q1_upper, q0_p32)
        q1_cq = vf.gather(q1_total, q0_comb_qidx)
        q1_pq = vf.gather(q1_total, q0_pp_local)
        q1_tss = vf.gather(q1_total, q0_i24)
        q1_tss = vf.select(q1_tss, q0_zero, q0_p1)
        q1_tss = vf.reduce_sum(q1_tss, q0_pall)
        q1_tss = vf.gather(q1_tss, q0_zero_id)
        q1_threshold_c = vf.full(q1_token * 16, q0_pu, dtype=pl.DT_UINT32)
        q1_threshold_p = vf.full(q1_token * 8, q0_pu, dtype=pl.DT_UINT32)
        q1_older_c = vf.lt(q0_ids, q1_threshold_c, q0_pu)
        q1_older_p = vf.lt(q0_ids, q1_threshold_p, q0_pu)
        q1_qc = vf.select(q1_qc, q1_cq, q1_older_c)
        q1_qp = vf.select(q1_qp, q1_pq, q1_older_p)
        q1_ss = vf.select(q1_ss, q1_tss, q1_older_c)
    q1_inv = vf.muls(q1_ss, inv4h, q0_pall)
    q1_inv = vf.adds(q1_inv, hc_eps, q0_pall)
    q1_inv = vf.sqrt(q1_inv, q0_pall)
    q1_one = vf.full(1.0, q0_pall, dtype=F32)
    q1_inv = vf.div(q1_one, q1_inv, q0_pall)
    q1_rawbase = vf.load_align(bases, 0)
    q1_basep = vf.gather(q1_rawbase, q0_pp_local)
    q1_basec = vf.gather(q1_rawbase, q0_comb_qidx)
    q1_mask31 = vf.full(31, q0_pu, dtype=pl.DT_UINT32)
    q1_pp_id = vf.and_(q0_ids, q1_mask31, q0_pu)
    q1_pp_inv_index = vf.shift_right(q1_pp_id, 3, q0_pu)
    q1_pp_inv_index = vf.shift_left(q1_pp_inv_index, 4, q0_pu)
    q1_pinv = vf.gather(q1_inv, q1_pp_inv_index)
    q1_pcount_pp = vf.update_mask(count1 * 8, dtype=F32)
    q1_c4 = vf.full(4, q0_pu, dtype=pl.DT_UINT32)
    q1_pre_lanes = vf.lt(q0_pp_local, q1_c4, q0_pu)
    q1_s0 = vf.load_align(scales, 0, dist=pl.LoadDist.BRC_B32)
    q1_s1 = vf.load_align(scales, 1, dist=pl.LoadDist.BRC_B32)
    q1_scale_pp = vf.select(q1_s0, q1_s1, q1_pre_lanes)
    q1_ppvalue = vf.mul(q1_qp, q1_pinv, q1_pcount_pp)
    q1_ppvalue = vf.mul(q1_ppvalue, q1_scale_pp, q1_pcount_pp)
    q1_ppvalue = vf.add(q1_ppvalue, q1_basep, q1_pcount_pp)
    q1_neg = vf.muls(q1_ppvalue, -1.0, q1_pcount_pp)
    q1_expv = vf.exp(q1_neg, q1_pcount_pp)
    q1_den = vf.adds(q1_expv, 1.0, q1_pcount_pp)
    q1_sig = vf.div(q1_one, q1_den, q1_pcount_pp)
    q1_pstore_pp = vf.lt(q0_pp_local, q1_c4, q1_pcount_pp)
    q1_pre = vf.adds(q1_sig, pre_eps, q0_pall)
    vf.store_align(pre1, q1_pre, q1_pstore_pp, 0)
    q1_post_index = vf.adds(q1_pp_id, 4, q0_pu)
    q1_post = vf.gather(q1_sig, q1_post_index)
    q1_post = vf.muls(q1_post, post_scale, q0_pall)
    vf.store_align(post1, q1_post, q1_pstore_pp, 0)
    q1_active = vf.update_mask(count1 * 16, dtype=F32)
    q1_s2 = vf.load_align(scales, 2, dist=pl.LoadDist.BRC_B32)
    q1_v = vf.mul(q1_qc, q1_inv, q1_active)
    q1_v = vf.mul(q1_v, q1_s2, q1_active)
    q1_v = vf.add(q1_v, q1_basec, q1_active)
    q1_mask3 = vf.full(3, q0_pu, dtype=pl.DT_UINT32)
    q1_cols = vf.and_(q0_ids, q1_mask3, q0_pu)
    q1_c1 = vf.full(1, q0_pu, dtype=pl.DT_UINT32)
    q1_ix1 = vf.xor(q0_ids, q1_c1, q0_pu)
    q1_c2 = vf.full(2, q0_pu, dtype=pl.DT_UINT32)
    q1_ix2 = vf.xor(q0_ids, q1_c2, q0_pu)
    q1_c4 = vf.full(4, q0_pu, dtype=pl.DT_UINT32)
    q1_ix4 = vf.xor(q0_ids, q1_c4, q0_pu)
    q1_c8 = vf.full(8, q0_pu, dtype=pl.DT_UINT32)
    q1_ix8 = vf.xor(q0_ids, q1_c8, q0_pu)
    q1_peer = vf.gather(q1_v, q1_ix1)
    q1_mx = vf.max(q1_v, q1_peer, q1_active)
    q1_peer = vf.gather(q1_mx, q1_ix2)
    q1_mx = vf.max(q1_mx, q1_peer, q1_active)
    q1_v = vf.sub(q1_v, q1_mx, q1_active)
    q1_v = vf.exp(q1_v, q1_active)
    q1_peer = vf.gather(q1_v, q1_ix1)
    q1_rs = vf.add(q1_v, q1_peer, q1_active)
    q1_peer = vf.gather(q1_rs, q1_ix2)
    q1_rs = vf.add(q1_rs, q1_peer, q1_active)
    q1_v = vf.div(q1_v, q1_rs, q1_active)
    q1_v = vf.adds(q1_v, eps, q1_active)
    q1_peer = vf.gather(q1_v, q1_ix4)
    q1_cs = vf.add(q1_v, q1_peer, q1_active)
    q1_peer = vf.gather(q1_cs, q1_ix8)
    q1_cs = vf.add(q1_cs, q1_peer, q1_active)
    q1_cs = vf.adds(q1_cs, eps, q1_active)
    q1_v = vf.div(q1_v, q1_cs, q1_active)
    q2_pall = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=F32)
    q2_pu = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    q2_p1 = vf.update_mask(1, dtype=F32)
    q2_p32 = vf.update_mask(32, dtype=F32)
    q2_ids = vf.arange(0, dtype=pl.DT_UINT32)
    q2_zero_id = vf.full(0, q2_pu, dtype=pl.DT_UINT32)
    q2_lowmask = vf.full(31, q2_pu, dtype=pl.DT_UINT32)
    q2_low = vf.and_(q2_ids, q2_lowmask, q2_pu)
    q2_high_index = vf.adds(q2_low, 32, q2_pu)
    q2_zero = vf.full(0.0, q2_pall, dtype=F32)
    q2_i24 = vf.full(24, q2_pu, dtype=pl.DT_UINT32)
    q2_i25 = vf.full(25, q2_pu, dtype=pl.DT_UINT32)  # noqa: F841
    q2_mask15 = vf.full(15, q2_pu, dtype=pl.DT_UINT32)
    q2_comb_local = vf.and_(q2_ids, q2_mask15, q2_pu)
    q2_comb_qidx = vf.adds(q2_comb_local, 8, q2_pu)
    q2_mask7 = vf.full(7, q2_pu, dtype=pl.DT_UINT32)
    q2_pp_local = vf.and_(q2_ids, q2_mask7, q2_pu)
    q2_qc = vf.full(0.0, q2_pall, dtype=F32)
    q2_qp = vf.full(0.0, q2_pall, dtype=F32)
    q2_ss = vf.full(0.0, q2_pall, dtype=F32)
    for q2_token in pl.range(count2):
        q2_total = vf.full(0.0, q2_pall, dtype=F32)
        if q2_token < count2:
            for q2_pair_id in pl.range(
                (Width + PROJECT_COLS - 1) // (2 * PROJECT_COLS)
            ):
                q2_value = vf.load_align(records2, [q2_token, q2_pair_id * 64])
                q2_total = vf.add(q2_total, q2_value, q2_pall)
            if (Width + PROJECT_COLS - 1) // PROJECT_COLS % 2 != 0:
                q2_tail = vf.load_align(
                    records2,
                    [q2_token, (Width + PROJECT_COLS - 1) // (2 * PROJECT_COLS) * 64],
                )
                q2_tail = vf.select(q2_tail, q2_zero, q2_p32)
                q2_total = vf.add(q2_total, q2_tail, q2_pall)
        q2_upper = vf.gather(q2_total, q2_high_index)
        q2_total = vf.add(q2_total, q2_upper, q2_p32)
        q2_cq = vf.gather(q2_total, q2_comb_qidx)
        q2_pq = vf.gather(q2_total, q2_pp_local)
        q2_tss = vf.gather(q2_total, q2_i24)
        q2_tss = vf.select(q2_tss, q2_zero, q2_p1)
        q2_tss = vf.reduce_sum(q2_tss, q2_pall)
        q2_tss = vf.gather(q2_tss, q2_zero_id)
        q2_threshold_c = vf.full(q2_token * 16, q2_pu, dtype=pl.DT_UINT32)
        q2_threshold_p = vf.full(q2_token * 8, q2_pu, dtype=pl.DT_UINT32)
        q2_older_c = vf.lt(q2_ids, q2_threshold_c, q2_pu)
        q2_older_p = vf.lt(q2_ids, q2_threshold_p, q2_pu)
        q2_qc = vf.select(q2_qc, q2_cq, q2_older_c)
        q2_qp = vf.select(q2_qp, q2_pq, q2_older_p)
        q2_ss = vf.select(q2_ss, q2_tss, q2_older_c)
    q2_inv = vf.muls(q2_ss, inv4h, q2_pall)
    q2_inv = vf.adds(q2_inv, hc_eps, q2_pall)
    q2_inv = vf.sqrt(q2_inv, q2_pall)
    q2_one = vf.full(1.0, q2_pall, dtype=F32)
    q2_inv = vf.div(q2_one, q2_inv, q2_pall)
    q2_rawbase = vf.load_align(bases, 0)
    q2_basep = vf.gather(q2_rawbase, q2_pp_local)
    q2_basec = vf.gather(q2_rawbase, q2_comb_qidx)
    q2_mask31 = vf.full(31, q2_pu, dtype=pl.DT_UINT32)
    q2_pp_id = vf.and_(q2_ids, q2_mask31, q2_pu)
    q2_pp_inv_index = vf.shift_right(q2_pp_id, 3, q2_pu)
    q2_pp_inv_index = vf.shift_left(q2_pp_inv_index, 4, q2_pu)
    q2_pinv = vf.gather(q2_inv, q2_pp_inv_index)
    q2_pcount_pp = vf.update_mask(count2 * 8, dtype=F32)
    q2_c4 = vf.full(4, q2_pu, dtype=pl.DT_UINT32)
    q2_pre_lanes = vf.lt(q2_pp_local, q2_c4, q2_pu)
    q2_s0 = vf.load_align(scales, 0, dist=pl.LoadDist.BRC_B32)
    q2_s1 = vf.load_align(scales, 1, dist=pl.LoadDist.BRC_B32)
    q2_scale_pp = vf.select(q2_s0, q2_s1, q2_pre_lanes)
    q2_ppvalue = vf.mul(q2_qp, q2_pinv, q2_pcount_pp)
    q2_ppvalue = vf.mul(q2_ppvalue, q2_scale_pp, q2_pcount_pp)
    q2_ppvalue = vf.add(q2_ppvalue, q2_basep, q2_pcount_pp)
    q2_neg = vf.muls(q2_ppvalue, -1.0, q2_pcount_pp)
    q2_expv = vf.exp(q2_neg, q2_pcount_pp)
    q2_den = vf.adds(q2_expv, 1.0, q2_pcount_pp)
    q2_sig = vf.div(q2_one, q2_den, q2_pcount_pp)
    q2_pstore_pp = vf.lt(q2_pp_local, q2_c4, q2_pcount_pp)
    q2_pre = vf.adds(q2_sig, pre_eps, q2_pall)
    vf.store_align(pre2, q2_pre, q2_pstore_pp, 0)
    q2_post_index = vf.adds(q2_pp_id, 4, q2_pu)
    q2_post = vf.gather(q2_sig, q2_post_index)
    q2_post = vf.muls(q2_post, post_scale, q2_pall)
    vf.store_align(post2, q2_post, q2_pstore_pp, 0)
    q2_active = vf.update_mask(count2 * 16, dtype=F32)
    q2_s2 = vf.load_align(scales, 2, dist=pl.LoadDist.BRC_B32)
    q2_v = vf.mul(q2_qc, q2_inv, q2_active)
    q2_v = vf.mul(q2_v, q2_s2, q2_active)
    q2_v = vf.add(q2_v, q2_basec, q2_active)
    q2_mask3 = vf.full(3, q2_pu, dtype=pl.DT_UINT32)
    q2_cols = vf.and_(q2_ids, q2_mask3, q2_pu)
    q2_c1 = vf.full(1, q2_pu, dtype=pl.DT_UINT32)
    q2_ix1 = vf.xor(q2_ids, q2_c1, q2_pu)
    q2_c2 = vf.full(2, q2_pu, dtype=pl.DT_UINT32)
    q2_ix2 = vf.xor(q2_ids, q2_c2, q2_pu)
    q2_c4 = vf.full(4, q2_pu, dtype=pl.DT_UINT32)
    q2_ix4 = vf.xor(q2_ids, q2_c4, q2_pu)
    q2_c8 = vf.full(8, q2_pu, dtype=pl.DT_UINT32)
    q2_ix8 = vf.xor(q2_ids, q2_c8, q2_pu)
    q2_peer = vf.gather(q2_v, q2_ix1)
    q2_mx = vf.max(q2_v, q2_peer, q2_active)
    q2_peer = vf.gather(q2_mx, q2_ix2)
    q2_mx = vf.max(q2_mx, q2_peer, q2_active)
    q2_v = vf.sub(q2_v, q2_mx, q2_active)
    q2_v = vf.exp(q2_v, q2_active)
    q2_peer = vf.gather(q2_v, q2_ix1)
    q2_rs = vf.add(q2_v, q2_peer, q2_active)
    q2_peer = vf.gather(q2_rs, q2_ix2)
    q2_rs = vf.add(q2_rs, q2_peer, q2_active)
    q2_v = vf.div(q2_v, q2_rs, q2_active)
    q2_v = vf.adds(q2_v, eps, q2_active)
    q2_peer = vf.gather(q2_v, q2_ix4)
    q2_cs = vf.add(q2_v, q2_peer, q2_active)
    q2_peer = vf.gather(q2_cs, q2_ix8)
    q2_cs = vf.add(q2_cs, q2_peer, q2_active)
    q2_cs = vf.adds(q2_cs, eps, q2_active)
    q2_v = vf.div(q2_v, q2_cs, q2_active)
    q3_qc = vf.full(0.0, q2_pall, dtype=F32)
    q3_qp = vf.full(0.0, q2_pall, dtype=F32)
    q3_ss = vf.full(0.0, q2_pall, dtype=F32)
    for q3_token in pl.range(count3):
        q3_total = vf.full(0.0, q2_pall, dtype=F32)
        if q3_token < count3:
            for q3_pair_id in pl.range(
                (Width + PROJECT_COLS - 1) // (2 * PROJECT_COLS)
            ):
                q3_value = vf.load_align(records3, [q3_token, q3_pair_id * 64])
                q3_total = vf.add(q3_total, q3_value, q2_pall)
            if (Width + PROJECT_COLS - 1) // PROJECT_COLS % 2 != 0:
                q3_tail = vf.load_align(
                    records3,
                    [q3_token, (Width + PROJECT_COLS - 1) // (2 * PROJECT_COLS) * 64],
                )
                q3_tail = vf.select(q3_tail, q2_zero, q2_p32)
                q3_total = vf.add(q3_total, q3_tail, q2_pall)
        q3_upper = vf.gather(q3_total, q2_high_index)
        q3_total = vf.add(q3_total, q3_upper, q2_p32)
        q3_cq = vf.gather(q3_total, q2_comb_qidx)
        q3_pq = vf.gather(q3_total, q2_pp_local)
        q3_tss = vf.gather(q3_total, q2_i24)
        q3_tss = vf.select(q3_tss, q2_zero, q2_p1)
        q3_tss = vf.reduce_sum(q3_tss, q2_pall)
        q3_tss = vf.gather(q3_tss, q2_zero_id)
        q3_threshold_c = vf.full(q3_token * 16, q2_pu, dtype=pl.DT_UINT32)
        q3_threshold_p = vf.full(q3_token * 8, q2_pu, dtype=pl.DT_UINT32)
        q3_older_c = vf.lt(q2_ids, q3_threshold_c, q2_pu)
        q3_older_p = vf.lt(q2_ids, q3_threshold_p, q2_pu)
        q3_qc = vf.select(q3_qc, q3_cq, q3_older_c)
        q3_qp = vf.select(q3_qp, q3_pq, q3_older_p)
        q3_ss = vf.select(q3_ss, q3_tss, q3_older_c)
    q3_inv = vf.muls(q3_ss, inv4h, q2_pall)
    q3_inv = vf.adds(q3_inv, hc_eps, q2_pall)
    q3_inv = vf.sqrt(q3_inv, q2_pall)
    q3_one = vf.full(1.0, q2_pall, dtype=F32)
    q3_inv = vf.div(q3_one, q3_inv, q2_pall)
    q3_rawbase = vf.load_align(bases, 0)
    q3_basep = vf.gather(q3_rawbase, q2_pp_local)
    q3_basec = vf.gather(q3_rawbase, q2_comb_qidx)
    q3_mask31 = vf.full(31, q2_pu, dtype=pl.DT_UINT32)
    q3_pp_id = vf.and_(q2_ids, q3_mask31, q2_pu)
    q3_pp_inv_index = vf.shift_right(q3_pp_id, 3, q2_pu)
    q3_pp_inv_index = vf.shift_left(q3_pp_inv_index, 4, q2_pu)
    q3_pinv = vf.gather(q3_inv, q3_pp_inv_index)
    q3_pcount_pp = vf.update_mask(count3 * 8, dtype=F32)
    q3_c4 = vf.full(4, q2_pu, dtype=pl.DT_UINT32)
    q3_pre_lanes = vf.lt(q2_pp_local, q3_c4, q2_pu)
    q3_s0 = vf.load_align(scales, 0, dist=pl.LoadDist.BRC_B32)
    q3_s1 = vf.load_align(scales, 1, dist=pl.LoadDist.BRC_B32)
    q3_scale_pp = vf.select(q3_s0, q3_s1, q3_pre_lanes)
    q3_ppvalue = vf.mul(q3_qp, q3_pinv, q3_pcount_pp)
    q3_ppvalue = vf.mul(q3_ppvalue, q3_scale_pp, q3_pcount_pp)
    q3_ppvalue = vf.add(q3_ppvalue, q3_basep, q3_pcount_pp)
    q3_neg = vf.muls(q3_ppvalue, -1.0, q3_pcount_pp)
    q3_expv = vf.exp(q3_neg, q3_pcount_pp)
    q3_den = vf.adds(q3_expv, 1.0, q3_pcount_pp)
    q3_sig = vf.div(q3_one, q3_den, q3_pcount_pp)
    q3_pstore_pp = vf.lt(q2_pp_local, q3_c4, q3_pcount_pp)
    q3_pre = vf.adds(q3_sig, pre_eps, q2_pall)
    vf.store_align(pre3, q3_pre, q3_pstore_pp, 0)
    q3_post_index = vf.adds(q3_pp_id, 4, q2_pu)
    q3_post = vf.gather(q3_sig, q3_post_index)
    q3_post = vf.muls(q3_post, post_scale, q2_pall)
    vf.store_align(post3, q3_post, q3_pstore_pp, 0)
    q3_active = vf.update_mask(count3 * 16, dtype=F32)
    q3_s2 = vf.load_align(scales, 2, dist=pl.LoadDist.BRC_B32)
    q3_v = vf.mul(q3_qc, q3_inv, q3_active)
    q3_v = vf.mul(q3_v, q3_s2, q3_active)
    q3_v = vf.add(q3_v, q3_basec, q3_active)
    q3_mask3 = vf.full(3, q2_pu, dtype=pl.DT_UINT32)
    q3_cols = vf.and_(q2_ids, q3_mask3, q2_pu)
    q3_c1 = vf.full(1, q2_pu, dtype=pl.DT_UINT32)
    q3_ix1 = vf.xor(q2_ids, q3_c1, q2_pu)
    q3_c2 = vf.full(2, q2_pu, dtype=pl.DT_UINT32)
    q3_ix2 = vf.xor(q2_ids, q3_c2, q2_pu)
    q3_c4 = vf.full(4, q2_pu, dtype=pl.DT_UINT32)
    q3_ix4 = vf.xor(q2_ids, q3_c4, q2_pu)
    q3_c8 = vf.full(8, q2_pu, dtype=pl.DT_UINT32)
    q3_ix8 = vf.xor(q2_ids, q3_c8, q2_pu)
    q3_peer = vf.gather(q3_v, q3_ix1)
    q3_mx = vf.max(q3_v, q3_peer, q3_active)
    q3_peer = vf.gather(q3_mx, q3_ix2)
    q3_mx = vf.max(q3_mx, q3_peer, q3_active)
    q3_v = vf.sub(q3_v, q3_mx, q3_active)
    q3_v = vf.exp(q3_v, q3_active)
    q3_peer = vf.gather(q3_v, q3_ix1)
    q3_rs = vf.add(q3_v, q3_peer, q3_active)
    q3_peer = vf.gather(q3_rs, q3_ix2)
    q3_rs = vf.add(q3_rs, q3_peer, q3_active)
    q3_v = vf.div(q3_v, q3_rs, q3_active)
    q3_v = vf.adds(q3_v, eps, q3_active)
    q3_peer = vf.gather(q3_v, q3_ix4)
    q3_cs = vf.add(q3_v, q3_peer, q3_active)
    q3_peer = vf.gather(q3_cs, q3_ix8)
    q3_cs = vf.add(q3_cs, q3_peer, q3_active)
    q3_cs = vf.adds(q3_cs, eps, q3_active)
    q3_v = vf.div(q3_v, q3_cs, q3_active)
    for _ in pl.range(repeat - 1):
        q0_peer = vf.gather(q0_v, q0_ix1)
        q2_peer = vf.gather(q2_v, q2_ix1)
        q1_peer = vf.gather(q1_v, q1_ix1)
        q3_peer = vf.gather(q3_v, q3_ix1)
        q0_rs = vf.add(q0_v, q0_peer, q0_active)
        q2_rs = vf.add(q2_v, q2_peer, q2_active)
        q1_rs = vf.add(q1_v, q1_peer, q1_active)
        q3_rs = vf.add(q3_v, q3_peer, q3_active)
        q0_peer = vf.gather(q0_rs, q0_ix2)
        q2_peer = vf.gather(q2_rs, q2_ix2)
        q1_peer = vf.gather(q1_rs, q1_ix2)
        q3_peer = vf.gather(q3_rs, q3_ix2)
        q0_rs = vf.add(q0_rs, q0_peer, q0_active)
        q2_rs = vf.add(q2_rs, q2_peer, q2_active)
        q1_rs = vf.add(q1_rs, q1_peer, q1_active)
        q3_rs = vf.add(q3_rs, q3_peer, q3_active)
        q0_rs = vf.adds(q0_rs, eps, q0_active)
        q2_rs = vf.adds(q2_rs, eps, q2_active)
        q1_rs = vf.adds(q1_rs, eps, q1_active)
        q3_rs = vf.adds(q3_rs, eps, q3_active)
        q0_v = vf.div(q0_v, q0_rs, q0_active)
        q2_v = vf.div(q2_v, q2_rs, q2_active)
        q1_v = vf.div(q1_v, q1_rs, q1_active)
        q3_v = vf.div(q3_v, q3_rs, q3_active)
        q0_peer = vf.gather(q0_v, q0_ix4)
        q2_peer = vf.gather(q2_v, q2_ix4)
        q1_peer = vf.gather(q1_v, q1_ix4)
        q3_peer = vf.gather(q3_v, q3_ix4)
        q0_cs = vf.add(q0_v, q0_peer, q0_active)
        q2_cs = vf.add(q2_v, q2_peer, q2_active)
        q1_cs = vf.add(q1_v, q1_peer, q1_active)
        q3_cs = vf.add(q3_v, q3_peer, q3_active)
        q0_peer = vf.gather(q0_cs, q0_ix8)
        q2_peer = vf.gather(q2_cs, q2_ix8)
        q1_peer = vf.gather(q1_cs, q1_ix8)
        q3_peer = vf.gather(q3_cs, q3_ix8)
        q0_cs = vf.add(q0_cs, q0_peer, q0_active)
        q2_cs = vf.add(q2_cs, q2_peer, q2_active)
        q1_cs = vf.add(q1_cs, q1_peer, q1_active)
        q3_cs = vf.add(q3_cs, q3_peer, q3_active)
        q0_cs = vf.adds(q0_cs, eps, q0_active)
        q2_cs = vf.adds(q2_cs, eps, q2_active)
        q1_cs = vf.adds(q1_cs, eps, q1_active)
        q3_cs = vf.adds(q3_cs, eps, q3_active)
        q0_v = vf.div(q0_v, q0_cs, q0_active)
        q2_v = vf.div(q2_v, q2_cs, q2_active)
        q1_v = vf.div(q1_v, q1_cs, q1_active)
        q3_v = vf.div(q3_v, q3_cs, q3_active)
    q0_output_row = vf.shift_right(q0_ids, 3, q0_pu)
    q0_output_index = vf.shift_left(q0_output_row, 2, q0_pu)
    q0_output_index = vf.add(q0_output_index, q0_cols, q0_pu)
    q0_comb_first = vf.gather(q0_v, q0_output_index)
    q0_output_index_high = vf.adds(q0_output_index, 32, q0_pu)
    q0_comb_second = vf.gather(q0_v, q0_output_index_high)
    q0_physical_token = vf.shift_right(q0_ids, 5, q0_pu)
    q0_token_count = vf.full(count0, q0_pu, dtype=pl.DT_UINT32)
    q0_first_tokens = vf.lt(q0_physical_token, q0_token_count, q0_pu)
    q0_cols8 = vf.and_(q0_ids, q0_mask7, q0_pu)
    q0_first_store = vf.lt(q0_cols8, q0_c4, q0_first_tokens)
    q0_physical_token_high = vf.adds(q0_physical_token, 2, q0_pu)
    q0_second_tokens = vf.lt(q0_physical_token_high, q0_token_count, q0_pu)
    q0_second_store = vf.lt(q0_cols8, q0_c4, q0_second_tokens)
    vf.store_align(comb0, q0_comb_first, q0_first_store, [0, 0])
    vf.store_align(comb0, q0_comb_second, q0_second_store, [8, 0])
    q1_output_row = vf.shift_right(q0_ids, 3, q0_pu)
    q1_output_index = vf.shift_left(q1_output_row, 2, q0_pu)
    q1_output_index = vf.add(q1_output_index, q1_cols, q0_pu)
    q1_comb_first = vf.gather(q1_v, q1_output_index)
    q1_output_index_high = vf.adds(q1_output_index, 32, q0_pu)
    q1_comb_second = vf.gather(q1_v, q1_output_index_high)
    q1_physical_token = vf.shift_right(q0_ids, 5, q0_pu)
    q1_token_count = vf.full(count1, q0_pu, dtype=pl.DT_UINT32)
    q1_first_tokens = vf.lt(q1_physical_token, q1_token_count, q0_pu)
    q1_cols8 = vf.and_(q0_ids, q0_mask7, q0_pu)
    q1_first_store = vf.lt(q1_cols8, q1_c4, q1_first_tokens)
    q1_physical_token_high = vf.adds(q1_physical_token, 2, q0_pu)
    q1_second_tokens = vf.lt(q1_physical_token_high, q1_token_count, q0_pu)
    q1_second_store = vf.lt(q1_cols8, q1_c4, q1_second_tokens)
    vf.store_align(comb1, q1_comb_first, q1_first_store, [0, 0])
    vf.store_align(comb1, q1_comb_second, q1_second_store, [8, 0])
    q2_output_row = vf.shift_right(q2_ids, 3, q2_pu)
    q2_output_index = vf.shift_left(q2_output_row, 2, q2_pu)
    q2_output_index = vf.add(q2_output_index, q2_cols, q2_pu)
    q2_comb_first = vf.gather(q2_v, q2_output_index)
    q2_output_index_high = vf.adds(q2_output_index, 32, q2_pu)
    q2_comb_second = vf.gather(q2_v, q2_output_index_high)
    q2_physical_token = vf.shift_right(q2_ids, 5, q2_pu)
    q2_token_count = vf.full(count2, q2_pu, dtype=pl.DT_UINT32)
    q2_first_tokens = vf.lt(q2_physical_token, q2_token_count, q2_pu)
    q2_cols8 = vf.and_(q2_ids, q2_mask7, q2_pu)
    q2_first_store = vf.lt(q2_cols8, q2_c4, q2_first_tokens)
    q2_physical_token_high = vf.adds(q2_physical_token, 2, q2_pu)
    q2_second_tokens = vf.lt(q2_physical_token_high, q2_token_count, q2_pu)
    q2_second_store = vf.lt(q2_cols8, q2_c4, q2_second_tokens)
    vf.store_align(comb2, q2_comb_first, q2_first_store, [0, 0])
    vf.store_align(comb2, q2_comb_second, q2_second_store, [8, 0])
    q3_output_row = vf.shift_right(q2_ids, 3, q2_pu)
    q3_output_index = vf.shift_left(q3_output_row, 2, q2_pu)
    q3_output_index = vf.add(q3_output_index, q3_cols, q2_pu)
    q3_comb_first = vf.gather(q3_v, q3_output_index)
    q3_output_index_high = vf.adds(q3_output_index, 32, q2_pu)
    q3_comb_second = vf.gather(q3_v, q3_output_index_high)
    q3_physical_token = vf.shift_right(q2_ids, 5, q2_pu)
    q3_token_count = vf.full(count3, q2_pu, dtype=pl.DT_UINT32)
    q3_first_tokens = vf.lt(q3_physical_token, q3_token_count, q2_pu)
    q3_cols8 = vf.and_(q2_ids, q2_mask7, q2_pu)
    q3_first_store = vf.lt(q3_cols8, q3_c4, q3_first_tokens)
    q3_physical_token_high = vf.adds(q3_physical_token, 2, q2_pu)
    q3_second_tokens = vf.lt(q3_physical_token_high, q3_token_count, q2_pu)
    q3_second_store = vf.lt(q3_cols8, q3_c4, q3_second_tokens)
    vf.store_align(comb3, q3_comb_first, q3_first_store, [0, 0])
    vf.store_align(comb3, q3_comb_second, q3_second_store, [8, 0])


@pl.vector_function
def _packed_rms_full(u, gamma, invh, eps):
    p = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=F32)
    ph = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=B16)
    pu = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    ss = vf.full(0.0, p, dtype=F32)
    for window in pl.range(0, Width, 512):
        ub = vf.load_align(u, window + 0, dist=pl.LoadDist.UNPK_B16)
        uv = vf.astype(ub, p, dtype=F32)
        ss = vf.mul_add_dst(uv, uv, p)
        ub = vf.load_align(u, window + 64, dist=pl.LoadDist.UNPK_B16)
        uv = vf.astype(ub, p, dtype=F32)
        ss = vf.mul_add_dst(uv, uv, p)
        ub = vf.load_align(u, window + 128, dist=pl.LoadDist.UNPK_B16)
        uv = vf.astype(ub, p, dtype=F32)
        ss = vf.mul_add_dst(uv, uv, p)
        ub = vf.load_align(u, window + 192, dist=pl.LoadDist.UNPK_B16)
        uv = vf.astype(ub, p, dtype=F32)
        ss = vf.mul_add_dst(uv, uv, p)
        ub = vf.load_align(u, window + 256, dist=pl.LoadDist.UNPK_B16)
        uv = vf.astype(ub, p, dtype=F32)
        ss = vf.mul_add_dst(uv, uv, p)
        ub = vf.load_align(u, window + 320, dist=pl.LoadDist.UNPK_B16)
        uv = vf.astype(ub, p, dtype=F32)
        ss = vf.mul_add_dst(uv, uv, p)
        ub = vf.load_align(u, window + 384, dist=pl.LoadDist.UNPK_B16)
        uv = vf.astype(ub, p, dtype=F32)
        ss = vf.mul_add_dst(uv, uv, p)
        ub = vf.load_align(u, window + 448, dist=pl.LoadDist.UNPK_B16)
        uv = vf.astype(ub, p, dtype=F32)
        ss = vf.mul_add_dst(uv, uv, p)
    total = vf.reduce_sum(ss, p)
    total = vf.full(total, p)
    mean = vf.muls(total, invh, p)
    mean = vf.adds(mean, eps, p)
    den = vf.sqrt(mean, p)
    one = vf.full(1.0, p, dtype=F32)
    inv = vf.div(one, den, p)
    for col in pl.range(0, Width, 64):
        ub = vf.load_align(u, col, dist=pl.LoadDist.UNPK_B16)
        gb = vf.load_align(gamma, col, dist=pl.LoadDist.UNPK_B16)
        uv = vf.astype(ub, p, dtype=F32)
        gv = vf.astype(gb, p, dtype=F32)
        y = vf.mul(uv, inv, p)
        y = vf.mul(y, gv, p)
        yb = vf.astype(y, ph, dtype=B16, round_mode=pl.VFRoundMode.CAST_RINT)
        packed = vf.bit_cast(yb, dtype=pl.DT_UINT32)
        vf.store_align(u, packed, pu, col, dist=pl.StoreDist.PACK)


@pl.vector_function
def _packed_rms_quant_direct(u, gamma, q, s, invh, eps):
    p = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=F32)
    pu = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    ph = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=B16)
    pfirst = vf.update_mask(32, dtype=pl.DT_UINT32)
    ids = vf.arange(0, dtype=pl.DT_UINT32)
    i32 = vf.full(32, pu, dtype=pl.DT_UINT32)
    psecond = vf.ge(ids, i32, pu)
    em = vf.full(32640, pu, dtype=pl.DT_UINT32)
    c262 = vf.full(262, pu, dtype=pl.DT_UINT32)
    eight = vf.full(8, pu, dtype=pl.DT_UINT32)
    p32 = vf.update_mask(32, dtype=F32)
    reduce_ids = vf.arange(0, dtype=pl.DT_UINT32)
    mask31 = vf.full(31, pu, dtype=pl.DT_UINT32)
    low32 = vf.and_(reduce_ids, mask31, pu)
    high32 = vf.adds(low32, 32, pu)  # noqa: F841
    ss = vf.full(0.0, p, dtype=F32)
    for window in pl.range(0, Width, 512):
        local = vf.full(0.0, p, dtype=F32)
        value_b = vf.load_align(u, window + 0, dist=pl.LoadDist.UNPK_B16)
        value_f = vf.astype(value_b, p32, dtype=F32)
        local = vf.mul_add_dst(value_f, value_f, p32)
        value_b = vf.load_align(u, window + 32, dist=pl.LoadDist.UNPK_B16)
        value_f = vf.astype(value_b, p32, dtype=F32)
        local = vf.mul_add_dst(value_f, value_f, p32)
        value_b = vf.load_align(u, window + 64, dist=pl.LoadDist.UNPK_B16)
        value_f = vf.astype(value_b, p32, dtype=F32)
        local = vf.mul_add_dst(value_f, value_f, p32)
        value_b = vf.load_align(u, window + 96, dist=pl.LoadDist.UNPK_B16)
        value_f = vf.astype(value_b, p32, dtype=F32)
        local = vf.mul_add_dst(value_f, value_f, p32)
        value_b = vf.load_align(u, window + 128, dist=pl.LoadDist.UNPK_B16)
        value_f = vf.astype(value_b, p32, dtype=F32)
        local = vf.mul_add_dst(value_f, value_f, p32)
        value_b = vf.load_align(u, window + 160, dist=pl.LoadDist.UNPK_B16)
        value_f = vf.astype(value_b, p32, dtype=F32)
        local = vf.mul_add_dst(value_f, value_f, p32)
        value_b = vf.load_align(u, window + 192, dist=pl.LoadDist.UNPK_B16)
        value_f = vf.astype(value_b, p32, dtype=F32)
        local = vf.mul_add_dst(value_f, value_f, p32)
        value_b = vf.load_align(u, window + 224, dist=pl.LoadDist.UNPK_B16)
        value_f = vf.astype(value_b, p32, dtype=F32)
        local = vf.mul_add_dst(value_f, value_f, p32)
        value_b = vf.load_align(u, window + 256, dist=pl.LoadDist.UNPK_B16)
        value_f = vf.astype(value_b, p32, dtype=F32)
        local = vf.mul_add_dst(value_f, value_f, p32)
        value_b = vf.load_align(u, window + 288, dist=pl.LoadDist.UNPK_B16)
        value_f = vf.astype(value_b, p32, dtype=F32)
        local = vf.mul_add_dst(value_f, value_f, p32)
        value_b = vf.load_align(u, window + 320, dist=pl.LoadDist.UNPK_B16)
        value_f = vf.astype(value_b, p32, dtype=F32)
        local = vf.mul_add_dst(value_f, value_f, p32)
        value_b = vf.load_align(u, window + 352, dist=pl.LoadDist.UNPK_B16)
        value_f = vf.astype(value_b, p32, dtype=F32)
        local = vf.mul_add_dst(value_f, value_f, p32)
        value_b = vf.load_align(u, window + 384, dist=pl.LoadDist.UNPK_B16)
        value_f = vf.astype(value_b, p32, dtype=F32)
        local = vf.mul_add_dst(value_f, value_f, p32)
        value_b = vf.load_align(u, window + 416, dist=pl.LoadDist.UNPK_B16)
        value_f = vf.astype(value_b, p32, dtype=F32)
        local = vf.mul_add_dst(value_f, value_f, p32)
        value_b = vf.load_align(u, window + 448, dist=pl.LoadDist.UNPK_B16)
        value_f = vf.astype(value_b, p32, dtype=F32)
        local = vf.mul_add_dst(value_f, value_f, p32)
        value_b = vf.load_align(u, window + 480, dist=pl.LoadDist.UNPK_B16)
        value_f = vf.astype(value_b, p32, dtype=F32)
        local = vf.mul_add_dst(value_f, value_f, p32)
        ss = vf.add(ss, local, p32)
    mask7 = vf.full(7, pu, dtype=pl.DT_UINT32)
    lane8 = vf.and_(reduce_ids, mask7, pu)
    eight_sums = vf.gather(ss, lane8)
    for group in pl.range(1, 4):
        offset = vf.adds(lane8, group * 8, pu)
        part = vf.gather(ss, offset)
        eight_sums = vf.add(eight_sums, part, p)
    mean = vf.full(0.0, p, dtype=F32)
    for lane in pl.range(8):
        lane_id = vf.full(lane, pu, dtype=pl.DT_UINT32)
        part = vf.gather(eight_sums, lane_id)
        mean = vf.add(mean, part, p)
    mean = vf.muls(mean, invh, p)
    mean = vf.adds(mean, eps, p)
    den = vf.sqrt(mean, p)
    one = vf.full(1.0, p, dtype=F32)
    reciprocal = vf.div(one, den, p, precision=True)
    negative_den = vf.muls(den, -1.0, p)
    residual = vf.move(mean, p)
    residual = vf.mul_add_dst(den, negative_den, p)
    half_reciprocal = vf.muls(reciprocal, 0.5, p)
    den = vf.mul_add_dst(residual, half_reciprocal, p)
    inv = vf.div(one, den, p, precision=True)
    align = vf.unalign_reg_for_store()
    for col in pl.range(0, Width, 64):
        ub = vf.load_align(u, col, dist=pl.LoadDist.UNPK_B16)
        gb = vf.load_align(gamma, col, dist=pl.LoadDist.UNPK_B16)
        uv = vf.astype(ub, p, dtype=F32)
        gv = vf.astype(gb, p, dtype=F32)
        y = vf.mul(uv, inv, p)
        y = vf.mul(y, gv, p)
        yb = vf.astype(y, ph, dtype=B16, round_mode=pl.VFRoundMode.CAST_RINT)
        packed = vf.bit_cast(yb, dtype=pl.DT_UINT32)
        bits = vf.and_(packed, em, pu)
        a0 = vf.reduce_max(bits, pfirst)
        a1 = vf.reduce_max(bits, psecond)
        e0 = vf.shift_right(a0, 7, pu)
        e1 = vf.shift_right(a1, 7, pu)
        e0 = vf.maxs(e0, 8, pu)
        e1 = vf.maxs(e1, 8, pu)
        e0 = vf.full(e0, pu)
        e1 = vf.full(e1, pu)
        sb0 = vf.sub(e0, eight, pu)
        sb1 = vf.sub(e1, eight, pu)
        b0 = vf.bit_cast(sb0, dtype=pl.DT_UINT8)
        b1 = vf.bit_cast(sb1, dtype=pl.DT_UINT8)
        vf.store_unalign(s, b0, align, 1, post_update=True)
        vf.store_unalign(s, b1, align, 1, post_update=True)
        e = vf.select(e0, e1, pfirst)
        re = vf.sub(c262, e, pu)
        rb = vf.shift_left(re, 23, pu)
        reciprocal = vf.bit_cast(rb, dtype=F32)
        rounded = vf.astype(yb, p, dtype=F32)
        scaled = vf.mul(rounded, reciprocal, p)
        clipped = vf.maxs(scaled, -448.0, p)
        clipped = vf.mins(clipped, 448.0, p)
        payload = vf.astype(
            clipped, p, dtype=pl.DT_FP8E4M3FN, saturate=pl.SaturateMode.ON
        )
        vf.store_align(q, payload, p, col, dist=pl.StoreDist.PACK4_B32)
    vf.store_unalign_post(s, align, 0, post_update=True)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
