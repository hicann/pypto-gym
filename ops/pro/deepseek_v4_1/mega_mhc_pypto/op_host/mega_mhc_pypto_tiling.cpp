/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "mega_mhc_pypto_tiling.h"
#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <limits>

namespace optiling {
static bool ShapeIs(const gert::StorageShape* shape, std::initializer_list<int64_t> dims)
{
    if (shape == nullptr || shape->GetStorageShape().GetDimNum() != dims.size())
        return false;
    size_t i = 0;
    for (auto dim : dims)
        if (shape->GetStorageShape().GetDim(i++) != dim)
            return false;
    return true;
}
static size_t Align(size_t bytes) { return (bytes + 511) / 512 * 512; }
struct MegaMhcPyptoAttrs {
    const float* hc = nullptr;
    const float* pre = nullptr;
    const float* sink = nullptr;
    const float* norm = nullptr;
    const int64_t* repeat = nullptr;
    const int64_t* batch = nullptr;
    const int64_t* quant = nullptr;
};

static bool ReadAttrs(gert::TilingContext* ctx, MegaMhcPyptoAttrs& attr)
{
    const auto* attrs = ctx->GetAttrs();
    if (attrs == nullptr)
        return false;
    attr.hc = attrs->GetFloat(0);
    attr.pre = attrs->GetFloat(1);
    attr.sink = attrs->GetFloat(2);
    attr.norm = attrs->GetFloat(4);
    attr.repeat = attrs->GetInt(3);
    attr.batch = attrs->GetInt(5);
    attr.quant = attrs->GetInt(6);
    if (!attr.hc || !attr.pre || !attr.sink || !attr.norm || !attr.repeat || !attr.batch || !attr.quant)
        return false;
    for (float value : {*attr.hc, *attr.pre, *attr.sink, *attr.norm})
        if (!std::isfinite(value) || value < 0)
            return false;
    if (*attr.hc <= 0 || *attr.norm <= 0 || *attr.repeat < 1 || *attr.repeat > 65535 ||
        (*attr.batch != 0 && *attr.batch != 16) || (*attr.quant != 0 && *attr.quant != 1))
        return false;
    return true;
}

static ge::graphStatus CheckInputs(gert::TilingContext* ctx, int64_t t, int64_t h)
{
    const std::initializer_list<int64_t> shapes[] = {{t, h},      {t, 4, h}, {t, 4}, {t, 4, 1}, {t, 4, 4},
                                                     {24, 4 * h}, {3},       {24},   {h}};
    const ge::DataType types[] = {ge::DT_BF16,  ge::DT_BF16,  ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
                                  ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_BF16};
    for (size_t i = 0; i < 9; ++i) {
        const auto* desc = ctx->GetInputDesc(i);
        if (!ShapeIs(ctx->GetInputShape(i), shapes[i]) || desc == nullptr || desc->GetDataType() != types[i] ||
            desc->GetStorageFormat() != ge::FORMAT_ND)
            return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckOutputs(gert::TilingContext* ctx, int64_t t, int64_t h)
{
    const std::initializer_list<int64_t> shapes[] = {{t, 4, h}, {t, 4, 1}, {t, 4, 4},     {t, h},
                                                     {t, 4},    {t, h},    {t, h / 64, 2}};
    const ge::DataType types[] = {ge::DT_BF16,  ge::DT_FLOAT,         ge::DT_FLOAT,      ge::DT_BF16,
                                  ge::DT_FLOAT, ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E8M0};
    for (size_t i = 0; i < 7; ++i) {
        const auto* desc = ctx->GetOutputDesc(i);
        if (!ShapeIs(ctx->GetOutputShape(i), shapes[i]) || desc == nullptr || desc->GetDataType() != types[i])
            return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus BuildTiling(gert::TilingContext* ctx, int64_t t, int64_t h, const MegaMhcPyptoAttrs& attr)
{
    const bool packed = h <= 5120;
    const bool b8 = *attr.batch == 0 && h == 7168 && t >= 4096;
    const int64_t jobs = b8 ? 27 : (h == 7168 ? 7 : 8);
    const int64_t rows = std::min(t, 2 * (b8 ? 8 : 16) * (packed ? 6 : jobs));
    const int64_t shards = packed ? (h + 191) / 192 : h / 256;
    // The packed pipeline pads its actual data shards with synchronization-only groups.
    constexpr int64_t MAX_MIX_CORES = 28;
    const int64_t launchCores = packed ? MAX_MIX_CORES : shards;
    const int64_t idleCores = launchCores - shards;
    auto platform = platform_ascendc::PlatformAscendC(ctx->GetPlatformInfo());
    if (shards <= 0 || idleCores < 0 || launchCores > MAX_MIX_CORES || platform.GetCoreNumAic() < launchCores)
        return ge::GRAPH_FAILED;
    const size_t invOffset = Align(rows * shards * 32 * sizeof(float));
    const size_t flagsOffset = invOffset + Align(rows * 16 * sizeof(float));
    size_t* workspace = ctx->GetWorkspaceSizes(1);
    workspace[0] = std::max<size_t>(
        1024, flagsOffset + (packed ? Align(rows * h * sizeof(uint16_t)) : Align((shards + 1) * 16 * sizeof(int32_t))));
    MegaMhcPyptoTilingData data;
    data.set_tokens(t);
    data.set_rows(rows);
    data.set_inv_offset(invOffset);
    data.set_flags_offset(flagsOffset);
    data.set_repeat(*attr.repeat);
    data.set_hc_eps(*attr.hc);
    data.set_pre_eps(*attr.pre);
    // hc_post_scale is fixed at 2.0: the model-side HcPre kernel hardcodes
    // post = 2 * sigmoid(...) and has no such parameter.
    data.set_post_scale(2.0f);
    data.set_sink_eps(*attr.sink);
    data.set_norm_eps(*attr.norm);
    data.set_quant_mode(*attr.quant);
    data.set_active_cores(shards);
    data.set_launch_cores(launchCores);
    data.set_idle_cores(idleCores);
    // The build force-includes MegaMhcPyptoKey_tilingkey.h; use its candidate mapping.
    ctx->SetTilingKey(
        GET_TPL_TILING_KEY(static_cast<uint64_t>(h), static_cast<uint64_t>(jobs), static_cast<uint64_t>(*attr.quant)));
    ctx->SetBlockDim(static_cast<uint32_t>(launchCores));
    // 1 = batch mode: the kernel uses full-core SyncAll, so all blocks must be resident
    // at launch; without it the cross-core barriers deadlock once the launch grid
    // exceeds the sub-kernel's own block count (e.g. inside a SuperKernel).
    static const uint32_t SCHEDULE_MODE_BATCH = 1;
    ctx->SetScheduleMode(SCHEDULE_MODE_BATCH);
    data.SaveToBuffer(ctx->GetRawTilingData()->GetData(), ctx->GetRawTilingData()->GetCapacity());
    ctx->GetRawTilingData()->SetDataSize(data.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus Tiling(gert::TilingContext* ctx)
{
    const auto* x = ctx->GetInputShape(0);
    if (x == nullptr || x->GetStorageShape().GetDimNum() != 2)
        return ge::GRAPH_FAILED;
    const int64_t t = x->GetStorageShape().GetDim(0), h = x->GetStorageShape().GetDim(1);
    if (t < 0 || h < 1024 || h > 7168 || h % 1024 != 0 || t > std::numeric_limits<int64_t>::max() / (4 * h))
        return ge::GRAPH_FAILED;
    if (CheckInputs(ctx, t, h) != ge::GRAPH_SUCCESS || CheckOutputs(ctx, t, h) != ge::GRAPH_SUCCESS)
        return ge::GRAPH_FAILED;
    MegaMhcPyptoAttrs attr;
    if (!ReadAttrs(ctx, attr))
        return ge::GRAPH_FAILED;
    return BuildTiling(ctx, t, h, attr);
}
struct MegaMhcPyptoCompileInfo {
    int64_t core_num;
};

// Without an explicit TilingParse the framework falls back to its AutoTiling parser, which
// requires the template-tiling pattern in the compile info; the PyPTO static rebuild has none.
static ge::graphStatus TilingParse(gert::TilingParseContext* const ctx)
{
    (void)ctx;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(MegaMhcPypto).Tiling(Tiling).TilingParse<MegaMhcPyptoCompileInfo>(TilingParse);
} // namespace optiling
