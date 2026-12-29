# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
require_pypto_pro(mega_mhc_pypto)
add_op_to_compiled_list()
target_sources(op_host_aclnn PRIVATE mega_mhc_pypto_def.cpp)
enable_pypto_kernel(mega_mhc_pypto)
add_modules_sources(OPTYPE mega_mhc_pypto ACLNNTYPE aclnn)
# Match the JIT tile lowering, including its reduction-order setting.
add_ops_compile_options(OP_NAME MegaMhcPypto OPTIONS
    --cce-auto-sync=off
    --enable-pto-tile-fusion
    --cce-disable-kernel-global-attr-check
    -mllvm -tile-fusion-skip-reduceop-fusion=true
    -mllvm -tile-fusion-skip-legality-check=false
    -Wno-deprecated-declarations)
if(NOT BUILD_OPS_RTY_KERNEL)
    add_tiling_modules()
endif()
