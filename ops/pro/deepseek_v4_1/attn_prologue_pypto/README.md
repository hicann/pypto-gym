# AttnProloguePypto（PyPTO Pro，KV compress 融合）

所有支持的 `T∈[1,262144]` 共用 FP32 A1 优化实现。公开 JIT 与 ACLNN 入口均使用
`op_kernel/attn_prologue_pypto.py`。文件里只有一个 `@pl.jit` kernel，按 tiling key 的
`W4Fused` 和 `WqbW4` 位在单 tile 的分段流水 W4、其余形状的 W4、W8 三份实现间路由。
W8 A1 在 T>128 时每波处理一个最多 256 行的块，单波覆盖到 T=256；T>128 的 QB 使用 M256 分块，T>256 时为 M256/N128；W4 完整恢复原版 M128/N128/K256 流水线，尾块只写有效行。
实现和验证结果见 [UNIFIED_FP32.md](UNIFIED_FP32.md)；原 T96 名称保留为同一入口的兼容别名。

本实现在 A2 KV 支路内直接完成 `kv_compress_epilog_v2` 的 FP8 E4M3 group-32
量化，写出 544B cache 记录，不再需要单独的 kcev2 kernel，也不再经过
E4M3(scale=1) → BF16 的二次量化。

- 目标芯片：Ascend 950（`ascend950`）
- 算子入口：`AttnProloguePypto`（ACLNN：`aclnnAttnProloguePypto` /
  `aclnnAttnProloguePyptoGetWorkspaceSize`）
- Torch 接口：`torch.ops.pypto_gym.attn_prologue_pypto`（前端
  `pypto_gym.attn_prologue_pypto`）

## 功能说明

本实现完成 QA/KV 投影、QR RMSNorm+动态量化、QB 投影和尾部 RoPE；KV 支路
在 kernel 内直接执行 `kv_compress_epilog_v2` 的 FP8 E4M3 group-32 量化，
写出 544B cache 记录。
这消除了“E4M3(scale=1) → BF16 → E4M3(group scale)”的双重量化。

记 `Deq` 为按 E8M0 scale 的逻辑反量化，`Quant32` 为每 32 元素一组的动态量化：

```text
X = Deq(x, descale_x)
qa = X @ Deq(wqa, descale_wqa)^T          # [T,R]
kv = X @ Deq(wkv, descale_wkv)^T          # [T,D]

qr, descale_qr = Quant32(RMSNorm(qa, norm_weight_qr))
q_proj = Deq(qr, descale_qr) @ Deq(wqb, descale_wqb)^T
q = BF16(TailRoPE(reshape(q_proj, [T,N,D])))

kv_bf16 = BF16(TailRoPE(RMSNorm(kv, norm_weight_kv)))   # [T,D]
```

KV compress（每 32 个元素一组）：

```text
amax = max(abs(kv_bf16[group]))
s0   = max(amax, 1e-4) / 448
s    = 2^ceil(log2(s0))                  # s0 恰为 2 的幂时保持不变
payload = E4M3FN(clamp(kv_bf16 / s, -448, 448))
scale   = BF16(s)

record = payload[512B] || scale[16 × BF16 = 32B]   # 544B
kv_cache[cache_index[t]] = record
```

## 函数原型

```python
q, qr, descale_qr = attn_prologue_pypto(
    x,                              # E4M3 [T,5120]
    wqa, wqb, wkv,                  # WQA/WKV: E4M3 NZ；WQB 按模式选择
    descale_x, descale_wqa, descale_wqb, descale_wkv,
    norm_weight_qr, norm_weight_kv,
    rope_sin, rope_cos,
    cache_index,                    # INT64 [T]
    kv_cache,                       # UINT8 [P,BS,1,C>=544]，原地更新
    qr_norm=None,                   # 可选：BF16 [T,1280] 归一化 QR 输出 buffer
    norm_eps=1e-6,
    wqa_dtype="w8a8",               # 当前 WQA 只支持 W8
    wqb_dtype="w8a8",               # "w4a8"：WQB 使用 packed MXFP4
)
```

`wqb` 支持两种权重格式，由显式参数 `wqb_dtype` 选择 tiling key 的
`WqbW4` 位：`"w8a8"` 表示 MXFP8（默认），`"w4a8"` 表示 MXFP4。
`wqa_dtype` 当前只支持 `"w8a8"`。W4 调用必须传 `wqb_dtype="w4a8"`；dtype 和 shape
只校验该格式的存储约定，不用于推断量化格式。

- **W8A8（默认）**：E4M3FN `[32768,1280]` **FRACTAL_NZ**，B 段 Cube 直接 `pl.load` 进 L1。
- **A8W4**：打包 UINT8 权重按 **K32 块主序**排成 grid `[R/32, N*D*16] =
  [40, 524288]`（每字节 2 个 code，低 nibble 为偶数 K；与 W4A8 epilogue 同
  打包序）。一条 grid 行 = 一个 K32 块的全部输出行（每行 16B），所以一条
  128-N 带的一个 (N16,K32) panel 是 **256B 连续**、一个 K64 chunk 是
  2×2KB 连续；host **无需 `npu_format_cast`、无需任何重排**（量化器直接按
  grid 序写出即可：`[N*D,R/2].view(N*D,40,16).permute(1,0,2)`）。
  `descale_wqb` 不变。

`qr_norm` 是可选输出：不传时 host tiling 选择 `QrNorm=0` 变体，kernel 在编译期
去掉对应分支和 GM 写回；传入时选择 `QrNorm=1` 变体。`rope_sin` / `rope_cos`
为 `[T,64]` FP32 逐元素表，GPTJ_INTERLEAVED 布局（与 V4.1 网络及 atten_epilogue
的 inverse RoPE 一致）；网络标准表每对频率重复两次（`cos[2i]=cos[2i+1]`，sin
同理），同一 token 的表在全部 Q head 与 KV 上共享。

## 输入输出契约

`T` 为 token 数，范围 `[1, 262144]`。所有张量必须在同一个 NPU 设备上。

| 名称 | dtype | shape | 格式 | 说明 |
|---|---|---|---|---|
| `x` | E4M3FN | `[T, 5120]` | ND | 已由调用方完成 MXFP8 量化的激活 |
| `wqa` | E4M3FN | `[1280, 5120]` | FRACTAL_NZ | QA 权重 |
| `wqb` | E4M3FN / UINT8 | `[32768,1280]` / `[40,524288]` | FRACTAL_NZ / ND | QB 权重：W8A8 为 E4M3 NZ；W4A8 为 MXFP4 K32-major 打包 grid |
| `wkv` | E4M3FN | `[512, 5120]` | FRACTAL_NZ | KV 权重 |
| `descale_x` | E8M0 | `[T, 80, 2]` | ND | 激活的 group-32 scale |
| `descale_wqa` | E8M0 | `[1280, 80, 2]` | ND | QA 权重 scale |
| `descale_wqb` | E8M0 | `[32768, 20, 2]` | ND | QB 权重 scale |
| `descale_wkv` | E8M0 | `[512, 80, 2]` | ND | KV 权重 scale |
| `norm_weight_qr` | FP32 | `[1280]` | ND | QR RMSNorm gamma |
| `norm_weight_kv` | FP32 | `[512]` | ND | KV RMSNorm gamma |
| `rope_sin` | FP32 | `[T, 64]` | ND | GPTJ_INTERLEAVED sin 表 |
| `rope_cos` | FP32 | `[T, 64]` | ND | GPTJ_INTERLEAVED cos 表 |
| `cache_index` | INT64 | `[T]` | ND | 每个 token 的 cache slot；`< 0` 跳过写 |
| `kv_cache` | UINT8 | `[B, S, 1, C>=544]` | ND | 原地更新；自动读取 view stride，支持页/行 padding |
| `norm_eps` | float | 标量 | — | RMSNorm epsilon，默认 `1e-6` |
| `wqa_dtype` | str | 标量 | — | 默认 `"w8a8"`；当前 `"w4a8"` 不支持 |
| `wqb_dtype` | str | 标量 | — | 默认 `"w8a8"`；`"w4a8"` 显式选择 MXFP4 |
| `qr_norm`（可选） | BF16 | `[T,1280]` | ND | 传入时额外写归一化 QR 给 Indexer；不传则跳过 |
| `block_stride`（内部） | int | 标量 | — | ACLNN 内部 attr；Torch binding 自动取 `kv_cache.stride(0)` |
| `row_stride`（内部） | int | 标量 | — | ACLNN 内部 attr；Torch binding 自动取 `kv_cache.stride(1)` |

输出：

| 名称 | dtype | shape | 说明 |
|---|---|---|---|
| `q` | BF16 | `[T, 64, 512]` | 经 TailRoPE 的 Q |
| `qr` | E4M3FN | `[T, 1280]` | 量化后的低秩 Q |
| `descale_qr` | E8M0 | `[T, 20, 2]` | QR 的 group-32 scale |
| `qr_norm`（可选） | BF16 | `[T, 1280]` | 传入时写出的归一化 QR |

### WQB A8W4 权重通路

#### 权重转换（量化器侧，模型加载期一次性）

```text
1. 真值    ：网络权重反量化（E4M3 × 组 E8M0 scale）或直接取 BF16
2. 共享指数：每 32-K 组取组内最大幅值的指数 − 1 作为 E8M0 字节
             （组最大值落在 [2,4)，E2M1 码永不饱和——其最大码值为 6）
3. 缩放    ：x ÷ 2^(E8M0−127)，纯 2 的幂除法零误差
4. 圆整    ：到 E2M1 网格 {0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}
             （最近邻 + 平局取偶码；负数码 +8）
5. 打包    ：两码一字节，低 nibble = 偶 K
6. 排布    ：[N*D, R/2].view(N*D, R/32, 16).permute(1,0,2) → grid [R/32, N*D*16]
```

- 第 6 步可由量化器直接按 grid 序写出（加载期**零操作、零 format_cast**）；语义上
  grid 就是"FP4 元素粒度的 FRACTAL_NZ"（见下：解码 = panel 内位宽加倍，布局同构）
- `descale_wqb` **不变**：与 W8A8 共用同一份 E8M0 `[N*D, R/64, 2]`
- 参考实现：`tests/assets/attn_prologue_pypto_w4a8.py`（`quantize_mx_fp4` /
  `pack_fp4_codes` / `pack_wqb_grid`）；量化精度见下文"与 W8A8 的精度对比"
  （该实现取 max 指数，生产侧可换逐组 MSE 最优 scale 再压误差）

设备侧 `matmul_mx` 只接受 `(FP8,FP8)` / `(FP4,FP4)` 同宽组合，不能直接算 A8×W4，
因此 WQB 的 4-bit 权重和 W4A8 epilogue 一样由 **Vector 在片内展开成 E4M3FN** 再交
Cube：

| 环节 | 承担者 | 说明 |
| --- | --- | --- |
| 权重读取 | AIV / MTE2 | grid 载体：每 AIV 每个 K0 slice 用**一个 `[4,2048]` 8KB 描述符**盖住本核 4 条连续 K32 行（512KB 行距），每 band 共 5 次 MTE2 事务 |
| nibble 展开 | AIV / VF | 一次 256B 寄存器载入 = 恰好一个 (N16,K32) panel；低/高 nibble 生成 E4M3 位模式 `S 00E1E0 M00`，交织 store 的 512B **恰好就是一个解码后的 NZ fractal**（16 行 × 32 K），直接落到 NZ 槽序 |
| 交 L1 | AIV / MTE3 | `pl.insert` 按 K 列偏移 0/64/128/192 写进 3 槽解码 ring（每槽 `[128,256]` E4M3 NZ）；**全程没有 ND→NZ、没有 `pl.move`** |
| 消费 | AIC / MTE1 | 每个 beat 等 READY、`pl.move` 到 L0B，与 W8A8 用同一 `matmul_mx` |

- ring 位置：pair 路径用 `0x28000/0x30000/0x38000`（原 wb5 前三槽），其余路径用
  `0x16000/0x1E000/0x26000`（A1 权重槽死区）。
- 跨核事件：每槽一对 READY/FREE（id 4–9）；两个 AIV 各解半个 slice（sub0: c=0,1
  即 K32 行 0–3，sub1: c=2,3 即行 4–7，各 8KB 单描述符载入），READY 用
  `INTRA_BLOCK`，两 subcore 都写完才放行。
- 生产者每个 beat 提前一个 beat 解码：split-T 跨 tile 用 `nxt = beat+1`（`nxt%256`
  取 hb）连续预取，distributed 镜像 `wu += num_cores`，2-tile pair 镜像 `hb` 序列。
- 数值补偿：展开后的 E4M3 字节 = 真值 × 2⁻⁶，B-epi 在 BF16 舍入前把 FP32 累加器
  乘 `64`（精确 2 的幂），因此结果与"标准 W4A8 数学"逐位一致。
- 一次搬运 = 每 AIV 一个 8KB 描述符（其半 slice 的 4 条 K32 行）；每 chunk 仍以
  `[0, c*64]` 常量偏移 insert，4 chunk 拼满一个 K0 ring 槽。**MTE2 按事务数计费**：
  4KB/chunk 载入时 15.3GB/s/核，8KB/slice 后 21.2GB/s/核——事务数是第一性能变量。
- UB scratch 每 AIV **40KB**：`WQB_W4_PK_DEPTH=4` 个 8KB pk 槽（半 slice 输入，
  单 8KB MTE2 描述符）+ **1** 个 8KB cv 槽——chunk1 的解码结果**原地写回**它刚
  读完的 pk 槽（VF 交织 store 本身就是 NZ，无需任何布局转换；insert 经同地址的
  NZ 别名组读取）。槽位分布在 A2 死区、R2 空档、UB 尾部与 `0x3D800–0x3F800`
  可寻址区（实测 UB 可寻址到 `0x40000` = 256KB）。
- 适用范围：全部 B 分布（1 tile / 2 tile pair / 3–31 tiles distributed / split-T）。
  大 T 时权重按 tile 重读，向量解码与 Cube 的 L1→L0 流水重叠。

#### 与 W8A8 的精度对比（同输入、仅 wqb 精度不同，T=96）

| 项 | 结果 |
|---|---|
| `qr` / `descale_qr` / `kv_cache` / `qr_norm` | **逐字节一致**（wqb 只喂 QB 段） |
| `q`：L2 相对误差 / SNR / 余弦 | **15.1% / 16.4 dB / 0.9884** |
| `q` 绝对差（\|q8\| mean 7.33） | max 8.49 / mean 1.11 |
| 权重级 FP4 量化误差 | L2 15.1%、SNR 16.4 dB、18.4% 权重归零（E2M1 步长固有） |
| 误差归因 | 实测 q4−q8 与 **FP64 纯量化差（ref4−ref8）max/mean 逐位吻合**；两条 kernel 对各自数学的误差 ≤0.125/0.031 abs——**误差 100% 来自 E2M1 量化，kernel 侧 <0.4%** |

注意逐元素相对误差会被近零元素主导（E2M1 最小非零 0.5×scale），请用 L2/余弦口径；
生产量化器若做逐组 MSE 最优 scale 搜索，该 15% 还能再压。

测试资产 `tests/assets/attn_prologue_pypto_w4a8.py` 提供 MXFP4 量化、打包网格与
参考反量化；`pytest -k wqb_w4a8` 覆盖 decode、多 tile 和 split-T 的 W4 路径，断言
`qr/descale_qr/kv_cache` 与 W8A8 逐字节一致，q 对 QB 段的 CPU 参考落在既有容差内。

#### 性能

当前实现的冷 L2 性能数据、测量口径以及与 cannbot-dsl 实现和旧实现的对比见 [UNIFIED_FP32.md](UNIFIED_FP32.md) 和 [W4_DSL_PORT.md](W4_DSL_PORT.md)；采集脚本为 `bench_perf.py`。

## 调用方式

### WQB W4A8

`wqa_dtype="w8a8", wqb_dtype="w4a8"` 同时适用于 JIT、Python 前端和 `torch.ops`。WQA/WKV、激活、
QR 动态量化和 KV cache 保持原协议；`descale_wqb` 仍是 `[32768,20,2]` E8M0，
group size 为 32。packed grid 的第 k 行对应第 k 个 K32 块，每个输出列占
16 字节，低 nibble 表示偶数 K、高 nibble 表示奇数 K，采用 OCP E2M1 编码。
如果加载期已有逻辑 `[32768,1280]` E2M1 codes，可按以下步骤准备：

```python
# codes: UINT8 [32768,1280]，每个元素为 0..15 的 E2M1 code
blocks = codes.reshape(32768, 40, 32)
packed = (blocks[..., 0::2] & 15) | ((blocks[..., 1::2] & 15) << 4)
wqb = packed.permute(1, 0, 2).contiguous().reshape(40, 524288)
# 移到 NPU 后作为 wqb 传入，并设置 wqb_dtype="w4a8"；不要做 npu_format_cast。
```

测试资产 `tests/assets/attn_prologue_pypto_w4a8.py` 提供 BF16→MXFP4 量化、
`pack_wqb_grid` 和独立解码参考。量化和打包应在权重加载时完成。
W4 的 A1/QR/KV/QB 全部使用原版流水线。A1 在 `ceil(T/128)*14*2 <= grid`
时启用两路 split-K，工作区为两带 M128，AIV 合并部分和后归一化；其余形状工作区为 T 行。
QB 保留原版 M128/N128/K256：
每份工作执行五次 K256 MMA；T129..256 的两个 M128 行块共享权重加载，这一段的 L0 窗口
按 K128 半步装载（A、B、scale 各四个槽），下一半步的搬运与本半步的矩阵乘重叠；
AIV 提前生产下一份工作，
再消费当前 Q。两个 AIV 各解包一半 K256，三槽 L1 ring 供 Cube 消费，
FP32 输出恢复 ×64 后执行 RoPE/BF16。

`WqbW4` 是 tiling key 的 bit 4，其余字段的含义见下文「结构与 Host 接入」。与 Bytenn 统一的
ACLNN 属性为 `wqa_dtype`（index 5）、`wqb_dtype`（index 6），均为 int64，W8=8、W4=4；
原生 GetWorkspaceSize 的外部 C/C++ 封装必须匹配这两个参数，并与新 wheel 一起更新。
Python 和 Torch schema 只接受字符串模式，拒绝 bool、整数和浮点；WQA 选择 `"w4a8"` 会明确报错。
公开接口使用普通逻辑 E8M0 scale，PackedA1 固定为 0。

### 直接 `torch.ops`（推荐）

```python
import torch
import torch_npu
import pypto_gym

pypto_gym.load()   # 加载 libpypto_gym_attn_prologue_pypto.so，注册 torch.ops.pypto_gym

q, qr, descale_qr, kv_cache = torch.ops.pypto_gym.attn_prologue_pypto(
    x, wqa, wqb, wkv,
    descale_x, descale_wqa, descale_wqb, descale_wkv,
    norm_weight_qr, norm_weight_kv,
    rope_sin, rope_cos, cache_index, kv_cache,
    norm_eps=1e-6,
)
```

直接 `torch.ops` 返回 4 个张量：`q`、`qr`、`descale_qr`、以及被原地更新的
`kv_cache`；`descale_qr` 的 dtype 为 E8M0。调用是异步的：在当前 NPU stream
入队，读取结果或计时前请 `torch.npu.synchronize()`。直接用 `torch.ops` 前必须
先 `pypto_gym.load()`（或访问一次 `pypto_gym.attn_prologue_pypto`）。

### 前端便捷接口

```python
q, qr, descale_qr = pypto_gym.attn_prologue_pypto(
    x, wqa, wqb, wkv,
    descale_x, descale_wqa, descale_wqb, descale_wkv,
    norm_weight_qr, norm_weight_kv,
    rope_sin, rope_cos, cache_index, kv_cache,
    norm_eps=1e-6,
)
```

前端返回 3 个张量，`descale_qr` 为 int8 字节视图；`kv_cache` 仍原地更新。

### JIT 方式（直接执行 `op_kernel`）

```python
import importlib.util
import sys
from pathlib import Path

import torch
import torch_npu

kernel_path = Path("ops/pro/deepseek_v4_1/attn_prologue_pypto/op_kernel/attn_prologue_pypto.py").resolve()
spec = importlib.util.spec_from_file_location("attn_prologue_pypto_kernel", kernel_path)
mod = importlib.util.module_from_spec(spec)
sys.modules["attn_prologue_pypto_kernel"] = mod
spec.loader.exec_module(mod)

torch.npu.set_device("npu:0")
q, qr, descale_qr = mod.attn_prologue_pypto(
    x, wqa, wqb, wkv,
    descale_x, descale_wqa, descale_wqb, descale_wkv,
    norm_weight_qr, norm_weight_kv,
    rope_sin, rope_cos, cache_index, kv_cache,
    qr_norm=None,
    norm_eps=1e-6,
)
torch.npu.synchronize()
```

JIT wrapper 与 `torch.ops`/ACLNN 最终执行同一份设备计算代码，返回 3 个张量
（`q`/`qr`/`descale_qr`），`kv_cache` 原地更新；`qr_norm` 可选。它直接使用
`op_kernel/attn_prologue_pypto.py`，需要 PyPTO/PyPTO-Pro 运行时和 kernel 源码；
首次调用会编译（计入 host 时间，不是设备 `Task Duration`），计时前应先完成
编译并预热。

### ACLNN 接口

ACLNN 接口通过 `op_api/include/aclnnop/aclnn_attn_prologue_pypto.h` 提供：
`aclnnAttnProloguePyptoGetWorkspaceSize` 后调用 `aclnnAttnProloguePypto`。参考
`tests/aclnn_bridge/aclnn_bridge_attn_prologue_pypto.cpp` 的 C++ 调用方式。

## ACLGraph / torch.compile 图模式

`kv_cache` 是原地更新参数（`Tensor(a!)`）。图模式下前端已做适配：

- 注册 `py_functionalize_impl` + `Functionalize` dispatcher kernel，编译期把
  in-place 调用改写成纯函数门面 `attn_prologue_pypto_functional`；
- 图中不会出现 `auto_functionalized_v2`，npugraph_ex / `static_kernel_compile` 可以入图；
- 三份权重都是 FRACTAL_NZ，图模式必须设置 `clone_input=False`。

### 拷贝阶梯（按接入方式选择）

| 接入方式 | 图结构 | cache 额外拷贝 | 适用 |
|---|---|---|---|
| `attn_prologue_pypto(...)`，`kv_cache` 作为图输入 | functional op + 1 次边界 `copy_` | 2（门面 clone + 回写） | 默认，保持原地语义 |
| `attn_prologue_pypto_functional(...)`，把返回的 `new_kv_cache` 传给下游 | 仅 functional op | 1（门面 clone） | 模型接受函数式传递 cache |
| cache 在 compiled region 内创建（非图输入）+ reinplace | inplace op | 0 | 整图静态 shape 推理；需后端修复 |

函数式入口示例：

```python
from pypto_gym._bindings.frontends.attn_prologue_pypto import (
    attn_prologue_pypto_functional)


def forward(x, ..., kv_cache):
    q, qr, descale_qr, new_kv_cache = attn_prologue_pypto_functional(
        x, ..., kv_cache, qr_norm=None, norm_eps=1e-6)
    # 后续所有消费方都使用 new_kv_cache；不要依赖 kv_cache 被原地更新
    return q, qr, descale_qr, new_kv_cache
```

### 0 拷贝（reinplace）的当前限制

前端已提供 `inplaceable_npu_ops` 注册（`mutated_arg=[13]`），但默认关闭，
需设置 `GYM_PROLOGUE_ACLGRAPH_REINPLACE=1`。原因：

- ACLGraph pass 的 Step 1b **禁止修改 program input**；`kv_cache` 作为图输入时不会命中；
- torch_npu 2.13 的 multi-inplace pass 会把 tuple 输出的 `getitem` 用户改写到被修改
  buffer，导致图损坏（`IndexError`）。需在修复该 pass 的 torch_npu 版本上启用。

图内创建的 cache 在 ACLGraph capture 时分配进 graph pool，replay 复用同一块内存；
Python 侧不再持有该 buffer。生产整图推理若采用该形态，需自行处理初始化/重置。

## 完整示例

```python
import torch
import torch_npu
import pypto_gym

dev = "npu:0"
torch.npu.set_device(dev)
pypto_gym.load()

T, H, R, D, N, DR = 96, 5120, 1280, 512, 64, 64
P, BS = 1, 128

def to_nz(w):
    return torch_npu.npu_format_cast(w.contiguous(), 29)

x = torch.randn(T, H, device=dev).to(torch.float8_e4m3fn)
wqa = to_nz(torch.randn(R, H, device=dev).to(torch.float8_e4m3fn))
wqb = to_nz(torch.randn(N * D, R, device=dev).to(torch.float8_e4m3fn))
wkv = to_nz(torch.randn(D, H, device=dev).to(torch.float8_e4m3fn))

unit_scale = torch.full((), 127, dtype=torch.uint8, device=dev).view(torch.float8_e8m0fnu)
descale_x = unit_scale.expand(T, H // 64, 2).contiguous()
descale_wqa = unit_scale.expand(R, H // 64, 2).contiguous()
descale_wqb = unit_scale.expand(N * D, R // 64, 2).contiguous()
descale_wkv = unit_scale.expand(D, H // 64, 2).contiguous()

norm_weight_qr = torch.ones(R, device=dev)
norm_weight_kv = torch.ones(D, device=dev)

# 真实部署应使用网络侧按 token 绝对位置生成的 GPTJ_INTERLEAVED 表
rope_sin = torch.randn(T, DR, device=dev)
rope_cos = torch.randn(T, DR, device=dev)

cache_index = torch.arange(T, dtype=torch.int64, device=dev)
kv_cache = torch.zeros(P, BS, 1, 544, dtype=torch.uint8, device=dev)

with torch.no_grad():
    q, qr, descale_qr, kv_cache = torch.ops.pypto_gym.attn_prologue_pypto(
        x, wqa, wqb, wkv,
        descale_x, descale_wqa, descale_wqb, descale_wkv,
        norm_weight_qr, norm_weight_kv,
        rope_sin, rope_cos, cache_index, kv_cache,
        norm_eps=1e-6,
    )
torch.npu.synchronize()
```

> 示例中的 `x/descale_x` 只是占位。生产环境必须传入网络 MXFP8 量化器产出的
> E4M3 激活和 E8M0 scale；KV cache 的 `cache_index` 应使用 paged KV cache 的
> 真实 slot id。

## 结构与 Host 接入

- 在 V1 基础上新增 `kv_compress_row_vf`，`kv_row_vf` 输出 BF16。
- W8 A1 使用 N64 完整 K 归约，T>128 时每波处理一个最多 256 行的块；W4 A1 在 T=129–256 时同样单波处理全部行，T=257–384 时同一引擎一次处理两个行块（0–255 行和其余行，权重面板只读一次），其余使用原版 M128/N128/K256 及 decode split-K。A2 保持 FP32 归一化结果，B-epi 接收 FP32 后做 RoPE 和最终 BF16 写出。
- `op_host` 完整（def / infershape / tiling / CMake），`kv_cache` 输入 / 原地写。
- tiling 字段：`t / cache_rows / block_size / block_stride / row_stride /
  ws_rows / norm_eps / emit_qr_norm`。
- tiling key 八个 1-bit 字段：
  - `Profile`（bit0）：W8 的阈值为 T≤96，W4 为 T≤256；阈值内用 `NotAllocKeep`，其余用默认 L2 策略。此外 W8 的 QB 权重在 T≤768、A1 权重在不超过三个波次时也用 `NotAllocKeep` 流式读取，更大形状保留默认策略。
  - `QrNorm`（bit1）：`0` 不请求 `qr_norm`，`1` 请求。
  - `PackedA1`（bit2）：JIT 预打包 A1 scale 时为 `1`；ACLNN 使用普通逻辑 scale，固定为 `0`。
  - `WideM`（bit3）：T>256 时为 `1`，仅 W8 用它选择 M256/N128。
  - `WqbW4`（bit4）：`1` 为打包 MXFP4 UINT8 `wqb`；host 按显式属性 `wqb_dtype`
    设置（默认 W8=8）。kernel 据此选择 W4 实现，W4 忽略 `WideM`。
  - `MidM`（bit5）：W8 且 96<T≤128 时为 `1`，选择 M128/N256 的 QB。
  - `BigM`（bit6）：W8 且 128<T≤256 时为 `1`，选择 QR 驻留的 M256/N256 QB。
  - `W4Fused`（bit7）：W4 且 T≤128（单个 128 行 tile）时为 `1`，走分段流水的 W4 路径。
- B 段工作分配：
  - W8 小形状按 M96/N256 遍历，大形状按 M256/N128 分配。
  - W4 使用原版 M128/N128 工作映射及双 M128 权重复用，Cube 与 AIV 共用任务映射。

## 测试

```bash
D=ops/pro/deepseek_v4_1/attn_prologue_pypto
python $D/tests/test_attn_prologue_pypto.py --t 1 --t 72 --t 192 --t 1024
pytest $D/tests -q
pytest $D/tests -q -k wqb_w4a8      # WQB A8W4：单 tile、多 tile 和 split-T 路径
```

当前 T=1/72/192/1024 与 binary/ACLNN、qr_norm 可选输出用例均通过。
KV 记录与独立 `kv_compress_epilog_v2` 的逐字节对比：T=1/72 完全一致；
T=1024 仅有 2 个 FP32 累加导致的 tie-break payload 字节（`kv_hard=0`）。

## 旧实现历史性能（64M BF16 flush）

以下为通用化前实现的历史数据。当前实现的 3×256 MiB FP32 Add 冷 L2 数据、
相对旧实现和 T96 专用基线的比较见 [UNIFIED_FP32.md](UNIFIED_FP32.md)。

采集口径：每次预热/正式调用前用 64M BF16 元素（128 MiB/缓冲）的
`torch.neg(src, out=dst)` 读写冲刷 L2（256 MiB/次），5 次预热 + 20 次正式调用取
中位数；指标为 `Task Duration(us)`，不含 host workspace、分配和 H2D/D2H。
设备为 Ascend950PR（28 Cube / 56 Vector），包为 hybrid + `QrNorm` tiling key 版本。

| T | 中位 µs | MFU | 模型 MBU（1.6 TB/s） |
|---:|---:|---:|---:|
| 5 | 43.43 | 1.56% | 81.68% |
| 72 | 49.54 | 19.63% | 77.91% |
| 96 | 51.78 | 25.04% | 76.70% |
| 144 | 84.86 | 22.92% | 48.25% |
| 192 | 87.86 | 29.52% | 49.64% |
| 240 | 92.95 | 34.87% | 49.79% |
| 576 | 152.18 | 51.12% | 42.67% |
| 1152 | 250.23 | 62.18% | 38.73% |

> T=128→129 有 host tiling 台阶（约 57.01→83.72 µs）；这是多 tile 路径的
> 结构性开销，不是 `QrNorm`/`Profile` key 选择导致的。完整 24 例数据见交付
> 测试报告；warm-L2 数字不作为本文口径。
