# 通用 FP32 实现

`attn_prologue_pypto` 同文件内包含完整原版 W4 与新 W8，入口按 `WqbW4` 编译期路由，每次只启动一个 MIX kernel。W8 A1 在 T>128 时每波处理一个最多 256 行的块（单波覆盖到 T=256），其余形状按 M96 行块循环，QB 在 T≤128 时使用 M96/N256，在 T>128 时使用 M256/N128；W4 A1/A2/QB 全部使用原版 M128/N128/K256 流水线。

所有支持的 T（包括 T96）统一使用 [op_kernel/attn_prologue_pypto.py](op_kernel/attn_prologue_pypto.py)。调用从算子包导入 `attn_prologue_pypto`，不再保留 T96 专用模块或兼容转发文件。

QA、QR 归一化结果和 QB→RoPE 交接保持 FP32；QR 的 MXFP8 量化、最终 Q 的 BF16 输出和 KV cache 的 544B 编码沿用原契约。可选 `qr_norm` 仍是 BF16 输出。

## 计算与同步

A1 每个 M96 行块有 20 份 QA N64 和 8 份 KV N64 工作，按实际 AIC 网格循环分配。每份工作完成整个 K5120 归约；L1 K256 五槽、提前四面板，L0 K128 四槽。工作区始终是 T 行，取消 split-K 和 AIV 部分和合并。

A1 使用显式块/网格交接。AIV 完成 QR 后发布，Cube 等待两份 AIV 并做 FIX/S 网格汇合，随后 QB 与 KV 后处理重叠。小形状 QB 保留十份 K128 权重面板驻留、跨任务替换、scale4 和两槽 L0A。

小形状 QB 在每个 M96 行块内先分配完整 head 的两个 N256 半块，再分配剩余半块。Cube 与 AIV 调用同一任务映射，交接序号跨行块连续增长；三槽 FP32 缓冲通过 ready/free 事件循环复用。尾块按 Cube 实际的 32 行取整高度分成两半，每份 AIV 只消费、写出自己的有效行；零有效行的 AIV 仍参与事件。

T>128 的 QB 对照 DSL `_DistributedResidentWqb` 修改为 M256/N128。每行块有 256 个列工作，工作编号按 core ID、网格步长分配；同一核仅在行块变化时重载整份 QR 和 scale。L1 的四个 K128 权重面板先预取，消费后补入 k+4；最后四步提前加载下一份工作。权重 scale 双槽、L0A/B 双槽、L0C 双槽、Cube→AIV FP32 交接双槽。只有每个 head 的最后一个 N128 工作执行尾部 64 维 RoPE，然后写出最终 BF16。

该路径保留 FP32 中间值，未复制参考 DSL 的 BF16 交接舍入。权重环为 10 个 K128 面板，L1 占 512000B，L0A 占 64KiB，L0C 占 256KiB，UB 占 196608B；地址容量和 MX 槽位步长由导入时断言检查。普通 scale 直接调用；JIT 与 ACLNN 的 `WideM`（bit 3）均按 T>128 选择，A1 和 workspace 不变。

参考 DSL 的 A1 是 M128/N128、两列共享 X，并非 M256；它的 M256 QB 受 grouped 执行计划门槛约束，T144/192 在 28 AIC 上不会自动进入该分支。本次按需求将 M256 QB 明确推广到所有 T>128。

## 调用与 scale 布局

公开接口与 Bytenn 一致，JIT、Python 前端和 Torch schema 均使用
`wqa_dtype="w8a8"` / `wqb_dtype="w8a8"`，WQB W4 传 `"w4a8"`。
WQA 暂不支持 W4，模式值必须为字符串。ACLNN 对应两个 int64 属性，W8=8、W4=4。
WQA/WKV scale 使用普通逻辑 E8M0 布局，PackedA1 固定为 0，公开接口不再接收预打包 scale。
W8 的 workspace 为 T 行，Profile 阈值为 96；W4 workspace 沿用下文 split-K 门控。

```python
from attn_prologue_pypto import attn_prologue_pypto

q, qr, descale_qr = attn_prologue_pypto(
    x, wqa, wqb, wkv,
    descale_x, descale_wqa, descale_wqb, descale_wkv,
    norm_weight_qr, norm_weight_kv,
    rope_sin, rope_cos, cache_index, kv_cache,
    wqa_dtype="w8a8", wqb_dtype="w8a8",
)
```

直接使用当前输入，不按指针缓存 scale。JIT 对 C>544 的 cache 使用最后一维 544B
的逻辑视图，保留真实的页/行 stride 和存储偏移。

## WQB W4A8：完整原版流水线

该替换版本通过 20 项与原版的逐字节比较以及全部 38 项 JIT/Torch/ACLNN 回归
（36 项首轮通过，T72 的两项在修正跨实现 qr_norm 断言后通过）。
T72 的 split-K 与 W8 full-K 仅有一个 qr_norm BF16 边界元素不同；W4 的 JIT/binary
均与完整原版逐字节一致，独立 FP64 中点复核通过。kernel 没有为此改变累加次序。

能力来自 `feat/attn-prologue-wqb-a8w4-20261124`（410b4f1d）。同文件中的
`_attn_prologue_w4_impl` 使用完整原版 A1/QR/KV/QB 与私有 helper、常量和事件；
`_attn_prologue_w8_impl` 保留新 W8 实现。入口按 bit 4
选择路径。显式 `wqb_dtype="w4a8"` 选择 MXFP4 E2M1 WQB；WQA/WKV、
激活、QR 和 KV 编码保持 FP8 协议。WQB packed grid 为 UINT8 ND `[40,524288]`，
scale 为 E8M0 `[32768,20,2]`，group size 32；packed grid 不使用 NZ format cast。

每份 N128 工作含五个 K256 面板。两个 AIV 各用一条 8KiB MTE2 描述符加载
四个 K32 grid 行，以位运算精确生成 E2M1×2⁻⁶ 的 E4M3 字节，直接插入 L1
NZ 三槽 ring。单槽被 Cube 的一次 K256 MMA 消费后才发布 free，每份工作共五次 MMA。输出始终
FP32，恢复 ×64 后执行 TailRoPE 和 BF16 写回。生产者沿用源分支的四槽
packed UB ring、单槽 decoded chunk 和第二 chunk 原位展开。

W4 QB 使用原版私有地址映射，每个 M128 行块由两个 AIV 各消费最多 64 行。
T129..256 时两个 M128 行块共享一次权重加载；AIV 提前生产下一任务后消费当前 Q。
W4 沿用原版两次 MIX 全局屏障，A1/A2 结束后复用原版 QB scratch。
W4 解包 ring 的 ready 使用 4/5/6，free 使用 7/8/9；QB 输出使用
0/1 ready 和 2/3 free。W4 与 W8 编译期互斥，事件资源不混用。

key 位从低到高为 Profile、QrNorm、PackedA1、WideM、WqbW4（bit 4）、MidM（bit 5）、
BigM（bit 6）和 W4Fused（bit 7）；W4Fused 为 W4 且 T≤128，选择单 tile 的融合路径。
W4 Profile 阈值沿用源分支的 T≤256；W8 仍为 T≤96。
W4 恢复原版 M128 工作编号，忽略 `WideM`。当 `ceil(T/128)*14*2 <= grid`
时，A1 启用原版两路 split-K，workspace 为两带 `ceil(T/128)*128` 行，
A2 以 FP32 加法合并后归一化；其余形状仍为 T 行。Python 与 C++ host 使用同一门控。
W8 A1 的预取距离统一由 `W8_A1_PREFETCH=4` 控制循环长度、消费起点与 K 索引，
避免 W4 实验误改 shared helper 后出现负 K scale 偏移的 LOAD2D 越界。
Torch schema、Python frontend、op definition、C++ tiling 和原生测试 bridge
均使用 `wqa_dtype` / `wqb_dtype` 枚举；原生外部封装应和新 wheel 一起更新。

初次能力合并的历史验证：T96/129/192/258/576 与独立 packed
codes 展开的精确 FP8 WQB 参考比较，Q、QR、scale、cache 和可选 QR norm
全部逐字节一致；同形状 W8 输出与合并前快照逐字节一致。T192 同时启用
PackedA1。首轮 6 项 JIT 与 14 项 Torch/ACLNN 检查通过、无跳过，
覆盖独立 FP64 QB 参考、可选 QR norm、分页/行 padding/非零 offset 和
完整未写 storage 的 sentinel 校验。构建和验证记录见项目
`tmp_results/attn_prologue_w4_merge_20261127/`。

### 同文件两份实现的验证与性能

本次混合 W4 的 wheel 构建通过，7 项 JIT 与 15 项 Torch/ACLNN 用例通过，
无失败或跳过。T96/129/192/258/576 的 Q、QR、scale、QR norm、完整 cache
与精确 E2M1→FP8 参考逐字节一致；W8 回归一致，T192 覆盖 PackedA1。
T5376/7168 还覆盖了 A1 和 QB 的 split-T 决策不同，输出与 cache 仍逐字节一致。

以下为 Ascend950 NPU10、S=6、28 AIC/56 AIV 的冷 L2 中位数（µs）。
每组 5 次独立预热＋20 次独立正式采样，正式权重每套只调用一次；
每次目标前独立 3×256MiB FP32 Add 刷脏 L2 并同步，目标耗时排除 Add。
原版与前一版复用已完成的独立运行，相同 seed 和数据生成规则。

| B | T | 原 W4 | 前一版 W4 | 混合 W4 |
|---:|---:|---:|---:|---:|
| 1 | 6 | 32.754 | 35.707 | 34.467 |
| 2 | 12 | 32.253 | 36.046 | 33.852 |
| 4 | 24 | 32.673 | 37.361 | 34.705 |
| 8 | 48 | 34.374 | 42.723 | 36.549 |
| 16 | 96 | 39.269 | 51.156 | 40.814 |
| 24 | 144 | 55.201 | 75.531 | 57.589 |
| 32 | 192 | 61.510 | 86.330 | 62.951 |

混合 W4 相对前一版延迟降低 3.47%～27.08%，但比原版仍慢 2.34%～6.33%。
测量覆盖完整融合算子，不把差异单独归因于 M 或 K；跨运行设备状态也可能影响差异。
报告、原始采样和完整验证记录位于 `tmp_results/attn_prologue_hybrid_w4_20261127/`。

## M256 decode 历史验证（W4 合并前）

同卡 Ascend950（28 AIC/56 AIV）、S=6，仅测 decode。每组 5 次独立预热＋20 次独立正式采样；三份实现输入数值一致、存储独立，每套正式权重调用一次，目标前用独立 3×256MiB FP32 Add 刷脏 L2 并同步。下表为内核耗时中位数，耗时不含 Add。

| B | T | master µs | 修改前 e56da42b µs | M256 QB µs | 相对修改前降低 | 配对更快 |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 96 | 53.345 | 47.656 | 47.648 | 0.02% | 11/20 |
| 24 | 144 | 78.930 | 82.252 | 73.973 | 10.07% | 20/20 |
| 32 | 192 | 81.084 | 87.130 | 77.172 | 11.43% | 20/20 |
| 48 | 288 | 102.790 | 107.554 | 99.334 | 7.64% | 20/20 |
| 96 | 576 | 146.927 | 168.472 | 155.870 | 7.48% | 20/20 |
| 192 | 1152 | 245.071 | 294.273 | 270.379 | 8.12% | 20/20 |

B24/32/48 相对 master 也全部 20/20 对更快；B96/192 仍比 master 慢约 6.1%/10.3%，本次收益不能解释为所有形状已超越 master。M256 仅修改 QB，测得收益也包含 N128 工作划分、四槽流水及交接变化，不是单独 M 值的消融结果。

12 个形状 T96/128/129/144/192/255/256/257/288/384/513/1152 的 Q、QR、scale、完整 cache 与修改前逐字节一致。性能采样的 150 对修改前/M256 输出与完整 cache 也逐字节一致。wheel 构建通过，8 项 Torch/ACLNN 与 3 项 JIT 检查全部通过、无跳过，覆盖宽行块精度、尾行、可选 QR norm、分页 cache 和预打包 scale 等价。完整报告、原始采样和构建/ACLNN 日志位于 `tmp_results/attn_prologue_m256_20261127/`。

## 统一版本历史验证（e56da42b，M256 修改前）

完整记录放在项目 `tmp_results/attn_prologue_unified_20261127/`。

首轮 28 种形状覆盖 T1–6144、M96 边界及 split-M 尾块；全部通过比较，25 种的 Q/QR/scale/cache 与旧实现逐字节一致，其余仅有累加次序带来的量化边界差异。全部 28 种的普通/预打包 scale 输出逐字节一致。原有 12 个 decode 和 T1024、T8192 两个 prefill 用例通过独立 FP64 值域判据，`qr_hard=kv_hard=untouched_bad=0`。

T262144 实际执行完整 kernel，抽取 22 行与独立小形状调用比较，Q/QR/scale 一致；负 slot 跳过、非零 storage offset、页/行 padding 和完整 cache backing 均通过。此项是抽样校验，不是全量 FP64 校验。

调整 QB 的多行块 L2 缓存策略及循环调度后，新增尾块、预打包等价、分页 cache、可选 QR norm 共 7 项 JIT 回归检查通过。下表为这一版同卡冷 L2 的 5 次独立预热＋20 次独立正式采样；对应输入数值相同但存储独立，每套正式权重只调用一次。目标前独立 3×256 MiB FP32 Add 刷脏 L2 并同步，目标耗时排除 Add 和 scale 准备。

| T | 旧通用实现 µs | 新通用（普通 scale）µs | 新通用（预打包）µs |
|---:|---:|---:|---:|
| 96 | 53.3920 | 48.1005 | 48.3365 |
| 192 | 83.1525 | 88.4955 | 88.4375 |
| 1152 | 245.8325 | 295.8140 | 296.0295 |

本次 T96 专用基线为 47.1535 µs，新通用预打包版本相对它配对中位慢 1.006 µs（20/20 更慢）。相对旧通用实现，T96 普通 scale 版本配对节省 5.3865 µs；T192、T1152 分别慢 5.294、49.261 µs（均 20/20 更慢）。统一实现已覆盖支持范围，但没有保住所有形状的最佳性能；该限制应在替换整网前评估。

当前版本的三种形状共 250 次目标调用完成正确性检查；T96 的新通用与专用基线输出逐字节一致。构建已通过，wheel 的 Torch/ACLNN 四项检查通过，见同目录 `binary_retry.log`。验证时在 Python/NPU 初始化之前设置 wheel vendor 的 `ASCEND_CUSTOM_OPP_PATH`，避免环境提前初始化后找不到 tiling 注册。
