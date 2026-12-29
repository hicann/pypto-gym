# MegaMhcPypto（mega_mhc_pypto）

MegaMhcPypto 是面向 Ascend 950 的融合算子，在一次调用中完成四路残差混合、
下一轮混合系数更新和当前层 RMSNorm 输出，支持普通模式和 `quant_mode=1` 的
MXFP8 量化模式（E4M3 payload + E8M0 scale）。两种模式均支持通过
`aclnnMegaMhcPyptoGetWorkspaceSize` 和 `aclnnMegaMhcPypto` 调用预编译二进制，
运行时无需 JIT。

## 计算与接口

融合残差混合、下一轮系数更新和 RMSNorm。混合后的残差和旧 pre 系数加权的
中间向量各进行一次 BF16 舍入；当前层输出使用旧 pre 系数。FN 输入保持 FP32
且只读；H≤5120 通过 PyPTO-Pro 公开接口启用 HF32 投影，舍入采用与 AscendC 参考实现一致的 RNA（中点远离零），宽行配置保留范围检测和 Vector 回退路径。
源码构建使用 `system.enable_hf32`、`system.disable_hf32`、`system.set_hf32_round_mode`
及 `HF32RoundMode`；计算结束后恢复入口的 HF32 开启状态和舍入模式。
普通与 quant 模式每次非空调用均只启动一个 MIX kernel。

| 输入（顺序固定） | 形状        | dtype |
| ---------------- | ----------- | ----- |
| x                | `[T,H]`   | BF16  |
| residual         | `[T,4,H]` | BF16  |
| previous_mix     | `[T,4]`   | FP32  |
| post_mix         | `[T,4,1]` | FP32  |
| comb_res_mix     | `[T,4,4]` | FP32  |
| fn               | `[24,4H]` | FP32  |
| mix_scales       | `[3]`     | FP32  |
| mix_bases        | `[24]`    | FP32  |
| rmsnorm_weight   | `[H]`     | BF16  |

七个输出依次为 `new_residual [T,4,H] BF16`、`new_post_mix [T,4,1] FP32`、
`new_comb_res_mix [T,4,4] FP32`、`y [T,H] BF16`、`new_previous_mix [T,4] FP32`、
`y_quant [T,H] FP8_E4M3`、`y_scale [T,H/64,2] FP8_E8M0`。后两者仅在
`quant_mode=1` 时有效；`quant_mode=0` 时仍会分配，但内容未定义。
`y` 仅在 `quant_mode=0` 时有效；quant 模式保留其接口槽位，但不保证内容，也不检查其精度。
量化计算仍保留内部 BF16 舍入；payload 与 scale 的精度要求见下文。
所有张量均为同设备、连续 ND；输入可以只读共享，输出和 workspace 必须互不重叠，
并与输入分离。Torch 绑定接受连续的 ND（format 2）和 NCHW（format 0）输入，
按相同物理存储创建 ND 描述，不拷贝数据、不启动格式转换 kernel；NZ 等重排存储仍拒绝。
输出由绑定分配为 ND；直接 ACLNN 调用的输入描述仍须满足 ND 约定。
`is_contiguous()` 为真也不代表底层格式没有重排。
`T >= 0`，`H ∈ {1024,2048,3072,4096,5120,6144,7168}`。
每个 H shard 使用一个常驻 AIC 组。H≤5120 使用 192 列分片，H6144/H7168 使用 256 列分片；
分片数仅由 H 决定，所有 T 复用同一 kernel 入口。H≤5120 的 packed 路径启动 28 个 mix 核；
有效核数由 tiling 按数据分片计算，空闲核数为启动核数减去有效核数。
`active_cores`、`launch_cores`、`idle_cores` 通过 tiling 传给 kernel，空闲核只参与就绪信号与末尾的一次全核同步，不读写输入输出数据。
各配置使用不超过 28 个 mix 核（28 Cube / 56 Vector）。

| ACLNN 属性（位于输入和输出之间） | 默认值 | 约束                        |
| -------------------------------- | ------ | --------------------------- |
| hc_norm_eps                      | 1e-6   | 有限、正（模型 HcPre `norm_eps`） |
| hc_pre_eps                       | 1e-6   | 有限、非负（模型 HcPre `hc_eps`） |
| sinkhorn_eps                     | 1e-6   | 有限、非负（模型 HcPre `hc_eps`） |
| num_sinkhorn_iters               | 20     | 整数 1..65535（模型 HcPre `hc_sinkhorn_iters`） |
| rmsnorm_eps                      | 1e-6   | 有限、正（模型 `npu_rms_norm` epsilon） |
| batch                            | 0      | 0 自动选择；16 强制 batch16 |
| quant_mode                       | 0      | 0 关闭；1 输出 `y` 的 MXFP8 量化 |

`hc_post_scale` **不是属性**：模型侧 HcPre kernel 把 post 固定为
`2 * sigmoid(...)`，没有对应入参，因此本算子内部固定为 **2.0**（不再对外暴露）。
`hc_pre_eps` 与 `sinkhorn_eps` 分别对应模型侧同一个 `hc_eps`，替换模型时两者应填相同值。

ACLNN 浮点属性以 `double` 传入，host tiling 按 FP32 使用。

## MXFP8 量化格式

`quant_mode=1` 将 RMSNorm 结果先舍入到 BF16，再沿 H 维每 32 个连续元素分为一组。
每组共用一个 E8M0 scale，每个元素输出一个 E4M3FN payload：

| 输出 | 含义 | 存储大小 |
|---|---|---|
| `y_quant [T,H]` | E4M3FN 量化数值：1 位符号、4 位指数、3 位尾数 | 每元素 1 字节 |
| `y_scale [T,H/64,2]` | E8M0 分组缩放因子：仅存指数，偏置为 127 | 每 32 个元素 1 字节 |

设组内 BF16 数值为 `z`，`amax = max(abs(z))`，其 BF16 指数字段为 `EF`
（带 127 偏置；全零组取 0）。量化过程为：

```text
b = max(EF, 8) - 8                 # 写入 E8M0 的原始字节
scale = 2 ** (b - 127)             # 该字节表示的实际缩放值
q = cast_E4M3FN_RNE(clamp(z / scale, -448, 448))
z_hat = float(q) * scale           # 反量化近似值
```

`RNE` 表示舍入到最近可表示值，恰好在中点时取偶数。全零组输出零 payload，
scale 字节为 0，对应数值 `2**-127`。这里使用内部 BF16 数值 `z`；quant 模式不对外提供有效的 BF16 `y`。

CPU golden 的 scale 使用原始 `uint8 [T,H/32]` 保存指数编码，算子输出使用
E8M0 `[T,H/64,2]` 保存相同编码。最后一维的两个字节分别对应相邻的两个 32 元素组：

```text
golden_scale[t, g] 的字节 == y_scale[t, g // 2, g % 2] 的字节
```

例如 H=5120 时，每个 token 有 160 个 scale，两个视图分别为 `[T,160]` 和 `[T,80,2]`。
若相邻两组的 `amax` 分别为 1 和 2，则指数编码分别为 119、120，实际 scale 分别为
`2**-8`、`2**-7`；golden 保存 `[119,120]`，E8M0 视图保存 `[[119,120]]` 这两个字节。
因此需要**重解释底层字节**，不能把 E8M0 的数值转换成 uint8 后比较：

```python
actual_bytes = y_scale.detach().cpu().contiguous().view(torch.uint8).reshape(-1)
golden_bytes = golden_scale.detach().cpu().contiguous().reshape(-1)  # uint8
assert torch.equal(actual_bytes, golden_bytes)
```

这种布局等价性只说明 scale 的保存方式。精度判据分别为：E4M3FN payload 按 ULP 比较，
E8M0 scale 按原始字节精确比较，具体阈值见“测试与精度标准”。

## 分块流水

H≤5120 使用与 JIT 相同的 batch16 六拍流水（小 T 只执行有效拍），每拍将四路输入沿 K 拼接后一次搬入 L1。
任意 T 按流水块循环处理，复用最多 192 行 Q/U 工作区；T96/H5120 自然只需一轮，
workspace 为 1,320,960 字节。不存在 T96 专用入口、TilingKey 或按 T=96 分派的分支。
普通与 quant 共用 8＋8 启动流水：每个 AIV 的第一个 16-token 块先载入前 8 个 token
及其混合系数，开始 hcpost 计算时再载入后 8 个。两半使用互不重叠的 UB 视图，
通过 MTE2→V 事件分别保证输入就绪；完成后拼成原有 batch16 的投影输入。
Cube 分块、按 H 分核、Q/U 工作区和后续完整流水保持一致；不足 16 个 token 时按有效行数处理。
全部 Sinkhorn 迭代保留。quant 尾部满足 HC 与 RMS 独立分工条件时，分别发布 U-ready 和
Q-ready：HC 核等待两者，纯 RMS 核等待 U-ready，并在本核 Q 整理完成后预取 U，
计算结束仍消费 Q-ready。这样可提前 RMS 的 MTE2，而不会覆盖仍被本核投影使用的 UB。
其他分工沿用原有 Q/U 就绪等待，跨轮工作区复用同步保持不变。
H6144/H7168 保留宽行配置；H7168/T≥4096 自动使用内部 batch8/J27，其他宽行用 batch16。
公共 batch8 override 不支持。

## 数学计算流

以下计算对每个 token 独立进行。记输入残差为
$R\in\mathbb{R}^{4\times H}$，残差混合矩阵为 $C$，
旧 pre 系数为 $a$，post 系数为 $p$，RMSNorm 权重为 $\gamma$。
`BF16` 表示舍入到 BF16；后续计算读取其舍入后的数值并转为 FP32。

```mermaid
flowchart TD
    RX["residual R、x、comb_res_mix C、post_mix p"]
    MIX["残差混合<br/>R_new = BF16(CᵀR + p · x)"]
    R_OUT["输出 1：new_residual<br/>[T,4,H] BF16"]
    OLD_PRE["previous_mix a<br/>当前层使用的旧 pre 系数"]
    U["四路加权求和<br/>u = BF16(Σ a_i · R_new_i)"]
    NORM["RMSNorm<br/>y = BF16(u · rsqrt(mean(u²) + rmsnorm_eps) · γ)"]
    GAMMA["rmsnorm_weight γ"]
    Y_OUT["输出 4：y（仅普通模式）<br/>[T,H] BF16"]
    QUANT["quant_mode=1：OCP MXFP8<br/>每 32 个值一组，RNE 舍入"]
    Q_OUT["输出 6：y_quant<br/>[T,H] FP8_E4M3"]
    S_OUT["输出 7：y_scale<br/>[T,H/64,2] FP8_E8M0"]
    PROJ["展平、FN 投影与 RMS 归一化<br/>z = flatten(R_new)<br/>v = (fn · z) · rsqrt(mean(z²) + hc_norm_eps)"]
    FN["fn：24 × 4H，FP32"]
    AFFINE["分组缩放与偏置<br/>l = v · broadcast(mix_scales) + mix_bases"]
    SB["mix_scales、mix_bases"]
    PRE["前 4 项<br/>sigmoid(l_pre) + hc_pre_eps"]
    POST["中间 4 项<br/>sigmoid(l_post) · 2"]
    SOFTMAX["后 16 项重排为 4 × 4<br/>S = softmax_row(l_comb) + sinkhorn_eps"]
    COL["首次列归一化<br/>S = S / (列和 + sinkhorn_eps)"]
    ITER["再执行 num_sinkhorn_iters − 1 次<br/>行归一化 → 列归一化<br/>每次分母均加 sinkhorn_eps"]
    P_OUT["输出 2：new_post_mix<br/>[T,4,1] FP32"]
    C_OUT["输出 3：new_comb_res_mix<br/>[T,4,4] FP32"]
    A_OUT["输出 5：new_previous_mix<br/>[T,4] FP32，供下一轮使用"]

    RX --> MIX
    MIX --> R_OUT
    MIX --> U
    OLD_PRE --> U
    U --> NORM
    GAMMA --> NORM
    NORM --> Y_OUT
    NORM --> QUANT
    QUANT --> Q_OUT
    QUANT --> S_OUT
    MIX --> PROJ
    FN --> PROJ
    PROJ --> AFFINE
    SB --> AFFINE
    AFFINE --> PRE
    AFFINE --> POST
    AFFINE --> SOFTMAX
    PRE --> A_OUT
    POST --> P_OUT
    SOFTMAX --> COL
    COL --> ITER
    ITER --> C_OUT
```

残差混合的索引定义为：

$$
R'_{t,j,h}=\operatorname{BF16}\!\left(
\sum_{i=0}^{3}C_{t,i,j}R_{t,i,h}+p_{t,j}x_{t,h}\right),
\qquad
u_{t,h}=\operatorname{BF16}\!\left(\sum_{j=0}^{3}a_{t,j}R'_{t,j,h}\right).
$$

投影得到的 24 项按 `pre[0:4]`、`post[4:8]`、`comb[8:24]` 分组，
三组分别使用 `mix_scales[0]`、`mix_scales[1]`、`mix_scales[2]`。
图中的行归一化沿矩阵最后一维求和，列归一化沿倒数第二维求和。
两个分支均读取已经舍入到 BF16 的 `R_new`；当前层 `y` 始终使用输入的
`previous_mix`，更新后的 `new_previous_mix` 供下一轮调用使用。

## 二进制构建与调用

在仓库根目录、已配置 CANN 和 PyPTO-pro 的环境执行：

```bash
python3 build_ci.py --ops mega_mhc_pypto --soc ascend950
bash build_out/cpack/cann-950-pypto_gym_*.run --run --pylocal \
  --install-path="$PWD/build_out/run/ascend950"
export PYTHONPATH="$PWD/build_out/run/ascend950/cann/python/site-packages${PYTHONPATH:+:$PYTHONPATH}"
```

安装后 C++ 使用 `op_api/include/aclnnop/aclnn_mega_mhc_pypto.h`：

```cpp
uint64_t workspaceSize = 0;
aclOpExecutor *executor = nullptr;
auto ret = aclnnMegaMhcPyptoGetWorkspaceSize(
    x, residual, previousMix, postMix, combResMix, fn, mixScales, mixBases,
    rmsnormWeight, 1e-6, 1e-6, 1e-6, 20, 1e-6, 0, 0,
    newResidual, newPostMix, newCombResMix, y, newPreviousMix, yQuant, yScale,
    &workspaceSize, &executor);
// 检查 ret；按 workspaceSize 在设备上分配 workspace。
ret = aclnnMegaMhcPypto(workspace, workspaceSize, executor, stream);
// 检查 ret；异步完成前保持输入、输出、workspace 存活。
```

Q、inverse RMS 和 range flags 被打包到同一 ACLNN workspace，分段按 512 字节
对齐，大小由 GetWorkspaceSize 返回。不同在途调用使用独立 workspace。

`op_kernel/mega_mhc_pypto.py` 提供开发用 JIT wrapper，支持上述九输入、标量和
`batch=None/16`；输出由 wrapper 内部申请。开发用 `allocate_workspace(x, batch=...)` 返回
单个 UINT8 张量（交付 ABI），其容量和偏移由 `select_config` 给出。
T=0 时 Python wrapper 和测试桥直接返回空输出。

## Torch 接口

wheel 和 `.run` 均交付 Torch 绑定。系统测试可用 `--stest-mode aclnn` 强制使用 ACLNN。

```bash
python3 build_ci.py --ops mega_mhc_pypto --soc ascend950
bash build_out/cpack/cann-950-pypto_gym_*.run --run --install-path="$ASCEND_HOME_PATH"
```

`--install-path` 指向 Ascend 顶层目录；若指向已有 CANN 根（含 `share/info`），安装器会识别并复用该版本目录。使用 `--pylocal` 时 wheel 安装到 `<install-root>/python/site-packages`，把该目录加入 `PYTHONPATH` 即可导入；ACLNN 库按绑定库的相对路径加载。

```python
import torch
import pypto_gym

result = pypto_gym.mega_mhc_pypto(*inputs)  # 上表顺序的九个同设备 NPU 输入
# quant 模式：RMSNorm 与 MXFP8 payload/scale 在同一融合 kernel 内完成。
result_quant = pypto_gym.mega_mhc_pypto(*inputs, quant_mode=1)
new_residual, new_post_mix, new_comb_res_mix, y, new_previous_mix, y_quant, y_scale = result_quant
# 直接使用 torch.ops 前先显式加载绑定：
pypto_gym.load()
result_quant = torch.ops.pypto_gym.mega_mhc_pypto(*inputs, batch=0, quant_mode=1)
```

`pypto_gym.mega_mhc_pypto` 只提供返回值形式，七个输出由绑定内部申请。
两种模式返回相同的七元组；普通模式的 `y_quant`、`y_scale` 内容未定义；quant 模式的 `y` 内容未定义，只使用量化 payload 和 scale。

`import pypto_gym` 惰性加载，不导入 torch/torch_npu；访问 `pypto_gym.mega_mhc_pypto` 或
调用 `pypto_gym.load()` 时才准备并加载 C++ 绑定；当前包在首次使用时编译绑定并缓存，
可在部署阶段调用 `pypto_gym.prewarm(["mega_mhc_pypto"])` 提前准备，不执行算子。

Python 入口的 `batch=None` 对应 dispatcher 的 `batch=0`。标量参数的名称和
默认值与上表一致。执行路径为 Torch dispatcher → 编译好的 C++ 绑定 → ACLNN
→ run 包中的预编译 kernel。NPU kernel 不经过 PyPTO JIT；C++ 绑定缓存准备完成后复用。
绑定支持 Meta/FakeTensor 输出推导；当前提供 forward 计算，不提供 backward。
部署时需使用与构建环境兼容的 Python、torch、torch_npu 和 CANN。

## ACLGraph / torch.compile

- 图中只有 `mega_mhc_pypto` 一个算子节点，无额外拷贝/算子。
- **必须设置 `clone_input=False`**：默认输入克隆（`empty_like`）会改变 GM 寻址，
  执行时报 `MTE instruction accesses an invalid GM address`（AI Core error）。
- 运行前需把 MIX grid 钉到 28 cube / 56 vector；`torch.npu.set_device_limit` /
  `torch.npu.set_stream_limit` 是进程内只能调用一次的接口。
- `quant_mode=0` 时 `y_quant`/`y_scale` 未初始化，`quant_mode=1` 时 BF16 `y` 未定义；
  入图/比较时不要消费未定义输出。

## 测试与精度标准

输出与 `tests/assets/mega_mhc_pypto_golden_cpu.py` 的独立 CPU golden 比较。
用例覆盖七种 H、空输入、单 token、分块边界、显式 batch16 和输入存储格式；
T80/T96/T100/T120/T144 的 quant 用例覆盖随机种子、全零和 tiny 输入。

每个有效数值输出分别要求至少 99.5% 元素满足
`abs(actual - reference) <= atol + rtol * abs(reference)`：

| 输出 | 判据 | 允许超差比例 |
|---|---|---:|
| BF16：`new_residual`、普通模式的 `y` | rtol=0.0078125（2⁻⁷），atol=1e-4 | ≤0.5% |
| FP32：三个更新后的 mix 输出 | rtol=0.005，atol=2.5e-5 | ≤0.5% |
| E4M3FN：quant 模式的 `y_quant` | ULP 距离 ≤1 | >1 ULP 的元素占比 ≤0.1% |
| E8M0：quant 模式的 `y_scale` | 按等价布局逐字节一致 | 0 |

ULP 表示相邻可表示数值之间的一个编码步长。payload 编码先展开为 int16，
按数值顺序处理符号后求距离，避免 8 位减法回绕；正负零视为同一数值。
例如 E4M3FN 的 1.0 与 1.125 相差 1 ULP，允许全部元素出现这种相邻值差异。
超过 1 ULP 的元素才计入 0.1% 超差比例；各输出独立统计，不合并计算比例。
E8M0 scale 是分组指数：编码差 1 会使整个组的 scale 相差一倍，因此仍要求字节完全一致。

NaN/Inf 直接判失败，不能作为允许的超差元素；数值输出的形状、dtype 和连续性严格检查。
quant 模式不检查 BF16 `y`，普通模式不检查无效的 payload/scale 槽位。
NPU 用例还检查只读输入及两端 guard 未改变。CPU 比较器用例覆盖误差比例边界、
FP8 相邻编码、符号与零、NaN、空输出和 scale 的等价字节布局。

安装带 Torch 绑定的 `.run` 并加载 CANN 环境后，在仓库根目录执行：

```bash
pytest ops/pro/deepseek_v4_1/mega_mhc_pypto/tests -q
pytest tests/unit/test_mega_mhc_pypto_precision_compare.py -q
```

算子测试直接导入安装包 `pypto_gym` 并调用 Torch 接口，
不受仓级 `--mode` 参数控制；CPU 比较器用例无需 NPU。
