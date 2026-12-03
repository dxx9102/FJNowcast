# FuXi-Nowcast 训练代码复现规划

## 1. 文档目的

本文档给出 FuXi-Nowcast 训练代码的复现依据、目标接口、实施顺序和验收标准。
它面向后续实现人员，要求实现时不再自行决定核心架构、数据契约或默认训练策略。

当前阶段没有论文所用的多年雷达、站点和 HRCLDAS 数据，因此复现分为两个层次：

1. **工程复现**：还原推理模型，建立训练分支、数据协议、损失、训练循环和评估
   工具，并通过合成数据与发布 ONNX 验收。
2. **科学结果复现**：取得受限数据并完成来源核验后，训练完整模型并比较论文
   指标。数据到位前不宣称完成这一层次。

## 2. 证据等级

所有实现决策使用以下标签。后续代码、配置和实验记录必须保留同样的区分。

| 标签 | 定义 | 冲突处理 |
| --- | --- | --- |
| 论文事实 | 论文主文明确给出的数据、公式或参数 | 训练设计优先采用 |
| ONNX 事实 | 从发布模型的图、initializer 或 I/O 直接读取 | 推理结构和数值行为优先采用 |
| 项目默认值 | 公开材料不能唯一确定，本项目选定的可配置实现 | 不得描述为作者原始设置 |

优先级不是全局的：推理网络发生冲突时以 ONNX 为准，训练专用组件以论文为准。

## 3. 当前仓库审计

### 3.1 已有内容

- 论文主文：`references/s41612-026-01558-7_reference.pdf`。
- 发布 ONNX：`references/FuXi_Nowcast_model/model_code/model.onnx`，约
  1.96 GB。
- 精简推理脚本：`references/FuXi_Nowcast_model/model_code/inference.py`。
- 通用推理草稿与样例数据：`references/FuXi_Nowcast_model/running_code/`。
- `references/` 已在 `.gitignore` 中排除，应始终保持只读。

### 3.2 当前缺口

- 没有 Python 包、项目依赖、训练入口、配置或测试。
- 没有多年训练数据、训练/验证索引和数据来源适配器。
- 没有 PyTorch 网络定义、辅助 TP 分类头和任一训练损失。
- 没有权重转换、ONNX 对齐、12 小时滚动和论文评估指标。
- 官方推理代码不能原样作为工程基础：`run.sh` 的样例包位置不匹配，通用脚本
  缺少 `load_zarr`。

## 4. 已确认的技术事实

### 4.1 数据与任务（论文事实）

| 项目 | 论文设置 |
| --- | --- |
| 区域 | 29.01--36.68 N，114.67--122.34 E |
| 网格 | `768 x 768`，分辨率 `0.01 degree` |
| 历史输入 | 3 帧，逐小时间隔，即 `t-2, t-1, t` |
| 预报范围 | 最长 12 小时，逐小时自回归 |
| 训练期 | 2019--2023 年每年 4--9 月 |
| 量化测试期 | 2024 年 4--7 月 |
| 大气变量 | 70 个 ERA5 变量；业务推理替换为 FuXi-2.0 预报 |
| 局地变量 | `t2m,q2m,u10m,v10m,ws,gs,cr,tp` |
| 训练样本筛选 | 18,546 个候选中保留 13,672 个，即 73.7% |

70 个大气变量由 5 个高空变量在 13 个气压层上的场，以及 5 个地表变量组成：

- 高空变量：`z,t,u,v,q`；
- 气压层：`50,100,150,200,250,300,400,500,600,700,850,925,1000 hPa`；
- 地表变量：`t2m,u10m,v10m,msl,tp`。

训练使用 ERA5 作为环境引导。推理时按有效时间选择当时最新可用的 FuXi-2.0
预报周期，不将未来观测或 ERA5 再分析泄漏进业务输入。

### 4.2 ONNX 接口（ONNX 事实）

模型由 PyTorch 2.1.1 导出，ONNX IR version 为 8。输入为：

```text
input: float32[B, 3, 78, 768, 768]
step:  float32[B]
hour:  float32[B]
doy:   float32[B]
```

输出为：

```text
next_history: float32[B, 3, 8, 768, 768]
prediction:   float32[B, 1, 8, 768, 768]
```

`next_history` 保留最近两帧局地历史并追加本次预测。下一次滚动时，由调用方把对应
有效时间的 70 个大气通道与这 8 个局地通道重新组成 78 通道输入。

图中有 311 个 initializer、约 452.5M 个 initializer 元素，其中包含归一化统计量
和静态缓冲区；据此估计可训练参数约 451M。原始权重数据约 1.81 GB。

### 4.3 推理架构（论文事实与 ONNX 事实）

- 输入三帧在 patch embedding 前展平为 `3 x 78 = 234` 个通道。
- patch embedding 使用 `kernel=8, stride=8`，输出 `96 x 96` token 网格，
  embedding 维度为 1024。
- 主干分为 4 个阶段，每阶段 6 个 block，共 24 个 Swin/AdaLN block。
- 注意力头数为 24。Q、K、V 投影维度分别为 1008，即每头 42 维；输出再投影到
  1024 维。
- MLP 使用 GEGLU 结构：第一次线性层产生 `2 x 2752`，门控使用 exact GELU，再从 2752
  投影回 1024。
- `step/hour/doy` 分别经过正弦位置编码和 MLP，形成 1024 维时间条件；时间条件
  注入每个 block 的 AdaLN。
- 每个阶段均包含预测头。预测头将空间区域拆分处理，使用
  `ConvTranspose2d(kernel=11, stride=8, padding=1)` 恢复分辨率，再裁剪和拼接。
- 每阶段预测与上一阶段场通过 ASF 融合，数学行为为：

```python
gate = sigmoid(raw_alpha)
fused = lerp(previous, stage_prediction, gate)
```

- 四阶段各自持有 8 通道 `raw_alpha`。发布权重中，平滑变量的门值接近 1，WS/GS
  的门值更偏向保留上一阶段场。
- 训练时的 TP 辅助分类头没有出现在推理 ONNX 中，需按论文新增。

### 4.4 TSP 与 ASF

TSP 对 `WS/GS/CR/TP` 使用阈值掩膜和 `15 x 15` 局地窗口。当前新版
ONNX（n00016/n00017）中的阈值为（n00016 是 `Constant` 节点，不是 initializer）：

| 变量 | 归一化阈值 | 物理阈值 |
| --- | ---: | ---: |
| WS | 0.30857143 | 10.8 m/s |
| GS | 0.27 | 10.8 m/s |
| CR | 0.5714285969734192 | 40 dBZ |
| TP | 0.05 | 5 mm |

ONNX 使用分组 `15 x 15` 卷积展开局地窗口后做归一化和最大值归约。阈值判断对应
`Greater`，必须是严格 `>`，不能替换为 `>=`。PyTorch 实现应保持相同的边界填充、
阈值比较和低阈值区域处理，并将 TSP 结果回写到三帧历史中的四个严重天气局地通道后再进入
patch embedding。upper/lower head 的四通道输出沿通道维拼接成 8 通道，不是空间拼接。

旧版 ONNX 使用 `CR 45 dBZ`（归一化 `0.64285714`）；新版 n00016/n00017 已改为
`CR 40 dBZ`（归一化 `0.5714285969734192`）。当前 ONNX 对齐和推理路径以新版
40 dBZ 阈值为准，`Greater` 仍为严格 `>`。

ASF 的原始初始化值为：

```text
[10, 10, 10, 10, 0, 0, 10, 10]
```

ONNX 对该参数先做 sigmoid，因此原始值 0 对应 0.5 插值，而不是“完全保留原场”。
实现以 ONNX 数学行为为准，同时在模型说明中保留这一文字差异。

### 4.5 静态场差异

论文主文只明确说明 ERA5-Land 陆海掩膜。ONNX 的 `const` initializer 实际形状为
`[1,2,768,768]`：

- 通道 0 是范围约为 `[0,1]` 的连续空间场；仅凭主文不能确认其物理名称；
- 通道 1 是 `[0,1]` 二值场，与陆海掩膜特征一致。

工程实现不猜测通道 0 的名称。准备工具从发布 ONNX 提取两个通道，记录模型
SHA-256、initializer 名称、dtype、形状和范围，并命名为
`static_continuous_0`、`land_sea_mask`。若以后获得作者源码，再更新语义名称，
但不得改变已有实验的原始数值。

## 5. 目标工程结构

```text
configs/
├── data/
├── eval/
├── model/
└── train/
src/fjnowcast/
├── data/
├── models/
├── losses/
├── train.py
├── evaluate.py
├── rollout.py
└── onnx_tools.py
tests/
├── data/
├── models/
├── losses/
└── integration/
```

配置采用 YAML，命令行只负责选择配置和覆盖单个键。路径、设备、网格大小、通道
清单、统计量、训练超参数和输出目录均不得硬编码。

建议的依赖边界：

- 核心：Python 3.10、PyTorch、NumPy；
- 数据：xarray、Zarr、Dask、netCDF4；
- 损失：torchmetrics 或项目内 SSIM、`lpips`；
- 推理对齐：onnx、onnxruntime；
- 测试与质量：pytest、ruff。

CPU 安装不依赖 CUDA。GPU 运行时单独安装与目标驱动匹配的 PyTorch 和
ONNX Runtime，不在代码中硬编码 CUDA 版本。

## 6. 数据设计

### 6.1 标准数据契约

预处理后的数据使用三个逻辑数组：

```text
atmosphere(time, channel=70, lat, lon)
local(time, channel=8, lat, lon)
static(channel=2, lat, lon)
```

要求如下：

- `time` 为严格递增、无重复的 UTC 整点；
- `lat/lon` 与目标 `768 x 768` 网格完全一致；
- `channel` 使用字符串坐标，禁止只依靠位置解释变量；
- 每个 store 记录来源、单位、插值方法、时间范围、空间范围和转换版本；
- 数组使用适合按时间窗口读取的 Zarr chunk，不一次加载多年数据。

局地通道顺序固定为：

```python
LOCAL_CHANNELS = ("t2m", "q2m", "u10m", "v10m", "ws", "gs", "cr", "tp")
```

大气通道的确切顺序不能仅按论文变量列表猜测。实现
`inspect_sample_channels` 从官方样例 NetCDF 读取 `channel` 坐标，移除 8 个局地
通道后生成版本化 manifest。所有来源适配器在输出前按 manifest 重排，并对缺失、
重复或额外通道报错。

### 6.2 训练批次

数据集返回具名结构 `NowcastBatch`：

```python
history:    Tensor  # [B, 3, 78, H, W]
target:     Tensor  # [B, 1, 8, H, W]
tp_class:   Tensor  # [B, H, W], int64, values 0..10
step:       Tensor  # [B], float32
hour:       Tensor  # [B], float32
doy:        Tensor  # [B], float32
valid_mask: Tensor  # 可广播到 target
```

训练采用单步 teacher forcing。对每个 12 小时训练窗口，确定性地随机选择
`step in [0,11]`，历史局地场使用对应有效时次的观测，目标为下一小时观测。
完整 12 步不做反向传播，只在验证和推理时滚动。

`hour` 使用目标滚动起点对应小时除以 24；`doy` 使用
`min(day_of_year,365)/365`，与发布推理脚本一致。`step=0` 产生第一个预报小时。

### 6.3 归一化

大气变量：

- TP 先做 `log1p(max(x,0))`，再使用训练期统计量做 z-score；
- 其余 69 个变量直接做 z-score；
- 默认从官方 `mean_era5.nc/std_era5.nc` 读取发布统计量；另提供计算训练集统计量
  的工具，产物必须带数据版本和时间范围，不能静默覆盖发布统计量。

局地变量：

| 变量 | mean | scale/std |
| --- | ---: | ---: |
| T2M | 293.404083 | 8.574564 |
| Q2M | 76.365128 | 19.009989 |
| U10M | -0.301362 | 1.935705 |
| V10M | 0.219227 | 2.652941 |
| WS | 0 | 35 |
| GS | 0 | 40 |
| CR | 0 | 70 |
| TP | 0 | 100 |

这些数值直接来自发布 ONNX 的 `mean/std` initializer。模型边界负责局地归一化和
反归一化，以便权重转换后的 PyTorch 接口与 ONNX 接收相同物理量输入。

归一化后将非有限值置 0，同时通过 `valid_mask` 排除对应 target loss。实现前还要
逐节点核对 ONNX 中正负 Inf 的处理；若与置 0 不同，推理兼容模式采用 ONNX 行为，
训练数据清洗仍保留显式掩膜。

### 6.4 样本筛选（项目默认值）

提供两种模式：

- `none`：不筛选；测试集强制使用此模式；
- `paper_like`：训练集默认模式。

`paper_like` 在任一历史或目标帧达到 TSP 物理阈值时标记为强天气样本，保留全部
强天气样本，再用种子 2026 对普通样本做确定性抽样，使总保留比例尽量接近 0.737。
若强天气样本本身已超过目标数量，则全部保留并记录实际比例。索引文件保存筛选
配置、输入清单哈希和最终样本 ID，确保恢复训练时不重新抽样。

该规则是工程近似，不是已确认的论文筛选算法。

## 7. 模型设计

### 7.1 公共接口

```python
@dataclass
class ForecastOutput:
    next_history: torch.Tensor
    prediction: torch.Tensor
    tp_logits: torch.Tensor | None

class FuXiNowcast(nn.Module):
    def forward(
        self,
        history: torch.Tensor,
        step: torch.Tensor,
        hour: torch.Tensor,
        doy: torch.Tensor,
        *,
        return_aux: bool = False,
    ) -> ForecastOutput: ...
```

接口校验 batch、时间帧、通道数、空间尺寸和 dtype。`return_aux=False` 时不执行
TP 分类头，以保持推理路径紧凑。

### 7.2 Full 配置

| 参数 | 值 |
| --- | ---: |
| 输入尺寸 | 768 |
| 历史帧 | 3 |
| 输入通道 | 78 |
| Patch size | 8 |
| Embed dim | 1024 |
| 阶段数 | 4 |
| 每阶段 block 数 | 6 |
| Attention heads | 24 |
| Head dim | 42 |
| GEGLU hidden dim | 2752 |
| TSP kernel | 15 |
| 输出通道 | 8 |
| TP classes | 11 |

每阶段顺序为：6 个时间条件化 block、阶段预测头、与上一局地估计做 ASF。最终
阶段预测经反归一化后作为 `prediction`，并与输入最近两帧局地场形成
`next_history`。

### 7.3 Tiny 配置

Tiny 只缩放容量，不改变模块和数据流：

| 参数 | 值 |
| --- | ---: |
| 输入尺寸 | 64 |
| Patch size | 8 |
| Embed dim | 128 |
| 阶段数 | 4 |
| 每阶段 block 数 | 1 |
| Attention heads | 4 |
| Head dim | 32 |
| GEGLU hidden dim | 256 |
| TSP kernel | 15 |

Tiny 必须在 CPU 上完成前向、反向和一次优化器更新，单项测试不超过 60 秒。

### 7.4 TP 辅助分类头

TP 阈值为：

```text
0.5, 1, 2, 5, 10, 15, 20, 30, 40, 50 mm
```

使用 `torch.bucketize` 形成 11 个互斥类别，分类头输出 `[B,11,H,W]` logits。
该头共享最终阶段特征，但参数独立于 8 通道回归头；不导出到默认推理 ONNX。

## 8. 损失设计

总损失为：

```text
L = 1.00 * L_charbonnier
  + 0.20 * L_balanced_l1
  + 0.10 * L_lpips
  + 0.05 * L_ssim
  + 0.10 * L_focal
  + 0.10 * L_dice
```

### 8.1 论文确定项

- Charbonnier 应用于全部 8 个输出，`epsilon=1e-6`。
- Balanced L1 只用于 TP。
- LPIPS 和 SSIM 只用于 `WS/GS/CR/TP`。
- Focal 和 Dice 用于 TP 分类；Focal `gamma=1.5, alpha=0.25`。
- 所有损失先按 `valid_mask` 排除缺测像素，再按各自定义聚合。

### 8.2 项目默认值

Balanced L1 使用与 TP 分类相同的 11 个区间。每批次统计 bin frequency，在 DDP
rank 间 all-reduce 后以 momentum 0.99 更新 EMA：

```text
weight_k = (1 / max(frequency_k, epsilon)) ** 0.5
```

逐像素绝对误差乘权重后除以有效权重和，避免不同批次改变总体 loss 尺度。EMA
状态进入 checkpoint，恢复训练时不得重置。

LPIPS 对四个变量分别处理：单通道复制为 RGB，裁剪到 `[0,1]` 后映射到
`[-1,1]`，使用冻结的预训练 VGG，四项取平均。权重缺失时训练启动失败并给出缓存
方法，不允许静默使用随机 VGG。

SSIM 使用 11 像素高斯窗口、`data_range=1`，四个变量分别计算后取平均。Dice 对
softmax 概率计算 macro Dice，排除无降水类 0，`epsilon=1e-6`。

## 9. 训练设计

### 9.1 优化器和调度器

| 参数 | 值 | 来源 |
| --- | ---: | --- |
| Optimizer | AdamW | 论文事实 |
| Beta 1 / Beta 2 | 0.9 / 0.95 | 论文事实 |
| Weight decay | 0.1 | 论文事实 |
| Peak LR | `2.5e-4` | 论文事实 |
| Final LR | `5e-6` | 论文事实 |
| Optimizer steps | 30,000 | 论文事实解释 |
| Warmup | 600 steps | 前 2%，论文事实 |
| Per-GPU batch | 1 | 论文事实 |
| Gradient accumulation | 2 | 论文事实 |
| Seed | 2026 | 项目默认值 |
| Precision | BF16 | 项目默认值 |
| Gradient clipping | 不启用 | 论文未说明 |

`30,000` 定义为完成梯度累积后的 optimizer step 数。两张 GPU 时有效 batch 为 4。
warmup 后使用 cosine decay，最后一个 optimizer step 到达 `5e-6`。

### 9.2 设备和分布式

- Full 默认使用 torchrun + DDP，每个进程绑定一个 GPU；
- 自动选择 `cuda` 或 CPU，但 full 配置在 CPU 启动时必须提示不可行，不得假装
  进入正常训练；
- Tiny 测试显式传入 CPU；
- BF16 不可用时由配置决定改用 FP16 或 FP32，并记录实际精度；
- Balanced L1 频率、验证指标和有效样本数必须跨 rank 同步；
- checkpoint 只由 rank 0 原子写入。

### 9.3 Checkpoint 与实验记录

每 500 个 optimizer step 保存可恢复 checkpoint，每 1000 步执行验证。至少保存：

- model、optimizer、scheduler 和 AMP scaler；
- 当前 optimizer/micro step、epoch 和 sampler 状态；
- Python、NumPy、PyTorch 和 CUDA RNG 状态；
- Balanced L1 EMA；
- 完整解析后的配置、Git commit、数据 manifest 哈希和通道 manifest；
- 最佳验证指标和最近一次指标。

保留 `last`、`best` 和最近 3 个周期 checkpoint。输出目录在配置中指定，并加入
Git 忽略规则。

## 10. 滚动推理与评估

滚动接口接收 3 帧局地历史、覆盖全部目标时次的大气引导序列、初始化时间和步数。
每一步执行：

1. 组合当前 3 帧大气与局地输入；
2. 计算 `step/hour/doy`；
3. 预测下一小时局地场；
4. 丢弃最早局地帧并追加预测；
5. 下一步使用相应有效时间的大气引导，不复用上一时次大气场。

支持 1、6、12 步；大气序列必须覆盖 `t+1` 到 `t+steps` 的全部目标时次，超过或
不足覆盖范围时立即报错。即使最后一步之后不再调用模型，也会用最后一帧未来大气
和最后一次预测更新并返回完整 `final_history`。

评估初始化每 3 小时一次。实现指标：

| 变量 | 阈值 |
| --- | --- |
| CR | 30、40、50 dBZ |
| GS | 10.8、13.9、17.2 m/s |
| TP | 1、20、50 mm |

每个阈值计算 CSI、POD、FAR、BIAS。CR 和 TP 在完整网格上评估，GS 只在固定站点
mask 上评估。FSS 使用 `5,11,21,41` 网格窗口；PSD 按论文定义对去均值二维场
做频谱和径向平均。

## 11. ONNX 权重转换与对齐

实现只读工具读取发布 ONNX：

- 输出模型 SHA-256、opset、输入输出、节点和 initializer 清单；
- 提取 `mean/std/const`；
- 将网络 initializer 映射到 PyTorch state dict；
- 对名称、shape 和 dtype 做严格校验，报告所有未映射项；
- 不修改或重写原 ONNX。

辅助 TP 头没有发布权重，保持正常初始化，并从推理对齐比较中排除。

对齐测试使用相同 FP32 输入和时间条件，比较 PyTorch 的 `next_history/prediction`
与 ONNX 两个输出。目标为：

```text
atol = 1e-4
rtol = 1e-4
```

同时报告 max absolute error、mean absolute error 和最差变量。Full 对齐需要足够
内存和 ONNX Runtime，默认标记为 GPU/大内存集成测试，不进入普通 CPU 单测。

## 12. 实施阶段与完成定义

### 阶段 0：文档基线

- 提交根 README 和本文档；
- README 不给出尚不可用的命令；
- 论文事实、ONNX 事实和项目默认值清晰分开。

完成定义：文档链接有效，描述与仓库实际内容一致，`references/` 无变化。

### 阶段 1：工程和数据基础

- 建立 `pyproject.toml`、包、配置和 pytest；
- 实现 schema、通道 manifest、归一化、静态场提取和合成数据；
- 实现 deterministic 样本索引和 paper-like 筛选。

完成定义：CPU 数据测试全部通过，合成 batch 满足公共数据契约。

### 阶段 2：模型与 ONNX 对齐

- 实现 TSP、时间编码、AdaLN block、四阶段主干、预测头和 ASF；
- 实现 full/tiny 配置和权重转换；
- 对齐发布 ONNX 的两个推理输出。

完成定义：tiny CPU 测试通过；full 在具备资源的环境达到数值容差。

### 阶段 3：损失和训练

- 实现 TP 辅助头及六项损失；
- 实现 DDP、BF16、梯度累积、LR 调度、日志和 checkpoint；
- 实现从 checkpoint 可重复恢复。

完成定义：tiny 在 CPU 完成一次更新；full 在 GPU 完成一次更新和恢复训练。

### 阶段 4：滚动和评估

- 实现 1/6/12 步滚动；
- 实现论文阈值指标、FSS 和 PSD；
- 对官方样例执行 ONNX/PyTorch 对比。

完成定义：时间条件和大气场无偏移，合成数据指标测试和官方样例对齐通过。

### 阶段 5：真实数据与科学复现

- 接入获准使用的雷达、站点、HRCLDAS 和 ERA5/FuXi-2.0；
- 核对单位、插值、缺测、样本数和测试期；
- 执行 30,000 step 完整训练并生成论文式评估报告。

完成定义：数据版本可追溯，完整实验可从配置和 checkpoint 重建；结果与论文比较时
同时报告数据和默认策略差异。

## 13. 测试矩阵

### CPU 必测

- 通道缺失、重复、重排和错误单位检查；
- 时间窗口与 lead 选择无越界、无未来泄漏；
- 局地/大气归一化和反归一化；
- 非有限值与有效掩膜；
- TSP 的 ONNX 阈值、严格 `>` 边界、回写到 patch input 和 `15 x 15` 局地窗口；
- ASF 在 gate 0、0.5、1 的端点行为及 raw alpha 梯度；
- AdaLN、GEGLU、辅助分类头的 shape 和梯度；
- 六项损失在全干、强降水和全缺测样例上的有限性；
- tiny 前向、反向、一次 optimizer step 和 checkpoint 恢复；
- 1/6/12 步滚动的历史更新与时间条件。

固定随机种子，单项测试小于 60 秒，不下载外部权重。LPIPS 测试使用注入的轻量
冻结特征网络；真实 VGG 另做可选集成测试。

### GPU/大内存集成测试

- full 单步前向和反向；
- 两进程 DDP 与梯度累积；
- BF16 有限 loss 和 checkpoint 恢复；
- ONNX 权重导入与 FP32 数值对齐；
- 12 小时 `768 x 768` 滚动的显存和耗时。

缺少 GPU 时显式 skip 并输出原因，不让普通 CPU CI 失败。

### 科学验收

仅在真实数据就绪后执行：

- 测试集不筛选；
- 初始化时次与论文一致；
- CR/TP 使用全网格，GS 使用站点 mask；
- 按 lead、变量和阈值输出 CSI/POD/FAR/BIAS；
- 输出 5/10/20/40 km 近似尺度的 FSS 和 PSD；
- 与论文图表比较时附上数据版本、模型 commit、checkpoint 和所有项目默认值。

## 14. 风险与阻塞项

| 风险 | 影响 | 处理 |
| --- | --- | --- |
| 受限训练数据不可用 | 无法复现论文指标 | 先完成工程复现，科学验收保持未完成 |
| Supplementary 未提供 | 筛选和损失参数不唯一 | 使用显式项目默认值并保持可配置 |
| ONNX 不含辅助头 | 无法恢复该头权重 | 按论文新增并从头训练 |
| 静态通道 0 含义未知 | 语义文档不完整 | 保留 ONNX 原值和中性名称 |
| Full 模型约 451M 参数 | 本地 CPU 不可训练 | tiny 做 CPU 验证，full 使用多 GPU |
| LPIPS 预训练权重依赖 | 离线环境可能缺权重 | 训练前显式校验，不静默降级 |
| ERA5 与 FuXi-2.0 分布偏移 | 训练/推理性能下降 | 分别记录来源，严格按有效时间构造输入 |

## 15. 默认假设清单

以下内容必须写入每次实验的解析配置：

- 单步 teacher forcing，而非 12 步反向传播；
- paper-like 筛选规则和种子 2026；
- Balanced L1 使用 11 个 TP bin、EMA 0.99、指数 0.5；
- LPIPS 单变量复制 RGB；
- Dice 排除无降水类；
- 30,000 表示 optimizer step；
- BF16 为 full 默认精度；
- 不启用梯度裁剪、标签平滑或额外正则；
- 静态场直接从发布 ONNX 提取；
- 推理结构以 ONNX 为最终裁决依据。

获得作者补充材料或训练源码后，应逐项更新这些假设；任何改变都通过新配置版本
实现，不覆盖既有实验配置和结果。
