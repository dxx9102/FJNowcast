# FJNowcast 训练指南

本文说明如何使用本仓库完成工程训练验证和标准 Zarr 数据训练。项目当前提供两种路径：

- 合成数据路径用于在 CPU 或小规模环境验证数据流、模型、损失、checkpoint 和评估工具。
- 标准 Zarr 路径用于真实数据训练。它会严格校验数据契约、通道顺序、网格、归一化统计量和采样索引。

请勿将合成数据结果视为天气预报精度或论文科学结果。`full` 模型需要 CUDA；CPU 上仅应使用 `tiny` 配置进行冒烟验证。

## 1. 环境与快速验证

项目使用预先解包的 `conda-pack` 环境。在仓库根目录激活环境：

```sh
source /HOME/cmafj_klli/cmafj_klli_1/HDD_POOL/dx/envs/fjnowcast/bin/activate

# 在 CPU 上完成一个确定性的训练步骤并写入 checkpoint。
python -m fjnowcast.train --config configs/train/tiny.yaml --synthetic --steps 1
```

`--steps` 表示 optimizer step 数，而不是 micro-step 数。设置
`gradient_accumulation: 2` 时，每个 optimizer step 会运行两个 micro-step。

## 2. 训练数据准备

### 2.1 标准 Zarr 数据契约

真实训练使用一个只读 Zarr group，至少应包含以下数组：

```text
atmosphere(time, channel=70, lat, lon)
local(time, channel=8, lat, lon)
static(channel=2, lat, lon)
```

动态数组应使用适合按时间窗口读取的 chunk。`time` 必须是严格递增、无重复的 UTC 整点序列，间隔为一小时。一个训练窗口需要 15 个连续时次：三个历史帧和覆盖 12 个可能预报步长的后续帧。

`local` 的通道及顺序必须严格为：

```text
t2m, q2m, u10m, v10m, ws, gs, cr, tp
```

`atmosphere` 必须有 70 个通道，并与 `configs/data/atmosphere_manifest.json` 中的 manifest 完全匹配。源数据的通道坐标可以是不同顺序，加载器会按 manifest 重排；缺失、额外或重复通道会导致训练在启动时失败。`static` 的两个通道和动态数组必须共享相同的空间网格。

Zarr 根属性或 `metadata` 属性中还必须有以下非空溯源字段：

```text
source, units, interpolation_method, time_range, spatial_range, conversion_version
```

默认完整网格为 `768 x 768`，纬度从 36.68 到 29.01（降序），经度从 114.67 到 122.34（升序），分辨率均为 0.01 度。数据坐标必须与 `configs/data/default.yaml` 的 `grid` 配置精确匹配。

### 2.2 通道 manifest 与归一化

仓库已提供从官方样例提取的 manifest。若使用其他经确认兼容的样例重新生成 manifest，可运行：

```python
from fjnowcast.data import inspect_sample_channels

manifest = inspect_sample_channels("path/to/input.nc")
manifest.save("configs/data/atmosphere_manifest.json")
```

真实训练需要 70 个大气通道的均值和标准差。可以从发布 v2 ONNX 图按显式名称读取 78 通道 initializer 统计，再使用前 70 个大气通道：

```yaml
normalization:
  onnx_path: references/FuXi_Nowcast_v2/running_data/model.onnx
  atmosphere_mean: null
  atmosphere_std: null
```

`normalization.onnx_path` 与显式均值/标准差配置互斥。也支持 NetCDF 均值/标准差文件对，以及包含 `mean` 和 `scale`（或 `std`）的 JSON、YAML 或 NPZ 文件。大气原始 TP 的单位必须是毫米，先按 `log(1 + max(TP, 0))` 变换，再按通道 z-score；其他大气通道直接 z-score。训练数据中的大气数组保留物理单位，归一化在数据管线执行。局地通道默认统计量见 `normalization.local`。

同时配置实际 Zarr 路径：

```yaml
# configs/data/default.yaml 的关键字段示例
paths:
  input_store: /data/fjnowcast/standard.zarr
normalization:
  onnx_path: null  # 可选择 ONNX v2 图统计；与下方两项互斥
  atmosphere_mean: /data/fjnowcast/mean_era5.nc
  atmosphere_std: /data/fjnowcast/std_era5.nc
```

训练加载器会将非有限的局地动态值置零，并通过有效掩码将相应目标像素排除在损失外；静态场的非有限值也会置零。不要在预处理时静默删除这些时次或更改通道含义。

模型接口接收已经标准化的大气 70 通道和物理量局地 8 通道。训练 Zarr 的大气数组仍保存物理单位，标准化由数据管线执行；局地值在模型内部标准化。推理时必须保留模型返回的 `next_history`：它包含 TSP 整理过并反标准化的局地滚动历史，不能用原始局地帧和预测拼接替代。

### 2.3 样本筛选

`sample_filter` 控制训练窗口的选择：

- `mode: none`：使用所有合法窗口。
- `mode: paper_like`：保留所有强天气窗口，并对其他窗口作确定性抽样，使保留比例尽量接近 `target_fraction`（默认 0.737）。

可选的 `sample_filter.index_path` 可保存样本索引，之后恢复或重跑时会校验输入数据指纹、manifest、筛选模式和随机种子。建议为每个数据版本单独保存该文件。

## 3. 模型与训练参数配置

训练配置位于 `configs/train/`，模型配置位于 `configs/model/`，数据配置位于 `configs/data/`。训练配置中的 `model` 和 `data` 分别选择模型名及数据 YAML。

`tiny` 使用 64 x 64 输入、128 维嵌入和每阶段一个 block，适合 CPU 冒烟验证。`full` 使用 768 x 768 输入、1024 维嵌入和每阶段六个 block，训练入口会拒绝在 CPU 上启动它。

常用训练字段如下：

| 配置路径 | 作用 |
| --- | --- |
| `device` | `cpu`、`cuda` 或 `auto`；`auto` 优先选择可用 CUDA。 |
| `precision` | `fp32`、`bf16` 或 `fp16`；非 CUDA 环境会使用 `fp32`。 |
| `optimizer` | 仅支持 `AdamW`；配置学习率、betas、权重衰减、warmup 和总步数。 |
| `gradient_accumulation` | 每个 optimizer step 累积的 micro-step 数。 |
| `checkpoint` | checkpoint 输出目录、保存/验证间隔、保留数量和最优指标方向。 |
| `loss` | 六项损失的权重，以及 Balanced L1 EMA 参数。 |

`configs/train/paper.yaml` 的默认值为 AdamW、`lr: 2.5e-4`、`betas: [0.9, 0.95]`、`weight_decay: 0.1`、600 步 warmup、30,000 个 optimizer step 和 2 次梯度累积。其 LPIPS 权重默认启用，因此必须将 `loss.lpips_weights` 设置为已验证的本地预训练权重路径；项目不会下载或静默使用随机 VGG 权重。

### 3.1 准备 LPIPS/VGG 权重

当 `loss.lpips_backend: lpips`（`paper.yaml` 的默认值）且 `loss.lpips_weight` 非零时，训练入口不会下载模型参数。它使用本地 `loss.lpips_weights` 文件严格加载完整的 LPIPS-VGG state dict；该文件必须同时包含 ImageNet 预训练 VGG 特征网络和 LPIPS 各层线性校准层的参数。仅将 torchvision 下载的裸 VGG-16 checkpoint（例如 `vgg16-397923af.pth`）填入该字段会因缺少 LPIPS 线性层参数而加载失败。

在一台允许联网的机器上，先创建与训练环境兼容的 Conda 环境并安装可选依赖，然后执行：

```powershell
pip install "lpips>=0.1.4" "torchvision>=0.16"
New-Item -ItemType Directory -Force weights | Out-Null
python -c "import lpips, torch; model = lpips.LPIPS(net='vgg', pretrained=True, pnet_rand=False, spatial=True); torch.save(model.state_dict(), 'weights/lpips-vgg-full.pt')"
```

其中 `pnet_rand=False` 会使 torchvision 下载 ImageNet 预训练 VGG-16；未设置 `TORCH_HOME` 时，其默认缓存通常为用户缓存目录下的 `torch/hub/checkpoints/vgg16-397923af.pth`。`lpips-vgg-full.pt` 才是需要转移到离线训练机器的完整 checkpoint。生成 checkpoint 的 `lpips` 版本应与训练环境一致，以避免 state dict 键或结构不匹配。项目运行环境按 AGENTS.md 使用打包环境；依赖变更需在该环境的来源环境中完成并重新打包。

将完整 checkpoint 放到训练机器上的任意可访问目录，并在训练配置中配置路径。相对路径按照启动训练进程时的当前工作目录解析；长期实验建议使用绝对路径：

```yaml
loss:
  lpips_weight: 0.1
  lpips_backend: lpips
  lpips_weights: weights/lpips-vgg-full.pt
```

命令行可使用重复的 `--override key=value` 覆盖已有键，支持点号访问嵌套键。例如：

```powershell
python -m fjnowcast.train --config configs/train/tiny.yaml --synthetic --steps 4 --override optimizer.lr=0.0001
```

覆盖只能修改配置中已存在的键；路径、统计量和实验输出目录应写入版本化的 YAML 配置，而不是依赖临时命令行参数。

## 4. 模型训练

### 4.1 合成数据训练

以下命令不读取真实数据，适用于安装、前向/反向传播、损失和 checkpoint 的工程验证：

```powershell
python -m fjnowcast.train --config configs/train/tiny.yaml --synthetic --steps 4
```

默认 checkpoint 目录为 `outputs/checkpoints`。训练会写入最近 checkpoint、按配置保留的周期 checkpoint；在验证间隔得到更优 `validation_metric` 时还会写入 `best.pt`。

### 4.2 标准 Zarr 训练

完成第 2 节的数据配置后，移除 `--synthetic` 即可使用标准 Zarr loader：

```powershell
python -m fjnowcast.train --config configs/train/paper.yaml
```

单机多 GPU 使用 `torchrun` 启动。每个进程绑定一个 GPU，训练会在 CUDA 下使用 DDP：

```powershell
torchrun --standalone --nproc_per_node=2 -m fjnowcast.train --config configs/train/paper.yaml
```

真实训练开始前会校验输入 store、网格、通道、统计量和静态场；任一校验失败应先修正数据或 YAML，不应绕过检查。训练使用单步 teacher forcing：每个 15 帧窗口会确定性地选择 `0` 到 `11` 的一个 lead，目标是下一小时局地场。

### 4.3 断点续训

使用完整 checkpoint 恢复模型、优化器、学习率调度器、AMP scaler、随机数状态、Balanced L1 EMA 及采样器状态：

```powershell
python -m fjnowcast.train --config configs/train/paper.yaml --resume outputs/checkpoints/last.pt
```

真实数据续训还会比对 checkpoint 内的 manifest hash 与当前输入数据；不一致时会终止，避免在改变通道契约的数据上继续训练。

## 5. 模型评估

训练过程中的 `validation_metric` 是当前训练批次 `total` 损失在 `checkpoint.validation_interval` 时的记录，并非独立验证集评估。若需可靠的模型选择，应以独立数据、独立样本索引和固定评估方案扩展该流程。

当前 CLI 仅实现合成数据评估，用于工程验证。它会进行 1 至 12 步滚动预报，输出 CR、GS、TP 的 CSI/POD/FAR/BIAS、FSS 和 PSD，并将 JSON 写入 `paths.output_dir`：

```powershell
python -m fjnowcast.evaluate --config configs/eval/paper.yaml --override model=tiny --override device=cpu --synthetic --steps 1
```

评估训练产物时传入 checkpoint：

```powershell
python -m fjnowcast.evaluate --config configs/eval/paper.yaml --override model=tiny --override device=cpu --synthetic --steps 12 --checkpoint outputs/checkpoints/last.pt
```

GS 指标可通过 `--station-mask path/to/mask.npy`（或 `.pt`/`.pth`）指定站点掩码，其形状必须与模型空间尺寸一致。真实数据的三小时初始化目录、真实滚动样本和独立评估 loader 尚未实现；因此，不带 `--synthetic` 的评估会明确报错，不能据此宣称完成真实数据或论文指标复现。

## 6. 训练前检查清单

- Conda 环境已激活，且 `python -m fjnowcast.train` 能导入项目。
- Zarr 数组、UTC 时间坐标、空间坐标、通道坐标和必填 metadata 均满足第 2 节契约。
- `atmosphere_manifest.json` 与数据源通道一致，且已显式配置 70 通道的大气均值和标准差。
- `full` 训练在 CUDA 环境执行；启用 LPIPS 时已提供有效的冻结预训练权重。
- checkpoint 和评估输出目录不与其他实验混用，并记录数据版本、配置和 checkpoint 路径。
