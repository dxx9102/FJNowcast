# FJNowcast

FJNowcast 是论文 *Environment-conditioned deep learning for severe convection
nowcasting* 的工程复现骨架。仓库包含阶段 1--4 的工程组件和 tiny/合成数据冒烟：统一
数据契约、tiny/full 同构 PyTorch 模型、六项训练损失、训练与 checkpoint 工具、滚动
推理、阈值指标/FSS/PSD，以及只读 ONNX inspection/mapping/alignment 工具。

这不是论文科学结果复现的声明。论文使用的多年雷达、站点、HRCLDAS 和 ERA5/FuXi-2.0
数据受限，当前仓库没有这些数据，因此阶段 5（真实数据训练和论文指标比较）未实施。

## 当前状态

| 阶段/工作项 | 状态 | 说明 |
| --- | --- | --- |
| 阶段 1：数据与工程基础 | 工程组件已实现 | `NowcastBatch`、基于官方样例的 70+8 通道 manifest、归一化/mask、合成 store、标准 Zarr lazy loader、确定性索引和 ONNX 静态场提取 |
| 阶段 2：模型与 ONNX 工具 | tiny 工程冒烟 | TSP、时间编码、AdaLN/GEGLU attention、四阶段头、ASF、TP aux head、full/tiny 配置；full GPU 和官方数值对齐未完成 |
| 阶段 3：损失与训练 | tiny/合成工程冒烟 | 六项损失、Balanced L1 EMA/DDP sync、精度/累积/调度、原子 checkpoint 和 RNG 恢复；完整真实数据训练与 GPU 恢复未验证 |
| 阶段 4：滚动与评估 | 合成工程验证 | 1/6/12 步滚动、CSI/POD/FAR/BIAS、FSS、PSD、站点 mask 接口和评估 CLI；官方 ONNX 数值对齐未完成 |
| 阶段 5：真实数据与科学复现 | 未实施 | 受限数据缺失，不宣称完成 |
| 发布 ONNX full 数值对齐 | 未在本环境完成 | 采用显式 mapping spec 和严格报告，不能可靠映射时不会猜测或声称对齐 |
| GPU/full 验证 | 未在本环境完成 | full 在 CPU 启动时明确拒绝；GPU/大内存测试属于集成测试 |

## 文档

- [训练指南](docs/TRAINING.md)：训练数据准备、模型参数配置、训练、断点续训与模型评估。

## 安装

项目统一使用预先解包的 `conda-pack` 环境。开始运行前激活：

```sh
source /HOME/cmafj_klli/cmafj_klli_1/HDD_POOL/dx/envs/fjnowcast/bin/activate
```

CPU 安装不需要 CUDA。GPU 用户应按目标驱动安装匹配的 PyTorch 和 ONNX Runtime；代码
不会硬编码 CUDA 版本或路径。

## CPU 冒烟命令

下面命令使用固定种子的合成数据，不下载权重，也不代表天气预报精度：

```powershell
python -m fjnowcast.train --config configs/train/tiny.yaml --synthetic --steps 1
python -m fjnowcast.evaluate --config configs/eval/paper.yaml --override model=tiny --override device=cpu --synthetic --steps 1
pytest -q
ruff check src tests
```

`configs/train/paper.yaml` 的 full 配置需要 CUDA；在 CPU 上启动会直接报告不可行，
不会假装执行论文规模训练。默认 full 训练的 LPIPS 项还要求调用方显式注入已验证的
冻结特征网络/权重，不能静默使用随机 VGG。

训练步数按 optimizer step 解释；例如 `gradient_accumulation: 2` 时每个 step 会执行
两个 micro-step，调度器只前进一步。`--resume outputs/checkpoints/last.pt` 会恢复模型、
优化器、调度器、AMP、随机数、Balanced L1 EMA 和步数计数器。

## 工程接口

数据标准契约是：

```text
atmosphere(time, channel=70, lat, lon)
local(time, channel=8, lat, lon)
static(channel=2, lat, lon)
```

局地通道顺序固定为 `t2m,q2m,u10m,v10m,ws,gs,cr,tp`。训练批次由
`fjnowcast.data.NowcastBatch` 表示：`history [B,3,78,H,W]`、`target [B,1,8,H,W]`、
`tp_class [B,H,W]`、三个 float32 时间条件和可广播 bool `valid_mask`。

模型公共接口为：

```python
from fjnowcast.models import FuXiNowcast, tiny_config

model = FuXiNowcast(tiny_config())
output = model(history, step, hour, doy, return_aux=False)
```

标准 Zarr 的大气值以物理单位存储，由训练数据管线先按配置统计量标准化；环境 TP
输入单位为毫米，使用 `log(1 + max(TP, 0))` 后再标准化。模型公共接口接收已标准化的
大气 70 通道和物理量局地 8 通道；局地通道在模型内部标准化。输出的 `prediction` 和
经过 TSP 整理、反标准化的局地 `next_history` 均为物理量。滚动推理直接使用模型返回的
`next_history`，不能从原始历史帧和预测值重建。
`ForecastOutput` 包含 `next_history [B,3,8,H,W]`、`prediction [B,1,8,H,W]` 和可选
`tp_logits [B,11,H,W]`。`return_aux=False` 不执行 TP 辅助头。full 配置遵循发布 ONNX
的 `[B,3,78,768,768]` 输入和两个推理输出形状；tiny 仅缩放容量和空间尺寸。

`fjnowcast.onnx_tools` 只读 ONNX，能够记录 SHA-256、I/O、节点和 initializer，按显式
名称提取数组，并对 mapping 的名称、shape、dtype 和所有未映射项做严格报告。发布图的
实际 initializer 命名和结构未能在本环境完成可靠全量映射时，报告会保留 limitation，
不会伪称 full 对齐完成。静态场工具使用中性名称 `static_continuous_0` 和
`land_sea_mask`，不猜测通道 0 的物理含义。

## 数据限制与复现边界

论文模型接收 70 个大气通道和 8 个局地通道，历史为连续三帧，最长滚动 12 小时。
`configs/data/atmosphere_manifest.json` 目前记录的是历史旧版样例来源；不能据此声称
manifest 已从新版样例生成。新版样例可通过下方 `inspect_sample_channels` 示例核对并生成
manifest。它的 `data` 变量维度为
`(time=9, channel=78, lat=768, lon=768)`：前 70 个通道是大气输入，后 8 个依次为
`t2m,q2m,u10m,v10m,ws,gs,cr,tp`。大气通道中的 `t2m`、`u10m`、`v10m` 和 `tp` 与局地
通道同名；它们由位置和出现次数区分，不能按名称全局删除或去重。缺失、额外通道、错误顺序
或错误的同名变量次数都会报错。局地归一化使用发布 initializer 中记录的统计量；大气 TP 使用
`log(1 + max(TP,0))` 后再 z-score。训练管线对 NaN 置零、按图中范围裁切 Inf，并保留
finite 有效 mask。

大气原始值使用物理单位，其中 TP 是毫米。训练统计可显式来自新版 ONNX 图：配置
`normalization.onnx_path` 后，程序按 initializer 名称 `v96583` 和 `v96585` 提取
78 通道统计并使用前 70 通道；此选项与显式均值/标准差配置互斥。也可继续使用显式
NetCDF、JSON、YAML 或 NPZ 统计文件。默认配置保持 `null`，不依赖 Git 忽略的
`references/` 目录。样例只提供 9 个时次，不是标准 Zarr 训练集。

```python
from fjnowcast.data import inspect_sample_channels

manifest = inspect_sample_channels(
    "references/FuXi_Nowcast_v2/running_data/sample_data/input.nc"
)
manifest.save("configs/data/atmosphere_manifest.json")
```

滚动接口第一次直接使用 `[B,3,78,H,W]` 历史；之后环境窗口每步前移一帧，局地三帧状态
直接取模型返回的 TSP 整理后 `next_history`。`atmosphere` 参数须提供从
`start_time + 1h` 开始的至少 `steps` 帧序列；不足时立即报错。最终 `final_history` 使用
最后一帧未来大气与最后一步模型 history。

标准 Zarr 训练路径只读取一个窗口所需的动态帧。它严格校验
`atmosphere(time,70,lat,lon)`、`local(time,8,lat,lon)` 和 `static(2,lat,lon)`，按
manifest 重排大气通道，并在训练启动时把 finite 的 static 字段复制到未包装模型的
`const` buffer（DDP 包装前）。static 源中的非有限值按显式 loader 策略替换为零，
同时保留 `static_valid_mask`；大气/局地动态非有限值也会进入 `valid_mask`。

合成数据只用于契约、梯度、checkpoint、时间条件和评估工具验证。它不用于论文业务
评分、科学结论或精度声明。`references/` 是外部只读材料并保持 Git 忽略；本项目不会
修改论文、ONNX、样例数据或官方脚本。

## 目录

```text
configs/                  # data、model、train、eval YAML
src/fjnowcast/data/       # schema、manifest、normalization、synthetic、static
src/fjnowcast/models/     # TSP、AdaLN/GEGLU、ASF、FuXiNowcast
src/fjnowcast/losses/     # 六项损失和 Balanced L1 EMA
src/fjnowcast/train.py    # 训练 CLI
src/fjnowcast/evaluate.py # 合成评估 CLI
src/fjnowcast/rollout.py  # 1/6/12 步滚动
src/fjnowcast/onnx_tools.py
tests/                    # CPU 单测和 tiny 集成冒烟
```

## 参考与许可

- 论文：*Environment-conditioned deep learning for severe convection nowcasting*, npj
  Climate and Atmospheric Science (2026), [DOI](https://doi.org/10.1038/s41612-026-01558-7)。
- 作者发布物：Zhu, Z., *FuXi-Nowcast* (2026),
  [Zenodo](https://doi.org/10.5281/zenodo.19911638)。

论文正文标注为 CC BY-NC-ND 4.0。代码、模型和受限气象数据的复制、修改、再分发和商用
权限分别以其发布页面和数据提供方许可为准。
