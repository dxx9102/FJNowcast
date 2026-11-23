# FJNowcast

FJNowcast 用于复现论文 **Environment-conditioned deep learning for severe
convection nowcasting** 中提出的 FuXi-Nowcast 模型及其训练流程。项目当前处于
“参考材料分析与复现设计”阶段：仓库内已有论文、官方推理脚本和发布的 ONNX
权重，但**尚未实现可运行的 PyTorch 训练代码**。

详细的技术结论、实施阶段和验收标准见
[训练代码复现规划](docs/REPRODUCTION_PLAN.md)。

## 当前状态

| 工作项 | 状态 | 说明 |
| --- | --- | --- |
| 论文方法与训练参数整理 | 已完成 | 已整理数据、网络、损失和优化器信息 |
| ONNX 接口与结构解析 | 已完成 | 已核对输入输出、主要层配置和静态场 |
| 标准数据管线 | 未实现 | 等待建立统一 schema、归一化和数据适配器 |
| PyTorch 模型 | 未实现 | 计划同时提供 full 和 tiny 两种同构配置 |
| 训练损失 | 未实现 | 包括回归、感知、结构和 TP 分类损失 |
| 分布式训练 | 未实现 | 目标为 DDP、BF16、梯度累积和断点恢复 |
| 评估与 12 小时滚动 | 未实现 | 计划实现 CSI、FSS、PSD 等论文指标 |
| ONNX 权重转换与数值对齐 | 未实现 | 目标 FP32 `atol=1e-4, rtol=1e-4` |

状态表描述的是本仓库自身的实现进度，不代表论文作者发布物的完整性。

## 参考材料

本地参考材料位于 `references/`，该目录已被 Git 忽略，不会随本仓库提交：

```text
references/
├── s41612-026-01558-7_reference.pdf
└── FuXi_Nowcast_model/
    ├── model_code/
    │   ├── inference.py
    │   ├── model.onnx
    │   ├── README.md
    │   └── run.sh
    └── running_code/
        ├── data_util.py
        ├── inference.py
        ├── README.md
        ├── requirements.txt
        └── sample_data.tar.gz
```

- `s41612-026-01558-7_reference.pdf`：论文主文，是训练目标、数据和损失设计的
  主要依据。
- `model_code/model.onnx`：约 1.96 GB 的单步推理模型，是还原推理网络结构和
  数值行为的最终依据。
- `model_code/inference.py`：针对发布模型和样例 NetCDF 的精简滚动推理脚本。
- `running_code/`：更通用但不完整的推理代码，仅作为接口和数据流参考。

参考材料保持只读。复现代码不会直接修改论文、ONNX、样例数据或官方脚本。

## 已确认的模型接口

发布模型接收以下 FP32 输入：

| 名称 | 形状 | 含义 |
| --- | --- | --- |
| `input` | `[B, 3, 78, 768, 768]` | 3 个逐小时时次，70 个大气变量和 8 个局地变量 |
| `step` | `[B]` | 从 0 开始的滚动预报步 |
| `hour` | `[B]` | 有效时次小时除以 24 |
| `doy` | `[B]` | 年积日除以 365，最大截断为 365 |

ONNX 实际包含两个输出：更新后的局地历史
`[B, 3, 8, 768, 768]`，以及下一小时预报
`[B, 1, 8, 768, 768]`。局地变量固定为：

```text
t2m, q2m, u10m, v10m, ws, gs, cr, tp
```

论文规模模型约有 451M 可训练参数。论文报告使用两张 A100、每卡 batch size 1、
梯度累积 2 次训练 30,000 次迭代，耗时约 24 小时。CPU 环境只用于 tiny
同构模型、模块单测和单步训练冒烟测试，不能承担论文规模训练。

## 数据限制

论文训练使用 2019--2023 年 4--9 月的以下数据：

- ERA5 的 70 个大气变量，推理时替换为相同有效时间的 FuXi-2.0 预报；
- 雷达组合反射率；
- 1300 余个地面站的风速和阵风；
- HRCLDAS 的地表分析变量；
- 静态场。

其中雷达、站点和 HRCLDAS 数据受许可限制，当前仓库不包含这些多年训练数据。
因此，在数据获得并完成来源核验以前，本项目只能验收网络结构、数据契约、合成
数据训练和 ONNX 数值对齐，不能声称复现论文中的业务评分。

计划中的标准数据接口为：

```text
atmosphere(time, channel=70, lat, lon)
local(time, channel=8, lat, lon)
static(channel=2, lat, lon)
```

原始数据路径、区域、统计量和输出位置都将通过配置传入，代码中不会硬编码。

## 已知参考代码问题

参考代码不能直接作为训练工程使用，当前已确认的问题包括：

1. `model_code/run.sh` 和同目录 README 假定存在
   `model_code/sample_data.tar.gz`，实际样例压缩包位于 `running_code/`。
2. `running_code/inference.py` 调用了 `load_zarr(...)`，但同目录
   `data_util.py` 没有定义该函数。
3. 通用推理脚本依赖输入拆分方式来匹配 8 通道输出；若直接传入 78 通道数据，
   其保存坐标逻辑并不成立。
4. 发布 ONNX 只包含推理分支，不包含论文训练时使用的 11 类 TP 辅助分类头和
   损失函数。

这些问题只在本项目文档中记录，不会通过修改 `references/` 来修补。

## 预期工程入口

以下结构和命令属于实施目标，**当前尚不可运行**：

```text
configs/                  # full、tiny、数据和训练配置
src/fjnowcast/data/       # schema、归一化、样本和来源适配器
src/fjnowcast/models/     # TSP、Swin/AdaLN、ASF 和预测头
src/fjnowcast/losses/     # 六项训练损失
src/fjnowcast/train.py    # DDP/BF16 训练入口
src/fjnowcast/evaluate.py # 滚动推理和论文指标
tests/                    # CPU 单元测试与冒烟测试
```

```powershell
# 实现完成后的预期形式，不是当前可用命令
python -m fjnowcast.train --config configs/train/paper.yaml
python -m fjnowcast.train --config configs/train/tiny.yaml
python -m fjnowcast.evaluate --config configs/eval/paper.yaml
```

## 复现原则

- 论文主文与 ONNX 冲突时，推理网络和数值行为以发布 ONNX 为准。
- 训练专用分支和损失以论文为准；主文未公开的参数使用可配置的项目默认值。
- 每项结论标注为“论文事实”“ONNX 事实”或“项目默认值”，不把反推结果当作
  作者声明。
- 所有自动化测试必须可在 CPU 上运行；完整模型 GPU 测试显式检查运行条件。
- 合成数据只用于工程验证，不用于天气预报结论或论文精度声明。

## 引用与许可

- 论文：*Environment-conditioned deep learning for severe convection
  nowcasting*, npj Climate and Atmospheric Science (2026),
  [DOI: 10.1038/s41612-026-01558-7](https://doi.org/10.1038/s41612-026-01558-7)。
- 作者发布物：Zhu, Z., *FuXi-Nowcast* (2026),
  [Zenodo: 10.5281/zenodo.19911638](https://doi.org/10.5281/zenodo.19911638)。

论文正文标注为 CC BY-NC-ND 4.0。代码、模型和数据是否允许复制、修改、再分发
或商用，应分别以其发布页面和数据提供方的许可为准；不要默认论文许可自动覆盖
模型、代码或受限气象数据。
