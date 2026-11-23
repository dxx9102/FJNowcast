# AGENTS.md

## 1. 职责分工
- **sol（主 Agent）**：负责项目整体规划设计、任务拆分下发、最终代码审核，全部在主对话中进行。
- **luna（子代理）**：只负责实际代码开发与自测，不决策架构；任务歧义须返回询问，不得自行假设。
- 流程：`sol 设计拆任务 → luna 开发自测 → sol 审核 → 通过合并 / 退回修改`

## 2. 测试验证（CPU 端）
- 默认开发设备**无独显**，所有测试必须能在 CPU 上跑通。
- 禁止硬编码 `cuda`；设备统一参数化：`torch.device("cuda" if torch.cuda.is_available() else "cpu")`，测试中显式用 CPU。
- 控制测试规模（单测 < 60s），固定随机种子保证可复现。
- GPU 强依赖功能须显式检查并报错，在交付说明中注明。

## 3. 代码规范
- 遵循 PEP 8，公开接口写类型注解；命名清晰，禁用 `tmp2` 之类无意义命名。
- 模块职责单一（单文件 < 500 行），配置与代码分离，禁止硬编码路径/密钥。
- 关键逻辑有注释或 docstring；新功能必配单测，修 bug 必配回归测试。

## 4. 交付自查
- [ ] 符合任务接口约定与验收标准
- [ ] 测试在 CPU 环境全部通过
- [ ] 无 GPU/路径/密钥硬编码
- [ ] 附简要变更说明

## 5. Python 虚拟环境管理
- 本项目的 Python 虚拟环境统一使用 Conda 管理；禁止使用 `venv`、`virtualenv`、Poetry 或其他工具创建并维护项目环境。
- 开始开发、运行脚本或执行测试前，先激活项目对应的 Conda 环境：`conda activate <environment-name>`。
- 新建环境时使用 `conda create -n <environment-name> python=<version>`，并在环境中安装项目依赖；不要将依赖安装到 Conda 的 `base` 环境。
- 新增、升级或移除依赖后，及时更新并提交项目的 Conda 环境定义文件（如 `environment.yml`）；依赖安装优先使用 `conda install`，仅在 Conda 未提供所需包时使用环境内的 `pip install`。
- 所有文档、脚本和自动化命令均应假设调用者已激活 Conda 环境，不应依赖系统 Python 或用户目录中的全局包。
