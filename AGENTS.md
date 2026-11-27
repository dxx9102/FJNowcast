# AGENTS.md

## 1. 职责分工
- **sol（主 Agent）**：负责项目整体规划设计、任务拆分下发、最终代码审核，全部在主对话中进行。
- **luna（子代理）**：只负责实际代码开发与自测，不决策架构；任务歧义须返回询问，不得自行假设。
- 流程：`sol 设计拆任务 → luna 开发自测 → sol 审核 → 通过合并 / 退回修改`

## 2. 测试验证
- 项目在使用 Slurm 作业调度的超算集群上开发；登录节点上的快速检查和单元测试必须能在 CPU 上跑通。
- 禁止硬编码 `cuda`；设备统一参数化：`torch.device("cuda" if torch.cuda.is_available() else "cpu")`，测试中显式用 CPU。
- 控制测试规模（单测 < 60s），固定随机种子保证可复现。
- GPU 强依赖的训练、推理或验证任务通过 `yhbatch` 提交；代理可准备作业脚本和完整提交命令，但不得自动执行 `yhbatch`、`sbatch` 或其他提交命令，必须由人工手动提交。
- GPU 强依赖功能须显式检查并报错，并在交付说明中注明所需 GPU 资源和建议的手动提交命令。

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
- 本项目统一使用位于 `/HOME/cmafj_klli/cmafj_klli_1/HDD_POOL/dx/envs/fjnowcast` 的、由 `conda-pack` 打包并解包的 Python 环境；禁止改用系统 Python、`venv`、`virtualenv`、Poetry 或其他环境管理工具。
- 开始开发、运行脚本或执行测试前，必须激活该环境：`source /HOME/cmafj_klli/cmafj_klli_1/HDD_POOL/dx/envs/fjnowcast/bin/activate`。
- yhbatch 脚本中不得在 `source` 上述打包环境之前启用 `set -u`（也不要直接使用含 `-u` 的 `set -euo pipefail`），否则 `activate` 可能因访问未定义的 `CONDA_PREFIX` 等变量而退出；应先执行 `source`，成功后再启用 `set -u`，例如开头使用 `set -eo pipefail`、`source .../bin/activate`、`set -u`。
- 不使用 `conda activate`、`conda create` 或 Conda 的 `base` 环境管理本项目依赖；依赖变更须在该环境的来源环境中完成并重新执行 `conda-pack`，再更新此处的已解包环境。
- 所有文档、脚本和自动化命令均应假设调用者已按上述命令激活环境，不应依赖系统 Python 或用户目录中的全局包。
