# ProPO-VOI（代码骨架 + 逻辑级校验）

本仓库当前侧重于把 `plan.md` 里的 **ProPO-VOI 主方法**与 **各 baseline 的数据处理管线**补齐为**可运行、可测试**的最小实现：不依赖外部模型权重、不自动下载数据集，支持在本地反复做代码/逻辑层面的完整校验。

## macOS 注意事项（重要）

- **如果你当前是 macOS：不要下载数据集和模型权重。**
- 本仓库默认只提供：代码实现 + 小型 toy 环境 + 单元测试（逻辑校验）。
- 需要完整复现实验（Spider/BIRD/WebArena/WorkArena++ + LLM/策略网络权重）时，请在合适的 Linux/服务器环境自行准备数据与权重，并在此代码骨架上接入。

## 快速开始（无需安装依赖）

要求：Python 3.10+（本地仅使用标准库）。

- 运行全部逻辑校验（推荐）：
  - `python3 -m propo_voi test`
  - 或 `python3 -m unittest discover -s tests -v`
  - 或一键校验（compile + tests + rollout + data fixtures）：`python3 scripts/verify_all.py`

- 跑一次 toy 环境 rollout，并验证 batch builder（PPO/GRPO）可用：
  - `python3 -m propo_voi rollout --algo propo_voi --episodes 3 --probe-cost 0.1 --seed 0`
  - `python3 -m propo_voi rollout --algo propo --threshold 0.9`
  - `python3 -m propo_voi rollout --algo react`

- 训练闭环（toy 环境，tabular PPO/GRPO，无需任何依赖/下载）：
  - `python3 -m propo_voi train --algo ppo --iterations 60 --episodes-per-iter 128 --probe-cost 0.1`
  - `python3 -m propo_voi train --algo grpo --iterations 60 --episodes-per-iter 128 --probe-cost 0.1`
  - 默认会把训练曲线/评估/单测报告写到 `runs/`；如需关闭落盘：追加 `--no-log`

### 训练后的验证与监控（runs/ 目录）

一次 `train` 会生成一个 run 目录（可用 `--runs-root` / `--run-name` 控制），典型内容：
- `meta.json` / `config.json`：环境信息与训练参数快照
- `train_metrics.jsonl` / `train_summary.json`：训练曲线与起止汇总
- `eval.json`：训练后验证（toy 环境 held-out seed）
- `checkpoints/*.json`：tabular policy/value 的 checkpoint
- `tests.json` + `tests_*.txt`：训练后单元测试的机器可读报告与输出捕获

也可以单独生成测试报告：
- `python3 -m propo_voi test --report /tmp/tests.json --capture-output`

## Text-to-SQL（Spider/BIRD）真实任务跑通与记录（需本地数据）

说明：本仓库**不下载** Spider/BIRD 数据与 sqlite 数据库；你需要把数据放到本地，然后用下面命令跑通并把指标写入 `runs/`。

- 评测（输出 `SR/HCR/SPT` + 每条样例记录）：
  - `python3 -m propo_voi text2sql eval --data-path /path/to/dev.json --db-root /path/to/database --eval-mode exec --agent direct --llm openai`
  - `python3 -m propo_voi text2sql eval --data-path /path/to/dev.json --db-root /path/to/database --eval-mode exec --agent schema_first --llm openai`
  - `python3 -m propo_voi text2sql eval --data-path /path/to/dev.json --db-root /path/to/database --eval-mode exec --agent voi --success-model /path/to/success_model.json --llm openai`

- 训练 belief/success 模型（用于 VOI 估计）并自动评测三种 agent（direct/schema_first/voi）：
  - `python3 -m propo_voi text2sql train-voi --train-path /path/to/train.json --eval-path /path/to/dev.json --db-root /path/to/database --eval-mode exec --llm openai`

OpenAI LLM 配置（不写入日志）：
- 设置环境变量：`export OPENAI_API_KEY=...`
- 可选：`--openai-model gpt-4o-mini`

产出在 `runs/.../`：
- `metrics_*.json`：包含 `sr/hcr/spt/total_tokens/probe_ratio/...`
- `episodes_*.jsonl`：逐样例记录（success、hallucination_types、pred_sql 等）
- `success_model.json`：训练得到的 belief/success 模型（VOI 用）

## WebArena / WorkArena++（需要外部模拟器；仓库只提供接入与离线校验）

本仓库**不包含** WebArena/WorkArena++ 的模拟器/浏览器环境（通常需要 Playwright/Selenium、网站镜像或企业系统等），但提供了：
- 统一的 `driver` 接口 + JSON action 协议（可对接你自己的 simulator）
- `direct / probe_first / voi` 三种 agent 的评测与 belief(成功率) 模型训练（VOI gating）
- `runs/` 下的指标记录（`SR/HCR/SPT`）与逐任务 episodes 记录

### 0) 为什么这里没有“模拟器本体”

WebArena/WorkArena 的“真实执行环境”依赖外部组件（浏览器自动化/网站实例或企业系统/账号权限/任务奖励定义），不同 fork 的 API 也不同，所以本仓库只做：
- 统一的接入层（driver 协议 + 评测/训练/记录）
- 可离线复现的 mock driver（用于逻辑级全流程校验）

如果你希望我帮你把某个真实 simulator 接进来，请提供至少一项：
- simulator 的 repo 地址 + 版本（tag/commit）
- 你已经能跑的最小 demo：`reset/step` 如何调用、返回字段长什么样
- simulator 是 Python API 还是独立进程/服务（HTTP/WS/CLI）

### 1) 纯离线（mock driver）跑通与验证

无需任何外部环境：
- WebArena：
  - `python3 -m propo_voi webarena eval --data-path tests/fixtures/webarena.jsonl --driver mock --llm mock`
  - `python3 -m propo_voi webarena train-voi --train-path tests/fixtures/webarena.jsonl --driver mock --llm mock`
- WorkArena++：
  - `python3 -m propo_voi workarena eval --data-path tests/fixtures/workarena.json --driver mock --llm mock`
  - `python3 -m propo_voi workarena train-voi --train-path tests/fixtures/workarena.json --driver mock --llm mock`

### 2) 对接真实模拟器（推荐：python driver）

在你自己的环境里实现一个 driver 工厂函数（示例：`my_sim/driver.py`）：
- 需要实现的方法：
  - `reset(task: dict) -> {"observation": dict, "info": dict}`
  - `step(action: dict) -> {"observation": dict, "reward": float, "done": bool, "info": dict}`
  - `close() -> None`
- Python driver 也可以直接返回 `DriverResetResult/DriverStepResult`（见 `propo_voi/envs/external_driver.py`）。
- action 统一为：
  - probe: `{"kind":"probe","action_type": "...","target": null|"...","payload": {...}}`
  - task: `{"kind":"task","action_type": "...","task_detail": "...","payload": {...}}`
- 建议约定一个“昂贵 probe”动作：`{"kind":"probe","action_type":"get_observation",...}`，并在 probe 的 `observation` 中返回 `observation_text/dom_text/html/text` 任一字段（用于 VOI 的成本估计与记录）；非 probe 步尽量不要返回这些大字段（env wrapper 会过滤掉重字段，只保留长度统计）。

然后通过 CLI 指向你的工厂：
- `python3 -m propo_voi webarena eval --data-path /path/to/tasks.json --driver python:my_sim.driver:create_driver --llm openai`
- `python3 -m propo_voi workarena eval --data-path /path/to/tasks.json --driver python:my_sim.driver:create_driver --llm openai`
- 如果 driver 需要额外配置（端口、网站根地址、账号等），可用 `--driver-kwargs '{"base_url":"...","port":1234}'` 传给工厂函数（或使用环境变量）。

### 3) 进程级对接（subprocess JSONL）

如果你的 simulator 不是 Python 包，也可以做一个“适配器进程”，用 stdin/stdout 走 JSONL：
- 请求：
  - `{"op":"reset","task":{...}}`
  - `{"op":"step","action":{...}}`
- 响应：
  - `{"observation":{...},"reward":0.0,"done":false,"info":{...}}`

CLI 示例：
- `python3 -m propo_voi webarena eval --data-path /path/to/tasks.json --driver 'subprocess:python adapter.py'`

### 4) Linux 服务器上怎么跑（最小 checklist）

- 先把 simulator 在 Linux 上跑起来（这一步不在本仓库范围内）
- 确保 Python 3.10+：`python3 --version`
- 如用 OpenAI：`export OPENAI_API_KEY=...`
- 如果你的 driver 是自定义 Python 包：`export PYTHONPATH=/path/to/driver_repo:$PYTHONPATH`
- 运行：
  - WebArena：`python3 -m propo_voi webarena eval --data-path /path/to/tasks.json --driver python:my_sim.driver:create_driver --driver-kwargs '{"...": "..."}' --llm openai`
  - WorkArena：`python3 -m propo_voi workarena eval --data-path /path/to/tasks.json --driver python:my_sim.driver:create_driver --driver-kwargs '{"...": "..."}' --llm openai`

### 5) 哪些任务不需要真实模拟器

- 全量逻辑校验：`python3 scripts/verify_all.py`
- toy 环境训练闭环：`python3 -m propo_voi train --algo ppo` / `python3 -m propo_voi train --algo grpo`
- Text-to-SQL：只需要本地数据/SQLite（不需要模拟器）：`python3 -m propo_voi text2sql eval ...`
- 数据 verify/process：只解析/校验本地文件：`python3 -m propo_voi data verify/process/prepare ...`
- WebArena/WorkArena 的离线 mock 全流程：`--driver mock`（用于对接前验证代码逻辑与记录链路）

## 数据准备脚本（实现了，但默认不下载）

仓库提供了“下载/处理/校验”管线脚本，但**默认只做 verify/process**，不会触发任何下载；`download` 需要你显式提供 URL，且在 macOS 默认会拒绝（符合本项目策略）。

- 校验本地原始数据是否存在且可解析：
  - `python3 -m propo_voi data verify --dataset spider --split train`
  - 或使用脚本入口：`python3 scripts/prepare_data.py verify --dataset spider --input /path/to/train.json`

- 将原始数据解析为统一 JSONL（写到 `data/processed/<dataset>/<split>.jsonl`）：
  - `python3 -m propo_voi data process --dataset spider --split train`
  - 可覆盖输入/输出：`python3 -m propo_voi data process --dataset spider --input /path/to/train.json --output /tmp/spider_train.jsonl`

- 一次性处理某个数据集的默认 splits（缺失可用 `--skip-missing` 跳过）：
  - `python3 -m propo_voi data prepare --dataset spider --skip-missing`

- （可选）下载命令（**不会在本 README 中执行**）：
  - `python3 -m propo_voi data download --dataset spider --url <YOUR_URL> --extract`
  - macOS 如需强制允许：追加 `--allow-macos`（不推荐）

默认目录结构：
- 原始数据：`data/raw/<dataset>/...`
- 处理后：`data/processed/<dataset>/<split>.jsonl`

## 代码结构

- `plan.md`：proposal / 设计文档（原始输入）
- `propo_voi/core/`：核心数据结构（Observation/Action/Reward/Episode）+ belief/entropy/VOI
- `propo_voi/envs/`：
  - toy POMDP 环境（`HiddenBitEnv`）
  - Text-to-SQL 环境（`Text2SQLEnv`）
  - WebArena/WorkArena 外部模拟器 wrapper（`WebArenaEnv`/`WorkArenaEnv`，通过 driver 接入）
- `propo_voi/algos/`：
  - `propo_voi.py`：主方法（ProPO-VOI，VOI gating）
  - `propo.py`：baseline（固定阈值 probing）
  - `ppo.py`：PPO 数据处理（returns/GAE/adv）
  - `grpo.py`：GRPO 数据处理（group-centered advantages）
  - `react.py`：ReAct prompt/parse 数据处理与基线 agent
  - `processing.py`：通用 batch/returns/GAE/group 工具
- `propo_voi/data/`：数据解析（本地文件 → 统一结构；不下载）
  - `text2sql.py`：Spider/BIRD 风格 JSON 解析
  - `webarena.py`：WebArena tasks JSON/JSONL 解析
  - `workarena.py`：WorkArena++ tasks JSON/JSONL 解析
- `propo_voi/pipelines/`：评测与 VOI 成功率模型训练闭环（Text2SQL/WebArena/WorkArena）
- `tests/`：单元测试 + 小型 fixtures（用于逻辑级校验）

## 当前实现覆盖的“完整部分”

- 主方法（ProPO-VOI）：VOI 计算 + probe/task gating + 信息增益（熵降低）内在奖励注入（toy 环境可验证）
- Baselines：
  - PPO：trajectory → returns/GAE/advantages 的完整数据处理
  - GRPO：在 PPO batch 基础上做 group-centered advantages 的完整数据处理
  - ProPO：固定阈值 probing 策略（作为对照）
  - ReAct：prompt 组装 + 输出解析为结构化 Action（作为对照）
- 校验：`tests/` 覆盖 VOI、rollout、batch builder、ReAct 解析、数据解析器的基本正确性

## 下一步（需要我继续的话）

下面是“上算力服务器（Linux）跑真实实验”的建议流程（本仓库不自动下载数据/权重，需你自行准备）。

### A) 服务器环境准备（一次性）

- Python 3.10+：`python3 --version`
- 建议先做一次自检：`python3 scripts/verify_all.py`
- 如用 OpenAI：`export OPENAI_API_KEY=...`（不会写入 runs 日志）
- 建议把日志落盘到大盘：用 `--runs-root /mnt/.../runs` 或软链 `runs -> /mnt/.../runs`

### B) Text-to-SQL（Spider/BIRD）在服务器上跑通

- 准备本地数据与 sqlite（仓库不下载）：
  - `--data-path /path/to/train_or_dev.json`
  - 可选：`--db-root /path/to/database_root`（`eval-mode exec` 才需要）
- 先跑 baselines + 记录：
  - `python3 -m propo_voi text2sql eval --data-path ... --db-root ... --eval-mode exec --agent direct --llm openai`
  - `python3 -m propo_voi text2sql eval --data-path ... --db-root ... --eval-mode exec --agent schema_first --llm openai`
- 训练 belief/success 模型并跑 VOI：
  - `python3 -m propo_voi text2sql train-voi --train-path ... --eval-path ... --db-root ... --eval-mode exec --llm openai`
  - 或手动：先 `train-voi` 得到 `runs/.../success_model.json`，再 `text2sql eval --agent voi --success-model runs/.../success_model.json`

### C) WebArena / WorkArena++ 在服务器上接入真实模拟器

- 先在服务器上把 simulator 跑起来（浏览器/网站/企业系统等，**不在本仓库范围内**）。
- 写一个 driver 适配层（Python 或 subprocess）：
  - Python driver：`--driver python:my_sim.driver:create_driver --driver-kwargs '{...}'`
  - Subprocess driver：`--driver 'subprocess:python adapter.py ...'`
- 跑通评测与记录：
  - `python3 -m propo_voi webarena eval --data-path /path/to/tasks.json --driver python:... --llm openai`
  - `python3 -m propo_voi workarena eval --data-path /path/to/tasks.json --driver python:... --llm openai`
- 训练 VOI 成功率模型并对比三种 agent：
  - `python3 -m propo_voi webarena train-voi --train-path ... --driver python:... --llm openai`
  - `python3 -m propo_voi workarena train-voi --train-path ... --driver python:... --llm openai`

### D) 还没做的“重训练”（需要你确认依赖策略）

- 当前实现提供：数据处理 + 评测 + belief/VOI 模型（logreg）训练 + toy(tabular) 策略训练闭环。
- 如果要在真实任务上做“神经网络策略训练 / LLM 训练”（Torch/Transformers/权重管理/分布式等），需要在此骨架上新增依赖与训练代码；我可以按你要用的框架继续补齐。
