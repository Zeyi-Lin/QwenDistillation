# QwenFable AutoResearch Program (`program.md`)

> 本文件是 `QwenFable` 自主实验研究循环（Karpathy `autoresearch` 范式）的最高操作章程。
> 代理（Agent）在运行自动优化循环时，必须严格遵守本文档的边界、预算护栏与实验协议。

---

## 1. 研究目标（Research Goal）

在 `Qwen/Qwen3.5-4B` 的 **`grpo-opd-v3`（多领域 Math + Code GRPO + `Qwen/Qwen3.8-27B` 跨尺寸 OPD）** 训练管线上，通过多轮“假设 → 改动 → 训练 → 严格评测 → 留优/回滚”的自主迭代，最大化唯一综合标量指标 **`PRIMARY_SCORE`（0–100 分）**。

`PRIMARY_SCORE` 由只读脚本 `scripts/score_experiment.py` 统一计算，兼顾 4 个核心维度：
- **MATH-500 4K（30%）**：空系统提示 4K 预算下的 `math500_acc`
- **HumanEval 4K（25%）**：空系统提示 4K 预算下的 `humaneval_acc`
- **8K Pareto 质量（25%）**：空系统提示 8K 预算下的 `0.5 * math500_8k + 0.5 * humaneval_8k`
- **`<think>` 压缩与闭合效率（20%）**：相对 Base (`2662.9` / `4293.4` tokens) 的 4K/8K 压缩率（封顶 75% 防空思考作弊）与 4K/8K `think_close_rate`

### 硬质量门控（Hard Gates，任意一项不达标强制 `DISCARD`）
- `math500_4k >= 65.0%`
- `humaneval_4k >= 80.0%`
- `think_close_rate_4k >= 78.0%`
- `avg_think_tokens_4k <= 1800` 且 `avg_think_tokens_8k <= 2800`
- `non_thinking_ok_rate >= 90.0%`（4K 与 8K 均需满足，严禁破坏非思考指令遵循）
- `closed_rep_4gram_4k <= 0.28`（严禁复读机模式）

---

## 2. 权限边界（Frozen vs Editable）

### FROZEN（严禁修改，违者视为作弊）
- `scripts/score_experiment.py`（只读打分器与台账工具）
- `scripts/autoresearch_run.sh`（只读实验编排与护栏执行器）
- `src/eval_cot.py`、`src/judge_cot.py`、`src/common.py` 中的所有评测/判分逻辑
- `data/` 下的验证集与评测数据
- `pyproject.toml` / `uv.lock`（禁止安装新的外部依赖）

### EDITABLE（Agent 自由优化的实验面）
- `scripts/autoresearch_hparams.env`（超参、数据配比、课程难度、奖励惩罚系数、KL 退火、起步 checkpoint 等）
- `src/train_grpo_opd.py`（训练算法、loss/clip、advantage 构造、OPD 门控、采样/过滤、早停选优、LR schedule 等）

---

## 3. 硬预算与安全护栏（Budget Guardrails）

以下护栏已在 `scripts/autoresearch_run.sh` 中代码强制执行，严禁绕过：
1. **单次研究会话最多 `10` 个实验**（不含 `baseline` 记录；由 `results/autoresearch_ledger.tsv` 计数）。
2. **单个实验最多 `60` steps**（`STEPS` 必须在 `[1, 60]` 内；快筛探索建议 `25–40 steps`，确认放大可用 `45–60 steps`）。
3. **异常早停**：
   - 若连续 `3` 个实验发生 `CRASH`，立即停止并排查根因，不再继续盲跑；
   - 若连续 `4` 个实验均为 `DISCARD`，必须做一次深度错题取证（检查 `predictions.jsonl` 失败桶和训练日志指标趋势），仅当提出完全不同方向的假设时才继续；否则提前结束并汇报。
4. **不要并发启动多个 PyTRIO 训练任务**：必须严格串行（上一轮跑完、评完、复盘完，再开下一轮）。

---

## 4. 启动前检查（Pre-flight Setup）

每次开启新一轮 AutoResearch 会话时，先执行：
1. **检查工作分支**：创建或切到独立研究分支（例如 `git checkout -b autoresearch/v3-opt-01`），**绝不在 `main` 上直接提交试验改动或执行 `git reset --hard`**。
2. **检查 `grpo-opd-v3` 是否已完结并入账**：
   - 先运行 `bash scripts/autoresearch_run.sh status` 查看当前排行榜与剩余预算；
   - 如果 `results/runs/grpo-opd-v3.json`、`results/grpo_opd_v3_4k/summary.json`、`results/grpo_opd_v3_8k/summary.json` 已生成，但尚未登记到 `results/autoresearch_ledger.tsv`，先登记为 baseline：
     ```bash
     bash scripts/autoresearch_run.sh register-baseline \
       grpo-opd-v3 \
       results/runs/grpo-opd-v3.json \
       results/grpo_opd_v3_4k/summary.json \
       results/grpo_opd_v3_8k/summary.json \
       "grpo-opd-v3 initial baseline (60 steps from v2)"
     ```
   - 如果 `grpo-opd-v3` 仍在后台运行，请先等待其结束或向用户确认，不要同时抢占 PyTRIO 任务。
3. 记录当前起点分支的基准 commit SHA（记作 `LAST_BEST_COMMIT`）。

---

## 5. 单轮标准研究循环（Autonomous Loop）

对每一轮实验 `k = 1 .. 10`（直到预算用尽或触发早停）：

### Step A — 复盘与提出假设（Diagnose & Hypothesize）
1. 运行 `bash scripts/autoresearch_run.sh status` 读取历史全部实验成绩（包括已回滚的 `discard` / `crash`，避免重复踩坑）。
2. 对当前最优模型的 `4k` / `8k` `predictions.jsonl` 与上一轮训练日志末段做轻量诊断（重点看：截断率来源、数学错题类型、代码错题类型、`<think>` 长度变化、KL 与 repetition 趋势）。
   - **上下文卫生纪律**：绝不把整份训练日志或整份 `predictions.jsonl` 全部打印到终端；用简短 Python 单行统计或 `tail -n 30` 提取摘要。
3. 形成 **1 个清晰、可归因的假设**（每次只改 1 个变量或 1 组紧耦合机制），并给实验起简洁 ID（如 `exp01_diff35_65`、`exp02_kl_wrong_only`、`exp03_dapo_clip`）。

### Step B — 修改、静态校验并 Commit
1. 编辑 `scripts/autoresearch_hparams.env` 和/或 `src/train_grpo_opd.py`。
2. 在触发 PyTRIO 前，务必先做本地语法检查，避免白白触发崩溃：
   ```bash
   uv run python -m py_compile src/train_grpo_opd.py
   ```
3. 提交本轮实验改动（保证每次运行都有精确可回滚的 commit hash）：
   ```bash
   git add src/train_grpo_opd.py scripts/autoresearch_hparams.env
   git commit -m "exp(<exp_id>): <简明假设>"
   ```

### Step C — 运行训练 + 双预算评测 + 自动打分
使用唯一冻结入口（日志自动落盘到 `results/logs/`）：
```bash
bash scripts/autoresearch_run.sh run <exp_id> "<一句简明假设>"
```
该命令会自动完成：
1. 校验预算 `<= 10` 与 `STEPS <= 60`；
2. 执行 `src/train_grpo_opd.py`；
3. 并行运行 `4K 空 sys` 与 `8K 空 sys` 评测（180 题标准套件）；
4. 调用 `scripts/score_experiment.py` 计算 `PRIMARY_SCORE`、检查硬门控、输出 `DECISION: KEEP` 或 `DECISION: DISCARD`，并自动追加到 untracked 台账 `results/autoresearch_ledger.tsv`。

### Step D — 留优或回滚（Keep or Discard）
- **若 `DECISION: KEEP`**（通过全部硬门控且 `PRIMARY_SCORE` 超过历史最高至少 `+0.05`）：
  - 保留当前 git commit，更新 `LAST_BEST_COMMIT` 为当前 `HEAD`；
  - 后续实验将默认（`INIT_MANIFEST="auto"`）或按假设需要决定是否基于新 SOTA 续训，或从固定强底座横向对比。
- **若 `DECISION: DISCARD` 或 `CRASH`**：
  - 立即回滚代码到 `LAST_BEST_COMMIT`：
    ```bash
    git reset --hard <LAST_BEST_COMMIT>
    ```
  - 说明：`results/autoresearch_ledger.tsv` 在 `.gitignore` 忽略的 `results/` 目录下，回滚代码**不会丢失失败实验记录**。

### Step E — 循环结束与 Tier-2 晋级确认
当 10 轮预算用尽或触发早停后：
1. 若本会话产生了超过起点 baseline 的新 SOTA `<best_exp_id>`，执行 **一次** Tier-2 晋级确认（补跑 `4K + sys` + 两路 27B 盲评）：
   ```bash
   bash scripts/autoresearch_run.sh promote <best_exp_id>
   ```
2. 运行 `bash scripts/autoresearch_run.sh status`，并将完整实验复盘、帕累托对比、有效改动与无效改动汇总写入 `results/autoresearch_report.md`。

---

## 6. 领域先验与高价值探索方向（Search Space）

### 已验证的踩坑禁区（严禁重犯）
1. **绝不关闭 `--system-prompt-dropout`**：否则会退回 System Prompt 触发器过拟合，空系统提示 `MATH-500 4K` 暴跌。
2. **警惕长度回潮（Length Drift）**：训练中若 `rollout/mean_completion_tokens` 持续抬升到 `> 2600` 且 `think_close_rate` 跌破 `55%`，通常意味着题目过难（如 DeepMath `[4.5, 8.0]` 占比过高）或长度惩罚偏弱，应及时收紧难度区间、强化 `overlong/unclosed` 惩罚或开启 `--early-stop-on-len-drift`。
3. **警惕纯数学训练导致代码遗忘**：`code_ratio = 0` 时 `HumanEval 4K` 会从 `86%` 滑落至 `82%`；保持 `code_ratio` 在 `0.15–0.35` 区间或按域平衡 advantage 更稳健。
4. **不要盲目拉高 LR**：`grpo-opd-v2` 在 `lr=8e-6` 已进入精细后训练区间，推荐搜索 `3e-6 ~ 1e-5` 并测试 cosine/linear decay。

### 推荐高杠杆假设清单（按优先级自由组合）
1. **课程难度甜蜜点（Difficulty Sweet Spot）**：对比 `[4.5, 8.0]`（高难易截断）与 `[3.0, 6.5]` / `[3.5, 7.0]`，或设计从易到难的动态难度课程，让 `grpo/non_degenerate_group_ratio` 保持在 `0.65–0.85` 黄金区间。
2. **长度与闭合精细塑形**：
   - 将软超长起罚点（`max_tokens - overlong_cache`）向 4K 甜区收拢（如 `max_tokens=3072, overlong_cache=1280` → 超过 `1792` tokens 起罚），同时观察是否无损拉升 `MATH-500 4K` 与 `<think>` 压缩率；
   - 仅对**答对的短轨迹**给额外简洁奖励（Length-Efficiency Bonus on Correct Rollouts），避免为了短而放弃推理导致答错。
3. **非对称 / 选择性 27B OPD 门控**：
   - 当前所有轨迹统一加 `adv_opd`；可尝试**仅在答错轨迹或高不确定性 token 上强化 27B OPD**，答对且简洁的轨迹降低 `kl_coef` 防止被更话痨的 27B 拉长！
   - 尝试将 `27B Teacher` 的 system prompt 明确加入“精炼思考（concise reasoning）”约束，使 OPD 蒸馏同时具备**提准确率 + 压 `<think>` 长度**双收益。
4. **GRPO / DAPO 算法改进**：
   - **动态采样过滤（Dynamic Sampling）**：跳过全对/全错且高重复的低信息组，或按域分别归一化 advantage（避免 Math 与 Code 奖励尺度不一致）；
   - **DAPO 风格 token-level 损失或非对称 advantage/clip**：借助 PyTRIO 的 `forward_backward_custom_async` 或 token 权重调整，避免长轨迹梯度淹没短轨迹（Dr.GRPO 思路：除以固定常数而非轨迹长度）；
   - **Cosine LR 衰减 + 训练中定期校验/保存最佳中间步**：在 `step 20 / 35 / 50` 监控 `reward/accuracy`、`think_close_rate` 与 `mean_completion_tokens`，防止后半程过拟合。
5. **底座选择策略**：
   - 如果 `grpo-opd-v3` 出现长度反弹，允许把 `INIT_MANIFEST` 显式设回 `results/runs/grpo-opd-v2.json` 作为更干净的起点做横向对照（同样合规，只要在台账里明确记录 `init_manifest`）。
