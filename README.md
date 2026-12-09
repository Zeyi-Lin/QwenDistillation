# QwenFable — Claude Fable 纯思维链蒸馏 Qwen3.5-4B（PyTRIO）

使用 **Claude Fable（Fable 5 / 5.1）** 纯思维链数据集、`DeepMath-103K` 与 Docstring 规范化算法 `MBPP` 单测，基于 **PyTRIO** 远程 LoRA 后训练服务构建 **SFT → OPSD → GRPO → GRPO+27B-OPD → 10 轮 AutoResearch 自主优化** 全流程管线，蒸馏优化 `Qwen/Qwen3.5-4B`（并同台标定同词表 **`Qwen/Qwen3.8-27B`** 教师天花板与盲评裁判），使用 **SwanLab** 全流程记录实验。

> - **ModelScope SOTA 权重（LoRA）**：[testUser/Qwen3.5-4B-Fable-RL](https://modelscope.cn/models/testUser/Qwen3.5-4B-Fable-RL)（`ar-exp09_group6_asym_opd`，`PRIMARY_SCORE = 80.37`）
> - **知乎实战详解**：[QwenFable：一台普通笔记本，用 SFT + RL + AutoResearch 把 4B 小模型训到逼近 27B](https://zhuanlan.zhihu.com/p/2113424234567550455)

## 实验总览（全阶段演进 & AutoResearch SOTA `80.37` vs `Qwen3.8-27B`）

![Qwen3.5-4B Reasoning Distillation Benchmark](docs/assets/benchmark_overview.png)

- **全项目总冠军（AutoResearch SOTA [`ar-exp09_group6_asym_opd`](https://modelscope.cn/models/testUser/Qwen3.5-4B-Fable-RL)，`PRIMARY_SCORE = 80.37`）**：
  - **空系统提示 4K（原生零提示）**：`MATH-500` **`24% → 78.0%`（+54%，收复 4B→27B 差距 93.1%！）**、`HumanEval` **`84.0%`**、数理+代码综合 **`81.93%`（全项目 4B 历史最高）**、`<think>` 闭合率 **`88.6%`**、平均 `<think>` 仅 **`1,112t`（-58.3%）**、Token 效率 **`4.29×`**；
  - **带系统提示 4K（Tier-2 Promote）**：`MATH-500` **`73%`（语义 `74%`）**、平均 `<think>` **`1,077t`（全项目最短）**、Token 效率 **`4.20×`**；
  - **`Qwen/Qwen3.8-27B` 盲测盲评（30 题）**：对 Base **`86.2%` 历史最高胜率（`25W-3T-1L`）**，综合分 **`2.88 → 4.35（+1.47）`**（`clarity 4.66`、`conciseness +2.10`），并正面击败 `grpo-opd-v2`（`+0.092`）；
- **专项强力里程碑**：
  - **`ar-exp07`（`79.64`）**：4K & 8K `HumanEval` 双达 **`88.0%`**（追平 27B 教师），`MATH-500` `71% / 77%`，8K 闭合率 `91.5%`；
  - **`ar-exp10`（8K 纪录）**：空 sys 8K `MATH-500` **`80.0%`**、综合 **`83.1%`**、平均 `<think>` **`1,531t`（-64.3%）**、闭合率 **`92.6%`**；
- **`Qwen/Qwen3.8-27B` 教师天花板参考**：4K `MATH-500 82% / HumanEval 88% / 952t`，8K `MATH-500 88% / HumanEval 88% / 1,235t`。

## 核心文档

- AutoResearch 自主研究章程：[program.md](program.md)
- 实验计划：[docs/experiment-plan.md](docs/experiment-plan.md)
- 实验报告（含 Section 14 完整 10 轮 AutoResearch 复盘）：[docs/experiment-report.md](docs/experiment-report.md)
- 深度脉络与路线图：[docs/experiment-analysis-and-roadmap.md](docs/experiment-analysis-and-roadmap.md)

## 目录结构

```text
QwenFable/
├── docs/
│   ├── assets/
│   │   ├── benchmark_overview.png         # 300 DPI 四联 Benchmark 总览图
│   │   └── benchmark_overview.svg         # 矢量版 Benchmark 图
│   ├── experiment-plan.md                 # 实验设计、清洗规则、超参与验收标准
│   ├── experiment-report.md               # 完整五阶段 + 27B 天花板实验记录与全量对比报告
│   └── experiment-analysis-and-roadmap.md # 深度取证分析、实验脉络图与路线图
├── program.md                             # Karpathy AutoResearch 自主优化最高操作章程
├── scripts/
│   ├── autoresearch_run.sh                # 冻结 AutoResearch 编排器与预算护栏（<=10轮, <=60步）
│   ├── score_experiment.py                # 冻结单标量 PRIMARY_SCORE 打分器与台账管理
│   ├── autoresearch_hparams.env           # 最优 SOTA（exp09）超参配置
│   ├── run_round4.sh                      # Stage 1-2 SFT + OPSD + 4路并行评测编排
│   ├── run_grpo_v1.sh                     # Stage 3 GRPO + 3路并行评测 + 27B盲评
│   ├── run_grpo_opd_v2.sh                 # Stage 4 Hybrid GRPO + 27B OPD + 评测 + 盲评
│   ├── run_eval_27b.sh                    # Qwen/Qwen3.8-27B 4K & 8K 教师天花板标定
│   ├── run_grpo_opd_v3.sh                 # Stage 5 多领域 Math+MBPP GRPO + 27B OPD 全流程
│   └── plot_benchmark.py                  # 从实测 JSON 一键重绘全阶段 + AutoResearch SOTA 图
├── src/
│   ├── common.py                          # Qwen3.5 ChatML 构造、数学判分、PyTRIO 异步辅助
│   ├── prepare_data.py                    # 数据下载、纯 CoT 清洗、不截断过滤、System Prompt Dropout
│   ├── train_sft.py                       # Stage 1 异步 LoRA SFT
│   ├── train_opsd.py                      # Stage 2 异步 OPSD（Privileged Teacher + 裁剪 reverse-KL）
│   ├── train_grpo.py                      # Stage 3 异步 GRPO（DeepMath-103K + Soft Overlong + 反死循环）
│   ├── train_grpo_opd.py                  # Stage 4-5 + AutoResearch SOTA（Safe-OPD + Dr.GRPO + Docstring 代码 + 非对称 27B OPD）
│   ├── eval_cot.py                        # 180 题双维度严格评测（MATH-500 + HumanEval + 内置套件）
│   ├── judge_cot.py                       # 随机 A/B 四维 CoT 盲评（自动优选 Qwen/Qwen3.8-27B）
│   └── summarize_runs.py                  # 汇总多轮 summary.json 生成对比表
├── pyproject.toml
└── README.md
```

## 完整五阶段实验复现指南

> 每阶段训练完成后，脚本都会自动把远程生成的 `sampler_weights_path` 与 `training_state_path` 写入 `results/runs/<run_name>.json`，下一阶段直接通过 `--init-manifest` 串联续训，无需手动复制 `trio://` 路径。

### 五阶段总览

| 阶段 | 核心方法 | 一键编排脚本（含训练 + 评测 + 盲评） | 上游 Manifest | 产出 Manifest |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 0** | `Qwen/Qwen3.5-4B` 4K & 8K 基线评测（180 题） | `src/eval_cot.py`（见下方命令） | — | `results/r3_e0_{4k,8k}/summary.json` |
| **Stage 1** | Fable 5/5.1 纯 CoT 精洗（2K）+ System Prompt Dropout SFT | `bash scripts/run_round4.sh`（Step 1–2） | Base | `results/runs/r4-e1a-v2-sft.json` |
| **Stage 2** | 40 步早停 OPSD（纠偏 `\boxed{}` 格式与代码能力） | `bash scripts/run_round4.sh`（Step 3–5） | `r4-e1a-v2-sft.json` | `results/runs/r4-e3-40-v2-opsd.json` |
| **Stage 3** | `DeepMath-103K` `[3.0, 6.5]` GRPO（Soft Overlong + 反死循环） | `bash scripts/run_grpo_v1.sh` | `r4-e3-40-v2-opsd.json` | `results/runs/grpo-v1.json` |
| **Stage 4** | Hybrid GRPO + `Qwen/Qwen3.8-27B` 跨尺寸逆 KL OPD | `bash scripts/run_grpo_opd_v2.sh` | `grpo-v1.json` | `results/runs/grpo-opd-v2.json` |
| **Stage 5** | AutoResearch **`exp09`**（Group6 + 非对称 27B Safe-OPD + Docstring MBPP） | `bash scripts/autoresearch_run.sh`（读取 `scripts/autoresearch_hparams.env`） | `grpo-opd-v2.json`* | `results/runs/ar-exp09_group6_asym_opd.json` |

### 0. 安装依赖并登录

```bash
uv sync
uv run trio login
uv run swanlab login
uv run swanlab ping && uv run swanlab verify
```

### Stage 0：跑 Base 4K / 8K 基线评测（必跑前置）

后续所有阶段的对比表与 27B 匿名盲评都会复用 `results/r3_e0_4k/` 与 `results/r3_e0_8k/`（180 题严格闭合套件：100 `MATH-500` + 50 `HumanEval` + 30 内置）：

```bash
uv run python src/eval_cot.py \
  --run-name r3-e0-4k \
  --extra-math500 100 \
  --extra-humaneval 50 \
  --max-tokens 4096 \
  --concurrency 16 \
  --output-dir results/r3_e0_4k

uv run python src/eval_cot.py \
  --run-name r3-e0-8k \
  --extra-math500 100 \
  --extra-humaneval 50 \
  --max-tokens 8192 \
  --concurrency 16 \
  --output-dir results/r3_e0_8k
```

### Stage 1 & Stage 2：精洗 SFT → 40 步早停 OPSD（`r4-e1a-v2-sft` → `r4-e3-40-v2-opsd`）

一键执行完整流程（数据清洗 → Stage 1 SFT → Stage 2 OPSD → 4 路并行评测 → 2 路盲评 → 汇总表）：

```bash
bash scripts/run_round4.sh
```

<details>
<summary>如需拆开单独运行 Stage 1 / Stage 2 训练命令（不含评测）</summary>

**Stage 1：准备 V2 数据集（2,000 训练 + 150 验证，含 `50/30/20` System Prompt Dropout）+ 1 epoch LoRA SFT**

```bash
uv run python src/prepare_data.py \
  --dataset-id HelioAI/Claude-Fable-5-5500x MoreThought/Fable-5.1-Max-Reasoning-Filtered-10000x \
  --output-dir data/processed_v2 \
  --max-train-samples 2000 \
  --val-samples 150 \
  --max-length 6144 \
  --domain-ratios math:0.45,code:0.30,general:0.25 \
  --system-prompt-dropout \
  --seed 42

uv run python src/train_sft.py \
  --run-name r4-e1a-v2-sft \
  --description "Round 4 V2 SFT: 2K balanced Math/Code/General + 50/30/20 System Prompt Dropout" \
  --swanlab-group round4-v2 \
  --train-file data/processed_v2/train.jsonl \
  --val-file data/processed_v2/val.jsonl \
  --num-epochs 1 \
  --batch-size 8 \
  --lora-rank 32 \
  --learning-rate 1e-4 \
  --think-weight 1.0 \
  --answer-weight 1.0
```

**Stage 2：从 `r4-e1a-v2-sft` 续训 40 步早停 OPSD（带长度漂移早停保护）**

```bash
uv run python src/train_opsd.py \
  --run-name r4-e3-40-v2-opsd \
  --description "Round 4 V2 early-stopped 40-step OPSD from E1a-v2 with length-drift guard" \
  --swanlab-group round4-v2 \
  --init-manifest results/runs/r4-e1a-v2-sft.json \
  --train-file data/processed_v2/train.jsonl \
  --steps 40 \
  --batch-size 4 \
  --group-size 2 \
  --max-completion-tokens 2048 \
  --max-total-tokens 9216 \
  --kl-penalty-coef 0.5 \
  --kl-clip 5.0 \
  --learning-rate 2e-5 \
  --max-len-growth-ratio 1.25 \
  --early-stop-on-len-drift \
  --seed 42
```

</details>

### Stage 3：DeepMath GRPO（`grpo-v1`）

一键执行（从 `r4-e3-40-v2-opsd.json` 续训 40 步 → 3 路并行评测 → 2 路 27B 盲评 → 汇总表）：

```bash
bash scripts/run_grpo_v1.sh
```

<details>
<summary>仅运行 Stage 3 训练命令（不含评测）</summary>

```bash
uv run python src/train_grpo.py \
  --run-name grpo-v1 \
  --description "grpo-v1: Stage 3 GRPO from opsd-v2 on DeepMath-103K (importance_sampling + Soft Overlong + Anti-Rep)" \
  --swanlab-group grpo-v1 \
  --init-manifest results/runs/r4-e3-40-v2-opsd.json \
  --num-shards 1 \
  --difficulty-min 3.0 \
  --difficulty-max 6.5 \
  --steps 40 \
  --batch-size 4 \
  --group-size 4 \
  --max-tokens 3072 \
  --overlong-cache 1024 \
  --overlong-penalty-max 0.50 \
  --rep-threshold 0.40 \
  --rep-penalty-max 0.30 \
  --learning-rate 1e-5 \
  --temperature 0.8 \
  --top-p 0.95 \
  --concurrency 8 \
  --system-prompt-dropout \
  --seed 42
```

</details>

### Stage 4：Hybrid GRPO + 27B 跨尺寸 OPD（`grpo-opd-v2`）

一键执行（从 `grpo-v1.json` 续训 40 步，Teacher=`Qwen/Qwen3.8-27B` → 3 路并行评测 → 2 路 27B 盲评 → 汇总表）：

```bash
bash scripts/run_grpo_opd_v2.sh
```

可选：同口径标定 `Qwen/Qwen3.8-27B` 4K & 8K 教师天花板：

```bash
bash scripts/run_eval_27b.sh
```

<details>
<summary>仅运行 Stage 4 训练命令（不含评测）</summary>

```bash
uv run python src/train_grpo_opd.py \
  --run-name grpo-opd-v2 \
  --description "grpo-opd-v2: Hybrid GRPO (Outcome+SoftOverlong+AntiRep) + Qwen3.8-27B dense OPD from grpo-v1 on DeepMath [2.5, 5.5]" \
  --swanlab-group grpo-opd-v2 \
  --init-manifest results/runs/grpo-v1.json \
  --teacher-model Qwen/Qwen3.8-27B \
  --num-shards 1 \
  --difficulty-min 2.5 \
  --difficulty-max 5.5 \
  --steps 40 \
  --batch-size 4 \
  --group-size 4 \
  --max-tokens 3584 \
  --overlong-cache 1280 \
  --overlong-penalty-max 0.50 \
  --rep-threshold 0.35 \
  --rep-penalty-max 0.45 \
  --kl-coef 0.25 \
  --kl-clip 5.0 \
  --adv-clip 5.0 \
  --learning-rate 8e-6 \
  --temperature 0.8 \
  --top-p 0.95 \
  --concurrency 8 \
  --system-prompt-dropout \
  --seed 2042
```

</details>

### Stage 5：AutoResearch 冠军实验 `exp09`（`ar-exp09_group6_asym_opd`）

仓库当前的 [scripts/autoresearch_hparams.env](scripts/autoresearch_hparams.env) 已锁定为最终 SOTA **实验 9** 的全部超参（`group_size=6, batch_size=3, steps=35`，`83.3%` DeepMath `[2.0, 5.5]` + `16.7%` Docstring-Stub MBPP，答对 `0.5×` / 答错 `1.4×` 非对称 27B Safe-OPD）。

**方式 A（推荐）：通过 `autoresearch_run.sh` 一键完成训练、4K/8K 评测、打分与 Tier-2 盲评确认**

```bash
# 1. 登记 Stage 4 产出作为基线（INIT_MANIFEST="auto" 将自动从该基线续训）
bash scripts/autoresearch_run.sh register-baseline \
  grpo-opd-v2 \
  results/runs/grpo-opd-v2.json \
  results/grpo_opd_v2_4k/summary.json \
  results/grpo_opd_v2_8k/summary.json \
  "grpo-opd-v2 baseline"

# 2. 运行实验 9（自动训练 + 并行 4K/8K 评测 + 计算 PRIMARY_SCORE）
bash scripts/autoresearch_run.sh run \
  exp09_group6_asym_opd \
  "group6 + asymmetric selective 27B safe-opd"

# 3. Tier-2 确认（4K 带系统提示评测 + vs Base / vs grpo-opd-v2 两路 27B 盲评）
bash scripts/autoresearch_run.sh promote exp09_group6_asym_opd
```

**方式 B：直接调用 `src/train_grpo_opd.py` 单跑实验 9（不经过台账与 10 轮预算护栏）**

<details>
<summary>展开完整 exp09 训练 + 评测命令</summary>

```bash
uv run python src/train_grpo_opd.py \
  --run-name ar-exp09_group6_asym_opd \
  --description "AutoResearch exp09_group6_asym_opd: group6 + asymmetric selective 27B safe-opd" \
  --swanlab-group autoresearch-v3 \
  --init-manifest results/runs/grpo-opd-v2.json \
  --teacher-model Qwen/Qwen3.8-27B \
  --num-shards 1 \
  --difficulty-min 2.0 \
  --difficulty-max 5.5 \
  --code-ratio 0.167 \
  --steps 35 \
  --batch-size 3 \
  --group-size 6 \
  --max-tokens 3584 \
  --overlong-cache 1450 \
  --overlong-penalty-max 0.50 \
  --unclosed-penalty 0.30 \
  --rep-threshold 0.32 \
  --rep-penalty-max 0.45 \
  --tail-rep-words 350 \
  --kl-coef 0.20 \
  --kl-coef-end 0.16 \
  --kl-clip 5.0 \
  --adv-clip 5.0 \
  --learning-rate 3e-6 \
  --lr-end 8e-7 \
  --temperature 0.8 \
  --top-p 0.95 \
  --concurrency 9 \
  --system-prompt-dropout \
  --max-len-growth-ratio 1.30 \
  --early-stop-on-len-drift \
  --skip-all-unclosed \
  --safe-opd-unclosed \
  --correct-len-bonus 0.18 \
  --missing-format-penalty 0.25 \
  --drgrpo-norm \
  --mbpp-min-code-chars 120 \
  --docstring-mbpp \
  --code-max-tokens 1536 \
  --kl-correct-mult 0.5 \
  --kl-wrong-mult 1.4 \
  --seed 4099
```

训练完成后评测 4K / 8K（空系统提示）：

```bash
uv run python src/eval_cot.py \
  --run-name ar-exp09_group6_asym_opd-4k \
  --run-manifest results/runs/ar-exp09_group6_asym_opd.json \
  --extra-math500 100 --extra-humaneval 50 --max-tokens 4096 --concurrency 16 \
  --compare-with results/grpo_opd_v2_4k/summary.json \
  --output-dir results/ar_exp09_group6_asym_opd_4k

uv run python src/eval_cot.py \
  --run-name ar-exp09_group6_asym_opd-8k \
  --run-manifest results/runs/ar-exp09_group6_asym_opd.json \
  --extra-math500 100 --extra-humaneval 50 --max-tokens 8192 --concurrency 16 \
  --compare-with results/grpo_opd_v2_8k/summary.json \
  --output-dir results/ar_exp09_group6_asym_opd_8k
```

</details>

> **说明**：
> - \* 完整发布权重（`80.37`）的原始 AutoResearch 谱系为 `grpo-opd-v2 → exp06 → exp07 → exp09`；精简五阶段直接从 `results/runs/grpo-opd-v2.json` 续训 `exp09` 即可（若已有中间 checkpoint，可修改 `INIT_MANIFEST` 或直接传 `--init-state-path trio://...` 续训）。
> - 若本地 `results/autoresearch_ledger.tsv` 已累计满 10 轮，`autoresearch_run.sh run` 会触发 `MAX_EXPERIMENTS=10` 预算护栏；请先备份/移除旧台账，或使用**方式 B** 直接运行。
> - 旧版 Stage 5 基线脚本 `bash scripts/run_grpo_opd_v3.sh`（`grpo-opd-v3`，`73.47`）已被 `exp09`（`80.37`）取代，仅保留作对照参考。

### 可选：一键重绘 Benchmark 总览图

```bash
uv run --with matplotlib python scripts/plot_benchmark.py
```

---

<details>
<summary>附：Phase 1 最小闭环冒烟命令（1,600 条 SFT + 30 题内置套件）</summary>

```bash
# 1. 数据清洗与精选（1,600 训练 + 150 验证）
uv run python src/prepare_data.py \
  --dataset-id HelioAI/Claude-Fable-5-5500x \
  --max-train-samples 1600 \
  --val-samples 150 \
  --max-length 6144

# 2. E0 Baseline 评测（30 题内置套件）
uv run python src/eval_cot.py \
  --run-name e0-baseline-qwen35-4b \
  --output-dir results/e0_baseline

# 3. E1a 等权异步 SFT（可选：加 --think-weight 0.5 --answer-weight 1.0 跑 E1b 消融）
uv run python src/train_sft.py \
  --run-name e1a-sft-fable-uniform \
  --train-file data/processed/train.jsonl \
  --val-file data/processed/val.jsonl \
  --num-epochs 1 \
  --batch-size 8 \
  --lora-rank 32 \
  --learning-rate 1e-4

# 4. 评测 E1a 并输出对比报告
uv run python src/eval_cot.py \
  --run-name e1a-sft-fable-uniform \
  --run-manifest results/runs/e1a-sft-fable-uniform.json \
  --compare-with results/e0_baseline/summary.json \
  --output-dir results/e1a_sft_uniform
```

</details>
