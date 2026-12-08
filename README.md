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

## 快速开始（Phase 1 最小闭环）

### 0. 安装依赖并登录
```bash
uv sync
uv run trio login
uv run swanlab login
uv run swanlab ping && uv run swanlab verify
```

### 1. 数据清洗与精选（1,600 训练 + 150 验证）
```bash
uv run python src/prepare_data.py \
  --dataset-id HelioAI/Claude-Fable-5-5500x \
  --max-train-samples 1600 \
  --val-samples 150 \
  --max-length 6144
```
也支持切换至 `MoreThought/Fable-5.1-Max-Reasoning-Filtered-10000x` 或本地 JSONL/Parquet 文件（`--local-file`）。

### 2. 跑 E0 Baseline 评测
```bash
uv run python src/eval_cot.py \
  --run-name e0-baseline-qwen35-4b \
  --output-dir results/e0_baseline
```

### 3. 跑 E1a 最小闭环异步 SFT
```bash
uv run python src/train_sft.py \
  --run-name e1a-sft-fable-uniform \
  --train-file data/processed/train.jsonl \
  --val-file data/processed/val.jsonl \
  --num-epochs 1 \
  --batch-size 8 \
  --lora-rank 32 \
  --learning-rate 1e-4
```
可选跑 **E1b 分层权重消融**（降低思考段权重，聚焦最终答案）：
```bash
uv run python src/train_sft.py \
  --run-name e1b-sft-fable-weighted \
  --think-weight 0.5 \
  --answer-weight 1.0
```

### 4. 评测 E1 并输出 E0 vs E1 对比报告
`train_sft.py` 会在 `results/runs/<run_name>.json` 自动记录远程生成的 `sampler_weights_path`，评测时直接通过 `--run-manifest` 读取即可，无需手动复制路径：
```bash
uv run python src/eval_cot.py \
  --run-name e1a-sft-fable-uniform \
  --run-manifest results/runs/e1a-sft-fable-uniform.json \
  --compare-with results/e0_baseline/summary.json \
  --output-dir results/e1a_sft_uniform
```
