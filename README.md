# QwenFable — Claude Fable 纯思维链蒸馏 Qwen3.5-4B（PyTRIO）

使用 **Claude Fable（Fable 5 / 5.1）** 通用/数理代码纯思维链数据集与 `DeepMath-103K`，基于 **PyTRIO** 远程 LoRA 后训练服务构建 **SFT → OPSD → GRPO** 三阶段推理蒸馏管线，蒸馏优化 `Qwen/Qwen3.5-4B`，并使用 **SwanLab** 全流程记录实验。

## 实验总览（`base` → `sft-v2` → `opsd-v2` → `grpo-v1`）

![Qwen3.5-4B Reasoning Distillation Benchmark](docs/assets/benchmark_overview.png)

- **空系统提示 4K**：`MATH-500` **`24% → 61%`（+37%）**、`HumanEval` **`82% → 86%`**、平均 `<think>` **`-44.0%`**、Token 效率 **`2.75×`**；
- **空系统提示 8K**：`MATH-500` **`47% → 68%`（+21%）**、`HumanEval` **`86% → 92%`（46/50）**、平均 `<think>` **`-44.5%`**；
- **带系统提示 4K**：`MATH-500` **`70%`（语义 `71%`）**、闭合率 **`84.7%`**、Token 效率 **`3.60×`**；
- **`Qwen/Qwen3.8-27B` 盲测盲评（30 题）**：`grpo-v1` 对 Base **`63.3%` 胜率（19W-5T-6L）**，综合分 **`2.99 → 4.07（+1.08）`**。

## 核心文档

- 实验计划：[docs/experiment-plan.md](docs/experiment-plan.md)
- 实验报告：[docs/experiment-report.md](docs/experiment-report.md)
- 深度脉络与路线图：[docs/experiment-analysis-and-roadmap.md](docs/experiment-analysis-and-roadmap.md)

## 目录结构

```text
QwenFable/
├── docs/
│   ├── assets/
│   │   ├── benchmark_overview.png         # 300 DPI 四联 Benchmark 总览图
│   │   └── benchmark_overview.svg         # 矢量版 Benchmark 图
│   ├── experiment-plan.md                 # 实验设计、清洗规则、超参与验收标准
│   ├── experiment-report.md               # 完整三阶段实验记录与全量对比报告
│   └── experiment-analysis-and-roadmap.md # 深度取证分析、实验脉络图与路线图
├── scripts/
│   ├── run_round4.sh                      # V2 SFT + OPSD + 4路并行评测编排
│   ├── run_grpo_v1.sh                     # Stage 3 GRPO + 3路并行评测 + 27B盲评
│   └── plot_benchmark.py                  # 从实测 JSON 一键重绘 Benchmark 图
├── src/
│   ├── common.py                          # Qwen3.5 ChatML 构造、数学判分、PyTRIO 异步辅助
│   ├── prepare_data.py                    # 数据下载、纯 CoT 清洗、不截断过滤、System Prompt Dropout
│   ├── train_sft.py                       # Stage 1 异步 LoRA SFT
│   ├── train_opsd.py                      # Stage 2 异步 OPSD（Privileged Teacher + 裁剪 reverse-KL）
│   ├── train_grpo.py                      # Stage 3 异步 GRPO（DeepMath-103K + Soft Overlong + 反死循环）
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
