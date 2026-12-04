# QwenFable — Claude Fable 纯思维链蒸馏 Qwen3.5-4B（PyTRIO）

使用 **Claude Fable（Fable 5 / 5.1）** 通用/数理代码纯思维链数据集、`DeepMath-103K` 与 `MBPP` 可执行代码单测，基于 **PyTRIO** 远程 LoRA 后训练服务构建 **SFT → OPSD → GRPO → GRPO+27B-OPD（v2 & v3）** 五阶段推理蒸馏管线，蒸馏优化 `Qwen/Qwen3.5-4B`（并同台标定同词表 **`Qwen/Qwen3.8-27B`** 教师天花板与盲评裁判），使用 **SwanLab** 全流程记录实验。

## 实验总览（`base` → `sft-v2` → `opsd-v2` → `grpo-v1` → `grpo-opd-v2` → `grpo-opd-v3` vs `Qwen3.8-27B`）

![Qwen3.5-4B Reasoning Distillation Benchmark](docs/assets/benchmark_overview.png)

- **4K 实用预算冠军（`grpo-opd-v2`）**：空系统提示 `MATH-500` **`24% → 70%`（+46%，收复 4B→27B 差距 79.3%）**、平均 `<think>` **`-51.3%`**、Token 效率 **`3.40×`**；带系统提示 `MATH-500` **`72%`（语义 `73%`，条件准确率 `96.0%`）**、综合 **`78.3%`**、平均 `<think>` 仅 **`1,155t`**、Token 效率 **`3.94×`**；8K `HumanEval` **`90.0%`** 反超 27B 教师（`88.0%`）；
- **8K 深度推理 & 盲评冠军（`grpo-opd-v3`）**：空系统提示 8K `MATH-500` **`47% → 74%`（语义 `76%`，+27%/+29%）**、数理+代码综合 **`78.92%`（4B 历史最高）**、`<think>` 闭合率 **`85.8%`**、平均 `<think>` **`-52.0%`**（`2,059t`）；
- **`Qwen/Qwen3.8-27B` 盲测盲评（30 题）**：`grpo-opd-v3` 对 Base **`80.0%` 历史最高胜率（24W-3T-3L）**，`clarity 4.53` / `verification 4.10` / `overall 2.89 → 4.22（+1.32）`；`grpo-opd-v2` 对 Base **`76.7%` 胜率（23W-2T-5L，+1.28）**；
- **`Qwen/Qwen3.8-27B` 教师天花板参考**：4K `MATH-500 82% / HumanEval 88% / 952t`，8K `MATH-500 88% / HumanEval 88% / 1,235t`。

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
│   ├── experiment-report.md               # 完整五阶段 + 27B 天花板实验记录与全量对比报告
│   └── experiment-analysis-and-roadmap.md # 深度取证分析、实验脉络图与路线图
├── scripts/
│   ├── run_round4.sh                      # Stage 1-2 SFT + OPSD + 4路并行评测编排
│   ├── run_grpo_v1.sh                     # Stage 3 GRPO + 3路并行评测 + 27B盲评
│   ├── run_grpo_opd_v2.sh                 # Stage 4 Hybrid GRPO + 27B OPD + 评测 + 盲评
│   ├── run_eval_27b.sh                    # Qwen/Qwen3.8-27B 4K & 8K 教师天花板标定
│   ├── run_grpo_opd_v3.sh                 # Stage 5 多领域 Math+MBPP GRPO + 27B OPD 全流程
│   └── plot_benchmark.py                  # 从实测 JSON 一键重绘五阶段 + 27B 天花板 Benchmark 图
├── src/
│   ├── common.py                          # Qwen3.5 ChatML 构造、数学判分、PyTRIO 异步辅助
│   ├── prepare_data.py                    # 数据下载、纯 CoT 清洗、不截断过滤、System Prompt Dropout
│   ├── train_sft.py                       # Stage 1 异步 LoRA SFT
│   ├── train_opsd.py                      # Stage 2 异步 OPSD（Privileged Teacher + 裁剪 reverse-KL）
│   ├── train_grpo.py                      # Stage 3 异步 GRPO（DeepMath-103K + Soft Overlong + 反死循环）
│   ├── train_grpo_opd.py                  # Stage 4-5 多领域 Math+Code GRPO + Qwen3.8-27B 跨尺寸 OPD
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
