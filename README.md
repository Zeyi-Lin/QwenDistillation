# QwenFable — Claude Fable 纯思维链蒸馏 Qwen3.5-4B（PyTRIO）

使用 **Claude Fable（Fable 5 / 5.1）** 通用/数理代码纯思维链数据集，基于 **PyTRIO** 远程 LoRA 后训练服务蒸馏 `Qwen/Qwen3.5-4B`，并使用 **SwanLab** 全流程记录实验。

## 核心文档

- 实验计划：[docs/experiment-plan.md](docs/experiment-plan.md)
- 实验报告：[docs/experiment-report.md](docs/experiment-report.md)

## 目录结构

```text
QwenFable/
├── docs/
│   ├── experiment-plan.md     # 完整实验设计、清洗规则、超参与验收标准
│   └── experiment-report.md   # 实验记录与对比报告模板
├── src/
│   ├── common.py              # Qwen3.5 ChatML 构造、tokenizer 校验、PyTRIO 异步辅助
│   ├── prepare_data.py        # 数据下载、纯 CoT 清洗、不截断过滤、领域分层抽样 (1K–2K)
│   ├── train_sft.py           # PyTRIO 异步 SFT（支持等权 E1a 与 Think/Answer 分层权重 E1b）
│   ├── train_opsd.py          # Phase 2 异步 OPSD（Privileged Teacher + 裁剪 reverse-KL）
│   ├── eval_cot.py            # E0/E1/E3 双维度严格评测（支持 --extra-math500 扩展）
│   └── summarize_runs.py      # 汇总多轮 summary.json 生成统一对比表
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
