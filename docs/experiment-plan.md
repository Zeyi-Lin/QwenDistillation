# 实验计划：基于 Claude Fable 纯思维链蒸馏 Qwen3.5-4B（PyTRIO 最小闭环版）

> **状态**：待执行（Phase 1 最小闭环）  
> **目标模型**：`Qwen/Qwen3.5-4B`（PyTRIO 远程 LoRA 后训练）  
> **核心方向**：通用推理 + 数学 + 代码**纯思维链（Pure CoT）**蒸馏  
> **样本规模**：1,500–2,000 条精选训练样本（+ 100–200 条 held-out 验证集）  
> **实验追踪**：SwanLab（项目名：`qwen35-4b-fable-cot`）

---

## 1. 实验目标与核心假设

### 1.1 研究目标
验证在 **PyTRIO** 远程 LoRA 训练框架下，使用经过严格清洗的 **Claude Fable（Fable 5 / 5.1）纯思维链数据（1K–2K 精选样本）** 微调 `Qwen/Qwen3.5-4B`，能否同时实现：
1. **任务表现提升**：在独立 held-out 数学、代码与通用逻辑测试集上保持或提升正确率，且不损伤原有通用能力与非思考模式；
2. **思维链质量提升**：提升 `<think>...</think>` 的结构清晰度、有效自我校验能力与忠实度，同时控制思考长度不膨胀、不出现截断死循环。

### 1.2 核心假设（Phase 1 最小闭环验证）
- **H1（数据质量优先于规模）**：相比未经筛选或硬截断的大数据，1K–2K 条严格满足 `<think>...</think>` 完整性、长度不截断且经过领域均衡的精选 Fable CoT 样本，足以在 1 epoch LoRA SFT 内显著改善 Qwen3.5-4B 的思维链结构质量，且避免灾难性遗忘。
- **H2（Think/Answer 分层权重假说 — 可选消融 E1b）**：对 `<think>` 区间赋予略低权重（如 `0.5`）、对最终答案区间赋予 `1.0` 权重，相比全等权（`1.0`），能在保留 Fable 思考风格的同时减少对长 CoT 措辞的过拟合，提升最终答案准确率与 Token 效率。

---

## 2. 实验范围与阶段规划

### Phase 1：最小闭环（当前执行）
优先跑通完整端到端链路：**环境预检 → 数据清洗与统计 → E0 基线评测 → E1 异步 SFT → E0 vs E1 对比评测 → 写入报告**。

| 实验编号 | 名称 | 方法描述 | 权重/Loss 策略 | 目的 |
| :--- | :--- | :--- | :--- | :--- |
| **E0** | `baseline-qwen35-4b` | 原始 `Qwen/Qwen3.5-4B`（无 LoRA） | 仅推理评测 | 确立准确率、CoT 长度、CoT 质量与非思考模式基线 |
| **E1a** | `sft-fable-uniform` | 异步 Conversation-Mask LoRA SFT | Assistant 全区间 `weight=1.0`（含 `<think>`、答案、`<|im_end|>`）；System/User `weight=0.0` | 验证最小闭环标准 SFT 效果 |
| **E1b** *(可选)* | `sft-fable-weighted` | 异步 Think/Answer 分层权重 LoRA SFT | `<think>...</think>` `weight=0.5`；最终答案 + `<|im_end|>` `weight=1.0` | 验证分层权重能否抑制 CoT 冗长与过拟合 |

### Phase 2：进阶扩展（Phase 1 达标后启动，不在本轮强塞）
若 Phase 1 出现“**风格变好但硬指标未涨/小幅回落**”或希望继续冲高准确率，直接基于 Phase 1 保存的 `training_state` 与评测基座进入 Phase 2：
- **E2（纯 OPSD）**：用冻结 step-0 `Qwen/Qwen3.5-4B` 作为 Privileged Teacher（输入 `problem + Fable CoT + Answer`），Student 仅看 `problem` 进行 on-policy 采样，用带裁剪的逐 token reverse-KL（`importance_sampling`）更新；
- **E3（两阶段精炼）**：从 E1 的 `training_state` 恢复，叠加 **OPSD** / **SAR-OPD（Base Teacher 通用能力锚定）** / **GRPO（可验证数理代码 RLVR）**。

---

## 3. 数据源选型与清洗规范

### 3.1 候选数据源（纯 CoT，不含 Agent 工具调用噪音）

| 优先级 | 数据集 ID | 平台 | 原始规模 | 字段形态 | 说明 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **首选 A** | `HelioAI/Claude-Fable-5-5500x` | Hugging Face / ModelScope | ~5.5K | `prompt` / `reasoning` / `answer` | 结构干净的纯思维链三元组，最适合 1K–2K 精选闭环 |
| **首选 B** | `MoreThought/Fable-5.1-Max-Reasoning-Filtered-10000x` | Hugging Face | ~10K | Chat `messages` 或三元组 | 高密度已过滤 Fable 5.1 推理轨迹，覆盖复杂逻辑/数理/代码 |
| **备选 C** | `TheFusionCube/Fable-5-CoT-Traces` | Hugging Face | 中小规模 | CoT 轨迹 | 偏向代码与复杂问题求解 |
| **冒烟对照** | `angrygiraffe/claude-opus-4.6-4.7-reasoning-8.7k` | Hugging Face | ~8.7K | `messages`（含 `<think>`） | PyTRIO 官方示例已验证，可用于排障对照 |

> `src/prepare_data.py` 已同时兼容 **`prompt + reasoning + answer`** 与 **`messages`** 两种 schema，并支持读取本地 JSONL/Parquet 文件。

### 3.2 严格清洗与精选规则（目标：1,500–2,000 训练样本 + 150 验证样本）
1. **纯文本 CoT 过滤**：剔除含工具调用标签（如 `<tool_call>`、`bash`、`read_file` JSON 轨迹）、多模态图片占位或明显截断/乱码的样本。
2. **思考标签完整性**：统一封装为 Qwen3.5 原生格式：
   ```text
   <think>
   {reasoning}
   </think>

   {answer}
   ```
   确保 `reasoning` 非空且 `answer` 非空（过滤 `reasoning` < 80 字符或 `answer` < 10 字符的退化样本）。
3. **宁筛勿截断（核心防坑）**：使用 `Qwen/Qwen3.5-4B` 真实 tokenizer 计算完整样本长度，**直接丢弃超过 `MAX_LENGTH`（默认 `6144` 或 `8192`）的样本**，绝不从 `<think>` 中间硬截断（防止模型学出不闭合 `</think>` 的死循环）。
4. **去重与防泄漏**：
   - 基于标准化后的 `user prompt` 做精确去重（以及前 200 字符前缀去重）；
   - 剔除与 held-out 评测题重叠的样本。
5. **领域分层抽样（1K–2K 精选配比建议）**：
   使用启发式分类器将清洗池划分为 `math`、`code`、`general_reasoning`，目标配比约为 **35% 数学 / 35% 代码 / 30% 通用逻辑分析**（若源数据某类不足则按实际分布回填并在 `data/processed/stats.json` 如实记录）。
6. **固定划分**：按 `seed=42` 切分为：
   - `train.jsonl`：1,500–2,000 条（默认 `1600` 条）
   - `val.jsonl`：150 条（用于训练期验证 loss，**不参与梯度更新**）

---

## 4. 模型与 PyTRIO 训练设计

### 4.1 Tokenizer 与 ChatML 对齐检查（Step 0 必做）
在开始训练前，通过 `training_client.get_tokenizer()` 校验：
- `<|im_start|>`、`<|im_end|>`、`<think>`、`</think>` 的 token ID 与单/多 token 拆分行为；
- 所有样本使用 `add_special_tokens=False` 编码，避免重复插入 BOS/EOS；
- 确认每条样本手动右移对齐：
  - `model_input = tokens[:-1]`
  - `target_tokens = tokens[1:]`（`int32`）
  - `weights = weights[1:]`（`float32`，非 assistant 区间为 `0.0`，**不使用 `-100`**）。

### 4.2 Phase 1 超参数配置

| 超参数 | E1a（标准 SFT） | E1b（分层权重 SFT） | 备注 |
| :--- | :--- | :--- | :--- |
| `base_model` | `Qwen/Qwen3.5-4B` | `Qwen/Qwen3.5-4B` | 通过 `get_supported_models()` 校验 |
| `lora_rank` | `32` | `32` | 4B 模型 `rank=32` 性价比与容量平衡最好 |
| `train_attn` / `train_mlp` | `True` / `True` | `True` / `True` | 覆盖混合注意力与 MLP 线性层 |
| `learning_rate` | `1e-4` | `1e-4` | 若 20 step 内 loss 震荡或 val_loss 过早反弹，降为 `5e-5` |
| `batch_size` | `8` | `8` | 1,600 条样本 ≈ 200 steps / epoch |
| `num_epochs` | `1` | `1` | 1K–2K 样本先跑 1 epoch，避免过拟合；看 val_loss 决定是否扩至 2 epoch |
| `max_length` | `6144`（可扩展至 `8192`） | `6144` | 仅保留不截断样本 |
| `think_weight` / `answer_weight` | `1.0` / `1.0` | `0.5` / `1.0` | E1b 通过连续 `weights` 实现 |
| `eval_every_steps` | `50` | `50` | 监控 `val/loss` 与 `val/think_loss` / `val/answer_loss` |
| 保存产物 | `sampler_weights` + `training_state` | `sampler_weights` + `training_state` | `sampler_weights` 用于评测，`training_state` 为 Phase 2 留接口 |

### 4.3 SwanLab 实验追踪规范
- **Project**：`qwen35-4b-fable-cot`
- **Group**：`phase1-minimal-loop`
- **Tags**：`["qwen3.5-4b", "fable-cot", "sft", "phase1"]`
- **核心记录指标**：
  - 训练曲线：`train/loss`、`train/think_loss`、`train/answer_loss`、`train/tokens_per_batch`、`train/step_time_sec`
  - 验证曲线：`val/loss`、`val/think_loss`、`val/answer_loss`
  - 评测汇总：`eval/math_acc`、`eval/code_acc`、`eval/general_score`、`eval/non_thinking_pass`、`eval/think_close_rate`、`eval/truncation_rate`、`eval/avg_think_tokens`、`eval/avg_answer_tokens`、`eval/rep_4gram_rate`
  - 定性文本：`swanlab.Text` 记录 E0 vs E1 典型样本对比。

---

## 5. 双维度评测方案（表现 + 思维链质量）

最小闭环评测由 `src/eval_cot.py` 统一驱动，确保 **E0 与 E1 使用完全相同的 prompt、采样参数、停止符与判分逻辑**。

### 5.1 采样参数（遵循 Qwen3.5 官方建议）
- **Thinking 模式**：`temperature=0.6`、`top_p=0.95`、`max_tokens=4096`、`stop=[eos_token]`
- **Non-Thinking 体检模式**：`enable_thinking=False`（或显式空 `<think>\n\n</think>\n` 模板）、`temperature=0.7`、`top_p=0.8`、`max_tokens=512`

### 5.2 评测集构成（独立 Held-Out，零泄漏）
1. **数学客观题（可自动判分）**：内置 10 道高区分度验证题（快速冒烟） + 支持接入 `MATH-500` 子集（如抽样 100 题，覆盖代数/数论/几何/组合，自动提取 `\boxed{}` 判分）。
2. **代码客观题（可单测执行验证）**：内置 8 道算法与边界条件编程题（本地沙箱 `pytest`/单测验证） + 支持接入 `HumanEval+` / `MBPP+` 子集。
3. **通用推理与分析题（CoT 质量核心场）**：逻辑推理、系统设计排障、反直觉陷阱题，用于检验拆解清晰度与自我校验能力。
4. **防灾难性遗忘体检**：
   - 指令遵循约束题（严格格式/字数/JSON 约束）；
   - `enable_thinking=False` 直接回答测试（检查是否仍能正常关闭思考）。

### 5.3 思维链质量指标
| 指标 | 计算方式 | 健康目标 |
| :--- | :--- | :--- |
| `<think>` 闭合率 | 同时含 `<think>` 与 `</think>` 且答案非空的比例 | ≥ 98% |
| 截断/打满率 | 生成 token 数触达 `max_tokens` 上限的比例 | ≤ 5%（且不高于 E0） |
| 4-gram 重复率 | `<think>` 区间内重复 4-gram 占比（检测复读死循环） | ≤ E0 且 < 15% |
| 平均思考长度 & 效率 | `avg_think_tokens` 与 `准确率 / (avg_think_tokens / 1000)` | 长度可控，效率不下降 |
| 盲测 LLM-as-a-Judge（1–5 分） | 拆解清晰度 / 有效自我校验 / 忠实度 / 简洁度（4 维盲评） | E1 综合分 > E0 |

---

## 6. 执行顺序与 Go/No-Go 门控标准

### 执行步骤
```bash
# 0. 安装依赖并确认账号登录
uv sync
uv run trio login          # 若尚未登录
uv run swanlab login       # 若尚未登录
uv run swanlab ping && uv run swanlab verify

# 1. 下载、清洗并精选 1,600 训练 + 150 验证样本（同时输出 stats.json）
uv run python src/prepare_data.py \
  --dataset-id HelioAI/Claude-Fable-5-5500x \
  --max-train-samples 1600 \
  --val-samples 150 \
  --max-length 6144

# 2. 评测 E0 Baseline（Qwen/Qwen3.5-4B）
uv run python src/eval_cot.py \
  --run-name e0-baseline-qwen35-4b \
  --output-dir results/e0_baseline

# 3. 跑 E1a 最小闭环异步 SFT
uv run python src/train_sft.py \
  --run-name e1a-sft-fable-uniform \
  --train-file data/processed/train.jsonl \
  --val-file data/processed/val.jsonl \
  --num-epochs 1 \
  --batch-size 8 \
  --lora-rank 32 \
  --learning-rate 1e-4

# 4. 评测 E1a 并生成 E0 vs E1a 对比摘要（自动从 train_sft.py 生成的 manifest 读取 sampler_weights_path）
uv run python src/eval_cot.py \
  --run-name e1a-sft-fable-uniform \
  --run-manifest results/runs/e1a-sft-fable-uniform.json \
  --compare-with results/e0_baseline/summary.json \
  --output-dir results/e1a_sft_uniform
```

### Phase 1 闭环验收（Go/No-Go 门控）
- **通过（进入优化/Phase 2）**：
  - 训练全程稳定收敛，`val/loss` 相对 step 0 下降且末端未剧烈反弹；
  - `<think>` 闭合率 ≥ 98%，截断率不高于 E0；
  - 数学/代码客观题准确率 ≥ E0（理想情况 +2% 以上），且非思考/指令遵循体检无明显退化；
  - CoT 盲评清晰度与自我校验得分优于 E0。
- **若出现退化时的排查优先级**：
  1. 闭合率下降 / 截断飙升 → 检查是否存在超长样本被截断或 `<think>` token 编码错位；
  2. 准确率下降但风格变像 → 跑 **E1b（`--think-weight 0.5 --answer-weight 1.0`）** 或降低学习率至 `5e-5`，随后引入 Phase 2 **OPSD**。

---

## 7. Round 3 扩展计划（方向一 + 方向二：去混淆公平评测 & 纯 OPSD / 延长 OPSD 对照）

在 Phase 1 & Phase 2 首轮跑出 `E3-OPSD`（40 步）全面领先后，Round 3 聚焦两个核心验证：

### 7.1 方向二：补齐四象限算法矩阵
- **E2（`e2-opsd-pure`）**：跳过 SFT，直接从 Base `Qwen/Qwen3.5-4B` 跑 **60 步 Pure OPSD**（`bs=4, g=2, max_comp=2048, kl_coef=0.5, kl_clip=5.0, lr=2e-5`），验证 Stage 1 Fable SFT 是否必要；
- **E3-100（`e3-opsd-100steps`）**：从 `e3-opsd-from-e1a` 的 `training_state` 再续训 **+60 步**（累计 100 步，`seed=1042` 切新样本顺序，`max_completion_tokens=3072`, `max_total_tokens=10240`），摸清 OPSD 收敛天花板与难题提升幅度。

### 7.2 方向一：去混淆公平评测 + 跨领域 + 盲测 CoT 质量打分
- **消除 System Prompt 混杂**：`eval_cot.py` 默认使用空 `--system-prompt ""`（原生 Qwen3.5 聊天模板），避免 Base 模型在 `<think>` 内反复揣摩自定义提示词；
- **跨领域与语义双口径**：统一评测 **180 题**（内置 30 + `MATH-500` 100 题 + `HumanEval` 50 题），同时汇报 `MATH-500` 严格与语义准确率；
- **Budget Pareto 对照**：在 `max_tokens=4096` 档跑全五组（`E0 / E1a / E2 / E3-40 / E3-100`），并在 `max_tokens=8192` 档加跑 `E0 vs E3-100`，区分“预算内防截断收益”与“高预算真实上限收益”；
- **CoT 质量盲评（`src/judge_cot.py`）**：使用 PyTRIO 最强可用模型（自动首选 `Qwen/Qwen3.6-27B`）对 `E0 vs E3-100` 与 `E2 vs E3-100` 各做 30 题随机 A/B 盲测，从 `clarity / verification / faithfulness / conciseness` 四维量化打分。

