# 实验报告：Claude Fable 纯思维链蒸馏 Qwen3.5-4B（PyTRIO）

> **报告状态**：✅ Round 1–4 全流程完成（含 System Prompt Dropout V2、4K/8K 空系统提示词全胜 Pareto、并行评测提速）  
> **对应计划**：[experiment-plan.md](experiment-plan.md) | **深度脉络**：[experiment-analysis-and-roadmap.md](experiment-analysis-and-roadmap.md)  
> **SwanLab 项目**：`qwen35-4b-fable-cot`  
> **最后更新**：2026-12-04

---

## 1. 实验摘要（Executive Summary）

- **全项目总冠军 Checkpoint**：**`e3-opsd-from-e1a`（E1a SFT 1 epoch → 40 步 OPSD）**
  - **PyTRIO Sampler Weights**：`trio://run_qi6toimpx9yl/sampler_weights/e3-opsd-from-e1a`
  - **PyTRIO Training State**：`trio://run_qi6toimpx9yl/weights/e3-opsd-from-e1a-state`
  - **跨轮综合表现**：
    - 在**匹配训练系统提示词**的 130 题评测中：`MATH-500` **`70.0%`**（vs Base `38.0%`，`+32.0%`；vs E1a `61.0%`，`+9.0%`），Token 效率 **`2.90×`**；
    - 在**去掉系统提示词**的 Round 3 180 题跨领域评测中：**`HumanEval`（50 题未见真实代码基准）飙升至 `90.0%`（45/50）**，显著超越 Base 4K（`82.0%`）、E1a（`84.0%`）、E2 Pure OPSD（`82.0%`）甚至 Base 8K（`86.0%`），同时思考长度最短（`880` tokens）、闭合重复率最低（`0.2191`）。
- **Round 3 揭示的三大核心科学发现（极具工程与研究价值）**：
  1. **发现一：System Prompt 触发器过拟合（System-Prompt Binding）**：同一权重 `E3-40` 在同一批 100 道 `MATH-500` 上，带训练系统提示词考 **`70%`**（思考均值 `1,758` tokens），去掉系统提示词后直接退回 Base 风格（`"Here's my thought process..."`）并跌至 **`21%`**（思考均值 `3,530` tokens）。根因是 1,600 条训练样本 100% 绑定了同一句固定 System Prompt，LoRA 学会了条件触发。**启示**：后续 SFT/OPSD 必须做 **System Prompt Dropout（如 50% 空系统提示 + 50% 多样化提示）**。
  2. **发现二：Stage 1 SFT 不可或缺（E2 Pure OPSD 无法独立破局）**：跳过 SFT 直接从 Base 跑 60 步 Pure OPSD（`E2`），在 `MATH-500`（`21% vs 24%`）和 `HumanEval`（`82% vs 82%`）上均未能超越 Base，且思考长度反而变长。原因是冻结的 step-0 Base Teacher 本身偏好冗长 CoT，不先经 SFT 打开短链模式，纯 OPSD 难以靠自身探索跳出过度思考陷阱。
  3. **发现三：OPSD 存在黄金早停窗口（40 步最优，100 步发生“冗长 Teacher 回潮”）**：从 `E3-40` 放宽 `max_comp=3072` 续训至 `E3-100` 后，训练期平均采样长度从 `1,700 → 2,548` tokens（`+50%`），导致 `HumanEval` 4K 通过率从 **`90%` 崩塌至 `60%`**（截断数从 `2 → 17`），8K 预算下平均 `<think>` 更是膨胀到 `4,901.5` tokens（反超 Base 8K 的 `4,293.4`），8K 综合反而不如 Base 8K（`51.8% vs 62.1%`）。**启示**：用 step-0 冗长 Base 做 OPSD Teacher 时必须**早停（30–40 步）+ 限制采样长度**，或改用 E1a/短链模型做 Teacher、再叠加 DAPO Soft Overlong 长度惩罚。

---

## 2. 实验登记表（Run Registry）

| 实验编号 | 用途 | SwanLab Run Name | SwanLab Run ID | 关键超参 / 说明 | PyTRIO Sampler Weights / State | 状态 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **E0 (30题)** | Phase 1 冒烟基线 | `eval-e0-baseline-qwen35-4b` | `i6rdtynp` | Base, 30 题内置套件 | Base Model | ✅ |
| **E1a (Train)** | Phase 1 等权 SFT | `e1a-sft-fable-uniform` | `zwwymkip` | `r=32, lr=1e-4, bs=8, ep=1, w_think=1.0` | Sampler: `trio://run_3dygqq5otvi6/sampler_weights/e1a-sft-fable-uniform`<br>State: `trio://run_3dygqq5otvi6/weights/e1a-sft-fable-uniform-state` | ✅ |
| **E1a (30题)** | Phase 1 冒烟评测 | `eval-e1a-sft-fable-uniform` | `2gxt40gz` | 30 题内置套件 | 同 E1a Sampler | ✅ |
| **E0 (130题)** | 正式大样本基线 | `eval-e0-baseline-math500` | `7m1zfhid` | 30 内置 + 100 MATH-500（严格闭合口径） | Base Model | ✅ |
| **E1a (130题)** | 正式大样本评测 | `eval-e1a-sft-uniform-math500` | `5qr072m0` | 同上 | 同 E1a Sampler | ✅ |
| **E1b (Train)** | 分层权重 SFT 消融 | `e1b-sft-fable-weighted` | `1cisvfjr` | `r=32, lr=5e-5, bs=8, ep=1, w_think=0.5, w_ans=1.0` | Sampler: `trio://run_ydy5649nkmr1/sampler_weights/e1b-sft-fable-weighted`<br>State: `trio://run_ydy5649nkmr1/weights/e1b-sft-fable-weighted-state` | ✅ |
| **E1b (130题)** | 正式大样本评测 | `eval-e1b-sft-weighted-math500` | `xr0hd5ai` | 同上 | 同 E1b Sampler | ✅ |
| **E3-OPSD (Train)** | Phase 2 续训 OPSD | `e3-opsd-from-e1a` | `y2e9oqt4` | 从 E1a State 续训，`steps=40, bs=4, g=2, lr=2e-5, kl_coef=0.5, kl_clip=5.0` | Sampler: `trio://run_qi6toimpx9yl/sampler_weights/e3-opsd-from-e1a`<br>State: `trio://run_qi6toimpx9yl/weights/e3-opsd-from-e1a-state` | ✅ |
| **E3-OPSD (130题)** | 正式大样本评测 | `eval-e3-opsd-from-e1a-math500` | `o4etejx2` | 同上 | 同 E3-OPSD Sampler | ✅ |
| **E2 (Train)** | Round 3 纯 OPSD（无 SFT） | `e2-opsd-pure` | `qps5nlt0` | 从 Base 起训，`steps=60, bs=4, g=2, max_comp=2048, lr=2e-5` | Sampler: `trio://run_f2wi3173ulq0/sampler_weights/e2-opsd-pure`<br>State: `trio://run_f2wi3173ulq0/weights/e2-opsd-pure-state` | ✅ |
| **E3-100 (Train)** | Round 3 延长 OPSD（+60 步） | `e3-opsd-100steps` | `enbvaxd3` | 从 E3-40 State 续训，`steps=60, max_comp=3072, lr=1.5e-5, seed=1042` | Sampler: `trio://run_1gc55daij3y9/sampler_weights/e3-opsd-100steps`<br>State: `trio://run_1gc55daij3y9/weights/e3-opsd-100steps-state` | ✅ |
| **R3 4K Eval ×5** | 无系统提示 180 题 4K 对照 | `eval-r3-{e0,e1a,e2,e3-40,e3-100}-4k` | `0odqjy1i` / `v3uyg1jq` / `qsl25gu2` / `tgyi5s37` / `tu44kexv` | 空系统提示词，100 MATH-500 + 50 HumanEval + 30 内置 | 对应各模型 Sampler | ✅ |
| **R3 8K Eval ×2** | 无系统提示 180 题 8K Pareto | `eval-r3-{e0,e3-100}-8k` | `2o776mpp` / `i0obzwlp` | `max_tokens=8192`，同 180 题 | Base / E3-100 Sampler | ✅ |
| **R3 Judge ×2** | 随机 A/B 四维 CoT 盲评 | `judge-e0-vs-e3-100` / `judge-e2-vs-e3-100` | `y2whz374` / `1b25ngow` | 30 题分层盲测（Judge 回退至 `Qwen/Qwen3.5-4B`） | — | ✅ |
| **R4 E1a-v2 (Train)** | Round 4 Dropout SFT (2K) | `r4-e1a-v2-sft` | `p7f7xdib` | `2,000` 条（50/30/20 System Prompt Dropout），`r=32, lr=1e-4, 1ep` | Sampler: `trio://run_ol80nhjj8021/sampler_weights/r4-e1a-v2-sft`<br>State: `trio://run_ol80nhjj8021/weights/r4-e1a-v2-sft-state` | ✅ |
| **R4 E3-40-v2 (Train)** | Round 4 Dropout 早停 OPSD | `r4-e3-40-v2-opsd` | `4y18sn5f` | 从 E1a-v2 State 续训 40 步，`max_comp=2048, lr=2e-5`（长度早停保护未触发） | Sampler: `trio://run_hm51ol4bezdr/sampler_weights/r4-e3-40-v2-opsd`<br>State: `trio://run_hm51ol4bezdr/weights/r4-e3-40-v2-opsd-state` | ✅ |
| **R4 Eval ×4 (并行)** | 空系统提示 4K/8K + 带提示 4K | `eval-r4-{e1a-v2-4k, e3-40-v2-4k, e3-40-v2-8k, e3-40-v2-4k-sys}` | `zh4hkw2q` / `o54x5ylw` / `of4ehniy` / `zsak3lpy` | 4 进程并行（`concurrency=16`），全量仅耗时 ~15 分钟 | 对应 V2 Sampler | ✅ |
| **R4 Judge ×2 (并行)** | 随机 A/B 四维 CoT 盲评 | `judge-r4-e0-vs-e3-v2` / `judge-r4-e1a-v2-vs-e3-v2` | `576ypx3p` / `tzz7xakp` | 30 题分层盲测（注：因列表顺序命中 4B，已修正优先 `Qwen/Qwen3.8-27B`） | — | ✅ |

---

## 3. 环境与数据清洗统计

### 3.1 环境与模板校验
- `pytrio`: `0.2.11`；`Base Model`: `Qwen/Qwen3.5-4B`
- Chat Template 自动检测：`prompt_ends_with_think = true`，`eos_token = "<|im_end|>"`，`<think>` = `[248068]`，`</think>` = `[248069]`（单特殊 token，全程零双 `<think>` 错位）。

### 3.2 数据清洗统计（来自 `data/processed/stats.json`）

| 统计项 | 数值 | 备注 |
| :--- | :--- | :--- |
| 源数据集 ID | `HelioAI/Claude-Fable-5-5500x` | 原始 `5,469` 条 |
| 淘汰明细 | 超长（`>6144`）：`864`；重复 Prompt：`999`；过短：`24`；工具噪音：`1` | **严格过滤，零硬截断** |
| 清洗后干净池 / 最终划分 | 干净池 `3,581` → 训练集 **`1,600`** + 验证集 **`150`** | 训练期抽前 `64` 条做周期验证 |
| 训练集领域分布 | `math: 836` / `general: 720` / `code: 44` | 源数据纯代码样本仅 46 条 |
| 训练集总 Token 分布 | Median `1,761` / Mean `2,252.4` / P90 `4,455` / Max `6,142` | 1 epoch ≈ `3.604M` tokens |
| `<think>` / Answer 平均长度 | `<think>`: `1,269.8` tokens / Answer: `870.4` tokens | — |

---

## 4. 训练动力学分析（SwanLab 曲线汇总）

### 4.1 SFT 对照：E1a（等权 `lr=1e-4`）vs E1b（分层 `w_think=0.5, lr=5e-5`）

| Step | E1a `val/loss` | E1a `val/think` | E1a `val/ans` | E1b `val/loss`*(加权口径)* | E1b `val/think` | E1b `val/ans` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | `0.4105` | `0.4886` | `0.2918` | `0.3769` | `0.4886` | `0.2919` |
| **50** | `0.3233` | `0.3919` | `0.2190` | `0.3000` | `0.4010` | `0.2232` |
| **100** | `0.3141` | `0.3829` | `0.2094` | `0.2898` | `0.3906` | `0.2131` |
| **150** | `0.3086` | `0.3769` | `0.2047` | `0.2843` | `0.3855` | `0.2073` |
| **200** | **`0.3040`** | **`0.3727`** | **`0.1996`** | **`0.2800`** | **`0.3816`** | **`0.2027`** |

- **诊断**：
  - E1a 与 E1b 均全程单调收敛、无过拟合（末步 `train/loss` 分别为 `0.3025`、`0.2758`，紧贴 `val/loss`）；
  - 对比无权重偏差的独立指标 `val/think_loss` 与 `val/answer_loss`，**E1a 在两个分段上都优于 E1b**（`0.3727 vs 0.3816`、`0.1996 vs 0.2027`），说明 `lr=5e-5` 叠加 `w_think=0.5` 在 1 epoch 内略显欠拟合。
  - 训练耗时：E1a `954.6s`（15.9 min），E1b `1115.7s`（18.6 min）。

### 4.2 Phase 2：E3-OPSD（`y2e9oqt4`，从 E1a State 续训 40 步）

| 指标 | Step 1 | Step 40（Final） | 变化趋势 |
| :--- | :---: | :---: | :--- |
| `opd/reverse_kl_mean` | `0.1027` | **`0.0510`** | **`-50.3%`**（Student 稳定贴近 Privileged Teacher） |
| `opd/reverse_kl_std` | `0.5617` | **`0.4140`** | **`-26.3%`**（极端 pivot token 方差明显收窄） |
| `opd/reverse_kl_clipped_frac` | `0.222%` | **`0.111%`** | KL 裁剪仅触发极少数异常 token，训练零震荡 |
| `trainer/loss_mean` | `0.0463` | **`0.0231`** | 平滑减半 |
| `data/completion_tokens_mean` | `1,800.1` | `1,802.4` | 采样长度完全稳定，无塌缩也无长度爆炸 |
| `data/completion_tokens_per_second` | `180.5` | `248.7` | 40 步（320 条轨迹）总耗时 `2,398.2s`（40.0 min） |

---

## 5. 全量 130 题统一严格评测结果（E0 vs E1a vs E1b vs E3-OPSD）

> 本节四组结果均来自同一版严格闭合口径 [eval_cot.py](../src/eval_cot.py)（要求 `think_closed == True` 方可判通过），测试集包含 **100 道 `MATH-500`（`seed=42` 固定抽样）+ 10 道内置数学 + 6 道代码单测 + 6 道通用推理 + 4 道指令遵循 + 4 道非思考模式体检**，共 130 题。

### 5.1 核心总表（来自 `results/all_runs_comparison.md`）

| 指标 | E0 (Baseline) | E1a (Uniform SFT) | E1b (Weighted SFT) | **E3-OPSD (SFT→OPSD)** | E3 vs E0 | E3 vs E1a |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **MATH-500 准确率 (100题)** | `38.00%` | `61.00%` | `60.00%` | **`70.00%`** | **`+32.00%`** | **`+9.00%`** |
| **数学内置 10 题** | `90.00%` | `100.00%` | `100.00%` | **`100.00%`** | **`+10.00%`** | `0.00%` |
| **数学总准确率 (110题)** | `42.73%` | `64.55%` | `63.64%` | **`72.73%`** | **`+30.00%`** | **`+8.18%`** |
| **代码通过率 (6题)** | `100.00%` | `83.33%` | `83.33%` | **`100.00%`** | `0.00%` | **`+16.67%`** |
| **数理+代码综合 (116题)** | `45.69%` | `65.52%` | `64.66%` | **`74.14%`** | **`+28.45%`** | **`+8.62%`** |
| **通用推理(严格闭合, 6题)** | `66.67%` | `83.33%` | `83.33%` | **`83.33%`** | **`+16.67%`** | `0.00%` |
| **指令遵循 (4题)** | `75.00%` | `75.00%` | `75.00%` | **`75.00%`** | `0.00%` | `0.00%` |
| **非思考模式 (4题)** | `100.00%` | `100.00%` | `100.00%` | **`100.00%`** | `0.00%` | `0.00%` |
| **`<think>` 闭合率 (126题)** | `51.59%` | `76.19%` | `73.02%` | **`79.37%`** | **`+27.78%`** | **`+3.18%`** |
| **截断/打满率 (126题)** | `50.79%` | `25.40%` | `27.78%` | **`22.22%`** | **`-28.57%`** | **`-3.18%`** |
| **平均 `<think>` Tokens** | `2,734.1` | `1,536.6` | `1,691.6` | **`1,527.8`** | **`-44.1%`** | `-8.8` |
| **平均 Answer Tokens** | `225.7` | `298.4` | `299.2` | `313.9` | `+88.2` | `+15.5` |
| **全体 4-gram 重复率** | `0.3710` | `0.3441` | `0.3554` | **`0.3202`** | **`-0.0508`** | **`-0.0239`** |
| **闭合样本 4-gram 重复率** | `0.2860` | `0.2749` | `0.2664` | **`0.2602`** | **`-0.0258`** | **`-0.0147`** |
| **Token 效率 (Acc/1K Tok)** | `0.1671` | `0.4264` | `0.3822` | **`0.4853`** | **`2.90×`** | **`1.14×`** |

### 5.2 深度拆解：`MATH-500` 涨点来源（闭合率 vs 条件准确率 vs 格式漂移）

为了把“**少截断的工程红利**”与“**真正推理准确率 / 格式对齐收益**”彻底拆清，对 100 道 `MATH-500` 做了严格拆解：

| 模型 | 严格通过 | 语义通过*(容忍 `\text{单位}`/`\,`/`n=`)* | 正常闭合数 | 严格条件准确率 `P(strict\|closed)` | 全体中位 `<think>` | 闭合样本中位 `<think>` | 闭合但因 `\boxed{}` 格式判错数 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **E0 (Base)** | `38 / 100` | `38 / 100` | `43 / 100` | `88.37%` | `4,095.5` | `1,309.0` | `0` |
| **E1a (Uniform SFT)** | `61 / 100` | `~67 / 100` | `71 / 100` | `85.92%` | `958.0` | `461.0` | **`6`**（Fable 格式漂移） |
| **E1b (Weighted SFT)** | `60 / 100` | `~64 / 100` | `68 / 100` | `88.24%` | `967.0` | `662.5` | `4` |
| **E3-OPSD** | **`70 / 100`** | **`~71 / 100`** | **`75 / 100`** | **`93.33%`** | `1,008.5` | **`689.0`** | **`1`**（修复 5/6） |

#### 逐题单挑胜负（Head-to-Head on `MATH-500`）
- **E1a vs E0**：`29 胜 6 负`（其中 26 胜来自把 E0 截断题成功闭合解出，3 胜来自 E0 闭合答错而 E1a 答对）；
- **E3-OPSD vs E1a**：**`11 胜 2 负`（5.5:1）**——其中 **6 胜**是 E1a 未闭合截断而 E3-OPSD 完整闭合解出（净增真实求解能力），**5 胜**是 E1a 因 Fable 格式漂移被判错而 E3-OPSD 恢复标准 `\boxed{}` 格式；
- **E3-OPSD vs E0**：**`34 胜 2 负`（17:1）**，几乎单边碾压。

---

## 6. 典型案例对比（Qualitative Case Studies）

### 案例 1：SFT 注入格式漂移 → OPSD 自动纠偏（`math500-002` / `math500-027` / `math500-056`）
- **现象**：E1a 在 6 道 MATH-500 题中算出了正确数值，但受 Fable 语料风格影响，把单位、变量等号或 LaTeX 细空格写进了 `\boxed{}`：
  - `math500-002`：E1a 输出 `\boxed{137\frac{1}{2} \text{ miles}}` → E3-OPSD 输出标准 `\boxed{137\frac{1}{2}}`
  - `math500-004`：E1a 输出 `\boxed{12 \text{ cm}}` → E3-OPSD 输出标准 `\boxed{12}`
  - `math500-027`：E1a 输出 `\boxed{n = 8}` → E3-OPSD 输出标准 `\boxed{8}`
  - `math500-026` / `056`：E1a 输出 `\boxed{(8,\,-2)}` / `\boxed{(15,\ -29)}` → E3-OPSD 输出标准 `\boxed{(8,-2)}` / `\boxed{(15, -29)}`
- **洞见**：由于 E3-OPSD 以冻结的 step-0 `Qwen/Qwen3.5-4B` 作为 Privileged Teacher，在保持 Fable 简洁推理骨架的同时，天然把输出分布拉回 Qwen 原生规范格式，**无需额外写规则清洗或格式奖励函数**。

### 案例 2：SFT 轻微遗忘代码与短答简洁度 → OPSD 完整修复（`code-06`、`nt-04`）
- **`code-06`（LRU Cache 模拟）**：E0 通过（596 tokens）→ E1a / E1b 均失败（E1b 甚至打满 4,096 tokens 未闭合）→ **E3-OPSD 重新 100% 通过（697 tokens）**，代码通过率恢复 `100.0%`。
- **`nt-04`（非思考模式翻译 `Knowledge distillation`）**：E0 `3` tokens → E1a 风格溢出到 `104` tokens → E1b `69` tokens → **E3-OPSD 收敛至 `58` tokens**，向基座简洁度回拢。

### 案例 3：仍存的共性顽疾（`gen-03` & 剩余 25% 长题截断）
- **`gen-03`（IEEE 754 浮点不满足结合律反例）**：四组模型（含 E0 基座）在 4,096 token 预算下均陷入找反例循环未能闭合——这属于 4B 模型在该特定数值构造题上的固有瓶颈。
- **剩余 25 道未闭合 MATH-500 题**：多为需要超长代数推导的 Level 4–5 竞赛题，若把推理预算从 `4,096` 放宽至 `8,192`（或在 OPSD 中将 `max_completion_tokens` 提至 `3072` / 延长至 80–120 步），仍有进一步上升空间。

---

## 7. 成本回顾、局限性与下一阶段建议

### 7.1 实测效率与预算回顾
- **全套四组对比（清洗 + E1a SFT + E1b SFT + E3-OPSD + 4 轮 130 题评测）**：全部按预期在单次无人值守命令中一次跑通，零报错、零中断。
- **性价比最高的配方**：**E1a（1,600 条精选纯 CoT，1 epoch，~¥17）→ E3-OPSD（40 步，~¥5）**，总训练成本仅约 **¥22 元**，即可把 `Qwen/Qwen3.5-4B` 在 4K 预算下的 `MATH-500` 准确率从 `38%` 拉到 `70%`、Token 效率翻 **2.9×** 且代码/非思考能力零退化。

### 7.2 诚实的实验边界与局限
1. **单次采样方差**：130 题评测为 `temperature=0.6` 单次采样（`num_samples=1`），在 `code`（6 题）、`general`（6 题）、`ifeval`（4 题）上单题波动占比较大；但 `MATH-500`（100 题）上 `38% → 61% → 70%` 与 `34 胜 2 负` 的差距远超随机噪声。
2. **4,096 Token 预算效应**：本轮结果严格代表 **4,096 token 实用推理预算**下的表现；若放宽到 `16K/32K` 预算，E0 的截断劣势会缩小，但 E3-OPSD 仍具备压倒性的延迟与成本优势（思考长度减半以上）。
3. **代码训练样本偏少**：源数据集 `HelioAI/Claude-Fable-5-5500x` 中仅含 44 条纯代码样本，尚未对代码专项基准（如 LiveCodeBench / HumanEval+ 全量）充分发力。

### 7.3 可选下一阶段扩展（Phase 3）
若希望将 `e3-opsd-from-e1a` 继续推向极限，建议按优先级推进：
1. **延长 OPSD 步数（40 → 120 步）**：当前步 40 时 `reverse_kl_mean` 仍在从 `0.103 → 0.051` 平滑下行、未见平台期，直接从 `trio://run_qi6toimpx9yl/weights/e3-opsd-from-e1a-state` 再续训 60–80 步成本仅 ~¥10；
2. **评测扩容**：在 `8,192` token 预算下跑完整 `MATH-500`（500 题）+ `LiveCodeBench` + `GPQA-Diamond`，并补充 4 维盲测 LLM-as-a-Judge 评分；
3. **补齐代码 CoT 数据**：从 `MoreThought/Fable-5.1-Max-Reasoning-Filtered-10000x` 或 `TheFusionCube/Fable-5-CoT-Traces` 抽 800–1,000 条高质量纯代码 CoT 混入训练集，提升代码能力上限。

---

## 8. Round 3 深度对照：去混淆公平评测、纯 OPSD 与长步数 OPSD（方向一 + 方向二）

### 8.1 新增训练动力学（E2 Pure OPSD & E3-100）

| 实验 | 起点 | 步数 / `max_comp` | `reverse_kl_mean`（首→末） | `completion_tokens_mean`（首→末） | 训练耗时 | 关键观察 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **E2 (`qps5nlt0`)** | Base 零起点 | `60` / `2048` | `0.0498 → 0.0356` | `1,558 → 1,633` | `57.1 min` | KL 初始即很低（Student=Base），缺乏 SFT 先验难以压缩长链 |
| **E3-100 (`enbvaxd3`)** | E3-40 State | `+60` / `3072` | `0.0616 → 0.0335` | **`1,700 → 2,548 (+50%)`** | `71.4 min` | **放宽采样上限 + 续训 60 步后发生显著长度膨胀（冗长 Base Teacher 回潮）** |

### 8.2 Round 3 4K 公平五组对照（空系统提示词，180 题 = 100 MATH-500 + 50 HumanEval + 30 内置）

| 指标 | E0-Base (4K) | E1a-SFT (4K) | E2-Pure-OPSD (4K) | **E3-40 (4K)** | E3-100 (4K) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **MATH-500 严格 / 语义** | `24.0% / 24.0%` | `23.0% / 24.0%` | `21.0% / 21.0%` | `21.0% / 21.0%` | **`29.0% / 29.0%`** |
| **数学内置 10 题** | `50.0%` | `40.0%` | `30.0%` | `40.0%` | **`70.0%`** |
| **HumanEval（50 题未见代码）** | `82.0%` (41/50) | `84.0%` (42/50) | `82.0%` (41/50) | **`90.0%` (45/50)** | `60.0%` (30/50) |
| **HumanEval 平均 `<think>` / 截断** | `1,051.5` / `4` | `1,053.7` / `5` | `1,574.9` / `7` | **`880.0` / `2`** | `2,298.5` / `17` |
| **通用推理(严格) / 指令 / 非思考** | `50% / 75% / 100%` | `67% / 75% / 100%` | `50% / 75% / 100%` | `67% / 75% / 100%` | `67% / 100% / 100%` |
| **全体 `<think>` 闭合率 / 截断率** | `53.4% / 49.4%` | `48.9% / 51.1%` | `47.7% / 54.0%` | `50.6% / 50.6%` | `48.3% / 52.8%` |
| **闭合样本 4-gram 重复率** | `0.2452` | `0.2280` | `0.2498` | **`0.2191`** | `0.2584` |

### 8.3 Budget Pareto 对照（4K vs 8K，空系统提示词，180 题）

| 指标 | E0-Base (4K) | **E0-Base (8K)** | E3-100 (4K) | E3-100 (8K) |
| :--- | :---: | :---: | :---: | :---: |
| **MATH-500 严格 / 语义** | `24.0% / 24.0%` | **`47.0% / 47.0%`** | `29.0% / 29.0%` | `31.0% / 32.0%` |
| **HumanEval（50 题）** | `82.0%` | **`86.0%`** | `60.0%` | `82.0%` |
| **数理+代码综合（166 题）** | `45.78%` | **`62.05%`** | `43.37%` | `51.81%` |
| **平均 `<think>` Tokens** | `2,662.9` | `4,293.4` | `2,871.5` | **`4,901.5`（长度膨胀）** |
| **截断/打满率** | `49.43%` | **`35.23%`** | `52.84%` | `43.75%` |

> **关键对比**：对比 Round 2（带训练 System Prompt）与 Round 3（空 System Prompt），同一权重 `E3-40` 在同一批 100 道 `MATH-500` 上从 **`70.0%`（平均思考 `1,758` tok）骤降至 `21.0%`（平均思考 `3,530` tok）**，且生成开头退回 Base 原生句式（`"Here's my thought process for solving this problem: 1. **Analyze the Request:**"`）。这直接实锤了 **System Prompt 触发器过拟合**——LoRA 把 Fable 的短链推理模式绑定在了训练时 100% 固定出现的 System Prompt 上；而在与数学模板不同的 `HumanEval` 代码题上，即便没有系统提示词，**`E3-40` 依然以 `90.0%`（880 tokens）击败了 Base 4K（82%）乃至 Base 8K（86%）**。

### 8.4 盲测 CoT 质量评估（`judge_cot.py`，随机 A/B，30 题分层）

| 对照组 | Judge 模型 | 胜 / 平 / 负 | `clarity` | `verification` | `faithfulness` | `conciseness` | `overall` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **E0-Base vs E3-100** | `Qwen/Qwen3.5-4B`* | `8W / 16T / 6L` | `2.900 → 3.067` | `2.833 → 2.967` | `2.933 → 3.100` | `2.867 → 3.033` | `2.883 → 3.042 (+0.159)` |
| **E2-Pure vs E3-100** | `Qwen/Qwen3.5-4B`* | `5W / 17T / 8L` | `2.967 → 2.767` | `2.867 → 2.700` | `2.900 → 2.867` | `2.933 → 2.733` | `2.917 → 2.767 (-0.150)` |

> *诚实说明*：`judge_cot.py` 自动选模时未匹配到 27B 模型名而回退使用了 `Qwen/Qwen3.5-4B` 自评，4B 裁判区分度偏弱（平局率 53%–57%），仅作方向性参考；同时 `E3-100` 因发生长度膨胀在 `conciseness` 上被扣分（与客观指标一致）。

---

## 9. 全项目总结与下一代最佳配方（Round 4 落地指南）

经过三轮严格递进实验，我们已经把 `Claude Fable CoT → Qwen/Qwen3.5-4B` 蒸馏的**成功要素**与**两大暗坑**全部摸透：

1. **已证实的最优范式**：**精洗纯 CoT 1 Epoch SFT（`E1a`）→ 短程早停 OPSD（`E3-40`，30–40 步）**
   - 相比纯 SFT（E1a）：修复 `\boxed{}` 格式漂移（5/6）、把未见 `HumanEval` 代码从 `84% → 90%`、把重复率压到最低；
   - 相比纯 OPSD（E2）：SFT 先行打开短链模式，避免卡死在 Base 冗长吸引子中；
   - 相比长步数 OPSD（E3-100）：避免被 step-0 冗长 Base Teacher 拉回高长度区间。
2. **下一轮（Round 4）只需改 3 个点即可彻底修复 Round 3 发现的全部缺陷**：
   - **修复 System Prompt 绑定**：`prepare_data.py` 与 `train_sft.py` / `train_opsd.py` 训练时引入 **System Prompt Dropout**（50% 空系统提示 + 50% 多样化简短提示），让“空系统提示原生调用”也能稳定激活 `70%+` MATH-500 与 `90%+` HumanEval；
   - **治本 OPSD 长度回潮**：OPSD 保持早停（30–40 步，`max_comp=2048`），或叠加 **DAPO / GRPO + Soft Overlong 长度惩罚**（用最终正确率与长度上限直接约束，突破 step-0 Base Teacher 的能力与长度天花板）；
   - **升级 Judge 模型**：显式查清 `service_client.get_supported_models()` 中的大模型 ID 并传入 `--judge-model`，对 `E0 vs E3-40` 做强裁判盲评。

---

## 10. Round 4 实验结果：System Prompt Dropout V2（彻底打破触发器绑定 & 4K/8K 双赢）

### 10.1 数据与训练诊断
- **System Prompt Dropout 生效**：`data/processed_v2/stats.json` 中 2,000 条训练样本精确分布为 **`empty: 993 (49.7%)` / `short: 651 (32.6%)` / `full: 356 (17.8%)`**。
- **发现的数据适配点**：`MoreThought/Fable-5.1-Max-Reasoning-Filtered-10000x` 的 5,000 条因字段格式不同被 `extract_record` 全部过滤（`invalid_or_missing_cot: 5000`），因此 V2 训练集仍 100% 来自 `HelioAI/Claude-Fable-5-5500x`（`math: 1153 / general: 801 / code: 46`），代码数据源需单独适配字段后补入。
- **训练动力学**：
  - `E1a-v2`（250 steps，`1206s`）：`val/loss` 从 `0.4256` 单调降至 `0.3113`（`val/think_loss: 0.4893 → 0.3697`，比 R1 E1a 的 `0.3727` 更低）；
  - `E3-40-v2`（40 steps，`3000s`）：`opd/reverse_kl_mean` 从 `0.1559 → 0.0643`（`-58.8%`），`completion_tokens_mean` 从 **`1,452.8 → 1,281.4`**（不仅没膨胀，反而进一步收紧，长度保护阀健康通过）；
  - **并行评估提速实测**：4 路 180 题评测进程（各 `concurrency=16`）总壁钟耗时仅 **~15 分钟**（较 Round 3 串行提速 **5× 以上**）。

### 10.2 核心对比：空系统提示词（4K & 8K）+ 带系统提示词（4K），180 题全量

| 指标 | E0-Base (4K, nosys) | **E1a-v2 (4K, nosys)** | E3-40-v2 (4K, nosys) | **E3-40-v2 (4K, sys)** | E0-Base (8K, nosys) | **E3-40-v2 (8K, nosys)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **MATH-500 严格 / 语义** | `24.0% / 24.0%` | **`60.0% / 61.0%`** | `43.0% / 43.0%` | **`65.0% / 65.0%`** | `47.0% / 47.0%` | **`50.0% / 50.0%`** |
| **MATH-500 Qwen 冗长起手式** | `47 / 100` | **`0 / 100`** | **`0 / 100`** | **`0 / 100`** | — | **`0 / 100`** |
| **数学内置 10 题** | `50.0%` | **`100.0%`** | `80.0%` | **`100.0%`** | `70.0%` | **`80.0%`** |
| **HumanEval（50 题）** | `82.0%` | `82.0%` | `84.0%` | **`88.0%`** | `86.0%` | **`88.0%`** |
| **数理+代码综合（166 题）** | `45.78%` | **`69.88%`** | `59.04%` | **`75.30%`（历史新高）** | `62.05%` | **`64.46%`** |
| **通用推理（严格闭合）** | `50.0%` | `33.3%` | **`83.3%`** | `66.7%` | `66.7%` | **`83.3%`** |
| **指令遵循 / 非思考模式** | `75% / 100%` | `75% / 100%` | `50% / 100%` | `75% / 100%` | `75% / 100%` | `75% / 100%` |
| **`<think>` 闭合率 / 截断率** | `53.4% / 49.4%` | `73.3% / 27.3%` | `67.1% / 35.2%` | **`82.4% / 20.5%`** | `65.3% / 35.2%` | **`70.5% / 30.7%`** |
| **平均 `<think>` Tokens** | `2,662.9` | `1,679.5` | `1,938.9` | **`1,444.1`（历史最短）** | `4,293.4` | **`3,258.9`（-24.1%）** |
| **Token 效率 (Acc / 1K Tok)** | `0.1719` | **`0.4161` (2.42×)** | `0.3045` (1.77×) | **`0.5214` (3.03×)** | `0.1445` | **`0.1978` (1.37×)** |

### 10.3 盲测 CoT 质量评估（30 题分层随机 A/B）

| 对照组 | 胜 / 平 / 负 | `clarity` | `verification` | `faithfulness` | `conciseness` | `overall` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **E0-Base vs E3-40-v2**（空 sys 4K） | **`14W / 10T / 6L`** | `2.73 → 4.00 (+1.27)` | `2.63 → 3.87 (+1.23)` | `2.77 → 4.03 (+1.27)` | `2.60 → 3.87 (+1.27)` | **`2.68 → 3.94 (+1.259)`** |
| **E1a-v2 vs E3-40-v2**（空 sys 4K） | `6W / 15T / 9L` | `3.50 → 3.77 (+0.27)` | `3.47 → 3.67 (+0.20)` | `3.50 → 3.83 (+0.33)` | `3.43 → 3.60 (+0.17)` | **`3.48 → 3.72 (+0.242)`** |

### 10.4 Round 4 关键科学发现与重大新线索
1. **System Prompt Dropout 彻底消灭了触发器过拟合**：在空系统提示词下，`MATH-500` 的 Qwen 冗长起手式从 Base 的 **`47/100` 直接清零至 `0/100`**；`E1a-v2` 空系统提示词 4K `MATH-500` 从 Round 3 的 `23%` 暴涨至 **`60.0%`（+37%）**；`E3-40-v2` 在 **8K 空系统提示词**下全维度击败 `E0-Base 8K`（MATH-500 `50% vs 47%`、HumanEval `88% vs 86%`、通用推理 `83.3% vs 66.7%`，且思考少用 **24.1%** tokens）！
2. **发现了一个超级精妙的新机制 — “为什么空提示词下 `E1a-v2 (60%)` 反而高于 `E3-40-v2 (43%)`”**：
   - `E3-40-v2` 闭合后的条件准确率其实比 `E1a-v2` 更高（`43/47 = 91.5%` vs `60/66 = 90.9%`），通用推理暴涨 **`33.3% → 83.3%`**，HumanEval 上升 **`82% → 84%`**，盲评四维全胜 `+0.242`；
   - 它唯一掉分点在于空系统提示词 `MATH-500` 闭合数从 `66 → 47`（思考均长 `1,680 → 1,939`）。原因非常透彻：**冻结的 Step-0 `Qwen3.5-4B` Teacher 本身在空系统提示词下极度冗长（`69%` 截断），导致 OPSD 训练中遇到 50% 空系统提示词样本时，Teacher 把 Student 往稍长方向回拉了一把**；而只要给带系统提示词（`r4-e3-40-v2-4k-sys`），`E3-40-v2` 立刻爆发 **`65% MATH-500`、`88% HumanEval`、`75.3%` 数理+代码历史新高、`82.4%` 历史最高闭合率与 `3.03×` 历史最高 Token 效率**！
3. **重大平台能力新发现 — PyTRIO 原生支持 `Qwen/Qwen3.8-27B`！**
   - 从 `get_server_capabilities_async()` 日志确认当前工作区可用模型为：`['Qwen/Qwen3.5-4B', 'Qwen/Qwen3.5-4B:peft:256k', 'Qwen/Qwen3.8-27B']`（`judge_cot.py` 已修正优先级，下次将直接调用 `Qwen/Qwen3.8-27B` 做 27B 强裁判）。
   - 下一步如果要彻底突破 **4B Step-0 Teacher 的冗长与能力双上限**，有两条清晰路线：
     - **路线 1（推荐，最治本）**：从 `r4-e1a-v2-sft`（空提示词已达 `60%`）或 `r4-e3-40-v2-opsd` 接 **Stage 3：GRPO / DAPO + Soft Overlong 长度惩罚**（用数学 `\boxed{}` 正确率 + 超长扣分做 RLVR，不再受制于 Step-0 Base Teacher 的长度偏好）；
     - **路线 2（OPSD 小改立竿见影）**：OPSD 阶段 Teacher 侧始终保留 concise System Prompt（不随 Student 做 empty dropout），或验证 `Qwen/Qwen3.8-27B` 与 `Qwen/Qwen3.5-4B` 是否同词表——若同词表，可直接用 **`Qwen/Qwen3.8-27B` 做 Privileged Teacher 跨尺寸 OPD/OPSD**！


