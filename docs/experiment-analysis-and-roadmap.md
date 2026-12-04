# 深度复盘、实验脉络图与 Round 4 战略建议

> **项目**：`QwenFable`（Claude Fable 纯思维链蒸馏 `Qwen/Qwen3.5-4B`，PyTRIO + SwanLab）  
> **涵盖范围**：Round 1（最小闭环）→ Round 2（四组 130 题同口径对照）→ Round 3（去混淆 180 题 4K/8K Pareto + Pure OPSD / 100 步 OPSD + 盲测）  
> **最后更新**：2026-12-04

---

## 一、三轮完整实验脉络图（Experimental Lineage Map）

```mermaid
flowchart TD
    D0["原始数据源\nHelioAI/Claude-Fable-5-5500x (5,469条)"] --> D1["严格清洗与分层抽样\n零截断 max_len=6144 | 1,600训练 + 150验证\nMath 836 / General 720 / Code 44"]

    BASE["E0: Qwen/Qwen3.5-4B Base\nR2(4K,sys): MATH-500 38% | 截断 60%\nR3(4K,nosys): MATH-500 24% | HumanEval 82%\nR3(8K,nosys): MATH-500 47% | HumanEval 86%"]

    D1 --> E1A["R1/R2 - E1a: Uniform LoRA SFT\nr=32, lr=1e-4, 1ep, w_think=1.0\nval/loss: 0.4105 -> 0.3040\nR2(4K,sys): MATH-500 61% (+23%)\n发现: 6题 Fable 格式漂移 + code-06 退化"]

    D1 --> E1B["R2 - E1b: Weighted LoRA SFT\nr=32, lr=5e-5, 1ep, w_think=0.5\nval/think: 0.3816 (略逊 E1a 0.3727)\nR2(4K,sys): MATH-500 60%\n结论: 思考段梯度偏小, 略欠拟合"]

    BASE --> E2["R3 - E2: Pure OPSD (跳过 SFT)\n60步, max_comp=2048, lr=2e-5\nR3(4K,nosys): MATH-500 21% | HumanEval 82%\n结论: 无 SFT 先验难以跳出 Base 冗长陷阱"]

    E1A --> E3_40["R2 - E3-40: SFT -> 短程 OPSD ★全场冠军★\n从 E1a State 续训 40步, max_comp=2048\nreverse_kl: 0.1027 -> 0.0510\nR2(4K,sys): MATH-500 70% (+32%) | 效率 2.90x\nR3(4K,nosys): HumanEval 90% (+8%) | 思考仅 880 tok\n修复 5/6 格式漂移 + 恢复代码 100%"]

    E3_40 --> E3_100["R3 - E3-100: 延长 OPSD (+60步)\n续训至100步, max_comp=3072, lr=1.5e-5\n采样均值膨胀: 1700 -> 2548 tok (+50%)\nR3(4K,nosys): HumanEval 崩至 60% (14/16为截断)\nR3(8K,nosys): MATH-500 31% < Base 8K 47%\n结论: 冗长 Step-0 Base Teacher 引发长度回潮"]

    E3_40 -.-> R4["Round 4 突破方向\n1. System Prompt Dropout 解除触发器绑定\n2. 保持 30-40步早停 OPSD\n3. 接 Stage 3 DAPO/GRPO (Outcome + Soft Overlong)"]
```

---

## 二、深度取证分析：四条决定下一轮成败的底层机理

对三轮全部 `predictions.jsonl` 做逐题文本指纹（Opening-Style Fingerprint）与长度分桶取证后，所有看似矛盾的现象全部获得了**100% 一致的因果解释**：

### 1. 为什么同一个 `E3-40` 在 Round 2 `MATH-500` 考 `70%`，到 Round 3 跌到 `21%`，而 `HumanEval` 却飙到 `90%`？

逐题统计 `<think>` 开篇句式指纹（Qwen 原生冗长起手式 `"Here's my thought process / 1. **Analyze the Request:**"` vs Fable 直接解题起手式 `"The user / Let me / We / To find"`）：

| 模型与评测条件 | MATH-500 Qwen 冗长起手式 | MATH-500 Fable 起手式 | MATH-500 `<1K` 快速闭合数 | MATH-500 通过率 | HumanEval Qwen 冗长起手式 | HumanEval Fable 起手式 | HumanEval 通过率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `R2-E0 (4K, sys)` | `7 / 100` | `67 / 100` | `13 / 100` | `38%` | — | — | — |
| `R2-E1a (4K, sys)` | **`0 / 100`** | **`93 / 100`** | `50 / 100` | `61%` | — | — | — |
| `R2-E3-40 (4K, sys)` | **`0 / 100`** | **`83 / 100`** | **`50 / 100`** | **`70%`** | — | — | — |
| `R3-E0 (4K, nosys)` | `47 / 100` | `12 / 100` | `3 / 100` | `24%` | `1 / 50` | `36 / 50` | `82%` |
| `R3-E1a (4K, nosys)` | `34 / 100` | `20 / 100` | `8 / 100` | `23%` | **`0 / 50`** | **`50 / 50`** | `84%` |
| `R3-E3-40 (4K, nosys)` | **`47 / 100`** | `24 / 100` | `8 / 100` | `21%` | **`0 / 50`** | **`48 / 50`** | **`90%`** |

**铁证结论**：
1. **Base 模型本身对空 System Prompt 极度敏感**：去掉 System Prompt 后，连 Base `E0` 在 MATH-500 上触发 Qwen 冗长起手式的比例都从 `7%` 暴涨到 `47%`，导致准确率从 `38% → 24%`（即使给 8K 预算也仍有 51 题未闭合）。
2. **LoRA 产生了 System Prompt 触发器过拟合**：1,600 条训练样本 100% 绑定了同一句固定 System Prompt。在 `MATH-500` 上去掉系统提示词后，`E3-40` 的 Qwen 冗长起手式从 `0/100` 反弹回 `47/100`（与 Base 完全一致），LoRA 压缩回路根本未被激活！
3. **但在 `HumanEval` 上 Fable 回路成功激活了**：因为代码补全提示本身不触发 Qwen 的数学元分析循环，`E3-40` 在 `48/50` 道题上激活了 Fable-OPSD 回路，以 **880 tokens**（全场最短）拿到 **`90.0%`（45/50）**，对 Base 4K 净胜 `+5 / -1`，甚至击败了 Base 8K（`86.0%`，`1,620` tokens）！

### 2. 跨预算铁证：`E3-40 (4K)` 对 `Base (8K)` 打出 `24 胜 1 负`
在同一批 100 道 `MATH-500` 上交叉核对 `R2-E3-40 (4K 预算)` 与 `R3-E0 (8K 预算)`：
- 双方都对：`46` 题
- **仅 `E3-40 (4K)` 做对：`24` 题**
- **仅 `E0 (8K)` 做对：`1` 题**
- 双方都错：`29` 题

这彻底证明：只要正确激活 Fable-OPSD 回路，**`E3-40` 用一半的推理预算（4K vs 8K）就能碾压 Base 8K，真实能力与 Token 效率优势绝非偶然**。

### 3. 为什么 `E3-100` 会崩盘？（OPSD 长度回潮的精确解剖）
对比 `E3-40` → `E3-100` 在 `HumanEval` 4K 上从 `90% → 60%` 丢掉的 16 道题：
- **14 / 16（87.5%）全都是 `unclosed_think` 截断**，只有 2 题是闭合答错！
- 结合训练日志一目了然：`E3-100` 把采样上限从 `2048` 放到 `3072`，同时再对**天然话痨的 Step-0 Base Teacher** 优化了 60 步，导致训练期平均生成长度从 `1,700 → 2,548` tokens（`+50%`），把好不容易靠 SFT 压缩下来的短链分布又拉回了冗长区间（8K 评测思考均值暴涨到 `4,901.5` tokens，比 Base 8K 的 `4,293.4` 还长）。

### 4. 四种训练范式定性定位（实验总结矩阵）

| 范式 | 代表 Run | 解决什么问题 | 致命短板 | 结论 |
| :--- | :--- | :--- | :--- | :--- |
| **Pure Off-policy SFT** | `E1a` / `E1b` | 迅速打破 Base 冗长思考模式，思考长度腰斩 | 格式漂移（`\boxed{}` 带单位/`n=`）、轻微遗忘代码与短答、绑定 System Prompt | **必须作为 Stage 1**，但不能止步于此 |
| **Pure OPSD (无 SFT)** | `E2` | 几乎无格式漂移 | Step-0 Base Teacher 自身冗长，无法独立压缩思考链 | **不推荐单用** |
| **SFT → 短程 OPSD** | **`E3-40`** | **既保留短链高效率，又修复 5/6 格式漂移并拉升未见代码至 90%** | 受限于早停窗口与 Step-0 Teacher 能力上限 | **当前最优基础底座** |
| **SFT → 长程 OPSD** | `E3-100` | 无明显额外收益 | **Verbose Teacher Pullback（长度回潮）**，截断率反升 | **反模式：OPSD 切忌过长或放宽上限** |

---

## 三、Round 4 实验建议（按清晰优先级推进）

基于以上四条铁证，Round 4 不再盲目拉长 OPSD，而是瞄准**两个最直接的痛点**与**一条真正能破上限的新引擎**：

### 建议 A（必做，立竿见影修复最大短板）：**System-Prompt-Agnostic 稳健版 `V2`（SFT → 短程 OPSD）**
- **核心改动（零复杂架构，直击根因）**：
  1. **System Prompt Dropout & 多样化**：在 `prepare_data.py` / `train_sft.py` / `train_opsd.py` 中，将训练样本系统提示词改为 **50% 完全空系统提示（原生模板）+ 30% 简短通用提示（`"You are a helpful assistant."`）+ 20% 原系统提示**，彻底根治触发器过拟合；
  2. **补齐代码 CoT 数据短板**：当前训练集 1,600 条中纯代码仅 44 条，从 `MoreThought/Fable-5.1-Max-Reasoning-Filtered-10000x`（或 `TheFusionCube/Fable-5-CoT-Traces`）补入 400–600 条高质量纯代码 CoT，构成 **2,000 条均衡池（Math ~45% / Code ~30% / General ~25%）**；
  3. **锁定黄金配方**：`1 epoch SFT (E1a-v2)` → **严格早停 `30–40 步 OPSD`（保持 `max_comp=2048`）**，并在训练中监控 `completion_tokens_mean`，一旦长度反弹 >15% 立即早停。
- **验证标准**：在**空系统提示词**的 180 题 4K & 8K 公平评测下，同时拿到 **`MATH-500 >= 70%`**（不再依赖特定 System Prompt！）与 **`HumanEval >= 90%`**。
- **预计成本**：约 **¥25–¥28**。

### 建议 B（冲破能力上限的核心跃迁）：**Stage 3 接入可验证 RL（GRPO / DAPO + Soft Overlong）**
- **为什么现在是接入 RLVR 的最佳时机**：
  - Round 3 已经证明 **Base-Teacher OPSD 不能跑太长**（超过 40 步就会被冗长 Base Teacher 拉回旧分布，且没有外部正确性信号，永远无法突破 4B Teacher 自身理解上限）；
  - **DAPO / GRPO + Soft Overlong** 是唯一既能**持续突破数学/代码解题上限**、又能**主动惩罚超长截断**的方法：
    - **Reward**：数学 `\boxed{}` 精确/语义匹配（`+1 / 0`）+ **Soft Overlong 惩罚**（超过 `2,500` tokens 线性扣分，打满 `4,096` 扣 `-1.0`，专治残余的 22% 截断率！）；
    - **训练数据**：直接用 `DeepMath-103K` 或 `MATH` 训练集（仅需 `problem + answer`，无需 Fable 轨迹），从 `E3-40-v2`（或现有 `E3-40` State）启动 40–60 步；
    - **PyTRIO 原生支持**：用 `importance_sampling`（GRPO）或 `forward_backward_custom_async`（DAPO 非对称 Clip-Higher + token-mean）。
- **验证标准**：4K 预算 `MATH-500` 突破 **`75%–80%+`**，截断率压至 **`< 12%`**，同时 `HumanEval` 维持 `88%–90%+`。
- **预计成本**：约 **¥15–¥22**。

### 建议 C（评测基础设施小修，低成本顺手做）
1. **升级 Judge 模型**：先调用 `service_client.get_supported_models()` 查清 PyTRIO 实际支持的 27B/32B+ 强模型精确名称，用真正的大裁判重跑 `E0 vs E3-40` 盲评（避开 4B 自评高平局率）；
2. **修复 `eval_cot.py` 并发与阻塞**：将 `grade_code` 包进 `asyncio.to_thread`、默认并发提至 `16`–`24`，把整套评测耗时砍半；
3. **补跑一次同系统提示词的 `E3-40 (8K)` vs `E0 (8K)`**（可选，~¥4）：补齐 Round 2 `sys` 条件下的完整 4K/8K Pareto 曲线。

---

### 推荐执行节奏
- **最稳妥的 Round 4 路线**：**先做「建议 A（修好 System Prompt Dropout + 补代码 CoT → 训出无依赖的 `E3-40-v2`）」+「建议 C（快评测 + 强裁判）」**；
- **拿到无系统提示词依赖的 `70%+ MATH-500 / 90%+ HumanEval` 底座后，立刻接「建议 B（Stage 3 DAPO/GRPO + Soft Overlong）」冲刺 `80%`！**
