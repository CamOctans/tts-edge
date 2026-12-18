# 显式经典搜索与隐式长思维链的对比研究：面向边缘大语言模型的预算感知自适应测试时扩展

**Explicit Classical Search vs. Implicit Long-CoT: Budget-Aware Adaptive Test-Time Scaling for Edge LLMs**

> **课程名称**：人工智能（本科结课设计）  
> **提交材料**：完整学术研究报告、可复现源码与单元测试、真实 GPU 训练与评测日志、3 分钟研究演示视频及交互式搜索树可视化系统  
> **核心技术栈**：`Qwen3.5-2B`（边缘策略模型）+ `Qwen3.5-0.8B`（LoRA 过程奖励模型 PRM）vs. `Qwen3.5-9B`（4.5× 同族大模型参照）  
> **实验平台**：NVIDIA GeForce RTX 4060 Laptop GPU (8.00 GiB VRAM) / Google Colab NVIDIA A100-SXM4-40GB & L4-24GB

---

## 摘要

以 DeepSeek-R1 与 Qwen3 为代表的新一代推理大语言模型（Reasoning LLMs）普遍依赖隐式长思维链（Implicit Long Chain-of-Thought，即 `<think>...</think>` 内部反思块）实现测试时计算扩展（Test-Time Compute Scaling）。然而，在显存与延迟双重受限的消费级边缘硬件（如 8 GiB 显存笔记本 GPU）以及现实的 1K–4K Token 推理预算下，边缘级小参数模型（2B 量级）是否依然适合采用隐式长思考范式？针对这一核心问题，本文在 `Qwen3.5` 混合架构模型族（`2B`、`0.8B` 与 `9B`）上展开了从先导病症诊断、经典搜索引擎构建、轻量过程奖励模型训练、预算感知强化学习后训练到全量 500 题基准验证与消费级显卡实测的系统性实证研究。

首先，在 `MATH-500` 分层先导诊断实验（Pilot-50，$N=50$）中，我们量化揭示了边缘推理模型的**「过度思考坍缩」（Overthinking Collapse）**现象：在 2048 Token 预算下，开启 `Qwen3.5-2B` 原生思考模式导致准确率从非思考贪心解码的 **64.0%** 断崖式暴跌至 **12.0%**（下降 52.0 个百分点），其中 **92.0%** 的轨迹耗尽预算仍无法闭合 `</think>` 标签、**66.0%** 陷入语义循环、平均触发 **6.46** 次强迫性自我怀疑；即便将预算放宽至 4096 Token，准确率仍仅停留在 **26.0%**（循环率反升至 **78.0%**、自疑飙升至 **14.40** 次），甚至 4.5× 参数量的 `Qwen3.5-9B` 在 2K 预算下亦大幅坍缩至 **32.0%**。

其次，为在端侧预算内以可控方式释放推理能力，我们将《人工智能》课程中的经典启发式图搜索（Beam Search、Best-First A\* 与 PUCT MCTS）改造为面向边缘大模型的**宏观步长锁步批处理搜索引擎（Macro-Step Batched Search Engine）**。步长粒度消融实验发现，传统按段落切分的微步搜索（24 Token）会引发严重的**「搜索树视界饥饿」（Tree Horizon Starvation）**（A\* 与 MCTS 触发兜底回退率高达 74%–82%），而引入 120–280 Token 宏观步长分块后，Beam、A\* 与 MCTS 准确率分别暴涨 **+12.0%**、**+36.0%** 与 **+32.0%**，其中 `Macro-A*` 在 Pilot-50 上达到 **82.0%**（平均 2,930.0 Token），较 `Best-of-8` 节省 **50.5%** Token。

再次，我们构建了严格去污染（与 540 道测试题 0 重叠）的 Math-Shepherd 蒙特卡洛过程标注流水线（1,963 条软标签样本，来自 249 道独立训练题），结合 `logits_to_keep=1` 与左截断优化，仅用 **3.79 GiB（3,876 MiB）峰值显存**完成了 `Qwen3.5-0.8B` LoRA 过程奖励模型（PRM，9.34M 可训练参数）训练。该轻量 PRM 在留出验证集上将步级验证 AUROC 从零样本的 **0.6347** 提升至 **0.9016**（最优检查点 Step 105 的 ECE 从 0.4874 降至 **0.0938**，训练轨迹最低 ECE 达 **0.0700**）；在未见过的全量 `MATH-500`（$N=500$）System-1 输出上更取得了 **0.9714 AUROC** 与 **0.0360 ECE**（校准精度较 `2B` 自身对数概率提升 **8.25 倍**）。同时，我们深入剖析了 **Weak-to-Strong 验证器容量–校准权衡**，并提出混合过程验证器（$0.5\cdot\text{PRM}+0.5\cdot\text{LogProb}$）与 **System-1 / System-2 自适应算力路由器**。

进一步地，本文提出**预算与循环感知群组相对策略优化（Budget- & Loop-Aware GRPO）**，通过连续循环/自疑惩罚、闭合引导与简洁性奖励，在完全控制变量的 96 步（0.24 epoch）消融实验中彻底消除了标准 `Accuracy-Only GRPO` 中高达 **25.0%–87.5%（均值 63.5%）**的零方差无效采样组（降至 **0.0%**），在 2K 与 4K 预算下分别反超标准 GRPO **+14.0%**（42.0% vs. 28.0%）与 **+18.0%**（64.0% vs. 46.0%），激进压缩配置更将 2K 循环率压降 **33 倍**（66.0% → 2.0%）。然而，在 ~2,925 Token 等预算对决下（2,930.0 vs. 2,921.4 Token），显式 `Macro-A*`（82.0%）依然领先轻量级 RL 后训练长思考（64.0%）整整 **+18.0%**，实证了边缘受限算力下显式多分支搜索相对隐式单链长思考的结构性优势。

最后，在全量 **500 道 `MATH-500`** 基准上，本文端到端 Live 自适应路由系统（`Qwen3.5-2B + 0.8B PRM` 门控 $\tau=0.80$ → `Hybrid Macro-A*`）取得 **69.0%（345/500，95% Wilson CI [64.81%, 72.90%]）**（结构截断门控 $\tau=0.00$ 帕累托最优点达 **69.2%，346/500 @ 2,664.5 Token**），较 `2B` 单次基线（53.6%）暴涨 **+15.4%**（McNemar 精确检验 $p = 5.08 \times 10^{-19}$，82 题挽救仅 5 题回退），并在 L1–L5 **全部五个难度等级上以 5:0 全线反超 4.5× 参数量的 1K 单次参照模型 `Qwen3.5-9B`（63.2%，316/500）**（净胜 **+5.8%**，McNemar 精确检验 $p = 0.00464$），System-2 升级率随题目难度严格单调递增（16.3% → 22.2% → 35.2% → 49.2% → 76.9%）。在消费级笔记本 **RTX 4060 Laptop GPU (8.00 GiB)** 实测中，双模型原生 BF16 同时驻留仅占 **4.92 GiB**（PyTorch allocated），524 Token 长轨迹单次 PRM 打分仅 **56.60 ms**（短步 **40.82 ms**），实时完成 L4 难题 `Hybrid Macro-A*` 峰值显存仅 **5.76 GiB / 8.00 GiB**（验证通过），而 `9B` 原生 BF16 静态权重即需 **16.68 GiB**（峰值 **21.26 GiB**），在消费级 8 GiB 端侧直接 OOM。

**关键词**：测试时计算扩展；启发式搜索；A\* 算法；蒙特卡洛树搜索；过程奖励模型；群组相对策略优化（GRPO）；自适应计算路由；边缘大语言模型

---

## Abstract

Recent reasoning large language models (LLMs) such as DeepSeek-R1 and Qwen3 rely heavily on implicit long Chain-of-Thought (Long-CoT) generation inside `<think>...</think>` blocks for test-time compute scaling. However, whether implicit Long-CoT remains viable for edge-scale small language models (2B class) under realistic 1K–4K token budgets and consumer 8 GiB VRAM constraints remains under-explored. This work presents a systematic empirical and algorithmic study on the `Qwen3.5` hybrid-architecture family (`2B`, `0.8B`, and `9B`), bridging classical Artificial Intelligence heuristic search with modern verifiable process supervision and reinforcement learning.

First, on a stratified `MATH-500` diagnostic benchmark (Pilot-50, $N=50$), we quantify **Overthinking Collapse**: enabling native thinking on `Qwen3.5-2B` under a 2048-token budget causes accuracy to plummet from **64.0%** (non-thinking greedy) to **12.0%** (-52.0 pp), with **92.0%** unclosed `</think>` blocks, **66.0%** semantic repetition loops, and **6.46** self-doubt triggers per trace. Even 4.5× larger `Qwen3.5-9B` collapses to **32.0%** at a 2K budget. Second, we engineer a unified **Macro-Step Batched Classical Search Engine** supporting Majority Voting, Beam Search, Best-First A\*, and PUCT MCTS. Ablating step granularity reveals **Tree Horizon Starvation** in micro-step (24-token) search (74%–82% fallback), whereas macro-step chunking (120–280 tokens) boosts Beam, A\*, and MCTS by **+12% / +36% / +32%**, with `Macro-A*` reaching **82.0%** on Pilot-50 (-50.5% tokens vs. `BoN@8`). Third, we construct 1,963 strictly decontaminated Math-Shepherd Monte Carlo process labels and train a `Qwen3.5-0.8B` LoRA Process Reward Model (PRM) within **3.79 GiB peak VRAM**, achieving **0.9016** held-out AUROC (best-checkpoint ECE **0.0938**, trajectory-minimum ECE **0.0700**) and **0.9714 AUROC / 0.0360 ECE** (8.25× lower ECE than 2B self-LogProb) zero-shot on full `MATH-500` ($N=500$). Fourth, our **Budget- & Loop-Aware GRPO** eliminates zero-variance rollout groups (**0.0%** vs. **25.0%–87.5%**, mean **63.5%**, in controlled `Accuracy-Only GRPO`), outperforming standard GRPO by **+14.0%** at 2K and **+18.0%** at 4K while slashing 2K loops by **33×** (66% → 2%); nevertheless, at an iso-budget of ~2,925 tokens (2,930 vs. 2,921), explicit `Macro-A*` (**82.0%**) still beats lightweight RL-tuned Long-CoT (**64.0%**) by **+18.0%**. Finally, on the full **500-problem `MATH-500`** benchmark, our live **System-1 / System-2 Adaptive PRM Router** achieves **69.0%** (345/500; **69.2%** at structural threshold $\tau=0.00$), sweeping the 4.5× larger 1K single-pass `Qwen3.5-9B` reference (**63.2%**, 316/500) **5-for-5 across all difficulty levels L1–L5** (exact McNemar $p = 0.00464$), while co-residing natively in BF16 on a consumer **RTX 4060 Laptop 8 GiB** at **4.92 GiB** allocated VRAM (**5.76 GiB** live A\* peak, **56.60 ms** 524-token PRM latency), whereas `9B` requires **16.68 GiB** resident / **21.26 GiB** peak VRAM (OOM on 8 GiB).

**Keywords**: Test-Time Compute Scaling; Heuristic Search; A\* Search; Monte Carlo Tree Search; Process Reward Model; Group Relative Policy Optimization (GRPO); Adaptive Compute Routing; Edge LLMs

---

## 1. 引言

### 1.1 研究背景与问题提出

近年来，大语言模型（Large Language Models, LLMs）的能力演进正经历一次关键的范式迁移：从单纯依赖预训练参数规模扩增（Pre-training Scaling Law），转向以推理阶段算力换取性能提升的**测试时计算扩展（Test-Time Compute Scaling, TTS）** [1, 2]。以 OpenAI o1、DeepSeek-R1 [3] 以及 Qwen3/Qwen3.5 [4] 为代表的新一代推理模型，通过在强化学习阶段鼓励模型生成长达数千乃至上万 Token 的内部思考轨迹（`<think>...</think>`），在数学竞赛与代码生成等复杂任务上实现了跨越式突破。

然而，当研究视角从云端千亿参数集群转向**消费级边缘计算设备**（如个人笔记本常见的 8.00 GiB 显存 NVIDIA RTX 4060 GPU）时，两道尖锐的现实矛盾凸显出来：

1. **物理显存壁垒（Edge VRAM Wall）**：以原生 `BF16` 精度部署 9B 级别模型仅静态权重即需约 **16.68 GiB** 显存（含激活与 KV 缓存实测峰值达 **21.26 GiB**），在 8 GiB 消费级显卡上完全无法加载；而 2B 量级边缘模型（静态权重仅 **3.51 GiB**）虽然推理轻快，但单次前向推理在复杂多步数学问题（如 `MATH-500` Level 4–5 与 `AMC23`）上的正确率骤降。
2. **边缘隐式长思考失效（Overthinking Collapse）**：主流推理模型默认开启隐式长思维链（Implicit Long-CoT），其训练先验假设推理预算极其充裕（8K–32K Token）。在边缘端受限的 1K–4K Token 预算下，2B 小模型极易在 `<think>` 块内陷入强迫性自我怀疑（反复输出 *"Wait, let me double check..."*）与局部语义死循环，直至耗尽全部预算仍未输出最终答案，反而比关闭思考模式表现更差。

与此同时，回顾本科《人工智能》课程的核心知识体系，**状态空间搜索（Beam Search、A\* 启发式搜索、蒙特卡洛树搜索 MCTS）**、**价值函数估计与概率校准**、以及**强化学习策略优化**正是人工智能学科最经典的三大支柱。如果将大语言模型的逐步推理重构为显式搜索树上的状态转移，用轻量级过程价值网络指导启发式剪枝，并与“快慢双系统”认知架构结合实现按难度动态分配算力，能否让消费级 8 GiB 显卡上的 **2B 边缘小模型**以可解释、可控预算的方式，**稳定反超 4.5× 参数量的大模型单次推理参照**？

### 1.2 核心研究问题（Research Questions）

围绕上述动机，本文明确提出并系统回答以下四个递进式研究问题：

- **RQ1（隐式长思考 vs. 显式经典搜索 vs. 预算感知 RL）**：在 2K–4K 边缘算力预算下，边缘小模型为何发生「过度思考坍缩」？通过预算与循环感知强化学习（Budget- & Loop-Aware GRPO）能否有效治愈该病症？在**同等 Token 预算（Iso-Budget）**与轻量端侧训练开销下，显式经典树搜索与经 RL 优化的隐式长思考孰优孰劣？
- **RQ2（搜索算法结构与粒度机制）**：在将 Beam Search、Best-First A\* 与 MCTS 适配至现代 LLM 推理时，为何细粒度微步切分会导致搜索崩溃？不同搜索拓扑结构对启发式价值函数噪声的敏感度存在何种规律？
- **RQ3（轻量过程验证器的弱到强权衡与校准价值）**：基于 Math-Shepherd 蒙特卡洛自动标注训练的超轻量 `0.8B` LoRA PRM，在面对 2.5× 更大的 `2B` 策略模型时，其**概率校准能力**与**高难题判别容量**呈现怎样的“弱到强（Weak-to-Strong）”权衡？混合验证器（Hybrid Verifier）能否有效弥合这一权衡？
- **RQ4（全量泛化与消费级端侧落地可行性）**：基于 System-1 / System-2 双系统的自适应算力路由器，能否在全量 500 题 `MATH-500` 上以统计学显著优势（$p < 0.01$）反超 4.5× 参数量的 1K 参照模型 `Qwen3.5-9B`，并实现原生 BF16 双模型在 8 GiB RTX 4060 笔记本上的实时运行？

### 1.3 本文主要贡献

1. **量化诊断边缘推理模型的「过度思考坍缩」**：在 `Qwen3.5-2B` 与 `9B` 上系统揭示并量化了 2K/4K 受限预算下原生 Thinking 模式准确率暴跌 52% 的底层机制（92% 未闭合 `</think>`、66% 语义循环、6.46 次/题自疑），并指出在标准 HuggingFace 解码器上依赖启发式惩罚代理难以根治该问题。
2. **发现并解决「搜索树视界饥饿」，构建锁步批处理经典搜索引擎**：提出 120–280 Token 宏观步长（Macro-Step）扩展策略与多树锁步 GPU 批处理引擎，将 Beam、A\*、MCTS 的准确率分别提升 **+12% / +36% / +32%**，使 `Macro-A*` 在 Pilot-50 上以 2,930.0 Token 达到 **82.0%**（较 `BoN@8` 省 50.5% Token）。
3. **低显存构建高校准 0.8B LoRA PRM 并揭示 Weak-to-Strong 权衡**：设计严格去污染的 Math-Shepherd 蒙特卡洛标注流程（1,963 条软标签）与 `logits_to_keep=1` 单步判别头训练，仅用 **3.79 GiB 峰值显存**训出全量 500 题 **0.9714 AUROC / 0.0360 ECE** 的超校准过程验证器（较 2B 自带对数概率校准误差降低 **8.25×**），并提出混合验证器兼顾校准与难题判别。
4. **提出预算与循环感知 GRPO 并完成严格控制变量消融**：设计连续去循环/自疑/闭合/简洁性复合奖励，彻底消除标准 `Accuracy-Only GRPO` 中 **25.0%–87.5%（均值 63.5%）**的零方差梯度浪费，在 2K/4K 预算下分别净胜标准 GRPO **+14.0% / +18.0%**，同时实证刻画了 RL 压缩–准确率权衡税与 ~2,925 Token 等预算下显式搜索的 **+18.0%** 结构性领先。
5. **全量 500 题 `MATH-500` 5:0 横扫 1K `9B` 与 RTX 4060 8 GiB 真实端侧部署**：端到端 Live 自适应路由在全量 500 题取得 **69.0% vs. 9B 63.2%**（L1–L5 五级全胜，McNemar $p=0.00464$）；在本地 RTX 4060 8 GiB 上实测原生 BF16 双模型共驻仅 **4.92 GiB**（A\* 实测峰值 **5.76 GiB**、524-Token 长轨迹 PRM 延迟 **56.60 ms**，LoRA 合并权重零显存/零延迟开销），并配套开源交互式搜索树可视化系统。

---

## 2. 相关工作与人工智能课程理论映射

### 2.1 经典人工智能启发式图搜索与符号推理

搜索与规划是人工智能学科诞生之初的核心基石 [5]。束搜索（Beam Search）通过在每一扩展深度维护宽度为 $B$ 的最优候选集合，以多项式复杂度近似全局最优解；Hart 等人提出的 **A\* 最佳优先搜索算法** [6] 引入代价估计函数 $f(s) = g(s) + h(s)$（其中 $g(s)$ 为已消耗路径代价，$h(s)$ 为到目标状态的启发式估计），在合理启发式引导下展现出极高的节点剪枝效率；蒙特卡洛树搜索（MCTS）与 UCT/PUCT 选择法则 [7, 8] 则通过“选择–扩展–评估–回传”四阶段闭环，在 AlphaGo 等高分支因子序贯决策问题中实现了卓越的探索–利用平衡。

早期基于神经语言模型的推理搜索工作如 Tree of Thoughts (ToT) [9] 与 RAP [10] 证明了将经典图搜索引入 LLM 推理链的可行性，但往往受限于高昂的 API 调用成本、单样本串行执行瓶颈以及缺乏针对边缘小模型步长粒度的系统性分析。

### 2.2 大语言模型测试时计算扩展

Snell 等人 [1] 首次系统提出测试时计算最优分配法则（Compute-Optimal Test-Time Scaling），指出在同等 FLOPs 预算下，针对中等及偏难问题，通过验证器引导的小模型测试时搜索往往优于直接增大 4×–14× 的预训练模型参数规模。并行采样方法如 Self-Consistency (Majority Voting) [11] 与 Best-of-$N$ [12] 实现简单，但存在严重的算力浪费：一方面对简单题和难题“一视同仁”地耗费相同采样预算，另一方面难以在长链路推理中途及时剪除早期代数错误。

### 2.3 过程奖励模型（PRM）与弱到强验证

Lightman 等人 [13] 证明，相比仅对最终结果打分的结果奖励模型（Outcome Reward Model, ORM），对每一步中间推理进行细粒度评估的**过程奖励模型（Process Reward Model, PRM）**在复杂数学推理中具有显著优势。为克服人工步级标注的高昂成本，Wang 等人提出 **Math-Shepherd** [14]，通过从任意中间步骤发起多次蒙特卡洛续写（Monte Carlo Rollout），以到达正确终态的经验频率作为该步骤的自动化过程软标签。此外，在边缘部署场景下，使用参数量小于策略模型的轻量验证器（如 0.8B 评估 2B）天然涉及 **Weak-to-Strong Verification** 问题：小模型在识别格式崩溃与明显逻辑断裂时可能拥有极佳的概率校准性，但在高难抽象步骤的语义判别上则受限于自身表示容量 [15]。

### 2.4 可验证奖励强化学习（RLVR）与 GRPO

DeepSeekMath [16] 与 DeepSeek-R1 [3] 提出的**群组相对策略优化（Group Relative Policy Optimization, GRPO）**抛弃了传统 PPO 中与策略模型等大的 Critic 网络，改为对同一问题采样 $G$ 条轨迹并以组内标准化奖励作为优势估计，大幅降低了强化学习显存开销；后续 DAPO [17] 进一步提出 Token 级策略梯度损失以缓解变长推理序列中的长度偏置。然而，近期研究 [18] 指出，原生 RL 推理模型在简单问题上存在严重的「过度思考」（Overthinking）冗余，当部署预算受限时极易因思维链无法闭合而性能骤降。如何结合预算感知奖励与显式外部搜索，成为边缘推理的核心前沿课题。

### 2.5 本文研究与本科《人工智能》课程大纲的系统映射

为确保结课设计既体现学术前沿深度，又紧密扎根于《人工智能》课程理论主线，表 1 总结了本文各核心模块与课程经典知识点的对应关系。

**表 1：本文各核心模块与本科《人工智能》课程知识大纲的理论映射**

| 课程核心知识模块 | 教材经典算法与理论 | 本文在边缘大模型推理中的创新重构与实证对应 |
| :--- | :--- | :--- |
| **状态空间与启发式搜索** | 状态空间表示、Beam Search、Best-First A\* ($f=g+h$)、剪枝与完备性 | 将数学推导重构为宏观步长搜索树；设计 Token 代价归一化 A\* 函数；发现并解决「视界饥饿」 |
| **博弈与序贯树搜索** | MCTS 四阶段（选择/扩展/评估/回传）、UCT/PUCT 探索-利用权衡 | 实现支持锁步批处理的 PUCT MCTS；实证对比噪声 LogProb 与校准 PRM 对回传值估计的影响 |
| **不确定性与概率校准** | 贝叶斯置信度、期望校准误差（ECE）、AUROC、决策阈值理论 | 基于 Math-Shepherd 蒙特卡洛估计训练 0.8B LoRA PRM，全量 500 题达成 0.9714 AUROC / 0.0360 ECE |
| **强化学习与策略优化** | MDP、策略梯度、优势函数、KL 散度正则、奖励塑形（Reward Shaping） | 设计 Budget- & Loop-Aware GRPO，消除 25.0%–87.5%（均值 63.5%）零方差组并完成控制变量消融 |
| **符号推理与神经-符号结合** | 符号代数等价化简、规则验证 | 构建三层符号验证器（标准化匹配 → `math-verify` → 2s `SIGALRM` 熔断 SymPy） |
| **现代大模型与系统工程** | Transformer/线性注意力混合架构、LoRA 高效微调 [20]、双系统认知架构 | `Qwen3.5` (Gated DeltaNet + Attention) 双模型共驻 RTX 4060 8 GiB，System-1/System-2 路由 |

---

## 3. 问题形式化与先导诊断实验：边缘小模型的「过度思考坍缩」

### 3.1 预算受限数学推理的形式化建模

给定一道数学问题 $x \in \mathcal{X}$、其真实标准答案 $y^\star$ 以及严格的边缘推理总完成 Token 预算 $B_{\max} \in \mathbb{N}^+$（例如消费级端侧常见的 1024、2048 或 4096 Token）。在经典状态空间视图下，推理过程可形式化为有限时域马尔可夫决策过程（Finite-Horizon MDP） $\mathcal{M} = (\mathcal{S}, \mathcal{A}, T, R, B_{\max})$：

- **状态空间 $\mathcal{S}$**：根节点状态 $s_0 = (x, \varnothing)$，深度 $d$ 的中间状态 $s_d = (x, a_1 \oplus a_2 \oplus \dots \oplus a_d)$ 表示问题与当前已生成推理前缀的拼接，且伴随已消耗累计 Token 成本 $C(s_d) = \sum_{t=1}^{d} |a_t|$。
- **动作空间 $\mathcal{A}$**：一次推理步生成 $a_t \sim \pi_\theta(\cdot \mid s_{t-1})$。在单次隐式长思考范式下，整个思考与回答被视作单一步长 $a_1$（$d=1$）；而在显式树搜索范式下，动作 $a_t$ 对应具有语义完整性的推理步长分块。
- **终态与符号验证器 $V(s, y^\star)$**：若状态 $s$ 包含显式最终答案标记 `\boxed{\hat{y}}`，则抽取最后一次出现的 `\boxed{\hat{y}}` 并交由三层符号等价验证器 $V(\hat{y}, y^\star) \in \{0, 1\}$ 判定对错。需要特别说明的是，为兼顾思考模式评测的严谨性与客观性：（a）在思考模式下，若模型未能闭合 `</think>` 标签但已在思维块中明确给出 `\boxed{\hat{y}}`，验证器仍按该显式答案判分，但**严禁**对其执行正则兜底猜数——凡未闭合 `</think>` 且无显式 `\boxed{}` 的截断输出一律严格判错（`unclosed_no_boxed`）；（b）在非思考模式下，若输出未含 `\boxed{}`，验证器允许通过受控正则规则（`extract_fallback_answer`，如匹配 `"answer is ..."` 或末行数值）提取候选结论（在全量 500 题 System-1 截断/无框子集 214 题中仅挽回 5 题，占比 2.34%）。

### 3.2 「过度思考坍缩」的量化诊断指标体系

为了超越定性观察、精确定量刻画小模型在思考模式下的失效机理，本文在 [math_verifier.py](../src/tts_edge/eval/math_verifier.py) 中实现了三项正交的自动化诊断指标：

1. **未闭合思考率（Unclosed `</think>` Rate）**：输出包含 `<think>` 起始标记但在耗尽 $B_{\max}$ 前未能生成 `</think>` 结束标记的样本比例。
2. **病态语义循环率（Pathological Loop Rate）**：满足以下任一条件的轨迹即判定为循环失效：（a）词级 12-gram 最大重复次数 $\ge 5$（或截断时 $\ge 3$）；（b）非空长行（$\ge 20$ 字符）的重复行比例 $\ge 0.35$；（c）在未闭合截断的同时触发自我怀疑次数 $\ge 6$。
3. **强迫性自疑频次（Self-Doubt Trigger Count）**：统计思考文本中典型反思/犹豫短语（`wait`、`hold on`、`double check`、`let me re-read`、`alternative approach/interpretation`、`is there a catch`、`is it possible`）的正则表达式命中总次数。

### 3.3 先导诊断实验结果与现象解剖

我们在 `MATH-500` 的确定性分层抽样子集 **Pilot-50**（$N=50$，L1–L5 每级精确 10 题，固定种子 `seed=42`）上，系统评测了 `Qwen/Qwen3.5-2B` 与 4.5× 参数量同族模型 `Qwen/Qwen3.5-9B` 在非思考贪心（1K）及原生思考模式（2K、惩罚代理实验、4K）下的表现，结果汇总如表 2 及图 1 所示。

**表 2：`MATH-500 Pilot-50` 先导诊断实验（`BF16` 精度，`Qwen3.5-2B` vs. `Qwen3.5-9B`，$N=50$）**

| 模型与解码模式 | 预算 | 总准确率 | L1 | L2 | L3 | L4 | L5 | 未闭合率 | 循环率 | 自疑次数 | 平均 Token |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3.5-2B` Non-Thinking Greedy | 1K | **64.0%** | 60% | 100% | 80% | 70% | 10% | 0.0% | 0.0% | 0.18 | 698.6 |
| `Qwen3.5-2B` Native Thinking ($T=0.6$) | 2K | **12.0%** | 40% | 10% | 10% | 0% | 0% | **92.0%** | **66.0%** | **6.46** | 2,032.8 |
| `Qwen3.5-2B` Native Thinking (`PP=1.5` 代理\*) | 2K | **10.0%** | 20% | 30% | 0% | 0% | 0% | **90.0%** | **62.0%** | **6.84** | 1,977.9 |
| `Qwen3.5-2B` Native Thinking ($T=0.6$) | 4K | **26.0%** | 50% | 20% | 30% | 30% | 0% | **78.0%** | **78.0%** | **14.40** | 3,814.2 |
| `Qwen3.5-9B` Non-Thinking Greedy（参照） | 1K | **76.0%** | 90% | 100% | 90% | 70% | 30% | 0.0% | 0.0% | 0.22 | 663.1 |
| `Qwen3.5-9B` Native Thinking ($T=0.6$) | 2K | **32.0%** | 50% | 60% | 30% | 20% | 0% | **78.0%** | 14.0% | 3.16 | 1,944.5 |

*\*工程说明：由于 HuggingFace `transformers.generate()` 接口不直接支持 OpenAI/vLLM 风格的加性 `presence_penalty`，先导脚本 [qwen35_runner.py](../src/tts_edge/models/qwen35_runner.py) 以乘性 `repetition_penalty = 1.0 + 1.5 = 2.5` 近似。乘性 2.5 惩罚对数学数字与符号复现具有较强破坏性，故该行结果反映的是 HF 原生接口下简单重复惩罚代理的失效，而非 vLLM 原生加性 `presence_penalty` 的上限。*

![图 1：MATH-500 Pilot-50 隐式长思考「过度思考坍缩」诊断图](../figures/fig1_overthinking_collapse.png)
*图 1：`Qwen3.5-2B` 与 `9B` 在 `MATH-500 Pilot-50` 上的「过度思考坍缩」实证诊断。(a) 随难度 L1–L5 的准确率对比，红色阴影直观展示了 2B 原生思考 2K 相对非思考基线高达 -52.0 个百分点的性能坍缩带；(b) 未闭合 `</think>` 率、病态循环率与最终准确率的三维柱状诊断。*

先导实验揭示了三项关键科学发现：
1. **灾难性预算坍缩并非 2B 独有，而是长思考先验与端侧预算的根本错配**：`Qwen3.5-2B` 在 2K 预算下开启思考反而倒退 **52.0 个百分点**（64% → 12%），即使 4.5× 参数量的 `9B` 模型同样倒退 **44.0 个百分点**（76% → 32%），78% 轨迹未能闭合 `</think>`。
2. **单纯解码层重复惩罚存在生态局限**：在标准 HuggingFace 推理管线中，若直接将官方 `PP=1.5` 映射为乘性重复惩罚（2.5），未闭合率仅微降 2%（92% → 90%），准确率反跌至 **10.0%**，说明在不引入专门服务引擎或显式预算约束的前提下，依赖简单解码惩罚难以治愈长思考截断。
3. **单纯加倍预算引发自疑雪崩**：将 2B 思考预算从 2K 翻倍至 4K 后，平均自疑次数从 6.46 飙升至 **14.40 次/题**，循环率恶化至 **78.0%**，L5 准确率依然为 **0.0%**。逐条检查轨迹日志发现，2B 模型往往在前 500 Token 已推导出正确结果，随后却在 `<think>` 内反复自我推翻、重算直至强行截断。这为后文引入**显式外部树搜索**与**预算感知 GRPO**奠定了坚实的实证前提。

---

## 4. 方法设计：双系统预算感知自适应测试时扩展框架

为解决边缘小模型“非思考单次上限不足（Pilot-50 L5 仅 10%、Full-500 L5 仅 24.6%）、隐式长思考严重坍缩（2K 仅 12%）”的双重困境，本文提出一套端到端的**双系统预算感知自适应测试时扩展框架**，由四大核心组件有机协同构成：（1）宏观步长锁步批处理经典搜索引擎；（2）基于 Math-Shepherd 蒙特卡洛标注的超轻量 `0.8B` LoRA 过程奖励模型与混合验证器；（3）预算与循环感知 GRPO 后训练基线对比体系；（4）基于结构与校准置信度门控的 System-1 / System-2 自适应算力路由器。

### 4.1 宏观步长经典搜索与多树锁步批处理引擎

在显式树搜索中，节点扩展的**步长粒度（Step Granularity）**决定了搜索深度与语义完整性的平衡。若沿用传统按首个双换行符 `\n\n` 切分的微步策略（`min_step_tokens=24`），现代指令模型生成的 Markdown 列表与独立公式块会被高频切碎为 15–50 Token 的无意义碎片，导致搜索树在耗尽最大深度 $D_{\max}$ 或最大扩展次数前始终无法触达终态 `\boxed{}`，我们称这一现象为**「搜索树视界饥饿」（Tree Horizon Starvation）**。

为此，本文在 [step_generator.py](../src/tts_edge/search/step_generator.py) 中设计了**宏观步长（Macro-Step）动态边界切分机制**：设定单步最小语义阈值 $L_{\min} = 120$ Token（对应字符下限 $\max(3 L_{\min}, 280) = 360$ 字符）与上限 $L_{\max} = 280$ Token，仅当累计生成超过 $L_{\min}$ 后才在下一个自然段落 `\n\n` 或终态 `\boxed{}` 处截断，并设置 768 Token 的安全兜底补全上限。在此基础上，我们实现了三种统一接口的经典搜索算法，并全部构建于 [batch_engines.py](../src/tts_edge/search/batch_engines.py) 的**多树锁步 GPU 批处理（Lockstep Multi-Tree Batching）**架构上——将多道题同一轮待扩展的 $K$ 个前沿状态打包为单次 GPU 批量 `generate()` 与批量验证器前向调用，实现 4×–5× 吞吐加速：

1. **束搜索（Macro-Step Beam Search）**：深度上限 $D_{\max}=6$，束宽 $B=3$，每步对当前活跃束各采样 $K=2$ 个分支（温度 $T=0.7$），经过程验证器 $V_\phi(x, s)$ 评分后保留前 $B$ 个高分节点继续扩展，已完成终态单独归档至终态池。
2. **预算感知最佳优先 A\* 搜索（Budget-Aware Best-First A\*）**：维护最小优先级队列（Open List），每个状态 $s$ 的综合代价值定义为式 (1)：
   $$f(s) = g(s) + \lambda \cdot h(s) = \frac{C(s)}{C_{\text{norm}}} + \lambda \cdot \bigl(1 - V_\phi(x, s)\bigr) \tag{1}$$
   其中 $C(s)$ 为根节点至状态 $s$ 的累计 Token 消耗，归一化常数 $C_{\text{norm}} = 2500$，$h(s) = 1 - V_\phi(x, s) \in [0, 1]$ 为基于过程正确概率的启发式剩余风险代价，权衡系数 $\lambda = 2.5$（根节点初始先验 $V_\phi(s_0)=0.5$，对应 $f(s_0)=1.25$）。每轮弹出 $f(s)$ 最小的节点扩展 $K=2$ 个宏步子节点，最大扩展次数 $E_{\max}=10$、最大深度 $D_{\max}=7$，收集到 $M_{\text{term}}=4$ 个有效终态或触达总预算 $B_{\max}=4096$ 即早停，并将未展开的低分前沿节点标记为 `PRUNED`。最终采用按验证器得分加权的等价答案聚类投票输出最优终态。
3. **蒙特卡洛树搜索（Macro-Step PUCT MCTS）**：执行 $N_{\text{sim}}=10$ 轮完整模拟，每轮包含四阶段：（a）**选择（Selection）**：自根节点递归选取最大化式 (2) PUCT 分数的子节点：
   $$a^\star = \arg\max_{c \in \text{Children}(s)} \left[ Q(c) + c_{\text{puct}} \cdot P(c) \cdot \frac{\sqrt{N(s)}}{1 + N(c)} \right] \tag{2}$$
   其中 $Q(c) = W(c)/N(c)$ 为回传平均价值，$c_{\text{puct}} = 1.25$，子节点策略先验 $P(c) = \operatorname{softmax}_{c' \in \text{Children}(s)}\bigl(\bar{\ell}(c')\bigr)$ 由同层兄弟节点的步级平均对数概率经 Softmax 归一化得到；（b）**扩展（Expansion）**：对叶节点采样 $K=2$ 个宏步子节点；（c）**评估（Evaluation）**：调用验证器为每个新子节点计算 $v_c = V_\phi(x, c)$ 并初始化 $N(c)=1, W(c)=v_c$；（d）**回传（Backpropagation）**：取本轮扩展子节点的最高估值 $v_{\max} = \max_c v_c$，自当前节点沿父节点链路回传更新 $N(u) \leftarrow N(u) + 1$、$W(u) \leftarrow W(u) + v_{\max}$。

**算法 1：预算感知锁步批处理最佳优先 A\* 搜索（Batched Macro-Step A\*）**
```text
Input:  批量问题集合 {x_1, ..., x_M}, 策略模型 π_θ, 过程打分器 V_φ,
        预算 B_max=4096, 宏步 [120, 280], 扩展数 K=2, 最大扩展轮次 E_max=10,
        最大深度 D_max=7, 目标终态数 M_term=4, λ=2.5
Output: 每道题的搜索树 T_i 及最优验证答案 ŷ_i
1. 对每道题 i=1..M 初始化根节点 s_{i,0}=(x_i, ""), 优先队列 PQ_i={(f=1.25, s_{i,0})}, 终态集 Term_i=∅
2. For step = 1 to E_max do:
3.   收集所有尚未达早停条件(|Term_i| < M_term 且已用预算 < B_max) 且 PQ_i 非空的问题集合 Active
4.   若 Active = ∅ 则 break
5.   对每个 i ∈ Active 弹出 PQ_i 中 f(s) 最小的前沿状态 s_i
6.   将 {(x_i, s_i)}_{i ∈ Active} 打包为单次 GPU 批处理调用，每个状态并行采样 K 个 Macro-Step 子状态
7.   对所有新生成子状态批量调用 V_φ 计算过程价值 v ∈ [0, 1] 与 f(c) = C(c)/2500 + λ(1 - v)
8.   For 每个子状态 c do:
9.     若 c 含 \boxed{} 或达 EOS，则加入 Term_i；否则若深度 < D_max 则压入 PQ_i
10. 对所有仍留在 PQ_i 未展开的节点标记 pruned = True（记录剪枝边界）
11. 若某题 Term_i = ∅，则对其最高分前沿节点执行一次 768-Token 安全补全兜底
12. 对每道题的 Term_i 执行按 V_φ(c) 加权的符号等价答案聚类，返回总权最高的终态答案 ŷ_i
```

### 4.2 严格去污染 Math-Shepherd 标注与 0.8B LoRA 过程奖励模型

传统启发式打分器（如策略模型自身 Token 平均对数概率映射到 $(0, 1)$）存在严重局限：策略模型往往对流畅但逻辑错误的推理步骤给出虚高置信度，尤其在长序列截断前夕几乎无法预警错误。为此，我们基于低秩适配（LoRA）[20] 训练了一个独立的超轻量 **`Qwen3.5-0.8B` 过程奖励模型**。

#### 4.2.1 严格去污染与蒙特卡洛软标签构造
数据构造脚本 [generate_prm_data.py](../scripts/generate_prm_data.py) 从 `DigitalLearningGmbH/MATH-lighteval` 的官方 `train` 划分中抽样训练题，并与 `MATH-500` 全量 500 题及 `AMC23` 40 题执行精确文本归一化去重比对，确认**测试集重叠率为严格的 0 / 540（0.0%）**。在按难度 L1–L5 分层抽取的 249 道训练题上，我们用 `Qwen3.5-2B` 生成初始多样化多步解答（$T=0.8$），对每个中间前缀 $s_{1:t}$ 发起 $R=4$ 次独立蒙特卡洛续写（$T=0.75$），以经三层符号验证器判对的经验频率作为软过程标签（式 (3)）：
$$y_{1:t}^{\text{MC}} = \frac{1}{R}\sum_{r=1}^{R} V\bigl(\text{Rollout}_r(x, s_{1:t}),\, y^\star\bigr) \in \{0.00, 0.25, 0.50, 0.75, 1.00\} \tag{3}$$
最终获得 **1,963 条**高质量步级过程监督样本（其中 **1,774 条**来自 225 道题用于训练，**189 条**来自 24 道**完全独立未见问题**的样本作为防泄露留出验证集）。

#### 4.2.2 判别头建模与显存极致优化
遵循 Math-Shepherd 架构，我们在 [prm_model.py](../src/tts_edge/models/prm_model.py) 中将 `(problem, partial_trajectory)` 封装为验证提示模板，以 `"Verdict:"` 结尾。经验证，`Qwen3.5` 分词器将 `" +"` 与 `" -"` 精确编码为单一 Token（ID 分别为 `478` 与 `471`），故单次前向传播即可直接由末位隐藏态的二元 Logit 差值计算过程正确概率（式 (4)）：
$$V_{\phi}(x, s_{1:t}) = \sigma\bigl(z_{\phi}(x, s_{1:t})_{+} - z_{\phi}(x, s_{1:t})_{-}\bigr) \tag{4}$$
训练采用针对软蒙特卡洛标签的**软二元交叉熵损失（Soft-BCE）**（式 (5)）：
$$\mathcal{L}_{\text{PRM}}(\phi) = -\frac{1}{|\mathcal{B}|}\sum_{(x, s, y^{\text{MC}}) \in \mathcal{B}} \Bigl[ y^{\text{MC}}\log V_\phi(x, s) + (1 - y^{\text{MC}})\log\bigl(1 - V_\phi(x, s)\bigr) \Bigr] \tag{5}$$

在训练工程中，我们解决了两个关键隐患：（1）**大词表显存爆炸优化**：`Qwen3.5` 词表规模高达 $V = 248,320$，常规训练计算全序列 $(B=4, L=1536, V)$ 完整输出 Logits 需占用超 20 GiB 显存直接触发 OOM；我们在前向传播中启用 **`logits_to_keep=1`**（仅对最后一个 `"Verdict:"` 位置投影 LM Head）并结合梯度检查点，使峰值训练显存从 >22 GiB 骤降至 **3.79 GiB（3,876 MiB）**；（2）**左截断保护**：显式设置 `tokenizer.truncation_side = "left"`，确保超长推理轨迹绝不会截断末尾的 `"Verdict:"` 判别位。LoRA [20]（$r=16, \alpha=32$）仅训练 9.34M 参数（占 0.8B 总参数 761.7M 的 1.23%），推理期调用 `merge_and_unload()` 合并权重以消除额外算子延迟。

### 4.3 混合过程验证器与 Weak-to-Strong 机制

当用 0.8B 验证器评估 2.5× 更大的 2B 策略模型时，本文提出显式的**混合过程验证器（Hybrid Verifier）**（式 (6)）：
$$V_{\text{hybrid}}(x, s) = w \cdot V_{\phi}^{\text{PRM}}(x, s) + (1 - w) \cdot V^{\text{LogProb}}(s), \quad w \in [0, 1] \tag{6}$$
其中策略自身启发式评分 $V^{\text{LogProb}}(s)$ 在 [base.py](../src/tts_edge/search/base.py) 中定义为步级平均对数概率 $\bar{\ell}(s)$ 的指数归一化映射加显式终态奖励：
$$
\begin{aligned}
V^{\text{LogProb}}(s) = \min\Bigl(0.99,\; & 0.05 + 0.90 \cdot \exp\bigl(\operatorname{clip}(\bar{\ell}(s), -10, 0) / 0.5\bigr) \\
& + 0.08 \cdot \mathbb{I}[\text{has\_boxed}(s)]\Bigr)
\end{aligned} \tag{7}
$$
当 $w=0.5$ 时，该混合验证器在树搜索内部融合了 0.8B PRM 卓越的截断/异常检测能力与 2B 策略本身更强的 L4–L5 抽象代数表示容量；而在 System-1 路由置信度评估环节，则直接使用纯 0.8B PRM（$w=1.0$）以充分发挥其 8.25× 更低的校准误差优势。

### 4.4 预算与循环感知 GRPO 后训练（Budget- & Loop-Aware GRPO）

为系统回答 RQ1——即“通过强化学习后训练能否在 2K 预算内治愈小模型的过度思考坍缩”，本文基于 TRL 与 DAPO Token 级损失 [17] 实现了 [train_grpo.py](../scripts/train_grpo.py)。对每道严格去污染的训练题 $x$（共 400 题，难度配比 L1:20%、L2:25%、L3:25%、L4:20%、L5:10%），从旧策略 $\pi_{\theta_{\text{old}}}$ 在思考模式下并行采样一组 $G=8$ 条轨迹 $\{o_1, \dots, o_G\}$（上限 2048 Token），组内相对优势定义为式 (8)：
$$\hat{A}_i = \frac{r_i - \text{mean}(\{r_1, \dots, r_G\})}{\text{std}(\{r_1, \dots, r_G\}) + \epsilon} \tag{8}$$
并最大化带 KL 正则的 DAPO Token 级裁剪替代目标（式 (9)）：
$$
\begin{aligned}
\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}_{x,\{o_i\}}\Bigg[ & \frac{1}{\sum_i |o_i|}\sum_{i=1}^{G}\sum_{t=1}^{|o_i|} \min\Bigl(\rho_{i,t}\hat{A}_i,\; \text{clip}(\rho_{i,t}, 1-\varepsilon, 1+\varepsilon)\hat{A}_i\Bigr) \\
& - \beta\, D_{\text{KL}}\bigl(\pi_\theta \,\|\, \pi_{\text{ref}}\bigr) \Bigg]
\end{aligned} \tag{9}
$$

在初始基线高达 92% 未闭合的极端病态环境下，标准 R1 风格的二元结果+格式奖励（`Accuracy-Only`：$r_i = \mathbb{I}[\text{correct}] + 0.10\cdot\mathbb{I}[\text{closed} \land \text{boxed}]$）会导致绝大多数采样组全部得 0 分，使得 $\text{std}(\{r_i\})=0$、策略梯度彻底消失。针对这一瓶颈，本文提出**四项连续复合塑形奖励（Budget- & Loop-Aware Reward）**：
$$R_{\text{total}}(o_i) = R_{\text{acc}} + R_{\text{closed}} + R_{\text{loop}} + R_{\text{len}} \tag{10}$$
其中各分量定义如下：
- **可验证正确性主奖励** $R_{\text{acc}} = 1.0 \cdot \mathbb{I}[V(o_i, y^\star)=1]$，始终占据绝对主导权重以杜绝“短错刷分”（Reward Hacking）；
- **思考闭合引导奖励** $R_{\text{closed}} = +0.25$（闭合且含 `\boxed{}`），$+0.10$（仅闭合 `</think>`），$-0.15$（未闭合截断）；
- **连续循环与自疑惩罚** $R_{\text{loop}} = -0.20\cdot\mathbb{I}[\text{loop}] - 0.03\cdot\min(d_{\text{doubt}}, 10) - 0.15\cdot\text{rep\_ratio}$，即使组内全部 8 条轨迹暂未答对，不同轨迹在自疑次数 $d_{\text{doubt}}$ 与重复率上的差异依然立即提供平滑且单调的组内优势方差；
- **预算感知简洁奖励** $R_{\text{len}}$：仅当 $R_{\text{acc}}=1$ 时，若长度 $|o_i| \le 900$ 给予 $+0.20$ 奖励，超过 900 至 2048 线性衰减至 0；若未闭合截断则额外施以 $-0.15$ 预算耗尽惩罚。

### 4.5 System-1 / System-2 双系统自适应算力路由器

受 Kahneman 双过程认知理论（快思考 System-1 与慢思考 System-2）启发，并非所有数学题都需要昂贵的树搜索：在 `MATH-500` 中，L1–L2 简单题仅需单次前向推理即可达 73%–84% 正确率。本文在 [run_adaptive_router.py](../scripts/run_adaptive_router.py) 中设计了零额外训练参数的自适应算力路由器（算法 2）。

**算法 2：基于结构完整性与 0.8B PRM 置信度门控的 System-1 / System-2 自适应算力路由**
```text
Input:  输入问题 x, 边缘策略模型 π_θ (Qwen3.5-2B), 校准验证器 V_φ (Qwen3.5-0.8B LoRA PRM),
        置信度门控阈值 τ (0.00 ~ 0.80), System-1 预算 B_1=1024, System-2 预算 B_2=4096
Output: 最终答案 ŷ 与路由遥测记录
1. [System-1 快通道] 使用 π_θ 在非思考贪心模式下生成单条解答 y_1 (最大 B_1=1024 tokens)
2. 检查结构完整性：truncated ← (|y_1| >= B_1 且无 EOS), has_boxed ← (extract_boxed(y_1) ≠ None)
3. [校准置信度评估] 单次前向调用 V_φ(x, y_1) 计算过程正确概率 p_prm ∈ [0, 1]（RTX 4060 仅 41–57 ms）
4. If (not truncated) and has_boxed and (p_prm >= τ) then:
5.     直接采纳 System-1 结果：Return (extract_boxed(y_1), route="System-1")
6. Else:
7.     [System-2 慢搜索升级] 调用算法 1 执行 Hybrid Macro-A* 搜索 (w=0.5, 预算 B_2=4096)
8.     Return (y_2, route="System-2")
```

该设计兼具三大优势：（1）置信阈值 $\tau \in [0, 1]$ 提供连续可调的**准确率–算力权衡滑块**，可根据设备电量或延迟 SLA 动态调节；（2）在无 `\boxed{}` 等显式定界符或需要软风险控制时，`0.8B PRM` 提供比 `LogProb` 低 8.25× 校准误差的连续置信度估计，避免启发式门控在高阈值下发生过度升级；（3）两套模型均为轻量级 BF16，可在 8 GiB 消费级显卡上**常驻共存、零模型换入换出开销**。

---

## 5. 实验设置

### 5.1 基准测试集与防数据泄露协议

为全面检验方法在域内（In-Distribution）不同难度层级与分布外（Out-of-Distribution, OOD）高难竞赛题上的表现，本文构建了三套标准化基准（均由 [prepare_datasets.py](../scripts/prepare_datasets.py) 确定性生成，随机种子统一为 `42`）：

1. **`MATH-500` 全量基准（$N=500$）**：源自经典的 Hendrycks 等人 MATH 数据集 [19] 的官方 `HuggingFaceH4/MATH-500` 测试子集，覆盖代数、数论、几何、计数与概率、微积分预备等 7 大分支，难度分布向高难题倾斜（L1: 43, L2: 90, L3: 105, L4: 128, L5: 134，其中 L4–L5 占比达 52.4%），作为本文最核心的大样本统计学主战场。
2. **`MATH-500 Pilot-50` 均衡分层子集（$N=50$）**：从 `MATH-500` 按 L1–L5 每级严格均匀抽样 10 题，用于密集的多算法横向对比、微步/宏步消融、PRM 对比与 GRPO 2K/4K 消融评测。
3. **`AMC23` 分布外竞赛基准（$N=40$）**：来自 `math-ai/amc23` 的 2023 年美国数学竞赛真实试题，推理链路显著长于常规 MATH 题目，用于严格检验 OOD 泛化能力。

所有 PRM 标注数据（249 题）与 GRPO 强化学习训练数据（400 题）均严格采自 `MATH-lighteval` 训练集，经题面去空格小写哈希与 `MATH-500` + `AMC23` 全量 540 题交叉去污染，验证重叠题目数为 **0**。

### 5.2 模型、硬件平台与三层符号验证器

- **模型选型**：采用开源同家族混合架构（Gated DeltaNet 线性注意力 + 稀疏全注意力）模型：`Qwen/Qwen3.5-2B`（边缘策略模型）、`Qwen/Qwen3.5-0.8B`（LoRA PRM 底座）及 `Qwen/Qwen3.5-9B`（4.5× 参数量同族大模型上限参照），所有实验均使用原生 `bfloat16` 精度以确保公平可比，无低比特量化精度干扰。
- **硬件环境**：云端大规模训练与全量 500 题评测使用 Google Colab `NVIDIA A100-SXM4-40GB`（PyTorch 2.14.1+cu130, `peft 0.22.0`, `flash-linear-attention`, `trl`）与 `NVIDIA L4-24GB`；消费级边缘端真实部署剖析在本地 Windows 11 笔记本 **`NVIDIA GeForce RTX 4060 Laptop GPU`（8,187.5 MiB VRAM**，PyTorch 2.11.0+cu128, `transformers 5.27.1`, `peft 0.22.0`, `triton-windows`）上实测完成。
- **三层符号验证器与防卡死工程保护**：所有数学判分统一经过三层流水线——（1）LaTeX 规范化精确匹配；（2）HuggingFace 官方 `math-verify 0.9.0` 解析对比；（3）`latex2sympy2-extended` + `SymPy` 符号差值化简。在 `AMC23` 大批量采样期间，我们捕获到单条畸形幂次输出引发 `SymPy simplify` 无限挂起的边界漏洞，随后在验证器中新增表达式长度熔断（$>120$ 字符）、超大指数正则拦截及 Linux `SIGALRM` 2 秒硬超时保护，确保全量 500 题零挂起、100% 确定性判分。

### 5.3 核心实验超参数与评测细节汇总

所有实验统一使用标准数学解题系统提示词（*"You are a precise mathematical problem solver. Show your reasoning step by step and put your final answer inside `\boxed{}`."*）与固定随机种子 `seed=42`。全量 `MATH-500` 的 System-1 与 `9B` 评测批大小为 `bs=25`，System-2 多树锁步 A\* 批大小为 `batch_problems=10`。表 3 汇总了三大核心模块的完整超参数。

**表 3：三大核心模块（经典搜索、0.8B LoRA PRM 训练、GRPO 后训练）关键超参数配置**

| 模块 | 关键超参数与实现细节 |
| :--- | :--- |
| **Macro-Step 经典搜索** | `min_step_tokens=120` ($\ge 360$ chars), `max_step_tokens=280`, `fallback_max_tokens=768`, `token_budget=4096`, `T=0.7, top_p=0.95, top_k=20`; Beam: $B=3, K=2, D_{\max}=6$; A\*: $K=2, E_{\max}=10, D_{\max}=7, C_{\text{norm}}=2500, \lambda=2.5, M_{\text{term}}=4$; MCTS: $N_{\text{sim}}=10, K=2, D_{\max}=7, c_{\text{puct}}=1.25$ |
| **0.8B LoRA PRM 训练** | Base=`Qwen/Qwen3.5-0.8B` (BF16), LoRA [20] $r=16, \alpha=32, \text{dropout}=0.05$, 目标层 9 类线性投影（含线性注意力 `in_proj_qkv`/`out_proj`）, 9.34M 可训练参数 (1.23%); Effective Batch=32 (`bs=4, accum=8`), AdamW `lr=1.5e-4`, Cosine 调度, 3 Epochs (168 steps), `max_length=1536` (left truncation), `logits_to_keep=1` (**3.79 GiB** Peak VRAM) |
| **GRPO 后训练（主实验与控制消融）** | Base=`Qwen/Qwen3.5-2B` (BF16), LoRA $r=16, \alpha=32$, 400 道去污染题, `max_steps=96` (12 Rollout Rounds = 0.24 epochs), `num_generations` $G=8$, `generation_batch_size=64`, `per_device_train_batch_size=4`, `grad_accum=2`, `max_completion_length=2048`, `loss_type="dapo"`, `mask_truncated_completions=False`, `T=0.8` (eval: `T=0.6, top_p=0.95, top_k=20`); Stage 1 & AccOnly 消融严格对齐 `lr=2.5e-5, β_KL=0.04, seed=42`; 激进版 v2: `lr=8.0e-5, β_KL=0.01` |

---

## 6. 实验结果与深度分析

本节按研究递进脉络依次汇报：（1）`Pilot-50` 全范式帕累托前沿与步长粒度消融（RQ2）；（2）`0.8B` LoRA PRM 校准鸿沟与弱到强权衡（RQ3）；（3）控制变量 GRPO 消融与等预算对决（RQ1）；（4）全量 500 题 `MATH-500` 主实验统计学检验与 `AMC23` OOD 竞赛迁移（RQ4）；（5）本地消费级 RTX 4060 8 GiB 实测系统剖析（RQ4）。

### 6.1 全范式帕累托前沿与「搜索树视界饥饿」步长粒度消融（RQ2）

表 4 汇总了 `MATH-500 Pilot-50`（$N=50$）上涵盖**隐式原生思考、RL 后训练、并行采样、微步/宏步经典树搜索、不同过程验证器及自适应路由**共计 19 组对比配置的完整横评，图 2 直观呈现了全范式帕累托前沿与粒度消融结果。需要指出的是，由于 Pilot-50 为单种子（`seed=42`）$N=50$ 诊断集（单题对应 2.0% 波动，且 BF16 批处理下 `2B Greedy` 在两次独立执行间存在 1 题漂移：64.0% vs. 62.0%），本节重在揭示跨范式的大幅结构性差异，而最终统计显著性检验将在第 6.4 节的全量 $N=500$ 基准上完成。

**表 4：`MATH-500 Pilot-50`（$N=50$ 均衡分层，单种子 `seed=42`）全范式测试时扩展综合对比表**

| 范式类别 | 方法与配置 | 总准确率 | L1 | L2 | L3 | L4 | L5 | 平均 Token | Oracle | 备注 / 核心现象 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **隐式长思考** | `2B` Native Thinking (2K) | 12.0% | 40% | 10% | 10% | 0% | 0% | 2,032.8 | — | 92% 未闭合，66% 循环 |
| **隐式长思考** | `2B` Native Thinking (4K) | 26.0% | 50% | 20% | 30% | 30% | 0% | 3,814.2 | — | 78% 未闭合，14.4 自疑 |
| **隐式长思考** | `9B` Native Thinking (2K) | 32.0% | 50% | 60% | 30% | 20% | 0% | 1,944.5 | — | 9B 同样严重坍缩 |
| **RL 后训练** | `2B` AccOnly-GRPO (2K / 4K) | 28% / 46% | 40/60 | 30/60 | 50/70 | 20/20 | 0/20 | 1,861 / 3,132 | — | 25.0%–87.5%（均值 63.5%）零方差组 |
| **RL 后训练** | `2B` Budget-GRPO S1 (2K / 4K) | 42% / **64%** | 50/70 | 80/80 | 50/70 | 30/**80** | 0/20 | 1,827 / **2,921** | — | +14%/+18% 胜 AccOnly |
| **RL 后训练** | `2B` Budget-GRPO v2 (2K / 4K) | 38% / 60% | 50/70 | 60/80 | 50/70 | 30/60 | 0/20 | 1,758 / 2,747 | — | 2K 循环率暴降至 **2.0%** |
| **单次基线** | `2B` Non-Thinking Greedy (1K) | 64.0% | 60% | 100% | 80% | 70% | 10% | 698.6 | — | 高效 System-1 快通道 |
| **大模型参照** | `Qwen3.5-9B` Greedy (1K, 4.5×) | **76.0%** | 90% | 100% | 90% | 70% | 30% | 663.1 | — | 同家族大模型上限参考 |
| **并行采样** | `2B` Maj@4 / WMaj@4 (LogProb)\* | 68% / 74% | 80% | 90% | 90% | 80% | 30% | 2,957.7 | — | 分级列示 `WMaj@4`（半预算估计） |
| **并行采样** | `2B` Maj@8 / WMaj@8 / BoN@8\* | 70/76/78% | 90% | 90% | 90% | 80% | 40% | 5,915.4 | 80% | 分级列示 `BoN@8`，Token 开销极高 |
| **微步消融** | `2B` Micro-Step Beam / A\* / MCTS | 68/46/40% | — | — | — | — | — | 2.3K–3.5K | 40–68% | **视界饥饿**（FB 40%–82%） |
| **显式宏步搜索** | `2B` Macro-Beam (LogProb) | 80.0% | 90% | 90% | 100% | 70% | **50%** | 3,973.8 | 82% | 较微步 +12%，超 9B +4% |
| **显式宏步搜索** | **`2B` Macro-A\* (LogProb)** | **82.0%** | 90% | **100%** | **100%** | 70% | **50%** | **2,930.0** | **84%** | **帕累托冠军**：较 BoN@8 省 50.5% |
| **显式宏步搜索** | `2B` Macro-MCTS (LogProb) | 72.0% | 90% | 80% | 100% | 60% | 30% | 3,263.5 | 74% | 噪声 LogProb 伤害回传 |
| **显式宏步搜索** | `2B` Macro-Beam (0.8B PRM) | 78.0% | 90% | 90% | 100% | 70% | 40% | 3,892.7 | 78% | 零选择遗憾 (Acc==Oracle) |
| **显式宏步搜索** | `2B` Macro-MCTS (0.8B PRM) | **76.0%** | 80% | 90% | 90% | **80%** | **40%** | **2,940.7** | 76% | **较 LogProb MCTS +4%，省 9.9% tok** |
| **显式宏步搜索** | `2B` Macro-A\* (0.8B PRM) | 78.0% | 90% | 100% | 100% | 60% | 40% | **2,734.6** | 78% | 零选择遗憾 (Acc==Oracle) |
| **显式宏步搜索** | **`2B` Macro-A\* (Hybrid 0.5/0.5)** | **80.0%** | 80% | 90% | **100%** | **80%** | **50%** | **2,735.9** | **82%** | 弥合弱到强瓶颈，L4 +20% / L5 +10% |
| **自适应路由** | **`2B` PRM Router (S1→LogProb A\*, $\tau=0.65$)** | **80.0%** | — | — | — | — | — | **2,229.3** | — | 34% 升级率，较 BoN@8 省 **62.3%** Token |

*\*注：`@4` 为从 8 路并行采样前 4 条轨迹解析统计（平均 Token 按 `5,915.4 / 2 = 2,957.7` 估算）；`Adaptive PRM Router` 若将 System-2 切换为纯 `0.8B PRM A*`（$\tau=0.65$），则取得 `78.0% @ 2,188.4` Token。*

![图 2：全范式测试时扩展帕累托前沿与微步/宏步视界饥饿消融](../figures/fig2_pareto_and_macrostep.png)
*图 2：(a) `MATH-500 Pilot-50` 涵盖全部推理范式的准确率–Token 帕累托前沿，绿色加号与蓝色星形构筑帕累托支配边界，虚线竖直箭头标出 ~2,925 Token 等预算下 `Macro-A*`（82.0% @ 2,930t）对 `Budget-GRPO S1`（64.0% @ 2,921t）的 **+18.0%** 领先；(b) 微步（24t）与宏步（120t）步长粒度消融，展示缓解视界饥饿（Horizon Fallback Rate `FB` 骤降）后的准确率跃升。*

**「搜索树视界饥饿」机理剖析**：在微步配置下，Beam、A\* 与 MCTS 的单终态兜底回退率（`single_term_fb_rate`）分别高达 **40%、74% 与 82%**，意味着在深度上限内搜索树根本来不及自然抵达 `\boxed{}` 终态就被迫退化为单次补全，因此 A\*（46%）与 MCTS（40%）甚至不如 2B 贪心基线（64%）。切换为 120–280 Token 宏观步长分块后，有效搜索深度覆盖完整解题链路，A\* 与 MCTS 的兜底回退率从 74%/82% 骤降至 **24%/32%**（配 0.8B PRM 进一步降至 **22%/26%**），准确率随之暴涨 **+36.0%** 与 **+32.0%**！这一工程发现对后续所有 LLM 树搜索系统具有普适指导意义。

---

### 6.2 0.8B LoRA PRM 校准鸿沟与 Weak-to-Strong 权衡机制（RQ3）

图 3 展示了 `Qwen3.5-0.8B` LoRA PRM 的训练收敛曲线及其在全量 500 题 `MATH-500` 上的零样本验证校准表现，表 5 给出了精确量化对比。

![图 3：0.8B LoRA PRM 训练收敛与全量 MATH-500 (N=500) 校准鸿沟](../figures/fig3_prm_training_and_calib.png)
*图 3：(a) `Qwen3.5-0.8B` LoRA PRM（9.34M 参数，3.79 GiB 峰值显存）在 24 道独立留出问题（189 步）验证集上的收敛曲线：最优检查点 Step 105 取得 **AUROC 0.9016**、步级准确率 **84.1%** 与 **ECE 0.0938**（较零样本 0.4874 降低 **5.2×**），训练轨迹最低 ECE 于 Step 75 达到 **0.0700**（降低 **7.0×**）；(b) 全量 500 题零样本校准鸿沟：`2B Self-LogProb` 对失败截断样本盲目给出 75.5% 高置信度（+73.1% 严重过度自信），而 `0.8B PRM` 预测均值 2.6% 与真实正确率 2.3% 几乎重合（ECE 降低 8.25×）。*

**表 5：全量 `MATH-500`（$N=500$）System-1 输出的零样本过程验证与概率校准对比**

| 评估指标（$N=500$ 未见测试题） | 真实经验准确率 | **`0.8B LoRA PRM`（本文）** | `2B Self-LogProb`（启发式） | PRM 净优势 |
| :--- | :---: | :---: | :---: | :---: |
| **验证判别 AUROC ($\uparrow$)** | — | **0.9714** | 0.9073 | **+0.0641** |
| **期望校准误差 ECE ($\downarrow$)** | — | **0.0360** | 0.2969 | **降低 8.25×** |
| 完整 `\boxed{}` 子集 ($n=286$) 预测均值 | 91.96% | **94.74%**（误差 2.78%） | 88.26%（误差 3.70%） | 更精准贴合真值 |
| 截断 / 无答案子集 ($n=214$) 预测均值 | **2.34%** | **2.62%（误差仅 0.28%！）** | **75.48%（虚高 +73.14%！）** | **0.9212 概率鸿沟** |

**深度讨论：Weak-to-Strong 验证器的能力–校准二元分化**。细看表 4 中纯 `0.8B PRM` 在三种树搜索（Macro-Beam、Macro-MCTS、Macro-A\*）中的差异，我们观察到一个极具启发性的科学现象：
1. **在迭代回传型算法（MCTS）与连续概率门控中，校准为王**：MCTS 的 PUCT 值回传 $Q(s)$ 会逐层累积打分器偏差，未校准的 `LogProb` 导致 MCTS 仅得 72.0%；换用高度校准的 `0.8B PRM` 后，MCTS 准确率提升 **+4.0%** 至 **76.0%**（其中 L4 暴涨 +20% 至 80%、L5 涨 +10% 至 40%），同时平均 Token 减少 **9.9%**（3,263.5 → 2,940.7）。同样，在 Pilot-50 高置信门控 $\tau=0.90$ 下，未校准的 `2B Self-LogProb` 会错误地将 **72%** 的题目（含 60%–70% 的 L1–L2 简单题）推入 System-2，而 `0.8B PRM` 仅升级 **48%**（L1–L3 仅 20%–30%，L5 达 100%）。
2. **在贪婪前向剪枝（A\* / Beam）的高难 L4–L5 节点排序中，存在弱验证器容量上限**：`0.8B` 参数量仅为 `2B` 策略的 40%，在 L4–L5 高度抽象的中间代数等价变换上，纯 `0.8B PRM` 驱动的 A\* 与 Beam 准确率均为 78.0%（均实现 `Acc == Oracle = 78.0%` 的零选择遗憾，但未能完全追上 2.5× 更大策略自身 `LogProb` 驱动的 82.0% / 80.0%）。
3. **混合验证器成功弥合权衡**：引入 `Hybrid (0.5·PRM + 0.5·LogProb)` 后，A\* 在几乎完全相同的 `2,735.9` Token 预算下将 Pilot-50 准确率由纯 PRM 的 78.0% 提升至 **80.0%**（Oracle 达 **82.0%**），且 L4/L5 分别跃升至 **80% / 50%**（超越纯 PRM 各 +20% / +10%），因此被选为全量 500 题 System-2 的核心打分引擎。

---

### 6.3 控制变量 GRPO 消融与等预算对决（RQ1）

为严格剥离本文连续循环/自疑/预算奖励塑形的真实贡献，我们在完全相同的模型底座（`Qwen3.5-2B`）、400 道去污染题、随机种子（`42`）、批处理结构（$G=8$，`gen_bs=64`）、训练步数（96 步 = 12 轮 rollout = 0.24 epochs，单次实验耗时约 43 分钟 A100）、学习率（`2.5e-5`）与 KL 系数（`0.04`）下，运行了 **`Budget-Loop GRPO S1` vs. `Accuracy-Only GRPO`** 的严格控制变量实验，并额外训练了更激进压缩配置 `Budget-GRPO v2`（`lr=8e-5, β=0.01`）。结果见表 6 与图 4。

**表 6：控制变量 GRPO 强化学习消融实验（`MATH-500 Pilot-50`，2K 与 4K 跨预算评估）**

| 模型与奖励配置 | 零方差采样组比例（全 12 轮） | **2K 准确率** | 2K 未闭合 | 2K 循环率 | 2K 自疑 | **4K 准确率** | 4K 循环率 | 4K 自疑 | 4K 平均 Token |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Base 2B` Native Thinking | — | 12.0% | 92.0% | 66.0% | 6.46 | 26.0% | 78.0% | 14.40 | 3,814.2 |
| `Accuracy-Only GRPO`（标准消融） | **25.0%–87.5%（均值 63.5%）** | 28.0% | 66.0% | 38.0% | 4.78 | 46.0% | 54.0% | 10.96 | 3,132.3 |
| **`Budget-Loop GRPO S1`（本文）** | **0.0%** | **42.0%** | 56.0% | **16.0%** | **2.72** | **64.0%** | **30.0%** | **5.36** | **2,921.4** |
| **`Budget-Loop GRPO v2`（激进版）** | **0.0%** | 38.0% | **52.0%** | **2.0%** | **1.20** | 60.0% | **22.0%** | **2.42** | **2,747.4** |
| *S1 相对 `AccOnly` 净胜幅度* | **均值 -63.5%** | **+14.0%** | **-10.0%** | **-22.0%** | **-43.1%** | **+18.0%** | **-24.0%** | **-51.1%** | **-210.9 tok** |

![图 4：GRPO 控制变量训练动态与 2K/4K 预算消融结果](../figures/fig4_grpo_ablation_dynamics.png)
*图 4：(a) 96 步（12 轮 rollout）训练过程中每条轨迹平均自疑触发次数演变：`Accuracy-Only GRPO` 在全 12 轮中出现 25.0%–87.5%（均值 63.5%）的零方差无效采样组，自疑次数始终徘徊于 3.89–7.27 次；而 `Budget-Loop GRPO` 将零方差组彻底降至 0.0%，`S1` 压降至 3.12 次、`v2` 压降至 1.33 次（第 9 轮最低 1.19 次）；(b) `Pilot-50` 留出集 2K/4K 准确率与循环率柱状对比，验证了 +14% / +18% 的净增益与 33× 循环压降。*

该消融实验揭示了三项深刻洞见：
1. **连续塑形彻底拯救了高截断下的梯度消失**：在基线未闭合率高达 92% 时，标准 `Accuracy-Only GRPO` 在 12 轮 rollout 中平均有 **63.5%**（单轮最高达 **87.5%**）的问题组内全部 8 条轨迹奖励完全相同（$\text{std}=0$），导致超六成采样算力白白浪费，最终仅提升至 28%（2K）与 46%（4K）；本文连续奖励塑形将零方差组降至 **0.0%**，在完全相同的步数与算力下分别净胜 **+14.0%**（2K）与 **+18.0%**（4K，其中 L4 从 20% 暴涨至 **80%**），并证明仅在 2K 上训练的策略能无缝跨长度泛化至 4K（相比原生 4K 暴涨 **+38.0%** 且少用 893 Token）。同时非思考模式回归检验确认 `Budget-GRPO S1` 保持 60.0% 正常作答能力，无灾难性遗忘。
2. **发现「RL 压缩–准确率权衡税」（Conciseness–Correctness Tax）**：将学习率提高至 `8e-5`、放松 KL 惩罚至 `0.01`（`v2`）后，2K 循环率压降 **33 倍**（66.0% → **2.0%**，L1/L2/L3/L5 全部 0% 循环），4K 自疑次数降 **6 倍**（14.40 → **2.42**）；然而，过强的长度压缩开始迫使模型提前截断难题必要推演，导致闭合样本条件准确率从 S1 的 **86.4%**（19/22）滑落至 v2 的 **75.0%**（18/24），总准确率微降至 38%（2K）/ 60%（4K）。
3. **等算力（Iso-Budget）对决与适用边界**：比较表 4 中耗费几乎相同 Token 的两组最优方法——经本文轻量 GRPO（96 步 / 0.24 epoch）修复的单次隐式长思考 **`Budget-GRPO S1 (4K)`（64.0% @ 2,921.4 Token）** 与外部显式经典搜索 **`Macro-A*`（82.0% @ 2,930.0 Token）**——显式搜索在**相差不足 9 个 Token 的同等预算下领先 +18.0 个百分点**！其结构性原因在于：隐式长思考一旦在单条链条中途发生算术失误，即便耗尽后续数千 Token 反复怀疑也很难跳出错误局部极小值；而显式树搜索允许并行保留多条独立思路并由外部验证器动态剪枝择优，具备更强的容错拓扑结构。诚然，该结论适用于**轻量边缘级 RL 后训练开销（单卡 <1 小时）与单次解码（$N=1$）**，并不排斥大规模多轮次 RLVR 进一步缩小差距的可能性。

---

### 6.4 主实验：全量 500 题 `MATH-500` 统计学显著性检验与 `AMC23` OOD 迁移（RQ4）

为克服 Pilot-50 小样本波动，我们在全量 **500 道 `MATH-500`** 测试集上完成了完整的端到端 Live 评测，将本文的边缘双模型自适应路由系统（`Qwen3.5-2B` + `0.8B LoRA PRM` 门控 $\tau=0.80$ → `Hybrid Macro-A*`）与同族 `2B` 单次基线及 **4.5× 参数量的 1K 参照模型 `Qwen3.5-9B`** 直接对决。表 7、表 8 与图 5(a) 汇报了完整分难度成绩、95% Wilson 置信区间与配对 McNemar 精确检验结果。

**表 7：全量 `MATH-500`（$N=500$）端到端主实验结果与分难度对比（所有显存统一为 GiB = MiB/1024）**

| 模型 / 方法 | 显存（常驻 / 峰值, BF16） | L1 (43) | L2 (90) | L3 (105) | L4 (128) | L5 (134) | **全量 Acc (500)** | 95% Wilson CI | 平均 Token | S2 升级率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3.5-2B` System-1 (1K) | 3.51 / 4.79 GiB | 83.7% | 73.3% | 65.7% | 50.0% | 24.6% | **53.6%** (268/500) | [49.2%, 57.9%] | 786.7 | 0.0% |
| `Qwen3.5-9B` Ref (1K, **4.5×**) | **16.68 / 21.26 GiB (OOM)** | 93.0% | 83.3% | 76.2% | 57.8% | 35.1% | **63.2%** (316/500) | [58.9%, 67.3%] | 770.2 | — |
| **本文：Live 自适应路由 ($\tau=0.80$)** | **4.92 / 5.76 GiB (✓)** | **95.3%** | **86.7%** | **81.0%** | **68.8%** | **39.6%** | **69.0%** (345/500) | **[64.8%, 72.9%]** | 2,764.1 | 46.0% |
| **本文：帕累托最优点 ($\tau=0.00$)** | **4.92 / 5.76 GiB (✓)** | — | — | — | — | — | **69.2%** (346/500) | **[65.0%, 73.1%]** | **2,664.5** | **42.8%** |
| *相对 `9B` 净增益 ($\tau=0.80$)* | *-70.5% 常驻 / -72.9% 峰值* | **+2.3%** | **+3.3%** | **+4.8%** | **+10.9%** | **+4.5%** | **+5.8% (+29 题)** | **McNemar $p=0.00464$** | 3.59× tok | — |

*注：各难度准确率与净增益均按精确整数分数计算后保留一位小数（如 L1: `41/43 = 95.35% → 95.3%`, 增益 `1/43 = +2.3%`; L2: `+3/90 = +3.3%`; L4: `+14/128 = +10.9%`），与图 5(a) 完全一致。同时须明确比较前提：`Qwen3.5-9B` 参照运行在 1K 单次非思考贪心模式（总截断率 38.2%、L5 截断率 67.2%），本文系统消耗约 3.59× 平均 Token（2,764.1 vs. 770.2），故该主实验验证的是**在 8 GiB 消费级显存硬约束下（9B 无法加载）以轻量端侧测试时算力稳定反超 4.5× 参数量单次大模型参照**，而非与无预算限制的多路 9B 进行等 Token 对比。*

核心统计审计与深度分析（数据源自 [statistical_audit_full500.json](../results/full_math500/statistical_audit_full500.json)）：
1. **五级全胜的统计学铁证**：本文 `2B+0.8B` 系统在 L1、L2、L3、L4、L5 **全部五个难度等级上以 5:0 全线反超 4.5× 参数量的 1K `Qwen3.5-9B` 参照**，尤其在极具区分度的 **Level 4 取得 +10.9% 的爆发式领先**（68.8% vs. 57.8%，88/128 vs. 74/128）。在配对 McNemar 检验中，本方案独解 **64** 题而 9B 独解仅 **35** 题（$\chi^2 = 7.919$，精确双侧检验 **$p = 0.00464 < 0.005$**）；相对 `2B` 单次基线，本方案成功将 **82** 道错题挽救为正解而仅回退 **5** 题（挽救–回退比高达 **16.4 : 1**，净增 +77 题，McNemar $\chi^2 = 66.391$，$p = 5.08 \times 10^{-19}$）。
2. **高度理性的难度感知算力分配**：无需任何人工难度标签，系统在全量 500 题上的 System-2 升级率呈现出完美的单调递增曲线：**L1: 16.3% → L2: 22.2% → L3: 35.2% → L4: 49.2% → L5: 76.9%**（L1 平均仅耗 1,080 Token，L5 自动聚焦分配 4,379 Token），真正实现了“易题快答、难题深搜”。
3. **全量 500 题阈值帕累托扫描与路由机理的坦诚剖析**：如表 8 所示，在 $\tau \in [0.00, 0.80]$ 区间内路由器表现高度稳健，**真正的帕累托最优点位于 $\tau = 0.00$（即“仅对截断或缺失 `\boxed{}` 轨迹升级”）**，以最低平均预算（**2,664.5 Token**，**42.8%** 升级率）达到 **69.2%（346/500）**；$\tau=0.65$ 同为 69.2% 但多耗 10.3 Token（多升级 2 道完整 `\boxed{}` 题且结果不变），$\tau=0.80$ 在完整 `\boxed{}` 子集（286 题，自身正确率已高达 91.96%）上额外升级 16 题（捕获 3 错并挽救 1 题，但 13 题原对样本中有 2 题经 S2 回退，净变化 -1 题）。这一细粒度审计表明：**当任务具备 `\boxed{}` + EOS 强结构定界信号时，结构门控已贡献路由的大部分收益；而 `0.8B LoRA PRM` 的不可替代价值主要体现在：（a）System-2 树搜索内部节点启发式评分（MCTS +4%、Hybrid A\* L4/L5 +20%/+10%、AMC23 A\* 45%）；（b）无格式定界符或软风险控制场景下 8.25× 更优的概率校准（ECE 0.0360 vs. 0.2969）；（c）杜绝 `LogProb` 在高置信阈值下将 60%–70% 简单题盲目升级的算力浪费。**

**表 8：全量 `MATH-500`（$N=500$）自适应路由阈值 $\tau$ 精确帕累托扫描**

| 门控阈值 $\tau$ | **0.00 (帕累托最优 / 结构门控)** | 0.40 | 0.65 | 0.72 | 0.76 | 0.80 (Live 实测) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **全量准确率 (%)** | **69.2%** (346/500) | 69.2% | 69.2% | 68.8% | 69.0% | 69.0% (345/500) |
| **平均完成 Token** | **2,664.5** | 2,664.5 | 2,674.8 | 2,706.7 | 2,739.7 | 2,764.1 |
| **System-2 升级率** | **42.8%** | 42.8% | 43.2% | 44.0% | 45.2% | 46.0% |

#### 分布外（OOD）高难竞赛迁移：`AMC23`（$N=40$）

为检验方法在完全超出 `MATH` 分布的高难竞赛题（`AMC23`, $N=40$，每题占 2.5%）上的泛化能力，表 9 与图 5(b) 汇总了各类范式在 `AMC23` 上的实测表现。

**表 9：分布外高难数学竞赛 `AMC23`（$N=40$，单种子 `seed=42`）跨范式泛化评测**

| 方法与配置 | 准确率 | 正确题数 | 平均 Token | 关键失效 / 成功机理 |
| :--- | :---: | :---: | :---: | :--- |
| `Qwen3.5-2B` Native Thinking (4K) | **5.0%** | 2 / 40 | 4,023.4 | 95% 未闭合、95% 循环、18.48 次自疑 |
| `Qwen3.5-2B` Budget-GRPO S1 (2K / 4K) | 2.5% / **10.0%** | 1 / 4 | 2,035 / 3,947 | 相比原生 4K 翻倍、自疑降 2.5×，但仍 87.5% 未闭合 |
| `Qwen3.5-2B` Hybrid Majority@8 / BoN@8 (1K) | **25.0%** | 10 / 40 | 7,702.8 | 竞赛题远超 1K 单次上限，大面积截断 |
| `Qwen3.5-2B` Non-Thinking Greedy (1.5K) | **42.5%** | 17 / 40 | 1,365.8 | 1.5K 较长单次预算显著减少截断，表现稳健 |
| `Qwen3.5-2B` + 0.8B PRM + Macro-Beam | 40.0% | 16 / 40 | 5,123.0 | 束宽 3 在高难多分支竞赛题上易过早收敛 |
| `Qwen3.5-2B` + Hybrid (0.5/0.5) + Macro-A\* | 40.0% | 16 / 40 | 4,348.7 | 较 `Maj@8` 高 **+15.0%** 且省 **43.5%** Token |
| **`Qwen3.5-2B` + 0.8B PRM + Macro-A\*** | **45.0%** | **18 / 40** | **4,147.9** | **2B 端侧 OOD 最高：超 GRPO 4K 达 4.5×** |
| `Qwen3.5-9B` Non-Thinking Greedy (1.5K, 4.5×) | 50.0% | 20 / 40 | 1,238.3 | 4.5× 参数量大模型上限参照（无法部署于 8 GiB 显卡） |

![图 5：全量 MATH-500 (N=500) 5-0 横扫 9B、AMC23 OOD 迁移与 RTX 4060 8 GiB 显存壁垒](../figures/fig5_full500_sweep_and_edge.png)
*图 5：(a) 全量 500 题 `MATH-500` 上本方案在 L1–L5 五个难度等级 5-0 全线反超 `Qwen3.5-9B` 1K 参照（McNemar $p=0.0046$），右侧红线展示随难度严格单调攀升的 System-2 升级率（16% → 77%）；(b) `AMC23` OOD 竞赛迁移对比及消费级 8 GiB 显存壁垒实测对比框。*

`AMC23` 的 OOD 实验极具警示价值：当题目难度飙升至国家级竞赛级别时，隐式长思考哪怕经过 GRPO 修复，在 4K 预算内依然有 87.5% 无法闭合（仅 10.0%）；常规 1K 上限的 `Majority@8`（耗费 7,702.8 Token）亦跌至 25.0%；而**宏步显式树搜索（`0.8B PRM + Macro-A*`）**以逐宏步推进突破单次截断限制，将 2B 准确率推升至 **45.0%**（18/40，大幅领先 GRPO 4K 达 4.5 倍，逼近 9B 模型的 50.0%）。客观而言，由于 $N=40$ 样本量较小，45.0% 仅领先 `2B Greedy 1.5K`（42.5%，17/40）1 道题且消耗约 3× Token，说明在极难 OOD 竞赛题上，单次非思考预算若适当放宽至 1.5K 同样是极具性价比的强基线。

---

### 6.5 消费级边缘硬件部署实测：RTX 4060 Laptop 8 GiB 系统剖析（RQ4）

为验证本文双系统框架在真实本科生消费级笔记本硬件上的工程落地能力，我们在本地 **NVIDIA GeForce RTX 4060 Laptop GPU（8,187.5 MiB VRAM，Windows 11，CUDA 12.8）** 上离线运行了端到端性能剖析脚本 [benchmark_rtx4060.py](../scripts/benchmark_rtx4060.py)，完整实测数据（归档于 [rtx4060_benchmark.json](../results/edge_4060/rtx4060_benchmark.json)）如表 10 所示。

**表 10：消费级笔记本 RTX 4060 8 GiB 原生 BF16 实测系统遥测 vs. 云端 9B 显存对比（PyTorch Allocated VRAM）**

| 部署方案与测试阶段（原生 `BF16` 精度） | 常驻显存 (MiB / GiB) | 峰值显存 (MiB / GiB) | 8 GiB 余量 | 实测速度 / 延迟 | 8 GiB 可部署性 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Stage 1：`Qwen3.5-2B` 单模型 System-1 (`bs=1`, 512t 限)\* | 3,589.3 (**3.51 GiB**) | 4,907.2 (**4.79 GiB**) | +3.21 GiB | **31.23 tok/s** (11.6–16.2 s/题) | ✓ 流畅运行 |
| Stage 2：**`2B` 策略 + `0.8B LoRA PRM` 双模型共驻** | **5,036.4 (4.92 GiB)** | 5,107.7 (**4.99 GiB**) | **+3.01 GiB** | PRM 短步 **40.82 ms** / 524t 长轨迹 **56.60 ms** / `bs=4` **56.15 ms** | ✓ 零换入常驻 |
| Stage 3：**双模型实时 `Hybrid Macro-A*`（L4 难题 `#246`）**\* | 5,036.4 (4.92 GiB) | **5,902.7 (5.76 GiB)** | **+2.24 GiB** | **42.87 s** (15 节点, **51.20 tok/s**, **答对 ✓**) | ✓ 实时可交互 |
| Stage 4：`Budget-GRPO` LoRA 独立合并权重 (`merge_and_unload`) | **3,597.4 (3.51 GiB)** | **4,841.5 (4.73 GiB)** | +3.27 GiB | **31.11 tok/s**（**0.00 GiB / 零延迟开销**） | ✓ 零开销融合 |
| 对比参照：`Qwen3.5-9B` 单模型（A100/L4 实测值） | 17,078.1 (**16.68 GiB**) | 21,773.4 (**21.26 GiB**) | **-13.26 GiB** | 无法在 8 GiB 显卡加载 | ✗ 直接 OOM |

*\*基准协议说明：Stage 1 在 3 道 L1/L2 题目上以 `max_new_tokens=512` 测速（加载耗时 4.95 s）；Stage 2 PRM 加载耗时 1.81 s，同时测量了短步（~25t, 40.82 ms）与贴近真实 System-1 长度的 ~524-Token 长轨迹（56.60 ms）；Stage 3 在 L4 难题 `test/algebra/246.json` 上以轻量实时交互预算（`E_max=8, D_max=6, token_budget=3072, M_term=3`）端到端运行并答对（金标 `8`）。上述显存为 PyTorch `memory_allocated` 精确计量；对应的 PyTorch `memory_reserved`（缓存池）在 Stage 2 为 5.64 GiB、Stage 3 为 6.47 GiB，同样稳妥落于 8.00 GiB 物理上限之内。*

实测证明：**（1）显存效率跨越壁垒**：得益于 `Qwen3.5` 的混合线性注意力架构（固定大小循环状态，KV 缓存极小）与 PRM 的 `logits_to_keep=1` 设计，2B 策略与 0.8B PRM 无需任何有损量化即可原生 BF16 同时驻留于 8 GiB RTX 4060（仅占 **4.92 GiB**），即使在实时展开 15 节点 A\* 搜索树处理 L4 难题时峰值显存也仅为 **5.76 GiB**，仍保留 **2.24 GiB** 余量供操作系统与桌面 GUI 使用；**（2）低延迟与零开销 LoRA 融合**：单次 System-1 快通道答复速度达 **31.23 tok/s**，0.8B PRM 对 524 Token 完整解答打分仅增加 **56.60 ms**（不足总延迟的 0.5%），且合并后的 `Budget-GRPO` LoRA 权重在独立加载时常驻显存（3.51 GiB）与推理吞吐（31.11 tok/s）均与基座模型完全持平。

---

## 7. 典型案例研究与搜索树交互可视化分析

### 7.1 Level 5 数论难题深度剖析：`test/number_theory/769.json`（以小博大绝杀 9B）

为直观展现双系统自适应路由与显式 A\* 剪枝的微观工作原理，图 6 绘制了来自全量 500 题真实日志中的经典 Level 5 数论题——*“求 $129^{34} + 96^{38}$ 除以 11 的余数”*（标准答案：`9`）的完整搜索树解剖。

![图 6：真实 MATH-500 Level 5 数论难题 #769 的 Hybrid Macro-A* 搜索树解剖](../figures/fig6_search_tree_case_study.png)
*图 6：(a) 实际运行生成的 19 节点 `Hybrid Macro-A*` 搜索树，蓝色粗边标出最终经验证的 6 宏步获胜路径（`ROOT → #2 → #4 → #6 → #7 → #12 → #18, ans=9`），绿色节点 `#17 (v=0.75)` 同样独立锁定正确答案 `9`，灰色虚线框标出被优先队列及时剪枝的 8 个低分前沿节点；(b) 双系统路由遥测与完整 6 步挽救摘要。*

该案例清晰展现了本文框架三大机制的协同威力：
1. **精准识破 2B 过度自信**：System-1（`2B` 贪心 1K）在模运算展开过程中发生冗长截断失败（耗尽 1,024 Token 且无 `\boxed{}`）；此时 `2B Self-LogProb` 依然盲目给出高达 **0.8275** 的置信度，若依赖传统启发式打分将被误判为高置信。相反，我们的 **`0.8B LoRA PRM` 仅给出 `0.0043`**（$< \tau=0.80$），精准标记高风险并升级至 System-2。值得注意的是，4.5× 参数量的 **`Qwen3.5-9B` 在此题上同样因 1K 截断而解答失败**。
2. **启发式价值攀升与死胡同剪枝**：在 System-2 `Hybrid Macro-A*` 中，根节点首次分叉出两条思路——分支 `#1` 虽同样以底数模 11 起手（$129 = 11\times 11 + 8$），但随后在 $8 \equiv -3 \pmod{11}$ 的等价检验中陷入冗长自我纠结并触及 280-Token 步长上限被中途截断，导致价值评分偏低（$v=0.34$），立即被优先队列搁置剪枝；分支 `#2`（$v=0.38$）以更简洁的结构确立模 11 化简框架，随后沿 6 个宏步 `#4`（$129 \equiv 8, 96 \equiv 8 \pmod{11}, v=0.53$）→ `#6`（化归为 $8^{34}+8^{38} \pmod{11}, v=0.60$）→ `#7`（正确应用费马小定理将指数模 10 降次，$v=0.69$）→ `#12`（计算 $8^2 \equiv 9 \pmod{11}, v=0.65$）稳步推进，同时剪除 8 个低分偏移支路，最终在终态 `#17`（$v=0.75$）与 `#18`（$v=0.89$）双路交叉印证锁定余数 **`9`**！

### 7.2 高难截断挽救与非截断隐蔽错答拦截：`#853`、`#686` 与 `#1558`

为了全面刻画不同失败形态下的双系统挽救行为，我们进一步剖析三道真实的 Level 5 案例：
- **复杂代数截断挽救（`test/algebra/853.json` 与 `test/algebra/686.json`，均绝杀 9B）**：在这两道高难 Level 5 代数题（标准答案分别为 `12` 与 `4`）上，`Qwen3.5-2B` 的 System-1 与 `Qwen3.5-9B` 1K 参照均耗尽 1,024 Token 发生截断且未输出 `\boxed{}`。值得注意的是，即便在截断前夕，`2B Self-LogProb` 仍分别给出 `0.8429` 与 `0.7732` 的偏高分数，而 `0.8B PRM` 给出更保守的 `0.7982` 与 `0.5927`（均低于 $\tau=0.80$）。升级至 System-2 `Hybrid Macro-A*` 后，引擎分别展开 19 与 21 个宏步节点、剪枝 7 与 9 条错误支路，双双精准求得正确答案 `12` 与 `4`。
- **非截断工整 `\boxed{}` 隐蔽错答捕获（`test/prealgebra/1558.json`）**：在全量 500 题中，`test/prealgebra/1558.json`（Level 5）展示了 `0.8B PRM` 捕获**未截断隐蔽算术错误**的能力——`2B` System-1 在 1,007 Token 正常结束并工整输出错误答案 `\boxed{1.03}`（标准答案为 `1.25`），`2B Self-LogProb` 给出了高达 **0.9221** 的盲目自信分，而 **`0.8B LoRA PRM` 仅给 `0.7311 < 0.80`**，成功将其拦截升级至 System-2 `Hybrid Macro-A*`（仅展开 13 节点、剪枝 3 节点、消耗 2,304 Token）并挽救出精确答案 **`1.25`**！如第 6.4 节所坦诚分析的，由于完整 `\boxed{}` 样本的基线正确率本就高达 91.96%，如何在高置信区间进一步降低误升级率（避免偶发 S2 回退）是未来值得深挖的方向。

### 7.3 交互式搜索树可视化演示系统

为增强课程展示的可解释性与科研复现体验，本文独立开发了零后端依赖的单文件交互式可视化系统 [tree_visualizer.html](../app/tree_visualizer.html)（基于 HTML5 + 动态 SVG 树布局 + KaTeX 数学公式渲染；离线环境下自动回退纯文本公式且交互功能完整可用）。该工具已内嵌 4 棵来自全量 500 题真实日志且**全部击败 `Qwen3.5-9B` 的 Level 5 搜索树**（`showcase_trees.json`），支持：（1）按步播放搜索树动态扩展与剪枝动画（`Play Replay` / 单步前进后退）；（2）按过程价值高/中/低热力色标呈现每个节点，点击任意节点审查其 `value_score`、`f(s)/g(s)`、Token 消耗及完整推导轨迹；（3）侧栏展示 `0.8B PRM` vs. `2B LogProb` 与 `9B` 胜负遥测卡片，并一键对比显式搜索与失败基线（自动高亮标红 `Wait` / `double check` 等自疑词）；（4）直接拖拽加载任意 `.jsonl` 搜索日志即时可视化。

---

## 8. 局限性、工程教训与未来展望

秉持严谨的科学诚实原则，我们总结本项目的四项局限性与关键工程经验，并指明后续改进方向：

1. **Weak-to-Strong 验证器容量瓶颈与非截断路由精度**：尽管 `0.8B` PRM 在 500 题零样本校准上表现优异（AUROC 0.9714, ECE 0.0360），但在 L5 极高难抽象证明步内部排序上仍受限于 0.8B 底座容量（纯 PRM 驱动 A\* 为 78%，混合策略提升至 80%），且在完整 `\boxed{}` 高正确率子集（91.96%）上的单阈值拦截仍有改进空间。未来可尝试使用同架构 `2B` LoRA PRM 与 `2B` 策略共享底座权重（通过动态切换约 55 MiB 的 `2B` LoRA Adapter 实现“单基座多角色”），在几乎不增加常驻显存的前提下彻底打破弱验证器容量天花板。
2. **极难 OOD 竞赛的绝对上限与 9B 预算对称性**：在 `AMC23` 上，虽然 `2B + 0.8B PRM + Macro-A*`（45.0%）大幅领先 `GRPO 4K`（10.0%）与 `Maj@8`（25.0%），但仍略低于 `9B`（50.0%），且主实验中 `9B` 参照仅测试了 1K 贪心预算而非 4K/多路采样。后续可结合外部符号工具调用（Python/SymPy 代码沙箱执行验证）进一步突破 2B 模型的构造性知识边界。
3. **边缘端 Windows 线性注意力算子生态**：本地 RTX 4060 实测中，Linux A100 上安装 `flash-linear-attention` 后显著加速了混合线性注意力内核，而 Windows 下 `causal-conv1d` 暂无官方预编译轮子，导致部分卷积核回退至 PyTorch 参考实现。后续若迁移至 `llama.cpp` GGUF Q4\_K\_M 量化或 WSL2 + FLA 环境，RTX 4060 单流吞吐有望从 31 tok/s 进一步跃升至 90–120 tok/s，将 L4 难题实时 A\* 耗时压缩至 10 秒以内。
4. **多领域泛化扩展与多随机种子统计**：本文聚焦于具备严格符号等价可验证性的数学推理领域，且 Pilot-50 / AMC23 采用了单种子评测；将宏观步长 A\* 搜索与预算感知路由推广至代码生成（单元测试作为可验证奖励）与逻辑规划任务，并辅以多种子置信区间评估，将是自然而富有潜力的延伸方向。

---

## 9. 结论

本文围绕“边缘小语言模型在受限预算下应如何进行测试时计算扩展”这一核心科学问题，系统构建并实证对比了**显式经典启发式搜索**、**隐式长思维链**与**预算感知强化学习**三大范式。通过从 `MATH-500` 先导诊断到全量 500 题大样本验证、从 `AMC23` OOD 迁移到 `RTX 4060 8 GiB` 本地硬件剖析的完整证据链，我们得出以下明确结论：

1. **边缘端隐式长思考存在显著的「过度思考坍缩」**：在 2K 预算下原生思考使 `Qwen3.5-2B` 暴跌 52%（64% → 12%，92% 未闭合），甚至 9B 也坍缩至 32%，不能盲目套用云端大模型的长思考配置。
2. **预算与循环感知 GRPO 可有效治愈循环病症，但受限于单链结构与训练开销**：本文连续塑形奖励彻底消除了 `Accuracy-Only GRPO` 中 25.0%–87.5%（均值 63.5%）的零方差无效组，在 2K/4K 预算下分别净胜标准 GRPO **+14.0% / +18.0%** 并将循环率压降 33 倍；但在 ~2,925 Token 等预算下，显式 **`Macro-A*`（82.0%）仍大幅领先轻量 RL 后训练长思考（64.0%）整整 +18.0%**。
3. **经典启发式搜索与轻量校准过程验证器的双系统融合，是突破边缘显存壁垒的高效路径**：解决微步「视界饥饿」后，由 `Qwen3.5-2B` 与 `0.8B LoRA PRM`（500 题 AUROC **0.9714**、ECE **0.0360**）构建的 `System-1 / System-2` 自适应路由在全量 500 题 `MATH-500` 上取得 **69.0%**（$\tau=0.00$ 帕累托最优达 **69.2% @ 2,664.5 Token**），在 L1–L5 **5:0 全线反超 4.5× 参数量的 1K 参照模型 `Qwen3.5-9B`（63.2%，McNemar $p=0.00464$）**，同时在消费级 8 GiB RTX 4060 笔记本上以仅 **4.92 GiB** 常驻显存（A\* 实时峰值 **5.76 GiB**、524-Token PRM 仅 **56.60 ms**）原生 BF16 稳定运行。这一结果生动印证了人工智能学科“历久弥新”的底层规律：将经典搜索算法的结构化规划能力与现代轻量化神经模型深度融合，完全能够在边缘端实现超越参数规模倍增的“以小博大”。

---

## 参考文献

[1] Snell C, Lee J, Xu K, Kumar A. Scaling LLM Test-Time Compute Optimally Can Be More Effective Than Scaling Model Parameters[C]. *International Conference on Learning Representations (ICLR)*, 2025.  
[2] Wu Y, Sun Z, Li S, Welleck S, Yang Y. Inference Scaling Laws: An Empirical Analysis of Compute-Optimal Inference for Problem-Solving with Language Models[C]. *ICLR*, 2025.  
[3] DeepSeek-AI, Guo D, Yang D, et al. DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning[J]. *arXiv preprint arXiv:2501.12948*, 2025.  
[4] Qwen Team. Qwen3 & Qwen3.5 Technical Report: Hybrid Gated-DeltaNet Architecture and Unified Thinking Modes[R]. Alibaba Cloud, 2025–2026.  
[5] Russell S, Norvig P. *Artificial Intelligence: A Modern Approach* (4th Edition)[M]. Pearson, 2020.  
[6] Hart P E, Nilsson N J, Raphael B. A Formal Basis for the Heuristic Determination of Minimum Cost Paths[J]. *IEEE Transactions on Systems Science and Cybernetics*, 1968, 4(2): 100–107.  
[7] Kocsis L, Szepesvári C. Bandit Based Monte-Carlo Planning[C]. *European Conference on Machine Learning (ECML)*, 2006: 282–293.  
[8] Silver D, Schrittwieser J, Simonyan K, et al. Mastering the Game of Go without Human Knowledge[J]. *Nature*, 2017, 550(7676): 354–359.  
[9] Yao S, Yu D, Zhao J, et al. Tree of Thoughts: Deliberate Problem Solving with Large Language Models[C]. *Advances in Neural Information Processing Systems (NeurIPS)*, 2023.  
[10] Hao S, Gu Y, Ma H, et al. Reasoning with Language Model is Planning with World Model (RAP)[C]. *EMNLP*, 2023.  
[11] Wang X, Wei J, Schuurmans D, et al. Self-Consistency Improves Chain of Thought Reasoning in Language Models[C]. *ICLR*, 2023.  
[12] Cobbe K, Kosaraju V, Bavarian M, et al. Training Verifiers to Solve Math Word Problems[J]. *arXiv preprint arXiv:2110.14168*, 2021.  
[13] Lightman H, Kosaraju V, Burda Y, et al. Let's Verify Step by Step[C]. *ICLR*, 2024.  
[14] Wang P, Li L, Shao Z, et al. Math-Shepherd: Verify and Reinforce LLMs Step-by-Step without Human Annotations[C]. *ACL*, 2024.  
[15] Burns C, Izmailov P, Kirchner J H, et al. Weak-to-Strong Generalization: Eliciting Strong Capabilities with Weak Supervision[C]. *ICML*, 2024.  
[16] Shao Z, Wang P, Zhu Q, et al. DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models[J]. *arXiv preprint arXiv:2402.03300*, 2024.  
[17] Yu Q, Zhang Z, Zhu R, et al. DAPO: An Open-Source LLM Reinforcement Learning System at Scale[J]. *arXiv preprint arXiv:2503.14476*, 2025.  
[18] Chen X, Xu J, Liang T, et al. Do NOT Think That Much for 2+3=? On the Overthinking of o1-Like LLMs[J]. *arXiv preprint arXiv:2412.21187*, 2024.  
[19] Hendrycks D, Burns C, Kadavath S, et al. Measuring Mathematical Problem Solving with the MATH Dataset[C]. *NeurIPS Datasets and Benchmarks Track*, 2021.  
[20] Hu E J, Shen Y, Wallis P, et al. LoRA: Low-Rank Adaptation of Large Language Models[C]. *ICLR*, 2022.

---

## 附录

### 附录 A：工程目录结构与一键复现命令

本项目代码组织严格遵循模块化、可复现科研仓库规范（所有核心逻辑通过 9/9 本地离线单元测试与符号验证器测试）：

```text
.
├── src/tts_edge/
│   ├── data/benchmarks.py           # MATH-500 / Pilot-50 / AMC23 确定性加载
│   ├── eval/math_verifier.py        # 三层符号等价验证器（含 2s SIGALRM 防挂起熔断）与循环检测
│   ├── models/
│   │   ├── qwen35_runner.py         # Qwen3.5 推理封装（BF16、LoRA merge_and_unload、VRAM 遥测）
│   │   └── prm_model.py             # 0.8B LoRA PRM（logits_to_keep=1）与 HybridPRMLogProbScorer
│   └── search/
│       ├── step_generator.py        # 宏观步长 (120-280t, >=360 chars) 边界切分生成器
│       ├── batch_engines.py         # 多树锁步 GPU 批处理 Majority / Beam / A* / MCTS 引擎
│       └── {base,majority,beam,astar,mcts,router}.py
├── scripts/
│   ├── prepare_datasets.py          # 构建标准 JSONL 测试基准
│   ├── test_search_engine.py        # 9 项离线确定性单元测试（无需 GPU）
│   ├── test_verifier.py             # 符号验证器与循环检测单元测试
│   ├── generate_prm_data.py         # 去污染 Math-Shepherd 蒙特卡洛过程标注
│   ├── train_prm.py                 # 低显存 0.8B LoRA PRM 训练（3.79 GiB Peak VRAM）
│   ├── train_grpo.py                # Budget- & Loop-Aware GRPO 与 Accuracy-Only 消融
│   ├── run_search_eval.py           # 统一经典搜索基准评测（支持 LogProb / PRM / Hybrid）
│   ├── run_adaptive_router.py       # System-1 / System-2 离线帕累托扫描与 Live 端到端路由
│   ├── eval_single_pass.py          # 统一单次推理与 GRPO 评测脚本
│   ├── benchmark_rtx4060.py         # 消费级 RTX 4060 8 GiB 双模型实测脚本
│   ├── analyze_full_results.py      # 全量 500 题 McNemar 检验、Wilson CI、AUROC/ECE 与案例提取
│   ├── generate_paper_figures.py    # 全量动态读取 JSON 一键重绘 6 张 300-DPI 论文插图
│   ├── embed_showcase_html.py       # 内嵌 4 棵真实 L5 搜索树至离线 HTML
│   └── render_report_html.py        # 导出 A4 学术三线表排版 HTML 与 PDF
├── app/
│   ├── tree_visualizer.html         # 交互式搜索树可视化系统（内嵌 4 棵 L5 绝杀 9B 实景树）
│   └── showcase_trees.json          # 4 棵完整 L5 真实搜索树与路由对比数据
├── figures/                         # 全部 6 张 300-DPI 论文发表级配图
├── report/                          # 完整 Markdown 论文及 A4 排版 HTML / PDF
├── results/                         # 全量脱敏 JSON/JSONL 原始实验日志与统计审计结果
├── checkpoints/                     # 0.8B PRM 与 GRPO 训练日志与适配器配置
└── docs/DEMO_VIDEO_SCRIPT.md        # 3 分钟高密度研究型演示视频分镜与逐字稿
```

**核心复现指令示例（PowerShell / Bash）**：
```bash
# 1. 运行离线单元测试与验证器测试（无需 GPU）
PYTHONPATH=src python scripts/test_search_engine.py
PYTHONPATH=src python scripts/test_verifier.py

# 2. 本地 RTX 4060 8 GiB 双模型共驻与实时 Hybrid Macro-A* 基准测试（支持全离线模式）
HF_HUB_OFFLINE=1 PYTHONPATH=src python scripts/benchmark_rtx4060.py

# 3. 全量 MATH-500 统计显著性审计、6 张论文配图一键重绘与 A4 PDF 导出
PYTHONPATH=src python scripts/analyze_full_results.py
python scripts/generate_paper_figures.py
python scripts/render_report_html.py
```

### 附录 B：关键系统调优与真实异常排错日志摘要

在完整实验周期中，我们记录并解决了四项极具代表性的工程与系统瓶颈（均已固化入最终开源代码）：
1. **搜索树视界饥饿修复**：初始微步切分（`min_step_tokens=24`）引发 A\*/MCTS 高达 74%–82% 兜底回退；调整为 `min_step_tokens=120` ($\ge 360$ chars), `max_step_tokens=280, fallback=768` 后一举提升 +36% / +32%。
2. **248K 大词表 PRM 训练显存 OOM 解决**：`Qwen3.5-0.8B` 全序列 LM Head 前向在 L4 上峰值突破 22 GiB 触发 OOM；引入 `logits_to_keep=1` + 梯度检查点后峰值显存骤降至 **3.79 GiB（3,876 MiB）**。
3. **Gated-DeltaNet 线性注意力内核加速与 LoRA 零开销融合**：在 Colab A100 单步冒烟基准（`gen_bs=8`）中，补装 `flash-linear-attention` 将纯 PyTorch 回退的 `Qwen3.5-2B` GRPO 单步耗时由 142.5 秒压降至 **11.29 秒（12.6× 加速）**（正式 `gen_bs=64, max_len=2048` 96 步训练均值 25.5–27.2 s/步）；推理期通过 `merge_and_unload()` 融合 LoRA 权重，在 RTX 4060 上实测实现 0.00 GiB 额外常驻显存与持平吞吐（31.11 vs. 31.23 tok/s）。
4. **符号验证器极端表达式防挂起熔断**：针对 `AMC23` 采样中偶发的畸形高次幂导致 `SymPy simplify` 无限卡死，在 `math_verifier.py` 中加入长度/指数阈值过滤与 Linux `SIGALRM` 2 秒硬超时，保障全量 500 题零中断完赛。
