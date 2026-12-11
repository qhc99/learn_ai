# 全领域深度学习原理研究主指南（面向 LLM 代码生成时代的系统路线）

## 1. 设计意图：当代码由 LLM 生成时，人脑究竟该学什么、忽略什么？

传统深度学习教材默认“学习者必须亲手敲出几千行框架 API 与张量下标变换”，把大量篇幅花在面向对象封装、数据加载管道与算子语法上。但在 **“人类负责架构选型与原理研究 + LLM 负责生成具体实现代码”** 的工作流下，学习投入产出的分界线发生了根本迁移：

1. **为什么不能只看浅层科普概念（LLM 的“静默错误”陷阱）**：
   LLM 极擅长写出**语法完全合法、`loss.backward()` 不报错、甚至训练曲线表面下降**的代码，但在涉及**概率分布假设、梯度估计无偏性、测度变换系数、信息泄露边界与硬件访存量纲**时，会高频生成**静默致命 Bug（Silent Mathematical/Systems Bugs）**——例如把离线历史轨迹直接喂给无重要性校正的在线策略梯度、在 GRPO 中按序列长度做均值归一化导致“长废话梯度稀释”、在流匹配/扩散模型中混用预测目标与信噪比权重、或在长序列推理中造出撑爆显存带宽的状态结构。如果不掌握严格的底层数学契约，你无法审出这些错误，也无法向 LLM 下达无歧义的规格指令（Spec）。
2. **为什么必须果断砍掉语法实操与历史过渡技巧**：
   既然不靠手敲样板代码谋生，记忆 PyTorch 具体 API 参数顺序、调试 DataLoader 多进程锁、复现早期过渡网络（AlexNet/VGG/GoogLeNet、传统手写门控 RNN 细节、Word2Vec 负采样近似、R-CNN/SSD 锚框裁剪、GAN 启发式正则变体）的边际收益趋近于零。

**本指南的核心策略**：将你的角色定位为 **全领域首席架构师与原理审计员（Principle Architect & Mathematical Verifier）**。全覆盖现代 AI 六大原理域 + 一套极简基础设施物理估算体系；**零样板代码练习**，所有验收标准全部锚定在 **“第一性原理推导闭环”** 与 **“识破 LLM 生成代码静默错误的能力”** 上。

---

## 2. 本地 5 本核心书籍的实测分工与排雷说明

当前工作区已完成清理与更新（已删除 346.98 MB 冗余扫描版 Bishop 及停留在 2023 版的 `d2l-en` 旧仓库，下载并解析了 **2026-12-03 最新编译的 3,251 页完整版 [Dive-into-Deep-Learning-pytorch.pdf](file:///c:/Users/quinn/workspace/learn_ai/Dive-into-Deep-Learning-pytorch.pdf)**）。全套书目的章节级目录索引已生成于 [BOOK_CATALOG_AND_TOC.md](file:///c:/Users/quinn/workspace/learn_ai/BOOK_CATALOG_AND_TOC.md)。

> [!IMPORTANT]
> **关于最新 3,251 页版 `Dive-into-Deep-Learning-pytorch.pdf` 的关键结构警示**
> 实测解析该 PDF 的 1,132 个内部书签后确认，全书实际由**新旧两套体系拼接而成**：
> - **2026 全新重写精华区（必读核心）**：
>   1. `Advanced`（第 9–17 章）：涵盖 `Edge of Stability`、`AdamW`、`Muon`、`WSD` 调度、`Maximal Update Parametrization (μP)`、`RoPE`、`FlashAttention` 思想、`Attention Circuits`（归纳头与上下文学习机制解释）、`KV Cache` 压缩、`Chinchilla Scaling Laws`、`MoE`、线性递归并行扫描、`Mamba`、矩阵状态递归（`GLA`）、**`The Delta Rule / Gated DeltaNet`（测试时回归记忆）**、`Hybrid` 混合架构、最优控制 `LQR/MPC`、模仿学习、离线 RL、模型规划搜索、序列生成 RL、连续流匹配与 **`Discrete Diffusion`（掩码离散扩散）**；
>   2. `Mathematics for Deep Learning`（6 大数学专章）：涵盖矩阵谱与 SVD 低秩近似、计算图前向/反向自动微分与期望梯度估计、凸对偶与二阶曲率、指数族与 ELBO、$f$-散度/最优传输/Fisher 分数散度、以及 **Itô SDE + Fokker–Planck 方程导出概率流 ODE + Flow Matching 与最优传输**；
>   3. `Tools for Deep Learning` 中的 `Hardware`、`Distributed Model Training`、`Model Serving`（恰好提供你所需的**基础设施简要全景**）。
> - **书内保留的历史遗产区（直接整编跳过，省掉 1,000+ 页无效阅读）**：
>   书内中后部的 `Language Models`（Word2Vec / GloVe / BERT 预训练与微调 / TextCNN 情感分析）、`Image Models`（Anchor Boxes / SSD / R-CNN / FCN / 样式迁移）以及末尾的 `Attic`（高斯过程 / 传统超参搜索 / 传统协同过滤推荐）均为早期版本归档保留内容，原理研究无需投入时间。

### 五本书的正交定位（同一原理只读讲得最透的那一本）

| 本地书籍 | 页数 / 版本 | 在“纯原理 + 全领域”路线中的唯一职责 | 严禁浪费时间的区域 |
| :--- | :--- | :--- | :--- |
| [Dive-into-Deep-Learning-pytorch.pdf](file:///c:/Users/quinn/workspace/learn_ai/Dive-into-Deep-Learning-pytorch.pdf) | 3,251 页（2026-12-03 最新版） | **绝对主干（占 55% 阅读量）**：读其 `Mathematics`（6 章数学与微分方程动力学）、`Advanced`（优化/注意力电路/Transformer/SSM-DeltaNet/RL-控制/扩散-离散扩散）与 `Tools`（硬件/分布式/推理引擎概览）；**代码段全部略过语法，只看张量形状变换与公式对应关系** | `Basics` 前 6 章（吴恩达已覆盖）、旧 `Language Models`、旧 `Image Models`、`Attic` |
| [UnderstandingDeepLearning_02_09_26_C.pdf](file:///c:/Users/quinn/workspace/learn_ai/UnderstandingDeepLearning_02_09_26_C.pdf) | 2026-02-09 版（Simon Prince） | **几何直觉与理论可视化伴侣（占 15% 阅读量）**：它的插图无可替代——专门用它看极大似然构造损失函数（Ch 5）、双下降与过参数化隐式正则（Ch 8, 9, 20）、残差网络梯度破碎几何（Ch 11）、GNN 等变性（Ch 10, 13）与四大生成模型统一分类学（Ch 14） | Ch 1–4, Ch 6, Ch 10 常规卷积堆叠、Ch 21 |
| [Deep Learning_ Foundations and Concepts (Bishop, 2023).pdf](file:///c:/Users/quinn/workspace/learn_ai/Deep%20Learning_%20Foundations%20and%20Concepts%20--%20Christopher%20M_%20Bishop%2C%20Hugh%20Bishop%20--%202023%20--%20Springer%20International%20Publishing%20AG%20--%20isbn13%209783031454677%20--%206d1f851e90bf7847ad9999efadc56d5b%20--%20Anna%E2%80%99s%20Archive.pdf) | 656 页（2023/2024 书签矢量版） | **经典贝叶斯图模型与采样/潜变量参考字典（占 10% 阅读量）**：精准补充有向概率图与 D-分离（Ch 11）、MCMC / 能量模型与 Langevin 动力学（Ch 14）、EM 与连续潜变量因子分析/卡尔曼滤波（Ch 15–16）、Neural ODE 伴随反传（Ch 18.3）、摊销变分推断与掩码自编码器 MAE（Ch 19） | Ch 1, Ch 4–10, Ch 12, Ch 17（与已知基础及 D2L 重叠） |
| [generative diffusion modeling a practical handbook.pdf](file:///c:/Users/quinn/workspace/learn_ai/generative%20diffusion%20modeling%20a%20practical%20handbook.pdf) | 48 页（Zihan Ding & Chi Jin） | **连续生成参数化与蒸馏统一字典（占 10% 阅读量）**：48 页打通 DDPM、Score SDE/ODE、Consistency Model、Rectified Flow、TrigFlow 的 $\epsilon/x_0/v/f$ 精确互转公式与 6 种一步蒸馏（SDS/VSD/DMD/ADD） | 全文高密度，无冗余章 |
| [RLHF-book-Chinese.pdf](file:///c:/Users/quinn/workspace/learn_ai/RLHF-book-Chinese.pdf) | 113 页（Nathan Lambert 中文版） | **LLM 后训练、对齐与推理扩展专著（占 10% 阅读量）**：深入偏好公理、ORM vs PRM、KL 估计器、PPO vs GRPO 损失聚合契约、DPO 离线边界、RLVR 推理时扩展与 Goodhart 过度优化定律 | 数据采购合同管理与纯历史轶事可速览 |

---

## 3. 全领域统一原理地图（四大第一性原理压缩全部现代 AI）

研究全领域原理最忌讳按“NLP、CV、生成、RL”割裂记忆。现代深度学习的所有分支都统一在以下四个数学与物理机制之下：

```mermaid
flowchart TD
    M1["第一性原理 1: 概率分布逼近与散度选择"] --> G1["自回归链式分解 (精确似然, 串行生成)"]
    M1 --> G2["潜变量变分下界 ELBO (VAE 压缩潜空间 / 离散扩散掩码界)"]
    M1 --> G3["连续微分方程测度输运 (Fokker-Planck -> Score SDE / 概率流 ODE / 最优传输 Flow Matching)"]
    M1 --> G4["两样本散度博弈与分布匹配 (f-散度 / Wasserstein / 扩散一步蒸馏 DMD & ADD)"]
    M1 --> G5["KL 约束下的奖励倾斜分布 (RLHF 吉布斯最优解 -> 在线 PPO/GRPO vs 离线 DPO)"]

    M2["第一性原理 2: 对称性、归纳偏置与序列记忆压缩"] --> A1["空间/图几何等变: 平移等变 (ConvNeXt) / 图置换等变 (GNN)"]
    M2 --> A2["无损键值生长记忆: Self-Attention + RoPE + KV Cache (精确检索, O(T) 显存)"]
    M2 --> A3["固定容量在线测试时回归记忆: 线性递归 / Mamba / GLA / Gated DeltaNet (O(1) 显存, 结合律并行扫描)"]
    A2 --> A4["现代混合主干: Hybrid (少数全局 Attention 层负责精确召回 + 多数 SSM/DeltaNet 层负责低成本状态演化) + 稀疏条件计算 MoE"]
    A3 --> A4

    M3["第一性原理 3: 非凸高维优化与尺度不变缩放"] --> O1["参数范数几何: 逐坐标自适应 AdamW vs 矩阵谱范数最速下降 Muon (Newton-Schulz 正交化)"]
    M3 --> O2["跨尺度超参迁移: 最大更新参数化 μP + 临界批大小噪声尺度 + Chinchilla 算力最优分配"]

    M4["第一性原理 4: 硬件 Roofline 物理边界"] --> S1["算术强度 (FLOPs/Byte) 决定 Compute-bound (训练/Prefill) vs Memory-bandwidth-bound (自回归 Decode)"]
```

### 几个最容易在零散学习中漏掉、但贯穿全领域的深层数学等价性

1. **为什么随机扩散（SDE）可以无损变成确定性常微分方程（ODE）与流匹配（Flow Matching）？**
   由 **Fokker–Planck 方程**（见新版 D2L `Mathematics -> Dynamics -> The Fokker–Planck Equation and Probability Flow`），含布朗运动噪声项的随机微分方程 $dx_t = f(x_t, t)\,dt + g(t)\,dw_t$ 所演化的边缘概率密度 $p_t(x)$，与确定性常微分方程
   $$
   \frac{dx_t}{dt} = f(x_t, t) - \frac{1}{2}g(t)^2 \nabla_x \log p_t(x)
   $$
   具有**完全相同的边缘分布族 $\{p_t\}_{t \in [0,T]}$**。这直接统一了随机去噪采样（高多样性、可纠错）与确定性 ODE/Rectified Flow 采样（可做精确似然积分、可做图像反演编辑、可通过 Flow Map 一步蒸馏）。
2. **为什么现代线性注意力、Mamba-2 与 Gated DeltaNet 本质都是“测试时在线回归学习（Memory as Regression）”？**
   传统注意力保留全部历史 $(K_i, V_i)$，推理期做延迟核查询；而矩阵状态递归 $S_t = \alpha_t S_{t-1} + v_t k_t^\top$ 本质是把历史键值压缩进固定大小的关联记忆矩阵 $S_t \in \mathbb{R}^{d_v \times d_k}$。**Delta Rule（Gated DeltaNet，见新版 D2L `State Space Models -> The Delta Rule`）** 进一步把写入步改为 $S_t = \alpha_t S_{t-1} - \beta_t (S_{t-1} k_t - v_t) k_t^\top$——这恰恰是对联想误差 $\frac{1}{2}\|S k_t - v_t\|_2^2$ 执行**一步在线梯度下降**！看透这一点，RNN、线性注意力、状态空间模型与 Test-Time Training (TTT) 就彻底合并成了同一个概念。
3. **为什么 `Muon` 优化器和 `μP`（最大更新参数化）是现代大模型扩展的底层数学革命？**
   神经网络每层权重 $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ 是将输入向量映射到输出向量的**线性算子**，不是一袋互不相干的标量。想要保证当网络宽度 $d \to \infty$ 时每层激活变化量 $\|\Delta h\|$ 保持 $\Theta(1)$ 不爆炸也不消失（即 **$\mu$P**，使小模型上调好的学习率可直接零成本迁移到百倍大的模型），就必须在**算子诱导范数（谱范数 / RMS-to-RMS 范数）**而非欧氏 Frobenius 范数下度量参数步长；而在谱范数约束下对梯度做最速下降的解析解，恰恰是将动量矩阵的全部非零奇异值归一化为 1（正交极因子 $U V^\top$），用 5 步矩阵乘法 Newton–Schulz 迭代逼近该极因子就是 **`Muon`**（见新版 D2L `Optimization -> Muon` & `Scaling Up`）。
4. **为什么 RL、最优控制（MPC）、模仿学习与 LLM 后训练是同一枚硬币的不同切面？**
   自回归生成一段回复 $y_{1:T}$，等价于在确定性状态转移 $s_{t+1} = (s_t, a_t)$ 下的序列决策轨迹。预训练/SFT 是纯离线**行为克隆（Imitation Learning）**，受困于复合误差（误差随步数累积导致偏离训练流形）；**DPO** 是利用 KL 正则最优策略与奖励函数的双射关系在静态离线对比集上做隐式价值拟合；**在线 PPO/GRPO** 则是让策略亲自在环境中采样轨迹消除分布偏移；而测试时的 **PRM + 树搜索/规划（Learned Models & Search as Policy Improvement）** 则是把训练期算力换成了推理期最优控制搜索算力。

---

## 4. 全领域知识生命周期分级：深钻原理 / 速览基线 / 彻底忽略

面向“研究原理 + 指挥 LLM 写代码”的目标，按投入产出比严格分级：

### A 级：必须深钻第一性原理（占 75% 精力 —— 推导目标函数、假设前提与失效边界）

1. **数学与连续动力学支柱**（新版 D2L `Mathematics` 核心节 + Bishop 指定节）：
   - 矩阵奇异值分解（SVD）、条件数与低秩近似（理解 LoRA、MLA、谱优化与病态曲率）；
   - 计算图上**前向模式（JVP）vs 反向模式（VJP）自动微分**的内存-计算权衡，以及**随机期望的两种梯度估计器**（路径重参数化梯度低方差但需可导 vs 对数导数 REINFORCE 梯度通用但高方差）；
   - 概率分布间距离的几何性质对比：**正向 KL vs 逆向 KL vs $f$-散度 vs Wasserstein 最优传输距离 vs Fisher Score 散度**（决定所有生成与对齐损失函数的性格）；
   - 指数族、潜变量 EM 与 ELBO 分解；
   - Itô SDE、Fokker–Planck 方程、概率流 ODE 与最优传输直线流（Flow Matching）。
2. **现代序列、注意力电路与混合记忆架构**（新版 D2L `Attention`, `Transformers`, `State Space Models`）：
   - 缩放点积、因果掩码、**RoPE 旋转位置编码**及长度外推衰减机制；
   - **Attention Circuits（注意力电路可解释性）**：残差流（Residual Stream）读写视角、复制头与**归纳头（Induction Heads）**如何涌现出上下文学习（In-Context Learning）；
   - 现代 Transformer 标准配方：`Pre-RMSNorm`、`SwiGLU`、**KV Cache 压缩谱系（MQA/GQA/MLA）**、Chinchilla 算力最优缩放律（参数量 $N \approx 12 L d^2$，训练计算量 $C \approx 6 N D$）、**MoE 条件计算与路由坍缩负载均衡**；
   - 状态空间与线性记忆全谱系：结合律并行前缀扫描、S4D、**Mamba 选择性动力学**、**矩阵状态对偶形式（GLA）**、**Delta Rule / Gated DeltaNet**，以及为什么纯固定大小状态无法完成任意精度回忆、必须采用 **Attention + SSM 混合架构（Hybrid）**。
3. **现代优化动力学与超参缩放理论**（新版 D2L `Optimization` + UDL `Ch 8, 20`）：
   - 损失曲面海森谱与 **Edge of Stability（稳定性边缘）**、双下降（Double Descent）与梯度下降隐式正则；
   - `AdamW` 解耦权重衰减、**`Muon` 谱范数正交化更新**、`WSD (Warmup–Stable–Decay)` 学习率调度与检查点分支训练、**梯度噪声尺度（Gradient-Noise Scale）与临界 Batch Size**、**最大更新参数化（$\mu$P）**。
4. **视觉、几何等变性与表征学习**（新版 D2L `ConvNeXt` & `ViT` + UDL `Ch 10, 13` + Bishop `Ch 13, 19.1.5`）：
   - 对称群不变性与等变性统一框架；**ConvNeXt** 如何用现代 Transformer 训练与块设计配方改造经典 ResNet；**ViT** Patch 化与无归纳偏置规模效应；**掩码自编码器（MAE）** 自监督表征；**图神经网络（GNN）** 置换等变聚合与过平滑（Over-smoothing）极限。
5. **连续与离散生成模型大一统**（新版 D2L `Diffusion Models` + Ding & Jin《Diffusion Handbook》）：
   - 最优去噪器与 Tweedie 分数公式、高斯概率路径（扩散 vs Flow Matching）、EDM 损失加权设计空间；
   - $\epsilon / x_0 / v / f$ 四种参数化精确互转、CFG 条件引导、基于概率流 ODE 反演的图像编辑；
   - 潜空间扩散（VAE 感知压缩 + **DiT Transformer 骨干**）；
   - **少步/一步生成**：Consistency Models、Flow Maps、Rectified Flow Reflow、**分布匹配蒸馏（DMD）** 与 **对抗扩散蒸馏（ADD）**；
   - **离散扩散（Discrete Diffusion）**：词元掩码腐蚀过程、掩码变分下界与并行解掩码采样（非自回归文本/代码/生物序列生成新范式）。
6. **决策控制、深度强化学习与 LLM 后训练对齐/推理**（新版 D2L `RL` & `Deep RL` +《RLHF-book-Chinese》）：
   - 通用决策谱系：贝尔曼最优方程、TD 学习、**模仿学习（从演示中学习）**、**已知动力学最优控制（LQR 与模型预测控制 MPC）**、策略梯度与 5 种方差缩减基线、**Actor-Critic 与 GAE**、**TRPO/PPO 信任域**、最大熵 **SAC**、**世界模型与规划（Search as Policy Improvement）**、**离线强化学习悲观主义（Pessimism under Uncertainty）**；
   - LLM 后训练与推理专精：偏好建模（Bradley-Terry）、**ORM vs PRM vs 生成式裁判模型**、KL 散度无偏非负估计、Best-of-N 拒绝采样、**GRPO 与序列损失聚合陷阱**、**DPO 闭式推导与在/离线分布鸿沟**、**可验证奖励强化学习（RLVR）与推理时扩展（Test-Time Scaling）**、奖励黑客（Goodhart 过度优化、长度偏置、过度拒绝）与评测污染。

---

### B 级：基础设施物理常识（占 15% 精力 —— 只抓“物理边界与信封估算”，不抠框架底层代码）

专门通过新版 D2L 的 **`Computational Performance`** 与 **`Tools -> Hardware / Distributed Model Training / Model Serving`** 建立宏观工程直觉，掌握以下 **5 张物理底牌** 即可在架构设计时不做违背硬件常识的决策：

1. **Roofline 算术强度判据**：计算量（FLOPs）除以 HBM 显存读写字节数（Bytes）。矩阵乘（大 Batch 训练 / Prefill）受限于算力峰值（Compute-bound）；逐元素激活、LayerNorm 以及自回归逐词生成（Decode）受限于显存带宽（Memory-bandwidth-bound）。因此**减少参数量不一定加速推理，减少 HBM 搬运字节数（算子融合、FlashAttention SRAM 分块、KV Cache 压缩、权重量化）才能真正加速受访存限制的阶段**。
2. **数值精度动态范围**：`FP32`（1+8+23）$\to$ `BF16`（1+8+7，指数位与 FP32 相同故无需动态 Loss Scaling，现代训练默认精度）$\to$ `FP8`（E4M3 用于前向权重激活保精度，E5M2 用于反向梯度保动态范围），但优化器主权重与累加器仍需保留 `FP32` 防止舍入停滞（Update Stagnation）。
3. **训练显存五项账本（精确到字节的数量级心算）**：
   对参数量为 $\Psi$ 的模型（混合精度 `BF16` + `AdamW`）：
   - 参数（`BF16`）：$2\Psi$ 字节；梯度（`BF16`）：$2\Psi$ 字节；
   - 优化器状态（`FP32` 主权重 + 一阶矩 + 二阶矩）：$4\Psi + 4\Psi + 4\Psi = 12\Psi$ 字节（若用 `Muon` 省去二阶矩则为 $8\Psi$）；
   - **静态训练状态合计约 $16\Psi$ 字节**（如 7B 模型静态占约 112 GB），外加随 `Batch × SeqLen` 增长的**中间激活值**（可用 Activation Checkpointing 以约 33% 额外重算开销换取平方根级显存下降）。
4. **多卡与分布式切分通信边界**：
   - **DDP（数据并行）**：每卡存完整 $16\Psi$，仅用 Ring AllReduce 同步梯度；
   - **ZeRO-1/2/3（FSDP 状态分片）**：依次把优化器状态、梯度、参数均摊到 $K$ 张卡上（静态显存降至 $16\Psi / K$），代价是前向反向按需 All-Gather 权重；
   - **TP（张量并行）/ PP（流水线并行）/ EP（MoE 专家并行）**：TP 需每层内同步激活，必须走机内超高速互联（NVLink）；跨节点低带宽网络只能放 PP 或 DP/FSDP。
5. **推理服务引擎核心机制**（新版 D2L `Tools -> Model Serving`）：
   - 两个核心指标：**TTFT（首词延迟，Prefill 算力瓶颈）** 与 **TPOT（每输出词延迟，Decode 显存带宽瓶颈）**；
   - 三大引擎支柱：**Continuous Batching**（请求级动态插入释放，消除尾长等待）、**PagedAttention**（按固定大小物理页非连续分配 KV Cache，彻底消灭显存碎片）、**Speculative Decoding（投机解码）**（小模型低成本串行猜 $k$ 个词，大模型单次前向并行验证，数学采样分布**严格无损**却把访存次数砍掉数倍）。

---

### C 级：已过时或对你的目标零价值（占 0% 精力 —— 直接跳过）

1. **所有手写框架样板与 `d2l` 辅助类封装代码**（如 `Object-Oriented Design for Implementation`、Kaggle 房价/狗品种刷榜数据清洗脚本、Colab/SageMaker 云主机开机器教程）。
2. **新版 D2L PDF 中保留的三大历史归档区**：
   - `Language Models` 旧章（Word2Vec 负采样推导、GloVe、BERT NSP 预训练与下游微调、RNN/TextCNN 情感分析、Decomposable Attention 自然语言推断）；
   - `Image Models` 旧章（手工 Anchor Boxes、SSD、R-CNN 系列、转置卷积 FCN、传统神经样式迁移）；
   - `Attic` 阁楼归档章（传统矩阵分解/FM/DeepFM 推荐系统、异步随机超参搜索；注：`Gaussian Processes` 仅在你想研究贝叶斯优化或无限宽神经网络 NTK 理论核极限时才按需翻阅）。
3. **早期 CNN 与 GAN 历史博物志**：AlexNet/VGG/NiN/GoogLeNet 具体层配置（新版 D2L 已将其压缩为一节历史回顾并直接导向 `ConvNeXt`）；GAN 各种启发式梯度惩罚动物园（只看新版 D2L `Adversarial Objectives and Divergences` 与 `Adversarial Losses Beyond GANs` 两节原理即可）。

---

## 5. 六模块原理研读路线与“LLM 代码审计验收单”

以下六个模块按严格的前置数学依赖排序。**阅读方法**：看每节的“问题动机 $\to$ 核心公式推导 $\to$ 复杂度/对比图表”，**遇到代码块只将其当作“无歧义的张量维度伪代码”扫一眼核心算子行，不做手动敲代码练习**。每学完一个模块，用对应的 **【原理自检 & LLM 静默 Bug 审计题】** 检验自己是否真正学透。

---

### 模块一：数学、信息散度与连续动力学地基
- **精确阅读路由**：
  1. [Dive-into-Deep-Learning-pytorch.pdf](file:///c:/Users/quinn/workspace/learn_ai/Dive-into-Deep-Learning-pytorch.pdf) $\to$ **`Mathematics for Deep Learning`**：
     - `Linear Algebra`：重点读 *Spectra in Practice* 与 *Singular Value Decomposition and Low-Rank Approximation*；
     - `Calculus and Automatic Differentiation`：重点读 *Automatic Differentiation (Forward vs Reverse Mode)* 与 *Expectations and Their Gradients*；
     - `Optimization`：重点读 *Gradient Descent and Curvature*、*Constrained Optimization*、*Duality*、*Numerical Stability and Conditioning*；
     - `Probability and Statistical Learning`：重点读 *Joint Distributions and Transformations*、*The Exponential Family*、*Maximum Likelihood*、*Latent Variables, EM, and the ELBO*；
     - `Information Theory and Divergences`：**全章精读**（KL、压缩与困惑度、$f$-散度、最优传输测试函数、基于 Score 的散度、互信息估计）；
     - `Dynamics: Differential Equations and Generative Flows`：**全章精读**（Neural ODE 与伴随法、Itô SDE、**Fokker–Planck 方程与概率流**、Score Matching、Flow Matching 与最优传输）。
  2. 辅助交叉对照：[UnderstandingDeepLearning_02_09_26_C.pdf](file:///c:/Users/quinn/workspace/learn_ai/UnderstandingDeepLearning_02_09_26_C.pdf) `Ch 5`（极大似然造损失套路）与 [Deep Learning_ Foundations and Concepts (Bishop, 2023).pdf](file:///c:/Users/quinn/workspace/learn_ai/Deep%20Learning_%20Foundations%20and%20Concepts%20--%20Christopher%20M_%20Bishop%2C%20Hugh%20Bishop%20--%202023%20--%20Springer%20International%20Publishing%20AG%20--%20isbn13%209783031454677%20--%206d1f851e90bf7847ad9999efadc56d5b%20--%20Anna%E2%80%99s%20Archive.pdf) `Ch 11`（有向图 D-分离）、`Ch 14.1–14.3`（重要性采样、MCMC 与 Langevin 动力学）。
- **原理自检 & LLM 静默 Bug 审计验收**：
  - *原理闭环*：给定多峰真实分布 $q(x)$ 和单峰近似分布 $p_\theta(x)$，解释最小化正向 $D_{\text{KL}}(q \| p_\theta)$ 与逆向 $D_{\text{KL}}(p_\theta \| q)$ 为何分别产生“均值摊平覆盖（Mode-covering）”与“锁定单峰（Mode-seeking）”；以及为何当 $p, q$ 支撑集不重叠时 KL 散度梯度失效，而 Wasserstein 最优传输距离与高斯平滑后的 Score Matching 依然提供平滑梯度。
  - *审出 LLM 静默 Bug*：当你让 LLM 写一个含离散随机采样节点 $z \sim p_\theta(z|x)$ 的损失优化代码时，若 LLM 直接对采样后的 one-hot 张量调 `.detach()` 或用 `torch.argmax` 拼直通估计器（STE）却未校正高方差/有偏梯度，你能立即指出此处违背了期望梯度交换条件，应改用 Gumbel-Softmax 松弛或带控制变量基线的 Score-function (REINFORCE) 估计器。

---

### 模块二：高维优化动力学、谱优化（Muon）与缩放定律（μP / Scaling Laws）
- **精确阅读路由**：
  1. [UnderstandingDeepLearning_02_09_26_C.pdf](file:///c:/Users/quinn/workspace/learn_ai/UnderstandingDeepLearning_02_09_26_C.pdf) $\to$ `Ch 7`（梯度与初始化方差守恒）、`Ch 8.4`（Double Descent 双下降）、`Ch 20`（过参数化为何能泛化）。
  2. [Dive-into-Deep-Learning-pytorch.pdf](file:///c:/Users/quinn/workspace/learn_ai/Dive-into-Deep-Learning-pytorch.pdf) $\to$ **`Advanced -> Optimization Algorithms`** 全章：
     - *Landscapes and Gradient Descent*（重点看 **The Edge of Stability**）；
     - *Adam and AdamW* $\to$ ***Muon*（范数与最速下降、Newton–Schulz 正交化）**；
     - *Schedules*（Warmup 与 **WSD 检查点分支调度**） $\to$ *Batch Size*（**梯度噪声尺度**与学习率缩放法则） $\to$ ***Scaling Up*（标准参数化缺陷与最大更新参数化 $\mu$P）** $\to$ *Practice*（梯度尖峰恢复与 EMA）。
- **原理自检 & LLM 静默 Bug 审计验收**：
  - *原理闭环*：阐明为什么二维全连接/注意力投影权重适合用 `Muon` 做矩阵正交化更新，而一维 Embedding / LayerNorm 缩放向量和输出分类头**不能**直接套用 `Muon`（必须与 `AdamW` 混用）。
  - *审出 LLM 静默 Bug*：当你让 LLM 把训练 Batch Size 扩大 8 倍或把模型隐藏维度宽度扩大 4 倍时，若 LLM 保持原学习率不变、或把 `RMSNorm` 增益参数也放进 `weight_decay` 惩罚组、或对 Embedding 层错误套用 Newton–Schulz 正交化，你能直接基于梯度噪声尺度、`AdamW` 参数分组规范与 $\mu$P 宽度缩放律指出错误。

---

### 模块三：现代序列架构——Attention 电路、Transformer、MoE 与状态空间/DeltaNet
- **精确阅读路由**：
  1. [Dive-into-Deep-Learning-pytorch.pdf](file:///c:/Users/quinn/workspace/learn_ai/Dive-into-Deep-Learning-pytorch.pdf) $\to$ **`Basics -> Sequence Models`**：仅读 *From Text to Tokens*（分词原理）与 *Decoding and Generation*（采样解码策略）。
  2. [Dive-into-Deep-Learning-pytorch.pdf](file:///c:/Users/quinn/workspace/learn_ai/Dive-into-Deep-Learning-pytorch.pdf) $\to$ **`Advanced -> Attention` & `Transformers` & `State Space Models`** 三章全读：
     - `Attention`：重点深钻 *Positional Information (RoPE 与外推)*、*Exact Attention Without the Matrix (在线分块 Softmax)*、*Windowed and Linear Attention*、***Attention Circuits (残差流、归纳头与上下文学习机理)***；
     - `Transformers`：`Pre-RMSNorm` + `SwiGLU`、***The KV Cache and Cache Reduction***、三种编码-解码接线判据、***Scaling Laws ($N \approx 12Ld^2, C \approx 6ND$)***、***Mixture of Experts (路由坍缩与负载均衡损失)***；
     - `State Space Models`：从固定状态瓶颈出发 $\to$ ***Linear Recurrences and Parallel Scans*** $\to$ S4D $\to$ ***Selective SSM (Mamba)*** $\to$ ***Matrix-State Recurrences (GLA 对偶形式)*** $\to$ ***The Delta Rule (Gated DeltaNet 在线回归记忆)*** $\to$ ***Hybrid Architectures***（为何仅掺入少量全局 Attention 层即可弥补纯 SSM 的精确检索短板）。
- **原理自检 & LLM 静默 Bug 审计验收**：
  - *原理闭环*：从信息论容量解释为何任何固定维度状态（无论 Mamba 还是 DeltaNet）在严格无损拷贝任意长度随机序列（大海捞针精确检索）上存在理论下界，从而导出工业界 Hybrid 混合架构（如 3:1 或 7:1 的线性层与全注意力层穿插）的必然性。
  - *审出 LLM 静默 Bug*：LLM 生成带 `RoPE` + `GQA` + `KV Cache` 的自回归模型时，最常见的三个静默错误是：① 在拼接历史 KV Cache **之后**才对整个缓存重复施加 `RoPE` 旋转（导致历史 token 位置每次步进都被二次旋转错位）；② 在 GQA 扩展 KV 头时搞反 `repeat_interleave` 与 `repeat` 的头分组顺序；③ 在 MoE 辅助负载均衡损失中对离散 Top-K 门控概率漏乘可导路由权重导致梯度断流。掌握本模块原理后可一眼定位。

---

### 模块四：视觉现代化、自监督表征与几何深度学习（CNN / ViT / MAE / GNN）
- **精确阅读路由**：
  1. [UnderstandingDeepLearning_02_09_26_C.pdf](file:///c:/Users/quinn/workspace/learn_ai/UnderstandingDeepLearning_02_09_26_C.pdf) $\to$ `Ch 10.1`（不变性与等变性定义）、`Ch 11`（残差网络为何消除梯度破碎）、`Ch 13`（图神经网络归纳式 vs 直推式、边图）。
  2. [Dive-into-Deep-Learning-pytorch.pdf](file:///c:/Users/quinn/workspace/learn_ai/Dive-into-Deep-Learning-pytorch.pdf) $\to$ `Modern Convolutional Neural Networks` 中的 *Normalization Layers*、*Efficient Convnets*、*Modern Training Recipes*、***ConvNeXt: Modernizing a ResNet Step by Step***，以及 `Transformers` 中的 ***Vision Transformer (ViT)***。
  3. [Deep Learning_ Foundations and Concepts (Bishop, 2023).pdf](file:///c:/Users/quinn/workspace/learn_ai/Deep%20Learning_%20Foundations%20and%20Concepts%20--%20Christopher%20M_%20Bishop%2C%20Hugh%20Bishop%20--%202023%20--%20Springer%20International%20Publishing%20AG%20--%20isbn13%209783031454677%20--%206d1f851e90bf7847ad9999efadc56d5b%20--%20Anna%E2%80%99s%20Archive.pdf) $\to$ `Ch 13.3.4–13.3.6`（GNN 过平滑机理与几何深度学习统一观）、`Ch 19.1.5`（Masked Autoencoders 掩码自编码器）。
- **原理自检 & LLM 静默 Bug 审计验收**：
  - *原理闭环*：说明为什么在中小规模数据集上 ConvNeXt 优于无先验的 ViT，而在超大规模多模态预训练中 ViT（配合 2D RoPE 与原生动态分辨率 Patch）成为主流；阐明深层 GNN 为何会出现所有节点表示趋同的“过平滑（拉普拉斯低通滤波不动点）”而不能简单堆叠到上百层。

---

### 模块五：现代生成模型全谱系（VAE / 对抗散度 / 连续扩散与流匹配 / 一步蒸馏 / 离散扩散）
- **精确阅读路由**：
  1. [UnderstandingDeepLearning_02_09_26_C.pdf](file:///c:/Users/quinn/workspace/learn_ai/UnderstandingDeepLearning_02_09_26_C.pdf) $\to$ `Ch 14`（无监督生成全景分类学）、`Ch 17`（VAE 几何直觉）。
  2. [Dive-into-Deep-Learning-pytorch.pdf](file:///c:/Users/quinn/workspace/learn_ai/Dive-into-Deep-Learning-pytorch.pdf) $\to$ `Generative Adversarial Networks`：仅读 *Adversarial Objectives and Divergences* 与 ***Adversarial Losses Beyond GANs (扩散蒸馏中的判别器)*** 两节。
  3. **[generative diffusion modeling a practical handbook.pdf](file:///c:/Users/quinn/workspace/learn_ai/generative%20diffusion%20modeling%20a%20practical%20handbook.pdf)**（48 页全文精读）：重点打通 `Sec 2.2–2.7`（DDPM / Score SDE / Consistency / Rectified Flow / TrigFlow 与 **$\epsilon, x_0, v, f$ 参数化转换表**）及 `Sec 3.2–3.3`（**SDS/VSD/DMD/ADD 蒸馏**与奖励微调）。
  4. [Dive-into-Deep-Learning-pytorch.pdf](file:///c:/Users/quinn/workspace/learn_ai/Dive-into-Deep-Learning-pytorch.pdf) $\to$ **`Advanced -> Diffusion Models`**：重点补充 Ding & Jin 手册未展开的四块极高价值内容：*Samplers, Inversion and Editing*（ODE 反演编辑）、*Likelihood, Weighting and the Design Space*（EDM 设计空间）、*Latent Diffusion and Transformers*（**VAE 感知压缩 + DiT 架构选型**）、*Few-Step Generation*（**Flow Maps**）以及 ***Discrete Diffusion*（词元掩码扩散界与解掩码采样）**。
- **原理自检 & LLM 静默 Bug 审计验收**：
  - *原理闭环*：完整对比 **自回归 Token 生成**、**连续潜空间 Rectified Flow (DiT)** 与 **离散掩码扩散（Discrete Masked Diffusion）** 三者在任意顺序双向补全（Inpainting）、单步并行度、似然精确性与多峰分布坍缩问题上的优劣边界。
  - *审出 LLM 静默 Bug*：LLM 写扩散/Rectified Flow 代码时，极易把离散时间步 $t \in \{1,\dots,T\}$ 与连续时间 $t \in [0, 1]$ 的方向搞反（例如 DDPM $t=0$ 是干净数据，而部分 Flow Matching 论文令 $t=1$ 是干净数据、$t=0$ 是噪声），或在做一步生成（单步均值回归）时漏掉蒸馏/分布匹配机制直接用单步 MSE 拟合多峰目标（导致输出变成所有模态的条件期望模糊均值 $\mathbb{E}[x_0 \mid x_t]$）。

---

### 模块六：决策控制、深度强化学习与 LLM 后训练对齐/推理扩展
- **精确阅读路由**：
  1. [Dive-into-Deep-Learning-pytorch.pdf](file:///c:/Users/quinn/workspace/learn_ai/Dive-into-Deep-Learning-pytorch.pdf) $\to$ **`Advanced -> Reinforcement Learning` & `Deep Reinforcement Learning`** 全读：
     - 建立通用控制与决策视野：MDP、动态规划、TD 学习、探索、**模仿学习（Learning from Demonstrations）**、**最优控制 LQR 与 MPC**（具身智能与机器人控制基础）、策略梯度与基线；
     - 深度 RL 核心：**Actor-Critic & GAE**、**信任域与 PPO**、***KL-Regularized Policy Optimization***、DQN（高估偏差来源）、最大熵 **SAC**、***Learned Models and Planning（世界模型与搜索即策略改进）***、***Offline RL（固定数据集上的悲观主义原则）***、***RL for Sequence Generation***。
  2. **[RLHF-book-Chinese.pdf](file:///c:/Users/quinn/workspace/learn_ai/RLHF-book-Chinese.pdf)**（核心精读）：
     - 深入钻透：**偏好数据与 Bradley-Terry / K-wise 奖励建模** $\to$ **结果奖励（ORM）vs 过程奖励（PRM）vs 价值函数 vs 生成式裁判模型** $\to$ **KL 散度正则化蒙特卡洛估计** $\to$ **Best-of-N 拒绝采样** $\to$ **PPO vs GRPO（重点看损失聚合细节）** $\to$ **DPO 公式闭式推导与 On-policy/Off-policy 本质边界** $\to$ **可验证奖励推理训练（RLVR）与推理时算力扩展（Test-Time Scaling）** $\to$ **过度优化（Goodhart 定律、话痨长度偏置、过度拒绝）与基准评测污染**。
- **原理自检 & LLM 静默 Bug 审计验收**：
  - *原理闭环*：解释为什么在数学/代码推理（RLVR）上必须使用**在线采样 RL（如 GRPO/PPO）**而不能只靠离线 DPO 或拒绝采样微调；解释离线 RL 的“悲观主义（Pessimism，对未见过动作压低价值）”与在线探索的“乐观主义（Optimism in the Face of Uncertainty）”为何正好相反。
  - *审出 LLM 静默 Bug*：当你让 LLM 实现 GRPO 或 RLHF 训练损失时，能直接审出四大高频静默灾难：① 先对单条序列求 token 平均损失再对 batch 求平均（导致正确短回答梯度大、错误长废话每 token 惩罚被稀释，诱发模型疯狂水字数）；② 把 SFT 或多轮工具调用中的 **Prompt / 环境返回观测 token** 忘了从策略梯度损失掩码（Mask）中剔除；③ 用旧策略采样多步更新时漏掉 $\pi_\theta / \pi_{\text{old}}$ 重要性比率或误把参考模型 $\pi_{\text{ref}}$ 当成采样旧策略 $\pi_{\text{old}}$；④ 直接用单样本 $\log(\pi_\theta(y) / \pi_{\text{ref}}(y))$ 充当无约束惩罚项导致负值被恶意利用。

---

### 模块七（轻量收官）：基础设施、分布式并行与推理服务全景
- **精确阅读路由**（总计仅约 120 页高密度概览，无需写底层分布式代码）：
  1. [Dive-into-Deep-Learning-pytorch.pdf](file:///c:/Users/quinn/workspace/learn_ai/Dive-into-Deep-Learning-pytorch.pdf) $\to$ **`Advanced -> Computational Performance`**：重点读 *The Performance Model (算术强度与 Roofline)*、*Hardware (GPU 内存层级)*、*Computation Graphs and Compilation (算子融合与 CUDA Graph 限制)*、*Memory and Precision (五项显存账本、混合精度、激活重算)*、*Multi-GPU (Ring AllReduce)* 与 ***Sharding the Training State (ZeRO-1/2/3 分片通信代价)***。
  2. [Dive-into-Deep-Learning-pytorch.pdf](file:///c:/Users/quinn/workspace/learn_ai/Dive-into-Deep-Learning-pytorch.pdf) $\to$ **`Tools for Deep Learning`**：仅读 ***Hardware***（离散训练卡 vs 统一内存推理机）、***Distributed Model Training***（并行维度组合与长程训练容错 Fault Tolerance）、***Model Serving***（**TTFT/TPOT 延迟指标、推理引擎架构、PagedAttention/连续批处理/投机解码**）。
- **原理自检验收**：
  - 随便给出一个业务场景（例如：“70B Dense vs 70B 总参 8B 激活 MoE，在长输入短输出摘要场景 vs 短输入长思维链高并发推理场景”），能够不查资料直接从算术强度、显存容量账本、KV Cache 带宽与专家并行负载角度，给出正确的架构与部署选型判断。

---

## 6. 剩余唯一资料外拼图提示（多模态统一架构与多轮 Agent 环境）

随着最新版 3,251 页 [Dive-into-Deep-Learning-pytorch.pdf](file:///c:/Users/quinn/workspace/learn_ai/Dive-into-Deep-Learning-pytorch.pdf) 入库，原本缺失的 **推理服务引擎（Model Serving）**、**离散扩散（Discrete Diffusion）**、**DeltaNet/混合序列架构** 与 **经典最优控制/世界模型规划** 均已被本地书库完整覆盖。

走完上述七个模块后，全领域仅剩 **两小块最新跨领域系统连接点** 可直接阅读代表性综述/技术报告补齐：
1. **原生多模态统一建模范式（Multimodal Alignment & Unified AR+Diffusion）**：跨模态对比学习（CLIP vs SigLIP Sigmoid 损失）、视觉语言动态分辨率编码（ViT + 2D RoPE + 投影桥接），以及在同一 Transformer 内对离散文本走因果自回归、对连续图像/视频潜变量走双向 Flow Matching 的原生融合架构（如 Transfusion 类设计）。
2. **长程多轮智能体强化学习（Multi-Turn Agentic RL under POMDP）**：将模块六的单轮回复轨迹扩展到“思考 $\to$ 调工具/沙箱执行 $\to$ 环境反馈 $\to$ 纠错重试”的长程多轮循环，重点理解环境观测 Token 梯度屏蔽、长上下文摘要压缩与稀疏结果奖励下的过程信用分配。
