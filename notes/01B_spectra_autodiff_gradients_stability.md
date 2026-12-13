# 单元 1B 精讲：算子奇异值谱、自动微分显存机制、随机期望梯度与在线安全数值

> 对应原书范围：`Dive-into-Deep-Learning-pytorch.pdf` (2026 版) p.2020–2063 (矩阵谱与 SVD) + p.2142–2189 (自动微分与期望梯度) + p.2300–2374 (约束对偶与浮点数值稳定性)

---

## 1. 矩阵奇异值谱（SVD）、算子诱导范数与激活感知低秩近似

### 设计意图
传统逐元素视角（如普通 L2 正则与 `AdamW`）将线性层权重矩阵 $W \in \mathbb{R}^{m \times n}$ 视为 $m \times n$ 个互不关联的独立标量（度量其平方和 **Frobenius 范数** $\|W\|_F = \sqrt{\sum_{i,j} W_{ij}^2}$）。该视角在大模型架构设计中存在两处严重盲区：
1. **无法约束层间最坏信号放大倍率**：即使参数总平方和 $\|W\|_F$ 受控，矩阵仍可能在单一特定方向上剧烈放大特征、而在其余正交方向上近乎归零，引发深层前向激活爆炸与反向病态峡谷震荡；
2. **静态权重压缩失真**：在对预训练权重做低秩分解或量化压缩时，最小化权重自身误差 $\|W - \hat{W}\|_F$ 并不等价于最小化层的真实输出误差 $\|(W - \hat{W})X\|_F$。

奇异值分解（SVD）的核心意图，是将任意矩形权重矩阵还原为**正交输入基旋转 $\to$ 各主轴独立缩放 $\to$ 正交输出基旋转**的线性算子结构，从而精确控制方向放大率与低秩信息截断。

### 核心机制与推导
- **符号定义**：
  - $W \in \mathbb{R}^{m \times n}$：输入维度为 $n$、输出维度为 $m$ 的权重矩阵（令 $r = \min(m, n)$）；
  - $V = [v_1, \dots, v_n] \in \mathbb{R}^{n \times n}$：输入空间的标准正交基矩阵（$V^\top V = I$）；
  - $U = [u_1, \dots, u_m] \in \mathbb{R}^{m \times m}$：输出空间的标准正交基矩阵（$U^\top U = I$）；
  - $\Sigma = \operatorname{diag}(\sigma_1, \dots, \sigma_r)$：按降序排列的非负实数对角阵 $\sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_r \ge 0$，即 **奇异值（Singular Values）**。

任意矩阵均可精确分解为秩-1 算子的加权和：

$$
W = U \Sigma V^\top = \sum_{i=1}^r \sigma_i u_i v_i^\top
$$

对任意输入向量 $x \in \mathbb{R}^n$，$Wx = \sum_{i=1}^r \sigma_i (v_i^\top x) u_i$ 的几何动作仅分三步：① 提取输入在正交基 $v_i$ 上的投影分量 $v_i^\top x$；② 按奇异值 $\sigma_i$ 独立伸缩该分量；③ 映射至输出正交方向 $u_i$。由此直接导出三个核心物理量：
1. **谱范数（算子诱导范数）** $\|W\|_2 = \max_{\|x\|_2 = 1} \|Wx\|_2 = \sigma_1$：等于最大奇异值，精确给出该层对任意输入向量的**最大放大倍率上限**（即该线性映射的最小 Lipschitz 常数）。
2. **条件数（Condition Number）** $\kappa(W) = \frac{\sigma_{\max}}{\sigma_{\min}}$：度量最大拉伸轴与最弱拉伸轴的不均衡比。当 $\kappa \gg 1$ 时，一阶优化步长受 $\sigma_{\max}$ 上限封锁以防发散，导致沿弱奇异方向的收敛速度按 $1/\kappa$ 比例停滞。
3. **最优低秩近似（Eckart–Young–Mirsky 定理）**：在所有秩不超过 $k$（参数存储量从 $mn$ 压缩为 $k(m+n)$）的矩阵中，截断前 $k$ 项 $W_k = \sum_{i=1}^k \sigma_i u_i v_i^\top$ 在谱范数与 Frobenius 范数下均达到理论最小误差（$\|W - W_k\|_2 = \sigma_{k+1}$）。

![算子奇异值谱几何与含异常值激活下的低秩压缩失真对比](assets/01B_svd_and_activation_lowrank.png)

### 用法场景、选型判据与代码审计要点
- **参数高效微调（LoRA）与 KV Cache 低秩潜空间（MLA）**：微调期间权重有效增量 $\Delta W$ 的奇异值谱高度集中于少数头部主方向，故可用低秩乘积 $B A$（$k \ll \min(m,n)$）无损替代全矩阵更新；推理阶段 DeepSeek MLA 将高维 KV 投影至低秩潜向量缓存，直接按秩比削减 HBM 显存占用与带宽搬运。
- **矩阵正交化谱优化器（`Muon`，模块 2 展开）**：为彻底消除高条件数 $\kappa \gg 1$ 导致的弱奇异方向停滞，`Muon` 将二维权重动量矩阵的所有非零奇异值统一重置为 $1$（$U \Sigma V^\top \mapsto U V^\top$），实现谱范数约束下的最速下降。
- **LLM 代码静默 Bug —— 压缩预训练权重时直接调用 `svd(W)`（见上图右栏 ②）**：
  大语言模型的隐藏层输入激活 $X$ 普遍存在**通道级异常值（Activation Outliers，少数特征维度的激活幅值达到常规通道的 $20\sim 100$ 倍）**。若直接对静态权重 $W$ 做截断 SVD（优化 $\min \|W - \hat{W}\|_F$），与大激活通道相乘的较小奇异值权重会被误判为“不重要”而截断，乘上几十倍的异常激活后将引发严重的层输出失真。**正确工程契约**：必须先用校准集统计输入激活协方差平方根 $S = (X X^\top)^{1/2}$，对**激活白化加权矩阵 $W S$** 执行截断 SVD 得 $U_k \Sigma_k V_k^\top$，再恢复为 $\hat{W} = U_k \Sigma_k V_k^\top S^{-1}$，才能真正最小化输出误差 $\|(W - \hat{W})X\|_F$。

---

## 2. 计算图自动微分：前向模式（JVP）vs 反向模式（VJP）的显存宿命

### 设计意图
推理阶段运行一个 7B 参数模型仅需约 14 GB 权重显存，前向算完一层即可丢弃上一层激活；但在训练阶段开启长序列或大 Batch 时，**中间激活值（Activations）却会消耗上百 GB 显存成为首要 OOM 瓶颈**。本节从链式法则的矩阵结合顺序阐明反向传播为何必须驻留激活显存，以及激活重算的精确算力-显存交换律。

### 核心机制与推导
考虑 $L$ 层复合网络：$h_0 = x$，$h_l = f_l(h_{l-1})$（$l = 1,\dots,L$），末端输出**标量损失** $\mathcal{L} = h_L \in \mathbb{R}^1$，模型总参数规模记为 $N$。设第 $l$ 层局部雅可比矩阵为 $J_l(h_{l-1}) = \frac{\partial f_l(h_{l-1})}{\partial h_{l-1}}$，总导数为矩阵连乘：

$$
\frac{\partial \mathcal{L}}{\partial h_0} = \underbrace{J_L(h_{L-1})}_{1 \times d_{L-1}} \cdot J_{L-1}(h_{L-2}) \cdots J_1(h_0)
$$

该连乘存在两种截然不同的括号结合方向：
1. **前向模式（Forward-Mode / JVP，自右向左结合）**：
   选定单一输入扰动方向向量 $v$，随前向计算同步递推切向量 $\dot{h}_l = J_l(h_{l-1})\dot{h}_{l-1}$。算完第 $l$ 层后，$h_{l-1}$ 与 $\dot{h}_{l-1}$ 均可立即释放，**激活驻留显存恒为 `O(1)`**。但单次运行仅能求得标量损失沿 $1$ 个参数方向的方向导数；要求齐全部 $N \sim 10^{10}$ 个参数的梯度需重复执行 $N$ 次前向传播，算力上彻底不可行。
2. **反向模式（Reverse-Mode / VJP / 反向传播，自左向右结合）**：
   从末端标量种子 $u^\top = [1]$ 出发向左递推余切行向量 $\bar{h}_{l-1}^\top = \bar{h}_l^\top J_l(h_{l-1})$。因最左端维度为 $1$，全程保持“向量乘矩阵”而无需物化完整雅可比方阵，**仅需 1 次前向 + 1 次反向（总算力约等于 3 次前向）即可求出全部 $N$ 个参数的梯度**。
   - **显存代价的微积分根源**：反向传播按 $l = L \to 1$ 逆序执行，而在计算第 $l$ 层的局部雅可比乘积（如线性层权重梯度 $\nabla_{W_l}\mathcal{L} = h_{l-1} \bar{h}_l^\top$ 或非线性激活函数导数 $\sigma'(h_{l-1})$）时，**局部导数表达式显式依赖前向阶段的输入值 $h_{l-1}$**。这迫使前向阶段将全部中间层激活 $h_1, \dots, h_{L-1}$ 完整保存在 HBM 显存中直至对应反向层执行完毕，导致激活显存按 `O(B · T · L · D)` 随深度与序列长度线性膨胀。

### 用法场景与选型判据
- **常规深度学习参数优化（参数维数 $N \gg$ 损失维数 $1$）** $\to$ 固定采用 **反向模式 VJP**；
- **长上下文/大批量训练显存受限** $\to$ 开启 **分段激活重算（Activation Checkpointing，见下图左栏 ①）**：将 $L$ 层切分为 $\sqrt{L}$ 段，前向仅保存段边界检查点激活，反向退至某段时从该段起点重跑一次局部前向以临时恢复段内激活——**以增加约 $33\%$ 计算量为代价，将峰值激活显存从 $O(L)$ 压缩至 $O(\sqrt{L})$**；
- **二阶曲率算子计算（海森-向量积 $H v$）** $\to$ 采用 **反向套前向（Forward-over-Reverse）** 组合，在无需构造 $N \times N$ 海森矩阵的前提下以约 2 倍反向开销精确求得 $H v$。

![自动微分显存机制与两类随机期望梯度估计器实测方差对比](assets/01B_autodiff_and_expectation_grads.png)

---

## 3. 随机采样期望的两类梯度估计器：路径重参数化 vs 对数导数（REINFORCE）

### 设计意图
当计算图中间包含**从参数化分布采样的随机节点** $z \sim p_\theta(z \mid x)$（如 VAE 采样潜向量、强化学习策略采样词元序列），优化目标为最小化（或最大化）期望函数 $\mathbb{E}_{z \sim p_\theta(z \mid x)}[f(z)]$ 时，参数 $\theta$ 位于概率分布内部，普通反向传播在离散/随机采样算子处无法直接定义导数 $\frac{\partial z}{\partial \theta}$。现代 AI 仅靠两条严格正交的估计路径解决此问题，两者在**连续可微前提**与**梯度方差量级**上存在硬性分界。

### 核心机制与无跳步推导
- **符号定义**：$x$ 为输入条件上下文，$z \sim p_\theta(z \mid x)$ 为采样输出，$f(z)$ 为标量目标评估函数（损失或负奖励）。

1. **路径重参数化梯度（Pathwise / Reparameterization Trick）**：
   - **前提条件**：**$z$ 为连续随机变量，且评估函数 $f(z)$ 对 $z$ 可微**。
   - **剥离随机性**：引入与参数 $\theta$ 无关的固定基准噪声 $\epsilon \sim p_0(\epsilon)$（如 $\mathcal{N}(0, I)$），将采样改写为确定性可微变换 $z = g_\theta(\epsilon, x)$（如高斯分布 $z = \mu_\theta(x) + \sigma_\theta(x) \odot \epsilon$）。此时期望积分测度由 $p_\theta(z \mid x)\,dz$ 转化为与 $\theta$ 无关的 $p_0(\epsilon)\,d\epsilon$，梯度算子可直接移入积分号并应用链式法则：
     $$
     \nabla_\theta \mathbb{E}_{z \sim p_\theta}[f(z)] = \mathbb{E}_{\epsilon \sim p_0}\Big[ \nabla_z f\big(g_\theta(\epsilon, x)\big)^\top \nabla_\theta g_\theta(\epsilon, x) \Big]
     $$
   - **方差优势**：直接利用了目标函数的方向导数信息 $\nabla_z f$（明确知晓将样本 $z$ 移向何方能改进目标），单样本梯度方差极低（见上图右栏 ② 绿线）。

2. **对数导数梯度（Score-Function / REINFORCE）**：
   - **适用条件**：当 **$z$ 为离散变量**（如 LLM 词表采样）或 **$f(z)$ 为不可微黑盒**（如代码编译器执行结果、外部验证器打分）时，$\nabla_z f(z)$ 不存在，无法使用重参数化。
   - **推导过程**：直接对积分（或离散求和）内的概率项求导，代入恒等式 $\nabla_\theta p_\theta = p_\theta \nabla_\theta \log p_\theta$：
     $$
     \nabla_\theta \int p_\theta(z \mid x) f(z)\,dz = \int p_\theta(z \mid x) f(z) \nabla_\theta \log p_\theta(z \mid x)\,dz = \mathbb{E}_{z \sim p_\theta}\big[ f(z) \nabla_\theta \log p_\theta(z \mid x) \big]
     $$
     由于概率归一化恒有 $\int p_\theta(z \mid x)\,dz = 1$，对任意**仅依赖上下文 $x$ 而不依赖当前采样值 $z$ 的基线函数（Baseline）$b(x)$**，均有零期望恒等式：
     $$
     \mathbb{E}_{z \sim p_\theta}\big[ b(x)\nabla_\theta \log p_\theta(z \mid x) \big] = b(x)\nabla_\theta \int p_\theta(z \mid x)\,dz = b(x)\nabla_\theta 1 = 0
     $$
     从原式中减去该零期望项不改变梯度无偏性，得到通用策略梯度公式：
     $$
     \nabla_\theta \mathbb{E}_{z \sim p_\theta}[f(z)] = \mathbb{E}_{z \sim p_\theta}\Big[ \big(f(z) - b(x)\big) \nabla_\theta \log p_\theta(z \mid x) \Big]
     $$
   - **方差代价**：因缺乏 $\nabla_z f$ 斜率指引，只能通过标量相对优劣 $(f(z) - b(x))$ 盲试调整概率，梯度方差随维度 $d$ 和序列长度剧烈增长（上图右栏 ② 紫线与橙线）。

### 用法场景、选型判据与 LLM 静默 Bug
- **连续潜变量或连续控制且评价器可微**（VAE、连续动作强化学习 SAC 策略更新、扩散重参数化损失）$\to$ **必选路径重参数化**；
- **离散词元序列生成或不可微奖励反馈**（LLM 后训练 PPO / GRPO、数学与代码可验证奖励强化学习 RLVR）$\to$ **必选带基线的对数导数梯度**；
- **LLM 代码审计三大高频静默 Bug**：
  1. **漏减基线 $b(x)$（上图右栏 ② 橙线）**：若标量奖励恒为正（如得分在 `[9.5, 10.5]` 波动）且未减均值基线，公式会对**包括最差样本在内的所有采样轨迹均施加正梯度提升概率**，方差激增数十至上百倍导致训练停滞；
  2. **基线泄露当前样本 $z$ 破坏无偏性**：基线 $b$ 严禁无修正地依赖单条样本自身的动作 $z$（否则 $\mathbb{E}[b(z)\nabla \log p_\theta(z)] \ne 0$ 产生有偏梯度；组采样算均值基线时，严格无偏形式为其余 $G-1$ 条样本的留一均值，直接减全组均值会引入 $\frac{G-1}{G}$ 的有效步长缩放因子）；
  3. **在大词表离散采样上滥用直通估计器（STE）**：对数万维离散词表 `argmax` 强套 `z_hard - z_soft.detach() + z_soft` 伪造重参数化时，伪梯度与真实期望梯度方向偏差极大，严禁替代正规策略梯度或 Gumbel-Softmax。

---

## 4. 拉格朗日对偶影子价格与在线安全数值（Online Safe Softmax）

### 设计意图
1. 阐明工程中为何常将“硬阈值约束问题”（如限制策略偏离参考模型的 KL 上限）转化为“带权重系数 $\beta$ 的无约束惩罚项”，以及超参 $\beta$ 的精确经济学/几何含义；
2. 解决低精度浮点数（`FP16` / `BF16`）下指数运算的上溢/下溢崩溃问题，并给出 **FlashAttention** 无需在 HBM 中存储 $N \times N$ 注意力矩阵即可完成精确全局归一化的单遍分块递推公式。

### 核心机制与推导
1. **拉格朗日乘子的影子价格（Shadow Price）对偶原理**：
   带约束优化问题 $\min_\theta \mathcal{L}_{\text{task}}(\theta) \;\text{s.t.}\; g(\theta) \le c$ 通过引入对偶乘子 $\lambda \ge 0$ 转化为 $\mathcal{L}_{\text{task}}(\theta) + \lambda(g(\theta) - c)$。在强对偶条件下，固定惩罚系数 $\lambda > 0$ 等价于隐式锁定某个约束预算半径 $c(\lambda)$（互补松弛条件保证只要 $\lambda^* > 0$，收敛解必紧贴边界 $g(\theta^*) = c$），且 $\lambda^* = -\frac{\partial \mathcal{L}_{\text{task}}^*}{\partial c}$ 度量了放宽单位约束上限所能换取的主损失边际收益。
2. **浮点指数溢出边界与单遍在线 Softmax（Online Softmax）**：
   - **溢出死区（下图左栏 ①）**：`FP16`（5 位指数）最大正数约 $65504$，故当打分 $z_i > \ln(65504) \approx 11.09$ 时 $e^{z_i}$ 直接溢出为 `Inf`；`BF16`/`FP32`（8 位指数）在 $z_i > 88.72$ 时同样溢出为 `Inf`。
   - **最大值平移安全变换**：令全局最大值 $m = \max_j z_j$，利用平移恒等式 $\frac{e^{z_i - m}}{\sum_{j=1}^K e^{z_j - m}}$ 与 $\operatorname{LogSumExp}(z) = m + \ln \sum_{j=1}^K e^{z_j - m}$，所有指数幂次满足 $z_j - m \le 0 \implies e^{z_j - m} \in (0, 1]$（零上溢风险），且最大项恒贡献 $e^0 = 1$ 使分母 $\ge 1$（零除零下溢风险）。
   - **Online Softmax 流式分块重缩放（下图右栏 ②）**：传统平移法需先扫全序列求全局 $m$，再扫第二遍求和（两次访存）。Online Softmax 维护当前已扫描前缀的运行最大值 $m_{\text{old}}$ 与局部分母 $d_{\text{old}} = \sum_{j \in \text{old}} e^{z_j - m_{\text{old}}}$；当从 SRAM 读入新数据块（块内最大值 $m_{\text{blk}}$、块内分母 $d_{\text{blk}}$）时，利用指数乘法结合律直接原地修正历史分母，无需重读旧块：
     $$
     m_{\text{new}} = \max(m_{\text{old}},\, m_{\text{blk}}), \qquad d_{\text{new}} = d_{\text{old}}\, e^{m_{\text{old}} - m_{\text{new}}} + d_{\text{blk}}\, e^{m_{\text{blk}} - m_{\text{new}}}
     $$

![浮点数指数溢出边界与 Online Softmax 单遍流式重缩放机制](assets/01B_floating_point_and_online_softmax.png)

### 用法场景与代码审计要点
- **自适应对偶超参控制**：当固定惩罚系数 $\beta$（如 RLHF 的 KL 惩罚或 SAC 的熵系数）跨任务敏感难调时，直接设定物理意义明确的目标阈值 $c_{\text{target}}$，按对偶梯度步动态调整 $\beta$（实测超标则增大 $\beta$，低于目标则减小 $\beta$）。
- **FlashAttention 内核原理**：正是依靠上述 $(m_{\text{new}}, d_{\text{new}})$ 流式递推，GPU 才能将长度 $128\text{k}$ 的 $K, V$ 切成小块依次加载进片上 SRAM，边算分块内积边用 $e^{m_{\text{old}} - m_{\text{new}}}$ 动态重缩放累加输出，全程**不在 HBM 显存中读写 $N \times N$ 注意力分数矩阵**，且结果与标准全矩阵 Attention **逐位数学等价（绝非近似注意力）**。
- **LLM 代码静默 Bug —— 严禁分步手写 `torch.log(torch.softmax(z) + 1e-8)`**：
  当某词元的真实对数概率为 $-40$ 时，`softmax` 先在浮点域下溢为精确的 `0.0`，加 `1e-8` 后取对数被硬截断为 `-18.42` 且**反向梯度彻底归零**（在 PPO / DPO / GRPO 计算低概率词元对数似然比时会引发严重数值截断与梯度丢失）。凡计算对数概率或交叉熵，必须一步调用对数域算子 `F.log_softmax(z)` 或 `F.cross_entropy(z, y)`。
