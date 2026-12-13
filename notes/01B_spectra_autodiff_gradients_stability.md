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

## 2. 计算图自动微分深度拆解：前向 JVP、反向 VJP、分段重算与二阶曲率算子 $Hv$

### 2.0 自动微分（AD）本质回顾：为何既非数值差分、也非符号求导？

- **设计意图（避开传统计算机求导的两条死路，见下图左栏 ①）**：
  1. **数值微分（有限差分 $\frac{f(x+h)-f(x)}{h}$）的双重死锁**：步长 $h$ 过大引入泰勒高阶项 $O(h)$ 截断误差；$h$ 过小则因有限位浮点数中 $f(x+h)$ 与 $f(x)$ 高位有效数字完全一致，相减触发**灾难性有效数字抵消（Catastrophic Cancellation）**（在 `FP32` 下最高仅能达到 $\sim 10^{-4}$ 粗糙精度，在 `BF16` 下甚至直接退化为 `0`），且求 $N$ 个参数偏导需执行 $N+1$ 次前向传播。
  2. **符号微分（如 Mathematica 代数展开）的双重死锁**：对深层复合函数展开乘法/链式求导而不复用中间数值变量，会导致导数代数表达式长度随深度呈 `O(2^L)` **指数级膨胀（Expression Swell）**，且无法穿透 `if / while` 等动态程序控制流。
- **自动微分（AD）的核心机制（原子运算磁带 Wengert Tape + 链式局部数值传递，见下图右栏 ②）**：
  无论程序多复杂（含循环与条件分支），在某次具体输入执行瞬间，实际发生的仅是一条由有限个**初等原子算子**（加、乘、`exp`、`sin`、`log`、矩阵乘）组成的有向无环图轨迹（只记录本次实际走过的 `if` 分支；对 `ReLU(0)` 等折点直接硬编码约定次梯度如 `0`）：
  - **前向模式底层（对偶数 Dual Numbers）**：将每个变量扩充为 $(v, \dot{v})$（代数上令 $v + \dot{v}\varepsilon, \varepsilon^2=0$），利用运算符重载在每次原子运算时同步算出数值与切导数，无需建图存磁带，显存 `O(1)`。
  - **反向模式底层（PyTorch 动态 `grad_fn` 磁带倒放与 `+=` 分叉累加）**：前向执行时将每个原子操作及输入引用按拓扑序记入磁带；调用 `.backward()` 时从终点 $\bar{y}=1$ 按**拓扑逆序**倒放磁带。当同一变量被多条下游路径复用时（如图 ② 中 $x_1$ 同时馈入 $\ln(x_1)$ 与 $x_1 x_2$，或残差连接 $x + f(x)$），反向引擎通过 **`grad += local_grad`** 自动将各分支回传梯度相加（对应多元微积分全导数法则）——这也正是 PyTorch 每步更新前必须显式调用 `optimizer.zero_grad()` 清空历史梯度的底层原因。
- **工程演进与三个高频 Autograd 静默 Bug**：
  - **动态磁带 vs 静态编译融合（`torch.compile` / JAX）**：Eager 动态磁带每步细碎读写 HBM；编译模式预先追踪出完整前向+反向静态图，将连续逐元素算子融合进单个 GPU Kernel，大幅削减 HBM 带宽开销。
  - **静默 Bug 1（中途转 Python 标量 `.item()` / NumPy 数组）**：导致新建张量丢失 `grad_fn` 指针，反向传播不报错但上游参数梯度静默变为 `None`/`0`；
  - **静默 Bug 2（原地修改 `in-place` 覆盖磁带引用内存）**：磁带仅保存前向张量内存地址引用而非深拷贝，后续执行 `x += 1` 会篡改反向求导所需的历史前向值（触发 `version_counter` 报错，若被 LLM 盲目加 `.detach()` 绕过则会静默截断梯度）；
  - **静默 Bug 3（非梯度累积场景漏调 `zero_grad()`）**：因底层固定执行 `+=` 汇合多分支梯度，未清零会导致跨 Step 历史梯度错误叠加。

![自动微分的数值精度优势与具体计算图磁带倒放累加执行实例](assets/01B_autodiff_principles_review.png)

### 2.1 设计意图：为什么需要多套微分与重算机制？
深度学习求导同时受制于三个物理瓶颈：① 参数量极大（$N \sim 10^{10}$）而损失仅为单个标量（$m = 1$），要求单次遍历求齐全部参数梯度；② 长序列训练时中间激活张量撑爆 HBM 显存；③ 二阶曲率矩阵（海森矩阵 $H \in \mathbb{R}^{N \times N}$）元素数达 $10^{20}$ 量级，无法在内存中实例化。以下用一个**具体的两层真实网络算子**将这四个机制全部拆解到底层矩阵算式。

### 2.2 用具体两层网络拆解 JVP（前向求导）与 VJP（反向求导）的执行差异

设输入向量为 $h_0 = x \in \mathbb{R}^d$，依次经过第一层权重矩阵 $W_1 \in \mathbb{R}^{d \times d}$、逐元素激活函数 $\phi(\cdot)$ 与第二层读出权重向量 $w_2 \in \mathbb{R}^d$ 得到标量损失 $\mathcal{L} \in \mathbb{R}^1$：

$$
h_1 = W_1 h_0, \qquad h_2 = \phi(h_1), \qquad \mathcal{L} = w_2^\top h_2
$$

1. **前向模式自动微分（Forward-Mode AD / JVP）：伴随扰动向右推，零激活驻留但只能逐方向提问**
   - **求解问题**：若将矩阵 $W_1$ 沿某个给定的单一扰动方向 $\Delta W_1$ 微调无穷小量（其余参数不动），最终损失 $\mathcal{L}$ 变化多少？
   - **双轨同步向右递推**：每算出一层激活 $h_l$，当场利用微分法则算出该层的无穷小变化向量（切向量 $\dot{h}_l$）：
     - 第 1 层：算 $h_1 = W_1 h_0$，当场算 $\dot{h}_1 = (\Delta W_1) h_0$ $\implies$ **用完 $h_0$，立即从显存释放**；
     - 第 2 层：算 $h_2 = \phi(h_1)$，当场算 $\dot{h}_2 = \phi'(h_1) \odot \dot{h}_1$ $\implies$ **用完 $h_1, \dot{h}_1$，立即从显存释放**；
     - 输出层：算 $\mathcal{L} = w_2^\top h_2$，当场得方向导数 $\dot{\mathcal{L}} = w_2^\top \dot{h}_2$ $\implies$ **释放 $h_2, \dot{h}_2$**。
   - **资源账本**：显存中始终只留当前正在计算的 1 层张量（**激活显存恒为 `O(1)`**）；但跑完一趟仅得到损失沿 $\Delta W_1$ **这 1 个特定方向**的变化率（即雅可比-向量积 $Jv$）。要求出 70 亿个参数各自的偏导，必须依次代入 70 亿个坐标基向量重复运行 **70 亿次前向**，算力不可行。

2. **反向模式自动微分（Reverse-Mode AD / VJP / 反向传播）：敏感度向左退，一次求全梯度但必须锁存前向激活**
   - **求解问题**：固定末端标量损失 $\mathcal{L}$，每层激活与每个参数每变动 1 单位会引起 $\mathcal{L}$ 变动多少（记余切敏感度向量 $\bar{h}_l \equiv \frac{\partial \mathcal{L}}{\partial h_l}$）？
   - **先向右生产激活、再向左消费激活（对照下图左栏 ①）**：
     - **前向趟**：依次算出 $h_0 \to h_1 \to h_2 \to \mathcal{L}$，**此时 $h_0, h_1, h_2$ 必须全部锁存在 HBM 显存中不能释放**；
     - **反向趟**（从末端恒等式 $\bar{\mathcal{L}} = \frac{\partial \mathcal{L}}{\partial \mathcal{L}} = 1$ 出发向左回传）：
       - 退至输出层：参数梯度 $\nabla_{w_2}\mathcal{L} = \bar{\mathcal{L}} \cdot h_2$（**必须跨时间读取前向锁存的 $h_2$**），同时算出传给上一层的敏感度 $\bar{h}_2 = \bar{\mathcal{L}} \cdot w_2$ $\implies$ 至此释放 $h_2$；
       - 退至激活层：$\bar{h}_1 = \bar{h}_2 \odot \phi'(h_1)$（**计算局部导数 $\phi'(h_1)$ 必须读取前向锁存的 $h_1$**）$\implies$ 释放 $h_1$；
       - 退至第一层：矩阵全梯度 $\nabla_{W_1}\mathcal{L} = \bar{h}_1 h_0^\top$（**外积必须读取前向锁存的 $h_0$**）$\implies$ 释放 $h_0$。
   - **资源账本**：仅跑 **1 次前向 + 1 次反向**，全网百亿参数的梯度矩阵一次性全部算出；代价是“前向自左向右生产、反向自右向左消费”的时间逆序，迫使全链路中间激活同时驻留 HBM，峰值激活显存随层数 $L$ 严格线性累加。

![VJP 锁存显存的具体算式根源与 9 层网络分段激活重算显存回收时间线](assets/01B_jvp_vjp_checkpoint_timeline.png)

### 2.3 分段激活重算（Activation Checkpointing）的逐拍执行时间线与 $\sqrt{L}$ 最优切分

- **核心机制（以 9 层网络均分为 $\sqrt{9}=3$ 段为例，对照上图右栏 ② 蓝色锯齿线）**：
  1. **全局前向趟**：仅在段边界存档检查点 **`{h_0, h_3, h_6}`**，段内中间激活 $h_1, h_2$ 与 $h_4, h_5$ 算完当场丢弃；最后一段 $h_7, h_8$ 因紧接着就要反向，直接留在显存。前向结束时峰值显存仅为 `3 个检查点 + 2 层段内激活 = 5 份`（标准 VJP 为 `9 份`）。
  2. **分段回退与局部重算（图中绿色窗口）**：先直接反向消费掉最后一段释放显存；当反向退到第 2 段边界 $h_6$ 需要 $h_4, h_5$ 时，**从存档的检查点 $h_3$ 出发向右重跑一次 2 层的局部前向**临时恢复 $h_4, h_5$，紧接着向左反向求完梯度并连同 $h_3$ 一并销毁；第 1 段同理从 $h_0$ 局部重算后销毁。
- **$\sqrt{L}$ 显存下界与 `33%` 算力代价推导**：
  设总层数 $L$、每段长度 $s$，需常驻 $L/s$ 个检查点加当前段 $s$ 层激活，峰值显存为 $\frac{L}{s} + s \ge 2\sqrt{L}$（当 $s = \sqrt{L}$ 时取等号；如 64 层网络显存从 64 份骤降至 16 份）。算力上每层至多额外重跑 1 次前向；因单层反向计算量约为前向的 2 倍（算权重梯度 + 算输入梯度），单步总计算量从 `1前 + 2前(反向) = 3×` 增至 `2前 + 2前(反向) = 4×`，**仅多支出 $33.3\%$ 算力**。
- **代码审计静默 Bug**：若段内含 `Dropout` 等随机层，局部重跑前向时必须恢复首次前向的随机数状态（`preserve_rng_state=True`），否则两次前向掩码不一致将导致反向雅可比错位。

### 2.4 二阶曲率算子 —— 海森-向量积（Hessian-Vector Product, $Hv$）的内积折叠原理

- **设计意图（绕开 $O(N^2)$ 海森方阵内存死锁）**：
  一阶梯度 $g(\theta) = \nabla_\theta \mathcal{L}(\theta) \in \mathbb{R}^N$ 仅反映局部斜率；在高条件数峡谷曲面（下图右栏 ②）中，陡峭方向大曲率（$\lambda_{\max}=22$）锁死了一阶学习率上限，导致沿平缓方向（$\lambda_{\min}=1$）推进极慢。二阶海森矩阵 $H(\theta) = \frac{\partial g(\theta)}{\partial \theta} \in \mathbb{R}^{N \times N}$ 刻画了全方向曲率，但 7B 模型显式构造 $H$ 需 $1.96 \times 10^8$ TB 显存。
  **核心突破**：所有实用二阶与曲率算法——包括测量损失曲面最大特征值锐度 $\lambda_{\max}(H)$（幂迭代 $v_{k+1} = \frac{Hv_k}{\|Hv_k\|}$）、共轭梯度法解牛顿方程 $Hd = -g$（下图 ② 蓝线 2 步直达谷底）、强化学习信任域自然梯度（TRPO）与训练样本影响力归因（Influence Functions）——**均无需实例化矩阵 $H$，只需计算任意给定探针方向 $v \in \mathbb{R}^N$ 与海森矩阵的乘积向量 $Hv \in \mathbb{R}^N$**。

- **一行恒等式折叠证明（Pearlmutter 技巧，对照下图左栏 ①）**：
  固定任意与 $\theta$ 无关的常数探针向量 $v \in \mathbb{R}^N$（因 $v$ 为常数，$\frac{\partial v}{\partial \theta} = 0$），先将一阶梯度 $g(\theta)$ 与 $v$ 做内积折叠为**单个标量** $s(\theta) = g(\theta)^\top v \in \mathbb{R}^1$，再对该标量关于 $\theta$ 求梯度：
  $$
  \nabla_\theta \big( g(\theta)^\top v \big) = \left(\frac{\partial g(\theta)}{\partial \theta}\right)^\top v + 0 = H(\theta)^\top v = H(\theta)\,v
  $$
  由此避免了对 $g(\theta)$ 的 $N$ 个分量逐一反向传播：
  1. **第 1 次 VJP**：对 $\mathcal{L}(\theta) \in \mathbb{R}^1$ 反向求导得 $g(\theta) \in \mathbb{R}^N$（开启 `create_graph=True` 保留计算图）；
  2. **内积坍缩**：计算点乘 $s(\theta) = g(\theta)^\top v$，**将 `[N]` 维向量重新折叠回 `[1]` 维标量**；
  3. **第 2 次求导**：对标量 $s(\theta)$ 执行第 2 次反向 VJP（或直接在 $g(\theta)$ 计算过程上套一层前向 JVP 计算 $\left.\frac{d}{d\epsilon}g(\theta+\epsilon v)\right|_{\epsilon=0}$，显存更省），一步输出机器精度的 $Hv \in \mathbb{R}^N$。**全程最大张量不超过 `[N]`，总耗时仅约 2 次常规反向传播，且无有限差分法的步长截断与精度抵消误差**。

![二阶曲率算子 Hv 的内积折叠计算图机制与高条件数峡谷二阶优化轨迹对比](assets/01B_hessian_vector_product_hv.png)

### 2.5 四类微分机制的选型判据与 LLM 静默 Bug 速查

| 微分机制 | 单步耗时（相对前向） | 峰值激活显存 | 典型用法场景与选型条件 | LLM 代码审计高频静默 Bug |
| :--- | :--- | :--- | :--- | :--- |
| **前向模式 JVP** | `O(N)`（单方向 `~2×`） | **`O(1)`** | 输入维数极小而输出极大的微分方程（如 4 维时空坐标 PINN）、套在反向外层算 $Hv$ | 误用于高维参数网络求损失梯度导致循环卡死 |
| **标准反向 VJP** | **`~3×`** | `O(L)` | 显存充裕时的中小规模/短序列模型训练 | 推理/验证循环漏加 `torch.no_grad()` 白占整条激活显存 |
| **分段重算 Checkpointing** | **`~4×`**（仅增 `~33%`） | **`O(√L)`** | **大模型长序列预训练、SFT 与 RLHF 标配** | 段内含 `Dropout` 却漏存 `RNG State` 导致重算掩码错位 |
| **二阶算子 $Hv$** | **`~6×`**（约 2 次反向） | `O(L)` | **曲面锐度 $\lambda_{\max}(H)$ 诊断、TRPO 自然梯度、共轭梯度二阶步、数据归因** | ① 首次求导漏传 `create_graph=True` 致二阶导恒为 0；② 普通一阶训练误开 `create_graph=True` 引发跨步计算图累积 OOM |

---

## 3. 随机采样期望的两类梯度估计器：路径重参数化 vs 对数导数（REINFORCE）

### 设计意图
当计算图中间包含**从参数化分布采样的随机节点** $z \sim p_\theta(z \mid x)$（如 VAE 采样潜向量、强化学习策略采样词元序列），优化目标为最小化（或最大化）期望函数 $\mathbb{E}_{z \sim p_\theta(z \mid x)}[f(z)]$ 时，参数 $\theta$ 位于概率分布内部，普通反向传播在离散/随机采样算子处无法直接定义导数 $\frac{\partial z}{\partial \theta}$。现代 AI 仅靠两条严格正交的估计路径解决此问题，两者在**连续可微前提**与**梯度方差量级**上存在硬性分界。

![自动微分显存缩放曲线与两类随机期望梯度估计器实测方差对比](assets/01B_autodiff_and_expectation_grads.png)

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
