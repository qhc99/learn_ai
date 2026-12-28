# 单元 1B 深度精讲：算子奇异值谱、自动微分显存机制、随机期望梯度与在线安全数值

> 对应原书范围：`Dive-into-Deep-Learning-pytorch.pdf` (2026 版) p.2020–2063 (矩阵谱与 SVD) + p.2142–2189 (自动微分与期望梯度) + p.2300–2374 (约束对偶与浮点数值稳定性)

---

## 1. 矩阵奇异值谱（SVD）、算子诱导范数与激活感知低秩近似

### 1.1 设计意图：突破逐元素视角在深度架构中的两处盲区

- **设计意图**：传统逐元素视角（如普通 $L_2$ 正则与 `AdamW`）将线性层权重矩阵 $W \in \mathbb{R}^{m \times n}$ 视为 $m \times n$ 个互不关联的独立标量（仅度量其元素平方和 **Frobenius 范数** $\Vert W \Vert_F = \sqrt{\sum_{i,j} W_{ij}^2}$），既无法限制单一特定方向上的极端信号放大，也无法指导激活敏感的低秩压缩。引入**奇异值分解（SVD）算子谱视角**的设计意图，是将任意矩形矩阵解耦为“正交输入旋转 $\to$ 独立主轴伸缩 $\to$ 正交输出旋转”，从而精确度量并调控每个正交特征子空间上的信号增益与信息截断边界。

### 1.2 核心机制与算子谱物理量

- **前置符号定义**：
  - $W \in \mathbb{R}^{m \times n}$：输入维度为 $n$、输出维度为 $m$ 的权重矩阵（记最大可能秩 $r = \min(m, n)$）；
  - $V = [v_1, \dots, v_n] \in \mathbb{R}^{n \times n}$：输入空间的标准正交基矩阵（$V^\top V = I_n$）；
  - $U = [u_1, \dots, u_m] \in \mathbb{R}^{m \times m}$：输出空间的标准正交基矩阵（$U^\top U = I_m$）；
  - $\Sigma = \operatorname{diag}(\sigma_1, \dots, \sigma_r)$：按降序排列的非负实数对角阵 $\sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_r \ge 0$，即 **奇异值（Singular Values）**。

任意矩阵均可精确分解为 $r$ 个正交秩-1 算子的加权和：

$$
W = U \Sigma V^\top = \sum_{i=1}^{r} \sigma_i u_i v_i^\top
$$

对任意输入向量 $x \in \mathbb{R}^n$，矩阵乘法 $Wx = \sum_{i=1}^r \sigma_i (v_i^\top x) u_i$ 在几何上仅执行三步独立操作：① 提取输入在输入正交基 $v_i$ 上的投影坐标 $(v_i^\top x)$；② 按奇异值 $\sigma_i$ 独立伸缩该坐标；③ 沿输出正交基 $u_i$ 合成结果。由此直接导出三个核心物理量：

1. **谱范数（算子诱导范数）** $\Vert W \Vert_2 \triangleq \max_{\Vert x \Vert_2 = 1} \Vert Wx \Vert_2 = \sigma_1$：严格等于首项最大奇异值，给出该层对任意单位输入向量的**最大放大倍率上界**（即该线性算子的最小 Lipschitz 常数）；而 Frobenius 范数则等于全部奇异值的平方和开方 $\Vert W \Vert_F = \sqrt{\sum_{i=1}^r \sigma_i^2}$。
2. **条件数（Condition Number）** $\kappa(W) = \frac{\sigma_{\max}}{\sigma_{\min}}$：度量最强拉伸轴与最弱拉伸轴的不均衡比。当 $\kappa \gg 1$ 时，一阶优化步长受 $\sigma_{\max}$ 上限约束以防发散，导致沿弱奇异方向的更新速率按 $1/\kappa$ 比例迟滞（模块 2 的 `Muon` 优化器正是通过将动量矩阵全部非零奇异值拉平至 `1` 消除该瓶颈）。
3. **最优低秩近似（Eckart–Young–Mirsky 定理）**：在所有秩不超过 $k$（参数存储量从 $mn$ 压缩为 $k(m+n)$）的矩阵中，保留前 $k$ 个最大奇异值截断所得的 $W_k = \sum_{i=1}^k \sigma_i u_i v_i^\top$ 在谱范数与 Frobenius 范数下均达到理论最小重构误差（$\Vert W - W_k \Vert_2 = \sigma_{k+1}$）。

![算子奇异值谱几何与含异常值激活下的低秩压缩失真对比](assets/01B_svd_and_activation_lowrank.png)

### 1.3 激活感知低秩近似机制（为何不可对预训练权重直接做静态 `svd(W)`，上图右栏 ②）

大语言模型的隐藏层输入激活 $X$ 普遍存在**通道级异常值（Activation Outliers，少数特定特征维度的日常激活幅值达到常规通道的 $20 \sim 100$ 倍）**。若直接对静态权重 $W$ 执行截断 SVD（仅优化 $\min \Vert W - \hat{W} \Vert_F$），与大激活通道相乘但自身绝对值偏小的权重分量会被误判为尾项截断丢弃，在前向传播乘上数十倍的异常激活后将引发严重的层输出失真。

**激活白化加权低秩近似规范**：先使用少量校准样本统计输入激活协方差平方根矩阵 $S = (X X^\top)^{1/2}$，对**激活加权后的复合矩阵 $W S$** 执行截断 SVD 得 $U_k \Sigma_k V_k^\top$，最后右乘逆矩阵还原为 $\hat{W} = U_k \Sigma_k V_k^\top S^{-1}$。如此则有：

$$
\big\Vert (W - \hat{W}) X \big\Vert_F = \big\Vert (W S - U_k \Sigma_k V_k^\top) S^{-1} X \big\Vert_F = \big\Vert W S - U_k \Sigma_k V_k^\top \big\Vert_F
$$

从而严格保证**层的真实激活输出误差最小化**（这一激活加权思想同样是 AWQ 激活感知权重量化的底层基础）。

---

## 2. 计算图自动微分深度拆解：前向 JVP、反向 VJP、分段重算与二阶曲率算子 $Hv$

### 2.1 自动微分（AD）的物理定位：为何既非数值有限差分、也非代数符号展开？

对比计算机求解函数导数的三种范式（见**下图左栏 ①**）：

1. **数值微分（有限差分 $\frac{f(x+h)-f(x)}{h}$）的双重局限**：
   - 步长 $h$ 偏大时引入泰勒高阶项 $\mathcal{O}(h)$ 截断误差；步长 $h$ 过小时，有限位浮点数中 $f(x+h)$ 与 $f(x)$ 的高位有效数字完全相同，两者相减触发**有效数字灾难性抵消（Catastrophic Cancellation）**（在 `FP32` 下最高仅能获得约 $10^{-4}$ 的粗糙精度，在 `BF16` 下甚至直接归零）；
   - 更致命的算力瓶颈：对含 $N = 7 \times 10^9$ 个参数的模型求梯度，有限差分需逐一扰动每个坐标执行 **$N + 1$ 次前向传播**，计算上完全不可行。
2. **纯符号微分（如代数系统公式展开）的表达式膨胀问题**：
   对 $L$ 层复合函数按乘法与链式法则做纯代数字符串展开而不共享中间数值节点，会导致导数公式项数呈 $\mathcal{O}(2^L)$ 指数级膨胀，且无法自然兼容 `if / while` 等依赖运行期数值的动态控制流。
3. **自动微分（AD）的核心机制（原子运算磁带 Wengert Tape + 链式局部雅可比传递，见下图右栏 ②）**：
   无论模型控制流多复杂，单次具体输入执行过的轨迹仅是一条由有限个**初等原子算子**（加、乘、`exp`、`ln`、矩阵乘）构成的有向无环图（仅记录本次实际进入的分支；在 `ReLU(0)` 等不可导折点处按约定返回固定次梯度 `0`）：
   - **前向模式底层（对偶数 Dual Numbers）**：将每个标量扩充为数值与切导数二元组 $(v, \dot{v})$（代数上令 $v + \dot{v}\varepsilon,\; \varepsilon^2 = 0$），每次执行原子运算时同步算出函数值与切导数，前向走完即弃，无需建图存磁带，激活显存恒为 $\mathcal{O}(1)$；
   - **反向模式底层（PyTorch 动态 `grad_fn` 磁带逆序回放与 `+=` 多路汇合）**：前向执行时按拓扑序记录每个原子算子及输入张量的内存引用；调用 `.backward()` 时自终点 $\bar{y} = 1$ 按**拓扑逆序**回放磁带。当同一变量在前向被多条路径复用时（如图 ② 中 $x_1$ 同时馈入 $\ln x_1$ 与 $x_1 x_2$，或残差主干 $x + f(x)$ 分叉），反向引擎通过 **`grad += local_grad`** 将各分支回传的偏导数自动累加（对应多元微积分全导数加法法则）——这也是 PyTorch 每步更新前必须显式调用 `optimizer.zero_grad()` 清零梯度的直接架构原因。

![自动微分的数值精度优势与具体计算图磁带倒放累加执行实例](assets/01B_autodiff_principles_review.png)

### 2.2 用具体两层网络拆解 JVP（前向求导）与 VJP（反向求导）的资源账本

深度学习求导面临三个刚性硬件约束：① 参数维数极大（$N \sim 10^{10}$）而损失仅为单标量（$m = 1$）；② 长序列训练时中间激活张量极易超出 HBM 显存上限；③ 二阶海森矩阵 $H \in \mathbb{R}^{N \times N}$ 元素达 $10^{20}$ 量级，无法在内存中实例化。

考察一个具体的两层网络算例：设输入 $h_0 = x \in \mathbb{R}^d$，依次经第一层权重 $W_1 \in \mathbb{R}^{d \times d}$、逐元素非线性激活 $\phi(\cdot)$ 与第二层读出向量 $w_2 \in \mathbb{R}^d$ 输出标量损失 $\mathcal{L} \in \mathbb{R}$：

$$
h_1 = W_1 h_0, \qquad h_2 = \phi(h_1), \qquad \mathcal{L} = w_2^\top h_2
$$

1. **前向模式自动微分（Forward-Mode AD / JVP）：伴随扰动向右同步推进，零激活驻留但只能逐方向求解**
   - **求解目标**：给定矩阵 $W_1$ 的某一个单一扰动方向 $\Delta W_1$，求最终损失沿该方向的变化率（方向导数）。
   - **双轨向右同步递推**：
     - 第 1 层：算 $h_1 = W_1 h_0$，当场算切向量 $\dot{h}_1 = (\Delta W_1) h_0$ $\implies$ **立即释放 $h_0$**；
     - 第 2 层：算 $h_2 = \phi(h_1)$，当场算 $\dot{h}_2 = \phi'(h_1) \odot \dot{h}_1$ $\implies$ **立即释放 $h_1, \dot{h}_1$**；
     - 输出层：算 $\mathcal{L} = w_2^\top h_2$，当场得方向导数 $\dot{\mathcal{L}} = w_2^\top \dot{h}_2$ $\implies$ **释放 $h_2, \dot{h}_2$**。
   - **资源账本**：显存始终仅驻留当前正在计算的 1 层张量（**峰值激活显存 $\mathcal{O}(1)$**）；但跑完一趟仅给出沿 $\Delta W_1$ **这 1 个方向**的导数（雅可比-向量积 $Jv$）。若输入维数极小而输出极大（如 4 维时空坐标输入求解偏微分方程场 PINN），JVP 效率极高；但对 $N$ 维参数求标量损失全梯度需重复运行 $N$ 次，不可用于常规权重更新。

2. **反向模式自动微分（Reverse-Mode AD / VJP / 反向传播）：敏感度向左回退，单趟求齐全部梯度但必须锁存前向激活（对照下图左栏 ①）**
   - **求解目标**：固定末端标量损失 $\mathcal{L}$，一次性求出 $\mathcal{L}$ 关于每层激活与全部参数的偏导数（记余切敏感度向量 $\bar{h}_l \triangleq \frac{\partial \mathcal{L}}{\partial h_l}$）。
   - **前向生产激活、反向跨时间消费激活**：
     - **前向趟**：自左向右算出 $h_0 \to h_1 \to h_2 \to \mathcal{L}$，**此时 $h_0, h_1, h_2$ 必须全部锁存在 HBM 显存中不可释放**；
     - **反向趟**（从终点恒等式 $\bar{\mathcal{L}} = \frac{\partial \mathcal{L}}{\partial \mathcal{L}} = 1$ 出发自右向左回传）：
       - 退至输出层：参数梯度 $\nabla_{w_2}\mathcal{L} = \bar{\mathcal{L}} \cdot h_2$（**必须读取前向锁存的 $h_2$**），同时算出传向上一层的敏感度 $\bar{h}_2 = \bar{\mathcal{L}} \cdot w_2$ $\implies$ 至此方可释放 $h_2$；
       - 退至激活层：$\bar{h}_1 = \bar{h}_2 \odot \phi'(h_1)$（**求局部导数 $\phi'(h_1)$ 必须读取前向锁存的 $h_1$**）$\implies$ 释放 $h_1$；
       - 退至第一层：全矩阵梯度 $\nabla_{W_1}\mathcal{L} = \bar{h}_1 h_0^\top$（**外积必须读取前向锁存的 $h_0$**）$\implies$ 释放 $h_0$。
   - **资源账本**：仅耗费 **1 次前向 + 1 次反向**（算力约相当于 3 次前向），全网百亿参数梯度一次性求齐；代价是“前向自左向右生产、反向自右向左消费”的严格时间逆序，迫使所有层的中间激活同时驻留 HBM，峰值激活显存随层深 $L$ 呈严格线性 $\mathcal{O}(L)$ 增长。

![VJP 锁存显存的具体算式根源与 9 层网络分段激活重算显存回收时间线](assets/01B_jvp_vjp_checkpoint_timeline.png)

### 2.3 分段激活重算（Activation Checkpointing）的设计意图与 $\sqrt{L}$ 最优切分（上图右栏 ②）

- **设计意图**：消除标准反向传播（VJP）中峰值激活显存随层深与序列长度线性累加导致的显存溢出，通过“全局前向仅保留每隔 $\sqrt{L}$ 层的稀疏边界检查点、反向退至该段时临时重跑一次段内局部前向”，以固定仅增加 `33.3%` 计算量的极小代价将激活显存复杂度压降至亚线性的 $\mathcal{O}(\sqrt{L})$。

- **逐拍执行机制（以 $L = 9$ 层网络均分为 $\sqrt{9} = 3$ 段为例，对照上图右栏 ② 蓝色锯齿线）**：
  1. **全局轻量前向趟**：仅在段边界存档检查点 **`{h_0, h_3, h_6}`**，段内中间激活 $h_1, h_2$ 与 $h_4, h_5$ 用完即释放；末段 $h_7, h_8$ 因紧接着进入反向而直接保留。前向结束时显存仅占 `3 个检查点 + 2 层末段激活 = 5 份`（标准 VJP 占 `9 份`）。
  2. **分段回退与局部按需重算（图中绿色窗口）**：先直接反向消费末段并释放显存；当反向退至第 2 段边界 $h_6$ 需要 $h_4, h_5$ 时，**从存档的检查点 $h_3$ 出发向右重跑一次 2 层的局部前向**临时恢复 $h_4, h_5$，随即向左反向求完本段梯度并连同 $h_3$ 一并释放；第 1 段同理从 $h_0$ 局部重算后释放。
- **$\mathcal{O}(\sqrt{L})$ 显存下界与 `33.3%` 算力代价核算**：
  设总层数 $L$、每段长 $s$，需常驻 $L/s$ 个检查点加当前段内 $s$ 层激活，由均值不等式得峰值显存 $\frac{L}{s} + s \ge 2\sqrt{L}$（取 $s = \sqrt{L}$ 时达极小值；例如 64 层大模型激活显存从 64 份压缩至 16 份）。算力上每个隐藏层至多额外重跑 1 次前向；因单层反向计算量是前向的 2 倍（单元 3B 第 3.1 节已证），单步总计算量从 `1 前 + 2 前(反向) = 3×` 增至 `2 前 + 2 前(反向) = 4×`（对应预训练算力公式从 $6ND$ 变为 $8ND$），**仅多支出 `33.3%` 算力即可换取数倍长序列训练空间**。

### 2.4 二阶曲率算子 —— 海森-向量积（$Hv$）的设计意图与内积折叠原理

- **设计意图**：百亿参数模型的二阶海森矩阵 $H \in \mathbb{R}^{N \times N}$ 含 $10^{20}$ 个元素，物理上绝无可能在显存中构造或存储；但曲面最大曲率诊断（幂迭代求 $\lambda_{\max}$）、共轭梯度二阶更新与信任域自然梯度真正需要的仅仅是“给定任意方向 $v$，求出 $H$ 作用在 $v$ 上的结果向量 $Hv$”。Pearlmutter 内积折叠算子的设计意图，正是**利用“先将一阶梯度向量与常数探针 $v$ 点乘坍缩回单标量、再求第二次反向梯度”的代数技巧，在不实例化任何 $N \times N$ 矩阵的前提下，以 $\mathcal{O}(N)$ 线性显存算出机器精度的精确二阶曲率乘积**。
- **Pearlmutter 内积折叠恒等式（对照下图左栏 ①）**：
  固定与参数 $\theta$ 无关的常数向量 $v \in \mathbb{R}^N$（故 $\frac{\partial v}{\partial \theta} = 0$），先将一阶梯度 $g(\theta)$ 与 $v$ 做内积折叠为**单个标量** $s(\theta) = g(\theta)^\top v \in \mathbb{R}$，再对该标量关于 $\theta$ 求一次梯度：

$$
\nabla_\theta \big( g(\theta)^\top v \big) = \left(\frac{\partial g(\theta)}{\partial \theta}\right)^\top v + 0 = H(\theta)^\top v = H(\theta)\,v
$$

  执行流程仅分三步：① 对 $\mathcal{L}(\theta)$ 执行第 1 次反向 VJP 得 $g(\theta) \in \mathbb{R}^N$（开启 `create_graph=True` 保留导数计算图）；② 点乘坍缩回标量 $s(\theta) = g(\theta)^\top v \in \mathbb{R}^1$；③ 对标量 $s(\theta)$ 执行第 2 次反向 VJP（或套一层前向 JVP 求 $\left.\frac{d}{d\epsilon}g(\theta+\epsilon v)\right|_{\epsilon=0}$），一步输出机器精度的 $Hv \in \mathbb{R}^N$。全程最大张量不超过 `[N]`，总耗时仅约 2 次常规反向传播。

![二阶曲率算子 Hv 的内积折叠计算图机制与高条件数峡谷二阶优化轨迹对比](assets/01B_hessian_vector_product_hv.png)

---

## 3. 随机采样期望的两类梯度估计器：路径重参数化 vs 对数导数（REINFORCE）

### 3.1 设计意图：跨越随机采样节点的梯度阻断

- **设计意图**：当计算图内部包含**从参数化分布采样的随机节点** $z \sim p_\theta(z \mid x)$（如 `VAE` 采样潜向量、大语言模型按概率采样词元序列），优化目标为 $\mathbb{E}_{z \sim p_\theta(z \mid x)}[f(z)]$ 时，参数 $\theta$ 控制的是采样分布本身，常规链式求导无法直接穿过随机抽样算子。设计两类期望梯度估计器的意图，是针对**下游连续可微**场景通过剥离随机源构造极低方差梯度（路径重参数化），而针对**离散词表或不可微外部验证器**场景通过直接对对数概率求导配合均值基线实现无偏概率奖惩（REINFORCE）。

![自动微分显存缩放曲线与两类随机期望梯度估计器实测方差对比](assets/01B_autodiff_and_expectation_grads.png)

### 3.2 两类估计器的完整推导与方差对比

1. **路径重参数化梯度（Pathwise / Reparameterization Trick，上图右栏 ② 绿线）**：
   - **严格适用前提**：**$z$ 必须为连续随机变量，且下游目标函数 $f(z)$ 对 $z$ 处处可微**。
   - **剥离随机源**：引入与参数 $\theta$ 无关的固定基准噪声 $\epsilon \sim p_0(\epsilon)$（如 $\mathcal{N}(0, I_d)$），将随机采样改写为确定性可微函数 $z = g_\theta(\epsilon, x)$（如高斯重参数化 $z = \mu_\theta(x) + \sigma_\theta(x) \odot \epsilon$）。此时期望积分测度由依赖 $\theta$ 的 $p_\theta(z \mid x)\,dz$ 转换为完全不含 $\theta$ 的固定测度 $p_0(\epsilon)\,d\epsilon$，梯度算子可直接移入期望内部应用常规反向传播：

$$
\nabla_\theta \mathbb{E}_{z \sim p_\theta(z \mid x)}[f(z)] = \mathbb{E}_{\epsilon \sim p_0(\epsilon)}\Big[ \nabla_\theta f\big(g_\theta(\epsilon, x)\big) \Big] = \mathbb{E}_{\epsilon \sim p_0}\Big[ \nabla_z f(z)^\top \nabla_\theta g_\theta(\epsilon, x) \Big]
$$

   - **低方差根源**：公式直接利用了目标函数的一阶方向导数 $\nabla_z f(z)$（明确告知网络往哪个方向微调样本 $z$ 能降低损失），单次采样即可提供极高信噪比的梯度（`VAE` 与连续动作 `SAC` 策略更新标配）。

2. **对数导数策略梯度（Score-Function / REINFORCE，上图右栏 ② 紫线与橙线）**：
   - **适用场景**：当 **$z$ 为离散变量**（如大语言模型词表采样）或 **$f(z)$ 为不可微黑盒**（如代码编译器测试通过率、外部规则验证器打分）时，$\nabla_z f(z)$ 不存在，路径重参数化失效。
   - **无跳步推导与零期望基线（Baseline）方差缩减**：直接对积分（或离散求和）内的概率密度项求导，代入对数导数恒等式 $\nabla_\theta p_\theta = p_\theta \nabla_\theta \ln p_\theta$：

$$
\nabla_\theta \int p_\theta(z \mid x) f(z)\,dz = \int p_\theta(z \mid x) f(z) \nabla_\theta \ln p_\theta(z \mid x)\,dz = \mathbb{E}_{z \sim p_\theta}\big[ f(z) \nabla_\theta \ln p_\theta(z \mid x) \big]
$$

   - **为何必须减去仅依赖输入 $x$ 的基线 $b(x)$？**
     因为概率分布归一化恒有 $\int p_\theta(z \mid x)\,dz = 1$，对任意**不依赖当前采样结果 $z$** 的基线函数 $b(x)$，恒有零期望性质：

$$
\mathbb{E}_{z \sim p_\theta}\big[ b(x)\nabla_\theta \ln p_\theta(z \mid x) \big] = b(x) \int \nabla_\theta p_\theta(z \mid x)\,dz = b(x)\,\nabla_\theta(1) = 0
$$

     从原梯度中减去该零期望项不改变梯度的数学无偏性，得到现代强化学习通用策略梯度形式：

$$
\nabla_\theta \mathbb{E}_{z \sim p_\theta}[f(z)] = \mathbb{E}_{z \sim p_\theta}\Big[ \big(f(z) - b(x)\big) \nabla_\theta \ln p_\theta(z \mid x) \Big]
$$

   - **基线的物理必要性**：若奖励值 $f(z)$ 恒为正数（例如所有候选回复得分在 `[9.0, 10.0]` 之间）且未减均值基线 $b(x)$，无基线公式会对**包括 9.0 分最差回复在内的所有采样轨迹均施加正权重拉高概率**，导致采样方差放大数十至上百倍（上图右栏 ② 橙线）；减去均值基线 $b(x) \approx 9.5$ 后（`PPO` 用 Critic 价值估计 $V(x)$，`GRPO` 用同题组均值 $\bar{r}$），高于均值的回复获得正梯度提升概率，低于均值的回复获得负梯度压低概率（紫线），方差大幅下降。

---

## 4. 拉格朗日对偶影子价格与单遍在线安全数值（Online Safe Softmax）

### 4.1 拉格朗日对偶乘子的影子价格机制

工程中常将“硬阈值约束优化” $\min_\theta \mathcal{L}_{\text{task}}(\theta) \;\text{s.t.}\; g(\theta) \le c$（如限制策略偏离参考模型的 KL 上限，或限制动作策略的最小熵）转化为无约束加权目标 $\mathcal{L}_{\text{task}}(\theta) + \lambda(g(\theta) - c)$（$\lambda \ge 0$）。在强对偶条件下，固定惩罚系数 $\lambda > 0$ 等价于隐式锁定某个对应的约束预算半径 $c(\lambda)$，且最优乘子 $\lambda^* = -\frac{\partial \mathcal{L}_{\text{task}}^*}{\partial c}$ 度量了放宽单位约束阈值所能换取的主损失边际下降量。当固定超参 $\lambda$ 跨任务敏感难调时（如 `SAC` 的熵温度系数 $\alpha$），工程标准做法是直接给定物理意义明确的目标阈值 $c_{\text{target}}$，通过梯度步动态自适应更新 $\lambda$（实测 $g(\theta) > c_{\text{target}}$ 则上调 $\lambda$，反之则下调 $\lambda$）。

### 4.2 低精度浮点指数溢出边界与单遍 `Online Softmax` 的设计意图（下图 ① & ②）

- **设计意图**：传统安全 `Softmax` 需先扫一遍全序列求出全局最大值 $m$ 防指数上溢、再扫第二遍求和归一化，导致在长序列上必须两次访问显存。`Online Softmax` 的设计意图是**通过指数乘法修正因子 $e^{m_{\text{old}} - m_{\text{new}}}$ 在单遍流式扫描中实时校准历史局部分母基准，无需预先知晓全局最大值，从而为片上分块融合算子（如 `FlashAttention`）奠定单遍扫描数学基础**。

1. **低精度指数上溢阈值（下图左栏 ①）**：
   - `FP16`（仅 5 位指数位）最大可表示正数约为 $65504$，因此只要未归一化打分 $z_i > \ln(65504) \approx \mathbf{11.09}$，直接计算 $\exp(z_i)$ 即溢出为 `Inf`，进而在除法 `Inf / Inf` 中产生全局 `NaN`；
   - `BF16` 与 `FP32`（同为 8 位指数位，动态范围一致）最大正数约 $3.4 \times 10^{38}$，上溢阈值为 $z_i > \mathbf{88.72}$（这也是大模型混合精度训练全面采用 `BF16` 替代 `FP16` 以免除 Loss Scaling 的硬件原因）。
2. **最大值平移恒等式与单遍流式 `Online Softmax`（下图右栏 ②）**：
   传统安全实现令全局最大值 $m = \max_j z_j$，计算 $\frac{e^{z_i - m}}{\sum_{j=1}^K e^{z_j - m}}$（指数幂次恒 $\le 0$ 彻底杜绝上溢，且最大项恒为 $e^0 = 1$ 杜绝分母下溢除零），但需要先扫一遍全序列找全局 $m$、再扫第二遍算指数和（两次访存）。
   **Online Softmax** 仅维护已扫描前缀的运行最大值 $m_{\text{old}}$ 与局部指数和 $d_{\text{old}} = \sum_{j \in \text{old}} e^{z_j - m_{\text{old}}}$；当读入新数据块（局部最大值 $m_{\text{blk}}$、局部和 $d_{\text{blk}}$）时，利用指数乘法结合律直接原地换算旧分母基准，实现单遍扫描精确归一化（并直接构成单元 3A `FlashAttention` 的核心算子）：

$$
m_{\text{new}} = \max(m_{\text{old}},\, m_{\text{blk}}), \qquad d_{\text{new}} = d_{\text{old}}\, e^{m_{\text{old}} - m_{\text{new}}} + d_{\text{blk}}\, e^{m_{\text{blk}} - m_{\text{new}}}
$$

![浮点数指数溢出边界与 Online Softmax 单遍流式重缩放机制](assets/01B_floating_point_and_online_softmax.png)

---

## 5. 工程决策与直觉盲区代码审计总表

| 故障表象 / 工程场景 | 直觉盲区（为何容易想当然写错） | 核心不变量与代码审计判据 |
| :--- | :--- | :--- |
| **对预训练大模型权重矩阵直接调用 `torch.linalg.svd(W)` 做低秩截断压缩后，困惑度急剧劣化** | 认为最小化权重自身误差 $\Vert W - \hat{W} \Vert_F$ 就等于最小化层输出误差；忽略了隐藏层激活存在数十倍幅值的异常值通道（Activation Outliers），误裁了与大激活通道配对的小奇异值方向 | **激活协方差白化加权不变量**：对预训练层做低秩分解前，必须用校准集统计输入协方差平方根 $S = (XX^\top)^{1/2}$，对加权矩阵 **$W S$** 做截断 SVD 后再右乘 $S^{-1}$ 还原，以直接最小化真实输出误差 $\Vert (W - \hat{W})X \Vert_F$ |
| **开启分段激活重算（Checkpointing）后模型含 `Dropout` 层时收敛异常，或一阶训练每跑几十步显存持续上涨直至 `OOM`** | ① 段内局部重跑第 2 次前向时未恢复首次前向的随机数种子，导致两次 `Dropout` 掩码不同、反向雅可比错位；② 在写梯度惩罚或日志时对一阶梯度误传了 `create_graph=True` 并将结果存入 Python 列表，导致整张高阶计算图跨步驻留内存 | **重算随机态一致与高阶图隔离不变量**：Checkpointing 必须保持 `preserve_rng_state=True`；`create_graph=True` 仅允许在显式计算二阶海森-向量积 $Hv$ 时开启，常规统计梯度范数必须在 `torch.no_grad()` 下读取 `.detach()` |
| **强化学习 `PPO / DPO / GRPO` 训练中计算低概率词元的对数概率时，梯度莫名断流归零** | 分两步手写了 `log_p = torch.log(torch.softmax(logits, dim=-1) + 1e-8)`；当某合法词元真实对数概率为 `-35.0` 时，`softmax` 先在浮点域下溢为精确的 `0.0`，加上常数 `1e-8` 后对数被硬截断在 `-18.42` 且该处对 `logits` 的导数恒为 `0` | **对数域融合算子不可拆分不变量**：凡计算对数概率或交叉熵，严禁先算 `softmax` 再取 `log`；必须一步调用内置 LogSumExp 平移消元的融合算子 `F.log_softmax(logits, dim=-1)` 或 `F.cross_entropy` |
| **在大词表离散文本生成中，为了绕开策略梯度方差而对 `argmax` 套用直通估计器（STE）回传梯度，训练迅速发散** | 模仿二值量化网络的写法构造 `y_hard - y_soft.detach() + y_soft` 试图把下游连续损失梯度传给 `128,000` 维词表采样器；在超高维离散单纯形顶点跳变处，STE 伪造的切线方向与真实期望梯度方向偏差极大 | **离散大词表策略梯度选型不变量**：离散词元序列采样或黑盒验证器反馈场景，必须使用带均值/价值基线的对数导数策略梯度（`GRPO / PPO`），严禁在大词表自回归采样链路中用确定性 STE 替代随机策略梯度 |
