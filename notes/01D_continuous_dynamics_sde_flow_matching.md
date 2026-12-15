# 单元 1D 精讲：连续时间微分方程、Fokker–Planck 大一统、Tweedie 去噪分数与流匹配（Flow Matching）

> 对应原书范围：`Dive-into-Deep-Learning-pytorch.pdf` (2026 版) `Continuous-Time Models` / `Differential Equations` (p.2820–2949)；`Bishop (2023)` Ch 18.3–18.4 / Ch 20 (连续流、分数匹配与概率流 ODE)

---

## 1. 神经常微分方程（Neural ODE）与连续归一化流（CNF）

### 1.1 设计意图（解决什么问题）
在单元 1A 中，离散归一化流（Normalizing Flows，如 RealNVP、Glow）通过可逆映射 $x = f_\theta(z)$ 实现精确概率密度建模：$\ln p_X(x) = \ln p_Z(z) - \ln |\det J_f(z)|$。但该离散范式存在两道致命架构枷锁：
1. **$O(d^3)$ 行列式算力墙与架构阉割**：对一般非受限 $d \times d$ 雅可比矩阵求行列式需通过 LU 分解消耗 $O(d^3)$ 浮点运算（高维图像 $d \sim 10^5$ 时完全不可行）；为了把行列式压到 $O(d)$，离散流被迫将网络限制为**三角雅可比耦合层**且要求**逐层严格代数可逆**，无法直接使用标准 ResNet、U-Net 或 DiT 等高表达力自由架构。
2. **深层展开激活显存线性爆炸**：若用 $N$ 步残差迭代逼近复杂密度形变，标准反向传播（BPTT）必须在显存中驻留全部 $N$ 步中间激活，峰值激活显存随步数 $O(N \cdot d)$ 线性增长。

**Neural ODE / 连续归一化流（CNF）** 的设计意图是：将残差连接 $x_{k+1} = x_k + \Delta t\,v_\theta(x_k, t_k)$ 推向步长 $\Delta t \to 0$ 的连续时间极限。在无穷小时间步内，**全局体积缩放的行列式在一阶泰勒展开下坍缩为局部雅可比矩阵的对角线迹（散度）**，从而彻底废除网络必须可逆或三角化的结构限制。

### 1.2 核心机制与无跳步推导

#### (1) 前置符号定义
- $t \in [0, 1]$：连续演化时间参数；$x_t \in \mathbb{R}^d$：$t$ 时刻的 $d$ 维连续状态向量；
- $v_\theta(x_t, t): \mathbb{R}^d \times [0, 1] \to \mathbb{R}^d$：由任意自由神经网络（无需可逆）参数化的**瞬时速度场（Velocity Field）**，驱动状态按常微分方程 $\frac{dx_t}{dt} = v_\theta(x_t, t)$ 演化；
- $J_v(x_t, t) \triangleq \frac{\partial v_\theta(x_t, t)}{\partial x_t} \in \mathbb{R}^{d \times d}$：速度场关于空间坐标 $x_t$ 的雅可比矩阵；
- $\nabla_x \cdot v_\theta(x_t, t) \triangleq \operatorname{tr}\big(J_v(x_t, t)\big) = \sum_{i=1}^d \frac{\partial v_\theta^{(i)}(x_t, t)}{\partial x_t^{(i)}}$：速度场的空间**散度（Divergence）**，物理意义为单位体积流体在 $(x_t, t)$ 处的瞬时体积膨胀率。

#### (2) 瞬时变量替换定理：$O(d^3)$ 行列式如何坍缩为散度迹（下图左栏 ①）
考虑无穷小时间步 $\Delta t$ 内的单步演化映射 $T_{\Delta t}(x_t) = x_t + \Delta t\,v_\theta(x_t, t) + o(\Delta t)$，其空间雅可比矩阵为 $I_d + \Delta t\,J_v(x_t, t) + o(\Delta t)$。设 $J_v(x_t, t)$ 的 $d$ 个复特征值为 $\lambda_1, \dots, \lambda_d$，则 $I_d + \Delta t\,J_v$ 的特征值为 $1 + \Delta t\,\lambda_i$。将行列式写为特征值连乘并展开 $\Delta t$ 的幂次：

$$
\det\big(I_d + \Delta t\,J_v\big) = \prod_{i=1}^d (1 + \Delta t\,\lambda_i) = 1 + \Delta t \sum_{i=1}^d \lambda_i + O(\Delta t^2) = 1 + \Delta t\,\operatorname{tr}(J_v) + O(\Delta t^2)
$$

代入单元 1A 的离散对数密度变量替换公式，并利用 $\ln(1 + u) = u + O(u^2)$：

$$
\ln p_{t+\Delta t}(x_{t+\Delta t}) - \ln p_t(x_t) = -\ln \big|\det\big(I_d + \Delta t\,J_v(x_t, t) + o(\Delta t)\big)\big| = -\Delta t\,\operatorname{tr}\big(J_v(x_t, t)\big) + O(\Delta t^2)
$$

两边同除以 $\Delta t$ 并取 $\Delta t \to 0$，即得**连续归一化流瞬时对数密度演化方程（Liouville 方程沿特征线的拉格朗日形式）**：

$$
\frac{d \ln p_t(x_t)}{dt} = -\operatorname{tr}\left(\frac{\partial v_\theta(x_t, t)}{\partial x_t}\right) = -\nabla_x \cdot v_\theta(x_t, t) \quad \Longrightarrow \quad \ln p_1(x_1) = \ln p_0(x_0) - \int_0^1 \nabla_x \cdot v_\theta(x_t, t)\,dt
$$

#### (3) Hutchinson 随机迹估计器：从 $d$ 次 VJP 进一步降至 $O(1)$ 单次 VJP
精确提取 $J_v \in \mathbb{R}^{d \times d}$ 的全部 $d$ 个对角元 $\sum_{i=1}^d e_i^\top J_v e_i$ 仍需对网络执行 $d$ 次反向传播（VJP）。引入满足零均值与单位协方差 $\mathbb{E}[\epsilon] = 0, \;\mathbb{E}[\epsilon \epsilon^\top] = I_d$ 的随机探针向量 $\epsilon \in \mathbb{R}^d$（工程首选各分量独立取 $\pm 1$ 的 **Rademacher 分布**，其对角项零方差，整体估计方差严小于标准高斯探针），由迹的循环置换律与期望线性性：

$$
\mathbb{E}_{\epsilon}\big[\epsilon^\top J_v(x_t, t)\,\epsilon\big] = \mathbb{E}_{\epsilon}\big[\operatorname{tr}\big(J_v(x_t, t)\,\epsilon \epsilon^\top\big)\big] = \operatorname{tr}\big(J_v(x_t, t)\,\mathbb{E}[\epsilon \epsilon^\top]\big) = \operatorname{tr}\big(J_v(x_t, t)\big)
$$

计算标量二次型 $\big(\epsilon^\top J_v(x_t, t)\big)\epsilon$ 时，先通过 **1 次反向 VJP** 算出向量 $\epsilon^\top J_v(x_t, t)$，再与 $\epsilon$ 做一次内积，即以与维度 $d$ 完全无关的 **$O(1)$ 单次反向传播**获得散度迹的无偏估计（FFJORD 机制）。

#### (4) 伴随灵敏度法（Adjoint Sensitivity Method）：$O(d)$ 恒定激活显存反向传播（下图右栏 ②）
设标量损失 $\mathcal{L}\big(x(1)\big)$ 仅依赖终点状态 $x(1) = x(0) + \int_0^1 v_\theta(x(t), t)\,dt$。定义**伴随状态（Adjoint State，即连续时间的反向激活梯度）** $a(t) \triangleq \left(\frac{\partial \mathcal{L}}{\partial x(t)}\right)^\top \in \mathbb{R}^d$。由多元链式法则连接 $t$ 与 $t + \Delta t$：

$$
a(t)^\top = a(t + \Delta t)^\top \frac{\partial x(t + \Delta t)}{\partial x(t)} = a(t + \Delta t)^\top \Big(I_d + \Delta t\,J_v\big(x(t), t\big) + o(\Delta t)\Big)
$$

移项除以 $\Delta t$ 并令 $\Delta t \to 0$，同时累加每个无穷小区间 $[t, t+dt]$ 内参数 $\theta$ 通过 $v_\theta(x(t), t)\,dt$ 对终点损失的链式贡献，得到逆向积分增广常微分方程组（从 $t = 1$ 逆向积分至 $t = 0$）：

$$
\frac{dx(t)}{dt} = v_\theta\big(x(t), t\big), \qquad \frac{da(t)}{dt} = -\left(a(t)^\top \frac{\partial v_\theta\big(x(t), t\big)}{\partial x(t)}\right)^\top, \qquad \frac{d\mathcal{L}}{d\theta} = \int_0^1 a(t)^\top \frac{\partial v_\theta\big(x(t), t\big)}{\partial \theta}\,dt
$$

前向传播时无需缓存任何中间时间步激活，仅保留终点 $x(1)$；反向传播时以 $[x(1), a(1)=\nabla_{x(1)}\mathcal{L}, 0]$ 为初值，沿 $t: 1 \to 0$ 同步逆向重算状态 $x(t)$、伴随向量 $a(t)$（一次对 $x$ 的 VJP）与参数梯度积分（一次对 $\theta$ 的 VJP），将时间维激活显存压缩至恒定 **$O(d)$**。

![Neural ODE 瞬时雅可比迹复杂度坍缩与伴随灵敏度法逆向重算漂移边界](assets/01D_neural_ode_trace_and_adjoint.png)

### 1.3 用法场景、选型判据与失效边界
- **核心应用落点**：① 不规则采样连续物理/生理动力学建模；② 现代扩散与流匹配模型在推理后评估精确对数似然（Bits-Per-Dimension, BPD）的唯一数学通道。
- **为什么纯最大似然训练 CNF 被现代 Diffusion / Flow Matching 取代**：
  1. **仿真训练算力墙（Simulation-Based Bottleneck）**：直接最大化 $\ln p_1(x_1)$ 训练 CNF 时，**每一次参数梯度更新**都必须在内循环串行调用上百步自适应 ODE 求解器执行前向与伴随逆向积分，且训练早期速度场剧烈振荡会使自适应步长急剧缩小，单步训练耗时高达普通前向网络的百倍以上；
  2. **耗散系统逆向重算数值不稳定性（上图右栏 ②）**：若前向动力学含耗散收缩项（如 $\dot{x} = -\lambda x, \lambda > 0$，特征值实部为负，前向指数稳定），沿 $t: 1 \to 0$ 逆向积分时时间微元变号（$dt < 0$），有效动态反转为主动发散的 $+\lambda x$，步长稍粗即产生指数级逆向轨迹漂移，直接污染伴随梯度（工程上若需精确梯度，常改用分段离散检查点 `Checkpointed ODE Solver` 替代纯连续逆向重构）。
  - **架构演进结论**：保留 CNF 优秀的**推理期连续 ODE 密度传输与自由网络架构**，但彻底抛弃训练期的内循环 ODE 积分，改用下文第 3、4 节的**免仿真（Simulation-Free）单时间步直接回归**——这就是现代扩散模型与 Flow Matching 诞生的直接动因。

---

## 2. Itô 随机微积分与 Fokker–Planck 方程：SDE 与概率流 ODE 大一统

### 2.1 设计意图（解决什么问题）
早期扩散模型分化为两条看似割裂的路线：一条是以 DDPM / SMLD 为代表的**离散马尔可夫加噪与随机朗之万反向采样**，另一条是以 DDIM 为代表的**确定性非马尔可夫跳步采样**。工程与理论上亟需回答三个核心问题：
1. 连续时间下向数据注入布朗噪声时，概率密度演化到底遵循什么偏微分方程？
2. **时间可逆性条件**：一个把多峰复杂数据分布 $p_0$ 抹平为各向同性高斯噪声 $p_1$ 的不可逆马尔可夫扩散过程，其严格逆时间随机过程是否存在？由什么量唯一决定？
3. **随机采样 vs 确定性采样的精确等价关系**：是否存在一条完全不含随机噪声的确定性常微分方程（ODE），在每一个时刻 $t \in [0, 1]$ 都与随机微分方程（SDE）演化出**一模一样的边缘概率密度 $p_t(x)$**？

### 2.2 核心机制与无跳步推导

#### (1) 前置符号定义与前向 Itô SDE
- $w_t \in \mathbb{R}^d$：标准 $d$ 维维纳过程（布朗运动），满足初值 $w_0 = 0$，且任意不重叠时间段增量独立服从高斯分布 $\Delta w_t = w_{t+\Delta t} - w_t \sim \mathcal{N}(0, \Delta t\,I_d)$；
- 前向加噪随机微分方程（$t: 0 \to 1$，$x_0 \sim p_0$ 为干净数据分布）：
  $$
  dx_t = f(x_t, t)\,dt + g(t)\,dw_t
  $$
  其中 $f(x_t, t) \in \mathbb{R}^d$ 为确定性**漂移系数（Drift）**，$g(t) \in \mathbb{R}_{\ge 0}$ 为标量**扩散系数（Diffusion Coefficient）**；
- $\Delta \phi(x) \triangleq \nabla_x \cdot \nabla_x \phi(x) = \sum_{i=1}^d \frac{\partial^2 \phi(x)}{\partial x_i^2}$：空间二阶拉普拉斯算子（Hessian 矩阵的迹）。

#### (2) Itô 二阶法则与 Fokker–Planck 方程无跳步推导
普通微积分中 $(dt)^2 = o(dt)$ 可忽略；但对布朗运动微元，因为 $\Delta w_t \sim \mathcal{N}(0, \Delta t\,I_d)$，其各分量的平方期望为 $\mathbb{E}[(\Delta w_t^{(i)})^2] = \Delta t$，方差为 $2(\Delta t)^2 = O(\Delta t^2)$！在均方极限 $\Delta t \to 0$ 下，**随机微元的二次变差收敛于确定性一阶时间微元**：

$$
dw_t\,dw_t^\top = dt\,I_d, \qquad dt\,dw_t = 0, \qquad (dt)^2 = 0
$$

将任意紧支集光滑测试函数 $\phi(x_t)$ 对 $x_t$ 展开至空间二阶泰勒级数，代入 $dx_t = f\,dt + g\,dw_t$ 并保留所有 $O(dt)$ 项，即得 **Itô 引理**：

$$
d\phi(x_t) = \nabla_x \phi(x_t)^\top dx_t + \frac{1}{2}\operatorname{tr}\Big(\nabla_x^2 \phi(x_t)\,dx_t dx_t^\top\Big) = \left[\nabla_x \phi(x_t)^\top f(x_t, t) + \frac{1}{2}g^2(t)\Delta \phi(x_t)\right]dt + g(t)\nabla_x \phi(x_t)^\top dw_t
$$

两边取关于粒子群体密度 $p_t(x)$ 与独立未来增量 $dw_t$ 的期望（随机项 $\mathbb{E}[\nabla_x\phi^\top dw_t] = 0$ 消去），左端为 $\mathbb{E}[\phi(x_t)]$ 的时间导数 $\int \phi(x)\frac{\partial p_t(x)}{\partial t}\,dx$；对右端第一项执行**一次分部积分**，对第二项执行**两次分部积分**（无穷远处 $p_t$ 及导数归零）：

$$
\int \phi(x)\frac{\partial p_t(x)}{\partial t}\,dx = \int \left[\nabla_x \phi^\top f p_t + \frac{1}{2}g^2 \Delta \phi \cdot p_t\right]dx = \int \phi(x)\left[-\nabla_x \cdot \big(f(x, t)p_t(x)\big) + \frac{1}{2}g^2(t)\Delta p_t(x)\right]dx
$$

因测试函数 $\phi(x)$ 任意，被积核必逐点相等，导出统治一切连续扩散过程的 **Fokker–Planck（前向 Kolmogorov）方程**：

$$
\frac{\partial p_t(x)}{\partial t} = -\nabla_x \cdot \big(f(x, t)p_t(x)\big) + \frac{1}{2}g^2(t)\Delta p_t(x)
$$

#### (3) 单行代数恒等式同时导出【概率流 ODE】与【逆时随机 SDE】（下图 ① & ②）
利用对数导数链式法则 $\nabla_x p_t(x) = p_t(x)\nabla_x \ln p_t(x)$，将拉普拉斯扩散项改写为携带**分数函数（Score Function，$\nabla_x \ln p_t(x)$）** 的散度通量：

$$
\Delta p_t(x) = \nabla_x \cdot \big(\nabla_x p_t(x)\big) = \nabla_x \cdot \big(p_t(x)\nabla_x \ln p_t(x)\big)
$$

将这一行恒等式按两种方式代入 Fokker–Planck 方程，立刻实现确定性流与随机逆过程的统一：

1. **导出确定性概率流 ODE（Probability Flow ODE，扩散项全额并入漂移）**：
   将 $+\frac{1}{2}g^2(t)\Delta p_t(x)$ 整项替换为 $+\nabla_x \cdot \big(\frac{1}{2}g^2(t)\nabla_x \ln p_t(x)\,p_t(x)\big)$ 并合并进散度号内：

   $$
   \frac{\partial p_t(x)}{\partial t} = -\nabla_x \cdot \left(\left[f(x, t) - \frac{1}{2}g^2(t)\nabla_x \ln p_t(x)\right]p_t(x)\right)
   $$

   上式正是无扩散项（$\tilde{g} \equiv 0$）的纯连续性方程（即第 1 节 CNF 的欧拉形式）！这意味着只需按如下**确定性常微分方程**从 $t = 1$ 逆向积分至 $t = 0$，其粒子群体在每一时刻 $t$ 的边缘分布 $p_t(x)$ 与原前向 SDE **严格全等**：

   $$
   dx_t = \left[f(x_t, t) - \frac{1}{2}g^2(t)\nabla_x \ln p_t(x_t)\right]dt \qquad (\text{Probability Flow ODE})
   $$

2. **导出 Anderson 逆时随机 SDE（Reverse-Time SDE，保留反转布朗噪声）**：
   设逆向时间坐标 $\tau \triangleq 1 - t \in [0, 1]$（$d\tau = -dt > 0$）。在逆时间轴 $\tau$ 上，带扩散系数 $g$ 的正向布朗注入会产生 $+\frac{1}{2}g^2 \Delta p$ 的熵膨胀项，换回原时间轴 $t$（$\frac{\partial}{\partial t} = -\frac{\partial}{\partial \tau}$）即对应 $-\frac{1}{2}g^2 \Delta p_t$。为使原 Fokker–Planck 方程右端凑出 $-\frac{1}{2}g^2 \Delta p_t$，做恒等拆分 $\frac{1}{2}g^2 \Delta p_t = g^2 \nabla_x \cdot (p_t \nabla_x \ln p_t) - \frac{1}{2}g^2 \Delta p_t$：

   $$
   \frac{\partial p_t(x)}{\partial t} = -\nabla_x \cdot \left(\left[f(x, t) - g^2(t)\nabla_x \ln p_t(x)\right]p_t(x)\right) - \frac{1}{2}g^2(t)\Delta p_t(x)
   $$

   换到逆时间演化（$t: 1 \to 0, \;dt < 0$，$d\bar{w}_t$ 为逆时独立维纳增量，方差 $|dt|$），立即读出 **Anderson (1982) 逆时随机微分方程**：

   $$
   dx_t = \left[f(x_t, t) - g^2(t)\nabla_x \ln p_t(x_t)\right]dt + g(t)\,d\bar{w}_t \qquad (\text{Reverse-Time SDE},\; dt < 0)
   $$

   - **系数 $\frac{1}{2}$ vs $1$ 的物理本质**：逆时 SDE 的分数牵引项是 $-g^2 \nabla_x \ln p_t$，恰好是概率流 ODE（$-\frac{1}{2}g^2 \nabla_x \ln p_t$）的**整整两倍**——其中前一半 $-\frac{1}{2}g^2 \nabla_x \ln p_t$ 负责执行从噪声流向数据峰值的确定性概率输运，后一半 $-\frac{1}{2}g^2 \nabla_x \ln p_t$ 专门用来抵消逆时布朗噪声 $g\,d\bar{w}_t$ 持续向外扩散造成的分布膨胀（构成零净漂移的瞬时朗之万平衡态）。

![Fokker-Planck 等价定理实测：逆时随机 SDE 与确定性概率流 ODE 单粒子轨迹及 10,000 粒子终点三峰密度完全重合验证](assets/01D_fokker_planck_sde_vs_pf_ode.png)

### 2.3 用法场景与采样器选型判据（PF-ODE vs 逆时 SDE）
**核心结论：训练阶段两者完全共享同一个分数/速度网络，零重新训练成本；仅在推理采样阶段按任务需求切换求解器：**

| 评估维度 | 确定性概率流 ODE（DDIM / DPM-Solver / Heun / Euler） | 逆时随机 SDE（Ancestral Sampling / Euler–Maruyama / EDM Stochastic Churn） |
| :--- | :--- | :--- |
| **少步快速生成（5–25 步 NFE）** | **绝对主力**：轨迹时间光滑（$C^\infty$），可直接套用二阶 Heun、多步 Adams 或指数积分器（DPM-Solver++），15–25 步即可收敛 | **不适用**：布朗运动处处不可导（阶数被锁死在强收敛 $O(\sqrt{\lvert\Delta t\rvert})$ / 弱收敛 $O(\lvert\Delta t\rvert)$），少步下残留明显颗粒噪声 |
| **精确潜空间反演与图像编辑** | **唯一选择**：由常微分方程解的唯一性（流线绝不交叉，见上图左栏蓝线），建立数据 $x_0 \leftrightarrow$ 噪声潜码 $x_1$ 的确定性双射，支持精准反演（Inversion）与插值 | **不可逆**：随机噪声淹没初始潜码信息（轨迹剧烈交叉，见上图左栏橙线），无法确定性重构原图 |
| **分数估计误差纠错与极限生成质量（50–200+ 步）** | **误差单向累积**：确定性积分无耗散遗忘机制，早期步的模型近似误差会原封不动带到终点 | **具备主动纠错优势**：多出的朗之万随机混洗项（$-\frac{1}{2}g^2\nabla\ln p_t dt + g d\bar{w}_t$）不断把偏离流形的点拉回高密度平衡区，步数充足时 FID 与高频纹理细节往往优于纯 ODE |
| **精确对数似然（BPD）评估** | **原生支持**：直接套用第 1 节 CNF 的 Hutchinson 散度迹公式积分出 $\ln p_0(x_0)$ | 仅能给出变分下界（ELBO），无法直接算精确似然 |

---

## 3. 去噪分数匹配（DSM）与 Tweedie 恒等式：免积分训练的数学支点

### 3.1 设计意图（解决什么问题）
第 2 节证明了：无论是跑确定性 PF-ODE 还是随机逆时 SDE，唯一未知的量只有各时刻的**边缘对数密度梯度（边缘分数）** $\nabla_{x_t}\ln p_t(x_t)$。但真实边缘密度是由全体未知数据分布卷积而成的积分：

$$
p_t(x_t) = \int p_{t \mid 0}(x_t \mid x_0)\,p_0(x_0)\,dx_0
$$

既无法解析积分出 $p_t(x_t)$，也绝不能像第 1 节 CNF 那样在训练内循环跑 ODE 积分去求它；若采用 Hyvärinen 显式分部积分分数匹配（ISM），又需要计算网络输出散度 $\nabla_x \cdot s_\theta(x_t, t)$，在高维空间每步训练开销高且易过拟合深层雅可比迹。

**去噪分数匹配（Denoising Score Matching, Vincent 2011）与 Tweedie 后验期望公式**的设计意图是：**绕开不可算的边缘密度 $p_t(x_t)$，利用单样本高斯条件转移核 $p_{t \mid 0}(x_t \mid x_0)$ 的闭合解析梯度，通过 $L^2$ 最小二乘条件期望正交投影定理，把学习全局边缘分数严格等价转化为单步“加噪—去噪”回归任务。**

### 3.2 核心机制与无跳步推导

#### (1) 线性高斯前向核一步跳变与 Tweedie 恒等式无跳步证明（下图左栏 ①）
几乎所有现代高斯扩散过程（VE、VP/DDPM、EDM）的前向线性 SDE $dx_t = f(t)x_t\,dt + g(t)\,dw_t$ 对固定起点 $x_0$ 积分后，其边际条件分布均为精确解析高斯核：

$$
p_{t \mid 0}(x_t \mid x_0) = \mathcal{N}\big(x_t;\,\alpha_t x_0,\,\sigma_t^2 I_d\big) \quad \Longleftrightarrow \quad x_t = \alpha_t x_0 + \sigma_t \epsilon, \quad \epsilon \sim \mathcal{N}(0, I_d)
$$

其中 $\alpha_t > 0$ 为信号缩放系数，$\sigma_t > 0$ 为噪声标准差（例如标准余弦 VP 调度取 $\alpha_t = \cos(\frac{\pi}{2}t),\,\sigma_t = \sin(\frac{\pi}{2}t)$，满足恒等方差 $\alpha_t^2 + \sigma_t^2 = 1$）。单样本条件对数密度关于 $x_t$ 的梯度 trivial 闭合可求：

$$
\nabla_{x_t} \ln p_{t \mid 0}(x_t \mid x_0) = \nabla_{x_t}\left(-\frac{\|x_t - \alpha_t x_0\|_2^2}{2\sigma_t^2} - \frac{d}{2}\ln(2\pi\sigma_t^2)\right) = -\frac{x_t - \alpha_t x_0}{\sigma_t^2} = -\frac{\epsilon}{\sigma_t}
$$

现在推导**边缘分数 $\nabla_{x_t}\ln p_t(x_t)$ 与条件分数的精确关系**（在积分号下求导并凑出贝叶斯后验 $p(x_0 \mid x_t) = \frac{p_0(x_0)p_{t \mid 0}(x_t \mid x_0)}{p_t(x_t)}$）：

$$
\begin{aligned}
\nabla_{x_t} \ln p_t(x_t) &= \frac{\nabla_{x_t} p_t(x_t)}{p_t(x_t)} = \frac{1}{p_t(x_t)} \int p_0(x_0)\,\nabla_{x_t} p_{t \mid 0}(x_t \mid x_0)\,dx_0 \\
&= \int \frac{p_0(x_0)\,p_{t \mid 0}(x_t \mid x_0)}{p_t(x_t)} \underbrace{\frac{\nabla_{x_t} p_{t \mid 0}(x_t \mid x_0)}{p_{t \mid 0}(x_t \mid x_0)}}_{\nabla_{x_t}\ln p_{t \mid 0}(x_t \mid x_0)}\,dx_0 = \mathbb{E}_{p(x_0 \mid x_t)}\Big[\nabla_{x_t} \ln p_{t \mid 0}(x_t \mid x_0)\Big]
\end{aligned}
$$

将 $\nabla_{x_t}\ln p_{t \mid 0}(x_t \mid x_0) = -\frac{x_t - \alpha_t x_0}{\sigma_t^2} = -\frac{\epsilon}{\sigma_t}$ 代入，直接得到统领现代扩散参数化的 **Tweedie 去噪分数恒等式**：

$$
\nabla_{x_t} \ln p_t(x_t) = \frac{\alpha_t \mathbb{E}[x_0 \mid x_t] - x_t}{\sigma_t^2} = -\frac{\mathbb{E}[\epsilon \mid x_t]}{\sigma_t}
$$

- **直观几何意义（下图左栏 ①）**：在加噪空间任一点 $x_t$ 处，全局边缘对数密度的最速上升方向 $\nabla_{x_t}\ln p_t(x_t)$，**严格指向以高斯似然为权重对所有可能干净样本加权平均得到的后验去噪质心 $\alpha_t \mathbb{E}[x_0 \mid x_t]$**，步长与噪声方差 $\sigma_t^2$ 成反比。
- **为什么单样本对最小二乘回归无偏收敛至全局分数（DSM 定理）**：
  对于任意随机变量对 $(X_t, Y)$，$L^2$ 均方误差泛函 $\mathbb{E}\big[\|h_\theta(X_t) - Y\|_2^2\big]$ 关于函数 $h_\theta(x_t)$ 的唯一全局极小解恰为条件期望 $h^*(x_t) = \mathbb{E}[Y \mid X_t = x_t]$（因为 $\mathbb{E}[\|h(X_t) - Y\|_2^2] = \mathbb{E}[\|h(X_t) - \mathbb{E}[Y \mid X_t]\|_2^2] + \mathbb{E}[\|Y - \mathbb{E}[Y \mid X_t]\|_2^2]$，交叉项恒为零！）。因此，训练时完全不需要知道全局 $p_t(x_t)$：只需随机抽取单条干净样本 $x_0 \sim p_0$、随机时刻 $t \sim \mathcal{U}(0, 1)$ 与高斯噪声 $\epsilon \sim \mathcal{N}(0, I_d)$，一步合成 $x_t = \alpha_t x_0 + \sigma_t \epsilon$，用单次前向回归单样本目标（$-\epsilon/\sigma_t$、$\epsilon$ 或 $x_0$），网络在收敛时自动逼近后验条件期望，进而给出精确边缘分数！

### 3.3 四种参数化（Score / $\epsilon$ / $x_0$ / $v$）的等价换算与端点奇异性选型边界
虽然代数上 $s_\theta(x_t, t)$、噪声预测 $\epsilon_\theta(x_t, t)$、干净数据预测 $\hat{x}_{0,\theta}(x_t, t)$ 与角度速度预测 $v_\theta(x_t, t) \triangleq \alpha_t \epsilon - \sigma_t x_0$（对应 $\alpha_t=\cos\phi_t, \sigma_t=\sin\phi_t$ 时的切向导数 $\frac{dx_t}{d\phi_t}$）可按 Tweedie 公式互相线性换算，但**有限容量神经网络在端点 $t \to 0$（低噪端 $\sigma_t \to 0$）与 $t \to 1$（纯噪端 $\alpha_t \to 0$）的数值条件数天差地别**：

| 网络直接输出目标 | 回归真值 | 与边缘分数 $\nabla_{x_t}\ln p_t$ 换算式 | 端点数值病态边界与现代架构选型判据 |
| :--- | :--- | :--- | :--- |
| **直接分数预测 $s_\theta$** | $-\frac{\epsilon}{\sigma_t}$ | $s_\theta(x_t, t)$ | **[已淘汰直接输出]** 当 $t \to 0$（$\sigma_t \to 0$）时目标范数按 $1/\sigma_t \to \infty$ 爆炸，网络输出动态范围失控（必须外挂 $1/\sigma_t$ 预条件缩放，如 EDM） |
| **噪声预测 $\epsilon$-pred** (DDPM / SD 1.5) | $\epsilon$ | $-\frac{\epsilon_\theta(x_t, t)}{\sigma_t}$ | 目标恒为单位方差 $\mathcal{O}(1)$；但**高噪端 $t \to 1$（$\alpha_t \to 0$）失效**：此时 $x_t \approx \epsilon$，网络只需恒等复读输入 $x_t$ 就能拿满低损失，反算 $\hat{x}_0 = (x_t - \sigma_t \epsilon_\theta)/\alpha_t$ 时微小的 $\epsilon_\theta$ 误差被除以 $\alpha_t \to 0$ 剧烈放大，导致全局构图与低频均值漂移 |
| **干净样本预测 $x_0$-pred** (EDM 内部基 / 一致性蒸馏) | $x_0$ | $\frac{\alpha_t \hat{x}_{0,\theta}(x_t, t) - x_t}{\sigma_t^2}$ | 高噪端稳定收敛至数据集全局均值 $\mathbb{E}[x_0]$；但**极低噪端 $t \to 0$（$\sigma_t \to 0$）高频梯度微弱**：此时 $x_t \approx x_0$，直接算 $\|x_0 - \hat{x}_{0,\theta}\|_2^2$ 对残余微小像素噪声不敏感，需配合 $\mathrm{SNR}(t)=\alpha_t^2/\sigma_t^2$ 加权 |
| **速度预测 $v$-pred / 流速度** (SD 2.1 $\to$ Flux / SD3 / Sora) | $\alpha_t \epsilon - \sigma_t x_0$（或直线流 $x_{\text{data}} - \epsilon$） | 由 $\hat{x}_0 = \alpha_t x_t - \sigma_t v_\theta$ 代入 | **[现代主流默认选型]** 在 $t \to 0$（$\alpha_t\to 1, \sigma_t\to 0$）自动退化为测高频噪声 $\epsilon$，在 $t \to 1$（$\alpha_t\to 0, \sigma_t\to 1$）自动退化为测全局图像 $-x_0$，两端目标范数全程稳定 $\mathcal{O}(1)$，彻底消除双端除零奇点！ |

---

## 4. 条件流匹配（Conditional Flow Matching / Rectified Flow）与路径曲率

### 4.1 设计意图（解决什么问题）
即便采用了概率流 ODE 与 $v$-prediction，传统扩散模型（DDPM / VP-SDE）依然背负着“必须由随机布朗扩散导出路径”的三项历史包袱：
1. **轨迹高度弯曲导致少步采样截断误差大（下图右栏 ②）**：余弦或指数方差保持调度 $x_t = \cos(\frac{\pi}{2}t)x_{\text{data}} + \sin(\frac{\pi}{2}t)\epsilon$ 在时间轴上是三角函数曲线（二阶导 $\frac{d^2 x_t}{dt^2} \neq 0$）。使用少步（如 3–8 步）一阶欧拉求解器积分时，每一步沿切线外冲飞出弯道，局部截断误差 $\frac{1}{2}\ddot{x}_t (\Delta t)^2$ 严重劣化生成质量。
2. **非零终端信噪比泄漏（Non-Zero Terminal SNR Leakage）**：真实高斯马尔可夫扩散在有限时间步 $T$ 内只能渐近趋于 $\mathcal{N}(0, I)$（传统线性 $\beta_t$ 调度在 $t=1$ 时仍残留 $\alpha_1 \approx 0.068 > 0$ 的原图低频均值信号）。训练时网络学会偷看残留均值，推理时却输入零均值纯高斯噪声，导致生成画面永远偏灰（无法生成极暗夜空或极亮纯白背景）。
3. **SDE 超参数调度强耦合**：$f(t)$、$g(t)$、$\beta_{\min/\max}$、离散时间步重加权彼此嵌套，迁移到新模态（高分辨率视频潜空间、3D 点云、语音流）需反复重调噪声表。

**条件流匹配（Conditional Flow Matching, Lipman et al. 2023）与矫正流（Rectified Flow, Liu et al. 2023）** 的设计意图是：**彻底抛弃前向随机 SDE 与高斯马尔可夫转移核假设，直接在噪声分布与数据分布之间按最优传输（Optimal Transport）铺设零曲率欧氏直线插值路径，使单对条件速度退化为与时间无关的常向量，从根源上消除终端信噪比泄漏并最小化少步 ODE 积分截断误差。**

### 4.2 核心机制与无跳步推导

> **重要前置约定警示（文献两套相反时间轴方向）**：
> 连续生成文献存在两套完全合法但方向相反的时间轴约定，阅读论文或审计代码时**第一步必须先确认 $t=0$ 与 $t=1$ 的定义**：
> - **最优传输 / Flow Matching 标准约定**（Lipman 2023, Rectified Flow）：$t = 0$ 为纯高斯噪声 $x_0 \sim p_0 = \mathcal{N}(0, I_d)$，$t = 1$ 为干净数据 $x_1 \sim p_1 = p_{\text{data}}$；生成推理从 **$t: 0 \to 1$ 正向积分**（`dt > 0`）。
> - **扩散对齐逆时约定**（Flux / SD3 部分实现及本文配图横轴）：$t = 0$ 为干净数据 $x_{\text{data}}$，$t = 1$ 为纯噪声 $\epsilon \sim \mathcal{N}(0, I_d)$，插值写为 $x_t = (1 - t)x_{\text{data}} + t\epsilon$，速度为 $\frac{dx_t}{dt} = \epsilon - x_{\text{data}}$；生成推理从 **$t: 1 \to 0$ 逆向积分**（`dt < 0`）。
> 下方推导采用最简洁的 **Flow Matching 标准正向约定（$t=0$ 噪声 $\to t=1$ 数据）**，两套公式仅差 $t \leftrightarrow 1 - t$ 与速度正负号。

#### (1) 最优传输直线条件路径与零终端泄漏
独立（或按耦合分布 $\pi(x_0, x_1)$）抽取噪声起点 $x_0 \sim \mathcal{N}(0, I_d)$ 与数据终点 $x_1 \sim p_{\text{data}}$，直接定义线性插值条件轨迹（注：若需为连续密度严格定义边界光滑核，可令 $p_t(x \mid x_1) = \mathcal{N}(x;\,t x_1, (1 - t)^2 I_d)$，其样本实现恰为下式）：

$$
x_t = (1 - t)x_0 + t x_1, \qquad t \in [0, 1]
$$

- 在 $t = 0$ 时，$x_0$ **精确等于**纯标准正态噪声（信噪比严格为 $0$，零信号泄漏）；在 $t = 1$ 时，$x_1$ **精确等于**真实数据样本。
- 对时间 $t$ 求一阶与二阶导数，得到单样本对的**条件速度向量 $u_t(x_t \mid x_0, x_1)$**：

  $$
  u_t(x_t \mid x_0, x_1) \triangleq \frac{dx_t}{dt} = x_1 - x_0, \qquad \frac{d^2 x_t}{dt^2} \equiv 0 \quad (\text{单对路径零曲率!})
  $$

#### (2) 条件流匹配（CFM）梯度等价定理无跳步证明
我们需要学习一个仅以当前位置 $x_t$ 和时刻 $t$ 为输入的神经网络速度场 $v_\theta(x_t, t)$（因为推理时不知道终点 $x_1$），使得按 $\frac{dx_t}{dt} = v_\theta(x_t, t)$ 推进能把边缘分布从 $p_0$ 精确输运到 $p_1$。

- **第一步：确认驱动真实边缘密度 $p_t(x)$ 演化的宏观边缘速度场 $u_t(x)$**。
  对任意光滑紧支测试函数 $\phi(x)$ 求 $\mathbb{E}[\phi(x_t)]$ 的时间导数，并应用条件期望全期望公式：

  $$
  \frac{d}{dt}\int \phi(x)p_t(x)\,dx = \frac{d}{dt}\mathbb{E}_{x_0, x_1}\big[\phi(x_t)\big] = \mathbb{E}_{x_0, x_1}\Big[\nabla_x \phi(x_t)^\top (x_1 - x_0)\Big] = \mathbb{E}_{x_t}\Big[\nabla_x \phi(x_t)^\top \underbrace{\mathbb{E}[x_1 - x_0 \mid x_t]}_{\triangleq u_t(x_t)}\Big]
  $$

  对最右端做一次分部积分，即得连续性方程 $\frac{\partial p_t(x)}{\partial t} + \nabla_x \cdot \big(p_t(x) u_t(x)\big) = 0$！这严格证明了：**宏观边缘速度场 $u_t(x) = \mathbb{E}[x_1 - x_0 \mid x_t = x]$ 精确生成边缘概率路径 $p_t(x)$**。

- **第二步：证明不可算的边缘流匹配损失 $\mathcal{L}_{\text{FM}}$ 与极简可算的条件流匹配损失 $\mathcal{L}_{\text{CFM}}$ 梯度逐点恒等**。
  理想边缘流匹配损失为 $\mathcal{L}_{\text{FM}}(\theta) = \mathbb{E}_{t, x_t}\big[\|v_\theta(x_t, t) - u_t(x_t)\|_2^2\big]$（其中 $u_t(x_t)$ 未知不可算）；实际训练采用的单样本对**条件流匹配损失**为：

  $$
  \mathcal{L}_{\text{CFM}}(\theta) = \mathbb{E}_{t \sim \mathcal{U}(0,1),\,(x_0, x_1)}\Big[\big\|v_\theta\big((1-t)x_0 + t x_1,\, t\big) - (x_1 - x_0)\big\|_2^2\Big]
  $$

  将两者的二范数平方同时展开，仅比较所有含参数 $\theta$ 的项：
  - 二次项均为 $\mathbb{E}_{t, x_t}\big[\|v_\theta(x_t, t)\|_2^2\big]$，完全相同；
  - 交叉项：由重期望定律（Law of Iterated Expectations），因 $v_\theta(x_t, t)$ 在给定 $x_t$ 下为确定性向量，可直接提出内层条件期望：

    $$
    \mathbb{E}_{t, x_0, x_1}\Big[v_\theta(x_t, t)^\top (x_1 - x_0)\Big] = \mathbb{E}_{t, x_t}\Big[v_\theta(x_t, t)^\top \mathbb{E}\big[x_1 - x_0 \mid x_t\big]\Big] = \mathbb{E}_{t, x_t}\Big[v_\theta(x_t, t)^\top u_t(x_t)\Big]
    $$

  两式的含 $\theta$ 项一字不差（仅相差一个与 $\theta$ 完全无关的条件方差常数 $C = \mathbb{E}[\|x_1 - x_0\|_2^2 - \|u_t(x_t)\|_2^2]$），两边对 $\theta$ 求梯度立即证毕：

  $$
  \nabla_\theta \mathcal{L}_{\text{CFM}}(\theta) \equiv \nabla_\theta \mathcal{L}_{\text{FM}}(\theta)
  $$

#### (3) 独立配对交叉弯曲 vs Reflow 直化与最优传输耦合（下图右栏 ②）
- **为什么独立采样 $(x_0, x_1) \sim p_0 \otimes p_1$ 学出的宏观 ODE 流线仍会有轻微弯曲**：
  虽然单对插值 $x_t = (1-t)x_0 + t x_1$ 是绝对直线，但当随机独立配对时，来自不同起点与不同数据模态的两条直线会在中间某时空点 $(x_t, t)$ 发生交叉。由于确定性 ODE 向量场在单点 $(x_t, t)$ 只能输出**唯一**速度 $u_t(x_t) = \mathbb{E}[x_1 - x_0 \mid x_t]$（对交叉路径求平均），宏观粒子到达交叉区前会自动偏转绕开（保证 ODE 解唯一且不交叉），从而重新引入一定的路径曲率。
- **消除残余曲率的两种工程武器**：
  1. **Minibatch OT Coupling（小批量最优传输预配对）**：在训练每个 Batch 内，先用 Sinkhorn 或匈牙利算法求解噪声点集 $\{x_0^{(i)}\}$ 与数据点集 $\{x_1^{(j)}\}$ 之间最小化欧氏平方距离 $\sum \|x_1 - x_0\|_2^2$ 的配对——由最优传输循环单调性定理，2-Wasserstein 最优配对连线在空间中**绝不交叉**；
  2. **Reflow（重流直化，Rectified Flow 核心机制）**：用第一轮训好的确定性流模型从噪声 $x_0$ 积分生成确定性配对终点 $\hat{x}_1 = \Phi_\theta(x_0)$（因为 $\Phi_\theta$ 是 ODE 解映射，其首尾连线交叉度大幅降低），再以 $(x_0, \hat{x}_1)$ 作为新端点对做第二轮直线流匹配（2-Rectified Flow），即可把边缘轨迹彻底拉直，实现 **1–2 步高质量生成**。

![Tweedie 后验去噪质心几何与弯曲 VP-扩散 vs 直线插值 Flow Matching 少步欧拉截断误差对比](assets/01D_tweedie_and_flow_matching_curvature.png)

### 4.3 现代架构落点与 LLM 代码三大静默 Bug 审计

- **现代工业界统治级落点**：2024–2026 年新一代多模态基础生成架构已全面从传统 DDPM 切换至 **Flow Matching / Rectified Flow + DiT（Diffusion Transformer）**：图像生成（**Flux.1 / Flux.2、Stable Diffusion 3 / 3.5**）、视频生成（**Sora、Wan 2.1、HunyuanVideo、Movie Gen**）、端到端语音合成（**F5-TTS、CosyVoice 2、Voicebox**）。
- **高维时间采样调度技巧（Logit-Normal Time Sampling）**：在图像/视频等高维潜空间中，$t \approx 0$ 与 $t \approx 1$ 两端的条件目标几乎退化为局部线性微调，真正决定全局语义分岔的最难区间集中在中间段 $t \in [0.3, 0.7]$。因此 SD3 / Flux 训练时不再使用均匀分布 $t \sim \mathcal{U}(0, 1)$，而是从正态分布采样 $u \sim \mathcal{N}(m, s^2)$ 后经 Sigmoid 映射 $t = \sigma(u)$（**Logit-Normal 分布**），将算力集中投向中段高曲率分岔区（并对高分辨率图像引入分辨率依赖的时间偏移 Shift，因为像素越多同噪声幅度下的有效信噪比越高）。

#### LLM 生成代码的三大高频静默 Bug（完全不报错，但生成纯噪点或似然卡死）

1. **[头号重灾区] $t=0 \leftrightarrow t=1$ 时间约定混搭导致欧拉积分反跑**：
   - **错误现场**：LLM 在写训练损失时抄了 SD3/扩散逆时约定 `x_t = (1 - t) * x_data + t * noise` 且回归 `target = noise - x_data`（注意此约定下 $t=1$ 是噪声，$t=0$ 是数据，速度 $\frac{dx_t}{dt} = \epsilon - x_{\text{data}}$ 指向**噪声**方向！）；但在写推理采样器时却抄了 Lipman 正向约定，从纯噪声出发执行 `x = x + (1.0 / steps) * model(x, t)`（`dt > 0`）！结果每一步都往噪声方向继续狂奔，输出全屏高幅彩色雪花噪点，且全程无任何 NaN 或维度报错。
   - **审计铁律**：用极小恒等测试手算核对更新方向——
     - 若 $x_t = (1-t)x_{\text{noise}} + t x_{\text{data}}$（$t: 0 \to 1$ 生成），则 $v = x_{\text{data}} - x_{\text{noise}}$，推理必须满足 $x_{t+\Delta t} = x_t + |\Delta t|\,v_\theta(x_t, t)$（当 $|\Delta t|=1$ 一步到位时，$x_{\text{noise}} + (x_{\text{data}} - x_{\text{noise}}) = x_{\text{data}}$ 精确还原！）；
     - 若 $x_t = (1-t)x_{\text{data}} + t x_{\text{noise}}$（$t: 1 \to 0$ 生成），则 $v = x_{\text{noise}} - x_{\text{data}}$，推理必须满足 $x_{t-|\Delta t|} = x_t - |\Delta t|\,v_\theta(x_t, t)$！

2. **欧拉采样时间栅格 `linspace(0, 1, steps)` 步长失配与末步越界 Bug**：
   - **错误现场**：LLM 常写出 `ts = torch.linspace(0.0, 1.0, steps)`，然后循环 `for t in ts: x = x + (1.0 / steps) * model(x, t)`。当 `steps = 4` 时，`linspace(0, 1, 4)` 生成 `[0.0, 0.333, 0.667, 1.0]`：前三个点之间的真实间隔是 `1/3 = 0.333`，乘以 `1/4 = 0.25` 导致步长严重缩水；最后一次还在终点 `t = 1.0`（数据流形奇异边界）多走了一步 `0.25 * v(x, 1.0)` 直接冲出数据流形！
   - **正确契约**：`steps` 步积分必须构造 **`steps + 1` 个栅格端点** `ts = torch.linspace(0.0, 1.0, steps + 1)`，循环 `for i in range(steps): dt = ts[i + 1] - ts[i]; x = x + dt * model(x, ts[i])`，保证 $\sum_{i=0}^{\text{steps}-1} dt = 1.0$ 分毫不差且绝不在终点 $t=1.0$ 多算虚步。

3. **PF-ODE / CNF 精确似然积分时在时间步内重采样 Hutchinson 探针 $\epsilon$**：
   - **错误现场**：调用自适应步长求解器（如 `torchdiffeq.odeint` 的 `dopri5`）积分 $\frac{d\ln p_t}{dt} = -\epsilon^\top J_v(x_t, t)\epsilon$ 时，在 ODE 右端函数 `ode_func(t, state)` 内部每次调用都写 `eps = torch.randint_like(x, 0, 2) * 2 - 1`（或未执行 `model.eval()` 关闭 Dropout）。
   - **后果与修复**：自适应 RK45 求解器依赖对同一区间多次评估右端函数的差值来估计局部截断误差；若每次调用随机刷新 $\epsilon$，右端函数在数学上不再是时间与状态的确定性 Lipschitz 连续函数，误差估计器会误判曲率无穷大，导致自适应步长无限折半坍缩（`dt -> 1e-12`）直至超时崩溃。**修复契约**：必须在调用 `odeint` **之前**采样并冻结同一组 Rademacher 探针 $\epsilon$，并在整个 ODE 轨迹积分期间全程复用该固定 $\epsilon$ 且强制 `model.eval()`。

---

## 5. 模块 1（单元 1A–1D）第一性原理全局闭环总表

至此，**模块 1（深度学习的现代数学与动力学地基）** 四个单元已形成严密闭环。后续模块 2–7 的所有现代架构与算法，均是以下四条底层守恒律与算子在特定工程约束下的实例化：

| 单元 | 核心矛盾与物理/几何问题 | 第一性原理核心算子 / 恒等式 | 决定的现代架构与工程选型 |
| :--- | :--- | :--- | :--- |
| **单元 1A**<br>损失、体积与散度 | 单点回归塌缩多峰均值；离散空间映射体积畸变；互不相交流形上 KL/JS 梯度失明 | 指数族负对数似然 $-\ln p_\theta(y \mid x)$；雅可比体积补偿 $-\ln\lvert\det J\rvert$；Wasserstein 最优传输 vs 多尺度高斯平滑分数场 | 多模态输出禁用单步 MSE；RLHF 用逆向 KL 保精准、预训练用正向 KL 保覆盖；生成式建模转向多尺度平滑与 OT 传输 |
| **单元 1B**<br>谱、自动微分与数值稳定 | 高维矩阵压缩准则；激活显存随层深爆炸；不可导采样期望求导；低精度浮点上溢与消减 | SVD 与激活感知白化投影；Wengert 磁带 VJP、`+=` 扇出累加、$\sqrt{L}$ 重算与 Pearlmutter $Hv$ 折叠；重参数化 vs REINFORCE 基线；Online Softmax 递推 | LoRA / AWQ 量化；大模型 Activation Checkpointing；VAE 低方差重参数化 vs 离散 Token RL（PPO/GRPO）；**FlashAttention** 物理基石 |
| **单元 1C**<br>潜变量、互信息与采样 | 连续高维互信息不可算；隐变量边缘积分不可解；长序列异策略重要性权重方差指数爆炸 | 最大熵对数配分函数凸性 $\nabla_\eta^2 A = \operatorname{Cov} \succeq 0$；InfoNCE 下界 $\ln K - \mathcal{L}$；**无近似 ELBO 恒等式**；IS 方差爆炸与 Langevin 分数攀爬 | CLIP vs 小 Batch **SigLIP**；VAE 后验坍缩根治；长序列 RL 拒绝序列级连乘 IS，强制采用 Token 级 PPO 裁剪与在线探索 |
| **单元 1D**<br>连续动力学与生成流大一统 | 离散流 $O(d^3)$ 行列式与仿真训练慢；随机 SDE 与确定性 ODE 割裂；传统扩散轨迹弯曲与终端泄漏 | 瞬时迹坍缩 $\frac{d\ln p_t}{dt} = -\nabla\cdot v_\theta$；**Fokker–Planck** 统一逆时 SDE 与 PF-ODE；**Tweedie 恒等式**；**CFM 直线流梯度等价定理** | 自由架构 DiT/U-Net；少步反演选 PF-ODE、高步纠错选逆时 SDE；**Flux / SD3 / Sora / F5-TTS** 全面统一于直线 **Flow Matching** |
