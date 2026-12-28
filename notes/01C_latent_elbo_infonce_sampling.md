# 单元 1C 深度精讲：指数族与对比互信息（InfoNCE / SigLIP）、潜变量 ELBO 恒等式及蒙特卡洛采样边界

> 对应原书范围：`Dive-into-Deep-Learning-pytorch.pdf` (2026 版) p.2444–2465 (指数族) + p.2521–2530 (潜变量 EM 与 ELBO) + p.2752–2776 (互信息估计与 InfoNCE)；`Bishop (2023)` Ch 14.1–14.3 (p.445–470，重要性采样与 Langevin 动力学)
>
> **本单元核心目标**：从概率推断与统计物理第一性原理出发，逐层拆通支撑现代跨模态检索、潜空间生成与强化学习后训练的 **4 条底层数学桥梁**：
> 1. 为什么分类 `Softmax`、能量模型以及 RLHF 最优策略 $\pi^*(y\mid x) \propto \pi_{\text{ref}}(y\mid x)\exp(r/\beta)$ 全部具有指数形式？对数配分函数 $A(\eta)$ 的一阶导与二阶导如何直接证明交叉熵关于末层 Logits 永远是全局凸函数？
> 2. 跨模态对比学习（`InfoNCE`）如何通过“1 正例对 $K-1$ 负例”多分类交叉熵间接逼近点态互信息 $\ln \frac{p(y\mid x)}{p(y)}$ 并导出下界 $I(X;Y) \ge \ln K - \mathcal{L}_{\text{InfoNCE}}$？为什么小批量受制于 $\ln K$ 饱和上限，而 `SigLIP` 的成对 Sigmoid 公式能彻底解除全局分母耦合？
> 3. 无需借助抽象的 Jensen 不等式，如何用三行贝叶斯恒等式直接拆出潜变量证据下界（`ELBO`）与真实后验间隙？高斯 `VAE` 的闭式 KL 惩罚项如何防止潜空间坍缩为空洞脉冲，以及为何过强的解码器会诱发“后验坍缩”？
> 4. 在长思维链强化学习（`PPO / GRPO`）中，为何整条序列连乘的重要性采样权重方差会随长度 $T$ 按 $(1+\delta)^T - 1$ 呈指数级发散？无配分函数的朗之万采样（`Langevin Dynamics`）为何必须配比 $\sqrt{2\eta}$ 而非 $\eta$ 的高斯噪声才能收敛至真实目标分布？

---

## 1. 指数族最大熵起源与对比学习互信息下界（`InfoNCE` $\to$ `SigLIP`）

### 1.1 设计意图（为何统一采用指数映射，以及如何绕开未知高维密度最大化互信息）

- **指数族分布的设计意图**：在仅知晓有限观测特征经验均值约束的前提下，构造**不掺入任何额外人为主观假设（香农熵最大）且负对数似然对输出打分保证全局严格凸**的唯一概率分布形式。
- **对比互信息下界（`InfoNCE` 与 `SigLIP`）的设计意图**：在图文对齐（CLIP）或向量检索（Embedding）中，直接生成重建像素/词元会把容量浪费在低级背景细节上，而直接计算高维连续变量的互信息 $I(X; Y) = \mathbb{E}[\ln \frac{p(y\mid x)}{p(y)}]$ 又因真实密度未知而不可行。`InfoNCE` 的设计意图是**将不可算的连续密度比估计转化为一道“从 1 个配对正例与 $K-1$ 个随机负例中指认搭档”的多分类交叉熵代理任务**；而 `SigLIP` 的设计意图则是进一步**将全局 $K$ 选 1 归一化拆解为样本对独立的二元逻辑回归，解除小批量 $\ln K$ 饱和上限与多卡全局分母同步开销**。

### 1.2 核心机制与关键推导桥梁

#### (1) 最大熵原理导出指数族与对数配分函数全局凸性（下图左栏 ①）

假设我们对未知分布 $p(y)$ 仅掌握特征统计量 $T(y) \in \mathbb{R}^m$ 的经验期望约束 $\int p(y) T(y)\,dy = \mu$（外加总概率归一化约束 $\int p(y)\,dy = 1$）。为保证模型不掺入观测数据之外的任何人为偏见，按统计力学**最大熵原理**最大化香农熵 $-\int p(y)\ln p(y)\,dy$。构造引入乘子 $\lambda_0 \in \mathbb{R}$ 与自然参数向量 $\eta \in \mathbb{R}^m$ 的拉格朗日泛函：

$$
\mathcal{J}[p] = -\int p(y)\ln p(y)\,dy + \lambda_0\left(\int p(y)\,dy - 1\right) + \eta^\top\left(\int p(y)T(y)\,dy - \mu\right)
$$

对特定点处的密度值 $p(y)$ 求变分偏导并令其为零：

$$
\frac{\delta \mathcal{J}}{\delta p(y)} = -\ln p(y) - 1 + \lambda_0 + \eta^\top T(y) = 0 \quad \Longrightarrow \quad p(y) = \exp(\lambda_0 - 1)\,\exp\big(\eta^\top T(y)\big)
$$

引入基准测度 $h(y)$ 并将前方的归一化常数写进指数内部，即唯一解出**指数族分布**（Exponential Family）标准形式：

$$
p_\eta(y) = h(y)\exp\big(\eta^\top T(y) - A(\eta)\big), \qquad \text{其中 } A(\eta) = \ln \int h(y)\exp\big(\eta^\top T(y)\big)\,dy
$$

此处的 $\eta$ 在神经网络中正是末层输出的未归一化打分向量（**Logits**），$A(\eta)$ 则是保证总概率恒为 `1` 的**对数配分函数**（离散 $K$ 分类下令 $T(y)$ 为 One-hot 向量，$A(\eta) = \ln \sum_{k=1}^K e^{\eta_k}$ 即为 `LogSumExp`）。直接对 $A(\eta)$ 关于 $\eta$ 求一阶与二阶导数（记配分分母 $Z(\eta) = \int h(y)e^{\eta^\top T(y)}\,dy$）：

- **一阶导生成预测期望**：

$$
\nabla_\eta A(\eta) = \frac{1}{Z(\eta)}\int T(y)\,h(y)e^{\eta^\top T(y)}\,dy = \int T(y)\,p_\eta(y)\,dy = \mathbb{E}_{p_\eta}[T(y)]
$$

  这解释了为何所有指数族分布的负对数似然损失 $-\ln p_\eta(y) = A(\eta) - \eta^\top T(y) - \ln h(y)$ 关于末层打分 $\eta$ 的梯度恒等于极其简洁的 **“模型预测期望减去真实观测统计量”** $\mathbb{E}_{p_\eta}[T(y)] - T(y)$（分类交叉熵即 $\hat{p} - y_{\text{one-hot}}$）。
- **二阶导恒等于协方差矩阵（全局凸性根源）**：对上式再求一次导数（商法则），直接化简为特征统计量的协方差矩阵：

$$
\nabla_\eta^2 A(\eta) = \mathbb{E}_{p_\eta}\big[T(y)T(y)^\top\big] - \mathbb{E}_{p_\eta}[T(y)]\,\mathbb{E}_{p_\eta}[T(y)]^\top = \operatorname{Cov}_{p_\eta}\big[T(y)\big] \succeq 0
$$

  由于任何随机向量的协方差矩阵恒为半正定矩阵（$\succeq 0$），**负对数似然损失关于末层打分 $\eta$ 永远是全局凸函数**（下图左栏 ① 蓝线曲率恒非负），在输出层绝不存在局部极小值或梯度饱和平坦区。

#### (2) `InfoNCE` 三步完整推导：如何绕开未知密度算出互信息下界？（下图右栏 ②）

既然无法直接求 $p(y \mid x)$ 与 $p(y)$，`InfoNCE` 构造了一道 **“从 $K$ 个候选中指认唯一真搭档”** 的代理分类题：给定锚点 $x$，从真实配对条件分布 $p(y \mid x)$ 抽取 `$1$` 个正例（不妨记为 $y_1$），并从全局无关边缘分布 $p(y)$ 独立抽取 `$K - 1$` 个负例 $y_2, \dots, y_K$。

1. **第一步 —— 求出该指认任务的真实贝叶斯最优打分函数**：
   在给定锚点 $x$ 和打乱顺序的 $K$ 个候选样本 $\{y_1, \dots, y_K\}$ 后，“第 $i$ 个候选恰好是那个采自 $p(y \mid x)$ 的正例、其余 $K-1$ 个全采自 $p(y)$”这一事件的条件概率，按贝叶斯公式（分子分母同除以全独立乘积 $\prod_{m=1}^K p(y_m)$）严格等于：

$$
P(\text{正例为 } i \mid x, y_{1:K}) = \frac{p(y_i \mid x)\prod_{j \neq i} p(y_j)}{\sum_{k=1}^K p(y_k \mid x)\prod_{j \neq k} p(y_j)} = \frac{\frac{p(y_i \mid x)}{p(y_i)}}{\sum_{k=1}^K \frac{p(y_k \mid x)}{p(y_k)}}
$$

   用双塔神经网络输出相似度打分 $s_\theta(x, y) = \frac{\hat{u}_\theta(x)^\top \hat{v}_\theta(y)}{\tau}$ 并代入 $K$ 分类 `Softmax` 交叉熵损失：

$$
\mathcal{L}_{\text{InfoNCE}}(\theta) = \mathbb{E}\left[ -\ln \frac{\exp\big(s_\theta(x, y_1)\big)}{\exp\big(s_\theta(x, y_1)\big) + \sum_{j=2}^{K} \exp\big(s_\theta(x, y_j)\big)} \right]
$$

   对比上面两式的分式结构立刻看出：当分类交叉熵取全局最小值时，$\exp(s^*(x, y))$ 必然正比于密度比 $\frac{p(y \mid x)}{p(y)}$ —— 即**最优打分网络学出的物理量正是点态互信息** $s^*(x, y) = \ln \frac{p(y \mid x)}{p(y)} + c(x)$。

2. **第二步 —— 导出互信息变分下界 $I(X; Y) \ge \ln K - \mathcal{L}_{\text{InfoNCE}}(\theta)$**：
   对任意参数 $\theta$，模型交叉熵必然不低于贝叶斯最优打分 $s^*$ 的交叉熵；将 $\exp(s^*(x, y)) \propto \frac{p(y \mid x)}{p(y)}$ 代入并把分子移至分母，同时注意到负例 $y_j \sim p(y)$ 的密度比期望恒等于 `1`（$\mathbb{E}_{p(y)}\!\left[\frac{p(y \mid x)}{p(y)}\right] = \int p(y \mid x)\,dy = 1$）：

$$
\begin{aligned}
\mathcal{L}_{\text{InfoNCE}}(\theta) \ge \mathcal{L}_{\text{InfoNCE}}(s^*) &= \mathbb{E}\left[ \ln \left( 1 + \frac{p(y_1)}{p(y_1 \mid x)} \sum_{j=2}^{K} \frac{p(y_j \mid x)}{p(y_j)} \right) \right] \\
&\approx \mathbb{E}\left[ \ln \left( 1 + (K - 1)\frac{p(y_1)}{p(y_1 \mid x)} \right) \right] \\
&\ge \mathbb{E}\left[ \ln \left( K \frac{p(y_1)}{p(y_1 \mid x)} \right) \right] \quad \Big(\text{当正例显著优于随机，即 } \frac{p(y_1 \mid x)}{p(y_1)} \ge 1 \text{ 时 } 1 \ge \frac{p(y_1)}{p(y_1 \mid x)}\Big) \\
&= \ln K - \mathbb{E}_{P_{XY}}\!\left[ \ln \frac{p(y_1 \mid x)}{p(y_1)} \right] = \ln K - I(X; Y)
\end{aligned}
$$

   移项即得著名的 `InfoNCE` 互信息下界（更严格的多样本变分证明对任意参数均严格成立）：

$$
I(X; Y) \ge \ln K - \mathcal{L}_{\text{InfoNCE}}(\theta)
$$

![指数族对数配分函数凸性几何与 InfoNCE 互信息下界的 ln K 饱和天花板实测](assets/01C_exp_family_and_infonce.png)

#### (3) $\ln K$ 饱和上限与 `SigLIP` 成对 Sigmoid 解耦机制（上图右栏 ②）

- **小批量下的 $\ln K$ 饱和瓶颈**：因为交叉熵损失非负（$\mathcal{L}_{\text{InfoNCE}} \ge 0$），上式右端能表征的互信息最高不超过 **$\ln K$**。若单卡批量仅为 $K = 32$，则 $\ln 32 \approx 3.47\;\text{nats}$（仅约 5 比特信息：从 32 张随机图片里挑出唯一沾边的那张极容易，模型只需看一眼主色调就能把损失压近 `0`，无需分辨细粒度物体关系）。这迫使原版 CLIP 必须跨数百张 GPU 同步拼接 $K = 32,768$ 的全局大批量以抬高 $\ln K$ 并提供充足困难负例。
- **`SigLIP`（Sigmoid Loss for Language Image Pre-Training）的公式级解耦**：
  `SigLIP` 彻底取消了跨全批次求全局分母的 $K$-way `Softmax`，改为对批次 $B$ 内每一对图文组合 $(i, j)$ 独立执行**二元逻辑回归**（令配对正例标签 $z_{ij} = +1$，非配对负例标签 $z_{ij} = -1$，引入可学习温度 $t$ 与**全局标量偏置 $b$**）：

$$
\mathcal{L}_{\text{SigLIP}} = \frac{1}{B} \sum_{i=1}^{B} \sum_{j=1}^{B} \ln \Big( 1 + \exp\big( -z_{ij} (t \cdot \hat{u}_i^\top \hat{v}_j + b) \big) \Big)
$$

  - **两项核心工程优势**：① 每个样本对独立算 Sigmoid，无需跨全集群同步全局 `Softmax` 分母，在小批量（如 $B = 256 \sim 512$）与超大批量下均无 $\ln K$ 天花板锁死问题；② **关键初始化细节**：在 $B \times B$ 矩阵中，只有 $B$ 个正样本对，却有 $B(B-1)$ 个负样本对（正负比例悬殊达 $1 : B$）。若偏置 $b$ 初始化为 `0`，第 1 步训练将被海量负例产生的大梯度主导；因此 `SigLIP` **必须将偏置初始化为显著负值（如 $b_0 = -10$）**，使初始预测天然偏向“不匹配”，保持起始步正负梯度均衡。

---

## 2. 潜变量模型与证据下界（`ELBO`）三步无近似恒等式

### 2.1 设计意图：绕开不可积边缘似然积分同步训练生成与推断网络

- **设计意图**：引入低维连续潜变量 $z \in \mathbb{R}^d$（先验 $p(z) = \mathcal{N}(0, I_d)$）经解码器网络 $p_\theta(x \mid z)$ 生成高维数据 $x$ 时，直接最大似然所需的边缘积分 $p_\theta(x) = \int p_\theta(x \mid z)p(z)\,dz$ 与真实后验 $p_\theta(z \mid x) = \frac{p_\theta(x \mid z)p(z)}{p_\theta(x)}$ 因同一高维积分分母而双双无法解析计算。**变分证据下界（`ELBO` / `VAE`）的设计意图**，是引入一个共享权重的可学习编码器网络 $q_\phi(z \mid x)$ 充当近似后验，构造出一个完全绕开边缘积分的可微目标函数——使得**推高该目标下界在数学上同步达成“最大化数据生成似然”与“迫使编码器逼近真实后验”两项任务**。

### 2.2 无需 Jensen 不等式的三步恒等式拆分与闭式高斯 KL 几何

因为真实对数似然 $\ln p_\theta(x)$ 与潜变量 $z$ 无关，对其关于任意分布 $q_\phi(z \mid x)$ 求期望值保持不变；将贝叶斯公式 $p_\theta(x) = \frac{p_\theta(x \mid z)p(z)}{p_\theta(z \mid x)}$ 代入对数内，并在分子分母同乘 $q_\phi(z \mid x)$，直接拆解为**严格等号成立的三项恒等式**：

$$
\begin{aligned}
\ln p_\theta(x) &= \mathbb{E}_{z \sim q_\phi(z \mid x)}\left[ \ln \left( \frac{p_\theta(x \mid z)\,p(z)}{q_\phi(z \mid x)} \cdot \frac{q_\phi(z \mid x)}{p_\theta(z \mid x)} \right) \right] \\
&= \underbrace{\mathbb{E}_{z \sim q_\phi(z \mid x)}\big[\ln p_\theta(x \mid z)\big] - D_{\text{KL}}\big(q_\phi(z \mid x) \,\Vert\, p(z)\big)}_{\operatorname{ELBO}(\theta, \phi; x)\text{：证据下界（两项均可直接计算）}} + \underbrace{D_{\text{KL}}\big(q_\phi(z \mid x) \,\Vert\, p_\theta(z \mid x)\big)}_{\text{后验近似间隙（不可直接计算，但恒 }\ge\, 0\text{）}}
\end{aligned}
$$

对照**下图左栏 ①**，这一行等式把潜变量推断的全部几何机理交代得一清二楚：

1. **为什么推高 `ELBO` 能自动逼出真实后验？**
   因为最右侧的 KL 散度恒非负，所以 $\operatorname{ELBO} \le \ln p_\theta(x)$ 恒成立；当固定解码器 $\theta$ 优化编码器 $\phi$ 时，等式最左端的 $\ln p_\theta(x)$ 是与 $\phi$ 无关的固定顶棚——**每把可算的 `ELBO` 向上推高 1 个单位，不可算的后验近似间隙 $D_{\text{KL}}(q_\phi \Vert p_\theta)$ 就被迫等量缩小 1 个单位**（若在简单模型中能直接令 $q = p_\theta(z \mid x)$ 使该间隙归零，即为经典 **EM 算法**的 E 步）。
2. **`ELBO` 内部两项的几何拉锯与高斯闭式 KL 公式（下图右栏 ② 左半）**：
   设编码器对样本 $x$ 输出对角高斯均值 $\mu_\phi(x) \in \mathbb{R}^d$ 与对数方差 $\ln \sigma_\phi^2(x) \in \mathbb{R}^d$：
   - **第一项（重构保真项）** $\mathbb{E}_{q_\phi}[\ln p_\theta(x \mid z)]$：通过单元 1B 的重参数化 $z = \mu_\phi(x) + \sigma_\phi(x) \odot \epsilon$（$\epsilon \sim \mathcal{N}(0, I_d)$）单样本回传梯度，迫使不同输入图片在潜空间拥有互不重叠的编码位置以精确还原原图；
   - **第二项（先验铺满正则项）** $-D_{\text{KL}}\big(\mathcal{N}(\mu, \operatorname{diag}(\sigma^2)) \Vert \mathcal{N}(0, I_d)\big)$：两个高斯分布的 KL 散度无需蒙特卡洛采样，具有精确解析闭式解：

$$
D_{\text{KL}}\big(q_\phi(z \mid x) \,\Vert\, \mathcal{N}(0, I_d)\big) = \frac{1}{2} \sum_{j=1}^{d} \Big( \mu_j^2 + \sigma_j^2 - 1 - \ln \sigma_j^2 \Big)
$$

   - **看清公式里每一项的物理防线**：$\mu_j^2$ 像弹簧一样阻止编码器把不同样本推向无穷远处；而函数 $g(\sigma^2) = \sigma^2 - 1 - \ln \sigma^2$ 在 $\sigma_j = 1$ 处取唯一极小值 `0`，**一旦编码器试图把标准差 $\sigma_j \to 0^+$ 退化成确定性普通自编码器（Autoencoder）以逃避采样噪声，$-\ln \sigma_j^2$ 就会趋向 $+\infty$ 施加强烈惩罚**——迫使每个样本在潜空间都维持具有一定体积的柔和概率云团，彼此无缝衔接铺满先验单位球，保证生成期从 $\mathcal{N}(0, I)$ 采样时不会踩入未训练的空洞区。

![ELBO 无近似恒等式三阶段演化与健康潜空间 vs 后验坍缩几何对比](assets/01C_elbo_and_posterior_collapse.png)

### 2.3 现代架构角色迁移与“后验坍缩”失效边界

- **现代核心定位 —— 潜空间连续分词器（Latent Tokenizer）**：现代高分辨率图像与视频生成（Stable Diffusion 3 / Flux / Sora / Wan）均采用两阶段架构——第一阶段正是卷积/注意力 `VAE`（配极小 KL 权重 $\beta \sim 10^{-6}$ 及感知对抗损失），将 $1024 \times 1024 \times 3$ 冗余像素空间压缩 $8 \times 8$ 倍为紧凑连续潜空间特征，使第二阶段主干 `DiT`（运行单元 1D 的 `Flow Matching`）序列长度缩减 **64 倍**、注意力计算开销降低 **4096 倍**。
- **静默失效模式 —— 后验坍缩（Posterior Collapse，上图右栏 ② 右半）**：
  若在潜变量模型中挂载了一个自回归能力过强的解码器（例如因果 Transformer 解码器在训练时能直接看到真实历史前缀 $x_{<t}$），训练初期编码器 $z$ 尚未学好，强解码器发现仅靠 $x_{<t}$ 就能更快压低重构损失，优化器便会走捷径将所有样本的编码参数统一推向 $\mu_\phi(x) \equiv 0,\; \sigma_\phi(x) \equiv 1$，使 $D_{\text{KL}}(q_\phi \Vert p(z)) \equiv 0$。此时表面上总 `ELBO` 损失平稳收敛，实则输入与潜码的互信息 $I(X; Z) = 0$，潜变量通道彻底失活（工程防线：采用 KL 系数从 `0` 缓慢爬升的 **KL Annealing**、为每维设定最低免罚阈值 **Free Bits** $\max(\text{KL}_j, \lambda_{\text{min}})$，或限制解码器的直接上下文感受野）。

---

## 3. 蒙特卡洛采样双支柱：长序列重要性采样方差爆炸与 `Langevin` 热平衡

### 3.1 重要性采样的设计意图与长序列连乘方差爆炸

- **设计意图**：在大模型强化学习后训练（`PPO / GRPO`）中，自回归生成一批长思维链轨迹耗时占单轮总开销的 $70\%$ 以上。引入**重要性采样概率比**的设计意图，是允许在数学无偏的前提下**复用旧策略 $\pi_{\text{old}}$ 已经采出的一批离线样本来连续更新当前新策略 $\pi_\theta$**；而将其从“整序列连乘”改造为“`PPO/GRPO` 词元级局部比率裁剪”的设计意图，则是斩断序列长度引起的方差指数爆炸。

#### (2) 序列连乘权重的指数方差证明（下图左栏 ①）

用提议分布 $q(x)$ 的样本估算目标分布 $p(x)$ 下的期望（要求支撑集满足 $p(x) > 0 \implies q(x) > 0$），引入密度比权重 $w(x) = \frac{p(x)}{q(x)}$ 可得严格无偏估计 $\mathbb{E}_{x \sim p}[f(x)] = \mathbb{E}_{x \sim q}[w(x)f(x)]$。尽管权重一阶矩恒为 $\mathbb{E}_q[w] = 1$，但其**方差等于卡方散度** $\operatorname{Var}_q(w) = \mathbb{E}_q[w^2] - 1 = \int \frac{p(x)^2}{q(x)}\,dx - 1 = \chi^2(p \Vert q)$。

当采样对象为长度为 $T$ 的词元序列 $y_{1:T}$ 时，整条轨迹的联合概率比等于 $T$ 个单步条件概率比 $r_t = \frac{\pi_\theta(y_t \mid y_{<t})}{\pi_{\text{old}}(y_t \mid y_{<t})}$ 的**连乘积**：

$$
w(y_{1:T}) = \prod_{t=1}^{T} \frac{\pi_\theta(y_t \mid y_{<t})}{\pi_{\text{old}}(y_t \mid y_{<t})} = \prod_{t=1}^{T} r_t
$$

假设每个词元位置上新旧策略仅相差极微小的单步 KL 散度（例如下图左栏 ① 实测设定：单步 `KL = 0.029 nats`，对应单步二阶矩 $\mathbb{E}[r_t^2] = 1 + \delta \approx 1.059$）。在近似独立偏移下，连乘 $T$ 步后的轨迹权重方差按指数规律增长：

$$
\operatorname{Var}\big(w(y_{1:T})\big) \approx (1 + \delta)^T - 1
$$

当思维链长度仅到 $T = 380$ 个词元时，$(1.059)^{380} \approx 2.9 \times 10^9$；在 `Batch = 128` 的实际批次内，**仅 1 条偶然连乘偏大的离群轨迹就占据了全批次约 `60%` 的梯度权重**（理想均匀占比为 $1/128 = 0.78\%$），导致有效样本量退化为 `1` 并极易引发单步参数更新发散。因此，`PPO` 与 `GRPO` 均**放弃整序列连乘权重**，改在**每个词元位置 $t$ 单独计算局部比率 $r_t$ 并施加区间裁剪 $\operatorname{clip}(r_t, 1-\epsilon, 1+\epsilon)$**（上图左栏 ① 绿色虚线），从结构上阻断跨时间步方差连乘。

![长序列重要性采样连乘权重的指数方差爆炸与 Langevin 动力学热平衡系数对比](assets/01C_importance_sampling_and_langevin.png)

### 3.2 无配分函数 `Langevin` 动力学的设计意图与 $\sqrt{2\eta}$ 热平衡系数（上图右栏 ②）

- **设计意图**：当模型通过分数匹配或能量网络仅学到了对数密度爬坡梯度 $\nabla_x \ln p(x)$（不知道归一化常数 $Z$，无法直接按分布公式抽样）时，纯粹沿梯度上升只会让所有样本滑向并凝固在局部峰值单点。**朗之万动力学（ULA）的设计意图**，是在每步梯度爬坡后精确注入匹配热力学平衡尺度的布朗噪声 $\sqrt{2\eta}\,\xi_k$，使粒子群在无需知晓配分常数 $Z$ 的前提下，稳态分布精确收敛并铺满整个真实多峰分布 $p(x)$。

**无调整朗之万算法（Unadjusted Langevin Algorithm, ULA）** 在每步确定性爬坡后，精确叠加标准差为 **$\sqrt{2\eta}$** 的各向同性高斯噪声：

$$
x_{k+1} = x_k + \eta \nabla_x \ln p(x_k) + \sqrt{2\eta}\,\xi_k, \qquad \xi_k \sim \mathcal{N}(0, I_d)
$$

- **为什么噪声系数必须是 $\sqrt{2\eta}$ 而非 $\eta$？**
  该离散步对应连续时间过阻尼朗之万随机微分方程 $dx_t = \nabla_x \ln p(x_t)\,dt + \sqrt{2}\,dw_t$。在连续布朗运动中，时间微元 $\Delta t = \eta$ 内的随机位移增量 $\Delta w_t$ 服从**方差等于时间跨度 $\eta$** 的正态分布 $\mathcal{N}(0, \eta I_d)$——将方差 $\eta$ 开平方提取标准差即产生 **$\sqrt{\eta}$**（乘以前方热扩散配平系数 $\sqrt{2}$ 即为 $\sqrt{2\eta}$）。唯有在此精确比例下，向外扩散的概率通量才与沿 $\eta \nabla_x \ln p$ 向内汇聚的概率通量在目标分布 $p(x)$ 处达成动态平衡（上图右栏 ② 蓝色直方图与黑线完全贴合）。

---

## 4. 工程决策与直觉盲区代码审计总表

| 故障表象 / 工程场景 | 直觉盲区（为何容易想当然写错） | 核心不变量与代码审计判据 |
| :--- | :--- | :--- |
| **多卡分布式训练对比学习（CLIP / 双塔检索）时零报错，但反向梯度彻底归零或有效学习率随卡数增加异常缩水** | 跨卡调用 `torch.distributed.all_gather(tensor_list, local_emb)` 收集全集群负例特征后，直接拿 `tensor_list` 算相似度矩阵求 Loss；忽略了原生 `dist.all_gather` 是纯通信拷贝、**输出张量不携带反向计算图 `grad_fn`** | **本地切片计算图回填不变量**：通信收集完毕后，必须显式执行一行回填 `tensor_list[dist.get_rank()] = local_emb`（或使用 `torch.distributed.nn.functional.all_gather`），确保本卡特征保留 `grad_fn` 并按分布式梯度缩放规则正确汇聚 |
| **从 `InfoNCE` 切换为 `SigLIP` 成对 Sigmoid 损失后，训练前几百步梯度极大、特征范数剧烈震荡且收敛极慢** | 照搬普通二分类习惯将逻辑回归偏置 `bias` 初始化为 `0.0`；忽略了在 $B \times B$ 配对矩阵中负样本对数量是正样本对的 $(B - 1)$ 倍，零偏置下初始负例概率为 `0.5` 会产生压倒性的负例排斥梯度洪峰 | **极不平衡成对分类负偏置初始化不变量**：实现 `SigLIP` 时必须引入可学习标量偏置 `b = nn.Parameter(torch.tensor(-10.0))`（可学习温度初始化为 $\ln 10$），使起始步负例预测概率接近 `0`，平衡正负样本对初始梯度量级 |
| **手写强化学习序列概率比或离线策略评估时，长回复频繁出现 `0.0`、`Inf` 或单步梯度 `NaN`** | 在概率域直接求商并跨时间步连乘：`ratio = torch.prod(pi_new / (pi_old + 1e-8), dim=-1)`；数百个小于 1 或大于 1 的浮点数连乘必然超出 `FP32` 指数表示范围并触发指数级方差爆炸 | **对数域差值与词元级裁剪不变量**：概率比运算全程必须在对数概率域做减法 `log_ratio = log_pi_new - log_pi_old`，并在**单个词元粒度**执行 `ratio_t = torch.exp(log_ratio_t)` 与 `torch.clamp(ratio_t, 1 - eps, 1 + eps)` |
| **实现朗之万 MCMC 采样或扩散随机校正步（Corrector）时，生成样本多样性彻底消失、全部冻结成尖锐单点** | 按一阶梯度下降的代码肌肉记忆写成 `x = x + step_size * score + step_size * torch.randn_like(x)`，把随机项系数误写成了步长的一次方 $\eta$（当 $\eta = 0.01$ 时噪声强度被人为缩小了 $14$ 倍，等效采样分布被篡改为极端低温的 $p(x)^{2/\eta}$） | **布朗运动平方根时间尺度不变量**：凡离散化一阶随机微分方程的时间步长为 $\eta$（或 `dt`），确定性漂移项乘 **`dt`**，而标准高斯噪声项 `randn_like(x)` **必须乘以平方根 `math.sqrt(2.0 * dt)`**（一般扩散系数 $g_t$ 下为 `g_t * math.sqrt(abs(dt))`） |
