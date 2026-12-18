# 单元 1C 精讲：指数族与对比互信息（InfoNCE）、潜变量 ELBO 恒等式及蒙特卡洛采样边界

> 对应原书范围：`Dive-into-Deep-Learning-pytorch.pdf` (2026 版) p.2444–2465 (指数族) + p.2521–2530 (潜变量 EM 与 ELBO) + p.2752–2776 (互信息估计与 InfoNCE)；`Bishop (2023)` Ch 14.1–14.3 (p.445–470，重要性采样与 Langevin 动力学)

---

## 1. 指数族最大熵起源与对比学习互信息下界（InfoNCE）

### 1.1 设计意图（解决什么问题）
1. **为什么分类 Softmax、能量模型与 RLHF 最优策略全都呈指数形式 $\exp(\cdot)/Z$**，而非平方或其他非负函数？
2. **高维连续表征如何对齐**：在跨模态图文对齐（如 CLIP）或文本向量检索（Embedding）中，输入 $X$ 与目标 $Y$ 均为高维连续语义空间，直接做像素/词元级生成重建会浪费大量容量去拟合无关低级细节。理想目标是直接最大化两者的**互信息（Mutual Information）** $I(X; Y) = D_{\text{KL}}(P_{XY} \Vert P_X P_Y)$，但高维连续空间中联合密度与边缘密度均未知，互信息无法直接计算。

### 1.2 核心机制与无跳步推导

#### (1) 最大熵原理导出指数族与对数配分函数凸性（下图左栏 ①）
设仅知观测统计量 $T(y)$ 的经验期望约束 $\mathbb{E}_p[T(y)] = \mu$。为不引入任何观测之外的主观偏见，在满足该线性期望约束与概率和为 $1$ 的前提下**最大化香农熵** $-\int p(y)\ln p(y)\,dy$。对泛函拉格朗日量关于 $p(y)$ 求变分导数并令其为零，唯一解出**指数族分布**：

$$
p_\eta(y) = h(y)\exp\big(\eta^\top T(y) - A(\eta)\big), \qquad A(\eta) = \ln \int h(y)\exp\big(\eta^\top T(y)\big)\,dy
$$

其中 $\eta$ 为拉格朗日乘子（在神经网络中即末层输出的未归一化打分 **Logits / 自然参数**），$A(\eta)$ 为保证总概率为 $1$ 的**对数配分函数（Log-Partition Function，离散下即 `LogSumExp`）**。对 $A(\eta)$ 求一阶与二阶导数直接给出两条核心几何性质：
- **一阶导生成预测期望**：$\nabla_\eta A(\eta) = \mathbb{E}_{p_\eta}[T(y)]$（故负对数似然梯度 $-\nabla_\eta \ln p_\eta(y) = \mathbb{E}_{p_\eta}[T(y)] - T(y)$ 永远是“预测期望减真实观测”）；
- **二阶导等于协方差矩阵（半正定凸性）**：$\nabla_\eta^2 A(\eta) = \operatorname{Cov}_{p_\eta}[T(y)] \succeq 0$ —— 协方差矩阵恒半正定，证明**负对数似然损失关于末层打分 $\eta$ 永远是全局凸函数，绝无局部极小值陷阱**。

#### (2) InfoNCE：把不可算的互信息转化为“1 正例 vs $K-1$ 负例”多分类交叉熵（下图右栏 ②）
给定锚点样本 $x$，从真实条件分布 $P(Y \mid x)$ 抽取 **1 个配对正例** $y^+$，并从边缘分布 $P(Y)$ 独立抽取 **$K-1$ 个无关负例** $y_1^-, \dots, y_{K-1}^-$，组成大小为 $K$ 的候选池。训练打分网络 $s_\theta(x, y)$（通常为余弦相似度除以温度系数 $\tau$）从这 $K$ 个候选中指认出哪一个是真正的配对样本，其 $K$ 分类交叉熵损失为：

$$
\mathcal{L}_{\text{InfoNCE}}(\theta) = \mathbb{E}\left[ -\ln \frac{\exp\big(s_\theta(x, y^+)\big)}{\exp\big(s_\theta(x, y^+)\big) + \sum_{j=1}^{K-1} \exp\big(s_\theta(x, y_j^-)\big)} \right]
$$

当打分网络收敛至最优对数密度比 $s^*(x, y) = \ln \frac{p(y \mid x)}{p(y)} + c(x)$ 时，将分母中的 $K-1$ 项负例均值近似替换为其总体期望 $\mathbb{E}_{P(Y)}[\frac{p(Y \mid x)}{p(Y)}] = 1$，即可严格导出**互信息变分下界**：

$$
I(X; Y) \ge \ln K - \mathcal{L}_{\text{InfoNCE}}(\theta)
$$

![指数族对数配分函数凸性几何与 InfoNCE 互信息下界的 ln K 饱和天花板实测](assets/01C_exp_family_and_infonce.png)

### 1.3 用法场景、选型判据与 LLM 静默 Bug
- **核心应用落点**：多模态图文/音文对齐（CLIP）、现代 RAG 稠密向量检索（Embedding 双塔对比预训练）与自监督视觉/语音表征学习。
- **选型边界 —— $\ln K$ 饱和天花板与 SigLIP 的架构演进（上图右栏 ②）**：
  由于交叉熵损失 $\mathcal{L}_{\text{InfoNCE}} \ge 0$，InfoNCE 能度量的互信息下界最高不超过 **$\ln K$**。若训练 Batch 较小（如单卡 $K = 32 \implies \ln 32 \approx 3.47$ nats），当图文真实共享信息远超 $3.47$ nats 时，损失触底饱和后梯度消失，模型停止学习细粒度对齐——这迫使原始 CLIP 必须跨数百张 GPU 拼接 `32,768` 的超大全局 Batch。**切换判据**：在中小 Batch 算力受限或超大规模跨卡通信昂贵时，应切换为 **SigLIP（成对 Sigmoid 二分类对比损失）**，将全局 $K$-way Softmax 拆解为独立的正负样本对逻辑回归，彻底解除全局分母归一化耦合与小 Batch 饱和限制。
- **LLM 代码静默 Bug —— 多卡分布式对比学习 `all_gather` 丢梯度**：
  跨 GPU 收集其他卡的特征拼成大负例池时，PyTorch 原生 `torch.distributed.all_gather` **不会附带反向计算图（无 `grad_fn`）**。若 LLM 直接用收集回来的张量覆盖了本卡切片，反向传播梯度将全部断流归零（或有效梯度幅值缩小为单卡 $1/\text{WorldSize}$）；必须显式将收集列表中对应本卡 `rank` 的切片替换回带 `grad_fn` 的本地原始输出张量。

---

## 2. 潜变量模型与变分下界（ELBO）无近似恒等式

### 2.1 设计意图（解决什么问题）
单一显式分布难以刻画高维复杂数据，因此生成建模引入低维潜变量 $z$（如语义结构、空间布局），令数据由 $z \sim p(z),\; x \sim p_\theta(x \mid z)$ 两步生成。但要使用最大似然训练生成网络 $\theta$，必须对所有可能的 $z$ 积分求边缘似然 $p_\theta(x) = \int p_\theta(x \mid z)p(z)\,dz$ —— 该高维积分无法解析求出，同时真实后验 $p_\theta(z \mid x) = \frac{p_\theta(x,z)}{p_\theta(x)}$ 也因分母就是 $p_\theta(x)$ 而一并卡死。变分推断（ELBO）旨在不计算该不可积积分的前提下，同时训练生成解码器与后验推断编码器。

### 2.2 核心机制与三步恒等式推导（无需借用 Jensen 不等式放缩）
- **符号定义**：
  - $p(z)$：潜空间先验分布（通常固定为标准正态 $\mathcal{N}(0, I)$）；
  - $p_\theta(x \mid z)$：**解码器（生成网络）**，给定潜码 $z$ 重构数据 $x$；
  - $q_\phi(z \mid x)$：引入的**编码器（近似后验网络）**，给定观测数据 $x$ 预测其对应的潜码分布（如输出高斯均值 $\mu_\phi(x)$ 与对数方差 $\ln \sigma_\phi^2(x)$）。

因为 $\ln p_\theta(x)$ 不含变量 $z$，对其关于任意分布 $q_\phi(z \mid x)$ 求期望值不变；代入贝叶斯公式 $p_\theta(x) = \frac{p_\theta(x \mid z)p(z)}{p_\theta(z \mid x)}$ 并在分子分母同乘 $q_\phi(z \mid x)$，直接拆分为**严格无近似恒等式**：

$$
\begin{aligned}
\ln p_\theta(x) &= \mathbb{E}_{z \sim q_\phi(z \mid x)}\left[ \ln \frac{p_\theta(x \mid z)\,p(z)}{p_\theta(z \mid x)} \cdot \frac{q_\phi(z \mid x)}{q_\phi(z \mid x)} \right] \\
&= \underbrace{\mathbb{E}_{z \sim q_\phi(z \mid x)}\big[\ln p_\theta(x \mid z)\big] - D_{\text{KL}}\big(q_\phi(z \mid x) \,\Vert\, p(z)\big)}_{\operatorname{ELBO}(\theta, \phi; x)\text{：证据下界（两项均可直接计算！）}} + \underbrace{D_{\text{KL}}\big(q_\phi(z \mid x) \,\Vert\, p_\theta(z \mid x)\big)}_{\text{后验近似间隙 }\ge\, 0\text{（不可算但恒非负）}}
\end{aligned}
$$

对照下图左栏 ①，这一行恒等式揭示了整个潜变量家族的运作机理：
1. **为什么最大化 ELBO 合法且一石二鸟**：由于最右侧 KL 散度恒非负，ELBO 严格不大于真实对数似然 $\ln p_\theta(x)$；当固定解码器 $\theta$ 优化编码器 $\phi$ 时，左端 $\ln p_\theta(x)$ 为常数顶棚，**推高 ELBO 在数学上 1:1 等价于挤压消除不可算的后验近似间隙**，迫使编码器 $q_\phi(z \mid x)$ 自动逼近真实后验 $p_\theta(z \mid x)$。
2. **ELBO 内部两项的几何平衡（下图右栏 ② 左半）**：
   - 第一项 $\mathbb{E}_{q_\phi}[\ln p_\theta(x \mid z)]$ 为**重构保真项**（利用单元 1B 的高斯重参数化 $z = \mu_\phi + \sigma_\phi \odot \epsilon$ 低方差反传梯度），迫使不同样本的编码分布在潜空间彼此分离、保留可辨识信息；
   - 第二项 $-D_{\text{KL}}(q_\phi(z \mid x) \Vert p(z))$ 为**先验填充正则项**（两个高斯分布的 KL 有解析闭式解），防止编码器将方差 $\sigma_\phi \to 0$ 退化为互不相连的孤立脉冲点，强迫所有样本的编码云团连续铺满标准正态球 $\mathcal{N}(0, I)$，保证推理阶段随机采样先验无空洞伪影。
3. **经典 EM 算法与现代 VAE 的唯一区别**：当模型简单到能解析求出真实后验（如高斯混合模型 GMM、线性因子分析）时，E 步直接令 $q(z) = p_{\theta_{\text{old}}}(z \mid x)$ 将后验间隙瞬间清零，M 步再优化 $\theta$，即为 **EM 算法**；深度神经网络无法解析求后验，改用一个共享权重的编码器网络 $q_\phi(z \mid x)$ 为所有样本统一预测近似后验（**摊销变分推断 Amortized VI**），即为 **VAE**。

![ELBO 无近似恒等式三阶段演化与健康潜空间 vs 后验坍缩几何对比](assets/01C_elbo_and_posterior_collapse.png)

### 2.3 用法场景、选型判据与静默失效模式
- **现代架构中的真实角色迁移**：单步高斯 VAE 已不再单独承担最终高分辨率图像生成（单步潜变量表达多峰高频细节不足），但它已成为几乎所有现代视觉/视频生成大模型（Stable Diffusion / SD3 / Flux / Sora 类潜空间扩散架构）**不可或缺的第一阶段连续潜空间分词器（Latent Tokenizer）**——通过极小的 KL 权重（$\beta \sim 10^{-6}$）将高维冗余像素空间无损压缩 $8 \times 8$ 倍至紧凑连续潜流形，让主干 DiT 算力降低数十倍。此外，ELBO 也是推导 DDPM 离散扩散似然界与离散词元掩码扩散（Discrete Diffusion）的直接母体。
- **静默失效模式 —— 后验坍缩（Posterior Collapse，上图右栏 ② 右半）**：
  若给 VAE 搭配了一个自身表达能力过强的解码器（例如强自回归 Transformer 解码器），解码器无需读取潜码 $z$ 即可仅凭历史上下文拟合 $x$；此时优化器会立刻走捷径将所有样本的编码分布设为 $q_\phi(z \mid x) \equiv \mathcal{N}(0, I)$ 以彻底消灭 KL 惩罚项（$D_{\text{KL}} = 0$），导致输入与潜码互信息 $I(X; Z) = 0$，编码器完全报废（训练损失表面平稳下降，实则潜特征全为白噪声；工程上需限制解码器感受野、使用 KL 权重渐进预热 Annealing 或设置最小每维 KL 阈值 Free Bits）。

---

## 3. 蒙特卡洛采样双支柱：长序列重要性采样方差灾难与 Langevin 动力学

### 3.1 重要性采样（Importance Sampling）的序列长度指数爆炸

#### (1) 设计意图
在强化学习后训练（PPO / GRPO）中，让大模型自回归采样一批长思维链回复耗时极长（占训练总耗时 $70\%$ 以上）。工程上必须利用**旧策略 $\pi_{\text{old}}$ 采出的一批现成样本**，连续执行多步新策略 $\pi_\theta$ 的梯度更新（Off-policy 数据复用）。这依赖重要性采样来修正分布差异，但也直接引爆了长序列强化学习最致命的数值灾难。

#### (2) 核心机制与指数方差证明
为用旧分布 $q(x)$ 的样本估计新分布 $p(x)$ 下的期望（要求支撑集满足 $p(x)>0 \implies q(x)>0$），乘除密度比 $w(x) = \frac{p(x)}{q(x)}$ 得数学上严格无偏的估计量：

$$
\mathbb{E}_{x \sim p}[f(x)] = \int q(x) \frac{p(x)}{q(x)} f(x)\,dx = \mathbb{E}_{x \sim q}\big[w(x) f(x)\big]
$$

虽然权重均值为 $\mathbb{E}_q[w(x)] = 1$（无偏），但其**方差等于卡方散度**：$\operatorname{Var}_q(w) = \mathbb{E}_q[w^2] - 1 = \int \frac{p(x)^2}{q(x)}\,dx - 1 = \chi^2(p \Vert q)$。
当采样对象是长度为 $T$ 的自回归词元序列 $y_{1:T}$ 时，整条轨迹的重要性权重是 $T$ 个单步条件概率比的**连乘积**：

$$
w(y_{1:T}) = \prod_{t=1}^T \frac{\pi_\theta(y_t \mid y_{<t})}{\pi_{\text{old}}(y_t \mid y_{<t})} = \prod_{t=1}^T r_t
$$

设每一步新旧策略仅存在极微小的单步二阶矩偏移 $\mathbb{E}_{\pi_{\text{old}}}[r_t^2] = 1 + \delta$（例如下图左栏 ① 中单步 KL 仅 $0.029$ nats，$\delta \approx 0.059$），连乘 $T$ 步后的轨迹权重方差将按 **$(1 + \delta)^T - 1$ 随序列长度 $T$ 指数爆炸**：
- 在 $T = 380$ 个词元处，方差膨胀超过 $10^9$ 倍；在 `Batch = 128` 的训练批次中，**单条偶然连乘偏大的样本独占了全批次约 $60\%$ 的梯度权重**（理想均匀占比仅为 $0.78\%$，其余 127 条样本沦为陪衬），极易触发单步更新崩溃。

#### (3) 用法场景与代码审计铁律
- **PPO / GRPO 的架构根源**：现代序列强化学习**严禁使用整条轨迹连乘权重 $\prod_{t=1}^T r_t$**，必须将其拆解为**词元级局部比率 $r_t = \exp(\ln \pi_\theta(y_t \mid y_{<t}) - \ln \pi_{\text{old}}(y_t \mid y_{<t}))$** 并施加硬截断 $\operatorname{clip}(r_t, 1-\epsilon, 1+\epsilon)$（图 ① 绿虚线），将单步权重锁死在 $[0.8, 1.2]$ 内，从根源上斩断指数方差累积。
- **LLM 代码静默 Bug**：计算概率比时严禁在概率域先求商再连乘 `torch.prod(pi_new / pi_old)`（几百步连乘必触发浮点下溢 `0` 或上溢 `Inf`），必须全程在对数域做减法 `log_pi_new - log_pi_old` 后再在单步局部取 `exp` 裁剪。

![长序列重要性采样连乘权重的指数方差爆炸与 Langevin 动力学热平衡系数对比](assets/01C_importance_sampling_and_langevin.png)

---

### 3.2 无配分函数 Langevin 动力学（朗之万采样）

#### (1) 设计意图
当模型通过分数匹配或能量函数给出了未归一化的爬坡梯度场 $\nabla_x \ln p(x)$（不知道配分函数 $Z$，且不存在正态分布那样的直接解析采样公式）时，如何从 $p(x)$ 中真正生成符合其概率密度比例的随机样本？这是所有扩散模型反向随机 SDE 采样器的离散原型。

#### (2) 核心机制与热平衡系数 $\sqrt{2\eta}$
若仅沿对数密度梯度执行确定性梯度上升 $x_{k+1} = x_k + \eta \nabla_x \ln p(x_k)$，所有随机初始化粒子都会单调滑向并死锁在局部概率密度极大值点（退化为求众数点估计，丧失分布宽度与随机性）。
**无调整朗之万算法（ULA）** 在确定性爬坡漂移步之后，每步精确注入 **方差为 $2\eta$**（即标准差为 $\sqrt{2\eta}$）的各向同性高斯热运动噪声：

$$
x_{k+1} = x_k + \eta \nabla_x \ln p(x_k) + \sqrt{2\eta}\,\xi_k, \qquad \xi_k \sim \mathcal{N}(0, I)
$$

- **物理机制**：第一项漂移力将粒子向高密度峰中心聚拢；第二项布朗扩散力将粒子向外随机推开。当噪声标准差严格取 $\sqrt{2\eta}$ 时（单元 1D 将由 Fokker–Planck 方程严格证明），向内汇聚的概率流与向外扩散的概率流在且仅在真实分布 $p(x)$ 处达到动态热平衡，使粒子群的稳态分布精确收敛于 $p(x)$（上图右栏 ② 蓝色直方图与黑线完全贴合），且全程无需知晓归一化常数 $Z$。

#### (3) 用法场景与 LLM 静默 Bug
- **应用落点**：能量模型 MCMC 采样、分数扩散模型的退火朗之万校正步（Predictor-Corrector 采样器）与贝叶斯后验采样（SGLD）。
- **LLM 代码静默 Bug —— 把 $\sqrt{2\eta}$ 误写为 $\eta$（上图右栏 ② 橙色针刺）**：
  由于连续时间布朗运动微元满足 $\operatorname{Var}(\Delta w_t) = \Delta t = \eta$，开方后的噪声标准差**必须是 $\sqrt{2\eta}$**。LLM 极易按梯度步惯性写成 `x = x + lr * score + lr * torch.randn_like(x)`（把系数错写为 $\eta$）。当步长 $\eta = 0.025$ 时，$\eta$ 比 $\sqrt{2\eta} \approx 0.224$ 小近 10 倍，等价于将系统热力学温度压低至 $T_{\text{temp}} = \eta / 2$，采出的稳态分布被篡改为极度尖锐的 $p(x)^{2/\eta}$ —— 代码不报任何错误，但所有生成样本全部冻结坍缩在模态峰尖上，彻底丧失分布方差与生成多样性。
