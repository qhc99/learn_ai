# learn_ai — 全领域深度学习与现代生成式 AI 原理研究库

面向 **“全领域第一性原理掌控 + 基础设施物理边界估算 + LLM 代码生成静默错误审计”** 的系统化学习工作区。

## 目录结构

- [`STUDY_GUIDE.md`](STUDY_GUIDE.md)：全领域原理研究主指南（四大第一性原理统一地图、基础设施五张物理底牌、七模块精确章节裁剪与 LLM 静默 Bug 审计验收单）。
- [`BOOK_CATALOG_AND_TOC.md`](BOOK_CATALOG_AND_TOC.md)：本地 5 本核心参考书完整机器提取目录索引。
- [`notes/`](notes/)：按模块与单元持续沉淀的高密度、零废话、零跳步原理精讲笔记：
  - [`notes/01A_loss_jacobian_divergences.md`](notes/01A_loss_jacobian_divergences.md)：单元 1A（损失函数最大似然统一构造、雅可比密度变量替换、正/逆 KL vs Wasserstein vs Score 多尺度加噪恢复权重）。
  - [`notes/01B_spectra_autodiff_gradients_stability.md`](notes/01B_spectra_autodiff_gradients_stability.md)：单元 1B（算子奇异值谱与激活感知低秩近似、自动微分磁带机制与分段重算/$Hv$ 曲率算子、路径重参数化 vs REINFORCE 期望梯度估计、对偶影子价格与 Online Softmax）。
  - [`notes/01C_latent_elbo_infonce_sampling.md`](notes/01C_latent_elbo_infonce_sampling.md)：单元 1C（指数族最大熵起源与对比学习 InfoNCE 饱和天花板、潜变量 ELBO 无近似恒等式与后验坍缩、长序列重要性采样指数方差灾难与 Langevin 动力学）。
  - [`notes/01D_continuous_dynamics_sde_flow_matching.md`](notes/01D_continuous_dynamics_sde_flow_matching.md)：单元 1D（Neural ODE 瞬时散度迹与伴随法、Itô SDE 与 Fokker–Planck 统一逆时 SDE 及概率流 ODE、Tweedie 去噪分数恒等式、条件流匹配 Flow Matching 与路径曲率）。

## 本地配套参考书清单（已由 `.gitignore` 忽略 `*.pdf`）

在新设备克隆本仓库后，可将以下 5 本 PDF 放入根目录与指南页码一一对应：

1. `Dive-into-Deep-Learning-pytorch.pdf` — *Dive into Deep Learning* (PyTorch 最新版，2026-12 编译，3,251 页)，官方直链：`https://d2l.ai/pdf/Dive-into-Deep-Learning-pytorch.pdf`
2. `UnderstandingDeepLearning_02_09_26_C.pdf` — Simon J.D. Prince, *Understanding Deep Learning* (MIT Press, 2026-02 版)，官方主页：`https://udlbook.github.io/udlbook/`
3. `Deep Learning_ Foundations and Concepts -- Christopher M_ Bishop, Hugh Bishop -- 2023 ... .pdf` — C. M. Bishop & H. Bishop, *Deep Learning: Foundations and Concepts* (Springer, ISBN `978-3-031-45467-7`, 656 页矢量书签版)
4. `generative diffusion modeling a practical handbook.pdf` — Zihan Ding & Chi Jin, *Generative Diffusion Modeling: A Practical Handbook* (48 页)
5. `RLHF-book-Chinese.pdf` — Nathan Lambert, *Reinforcement Learning from Human Feedback (RLHF Book)* 中文版 (113 页)
