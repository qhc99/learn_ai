# learn_ai — 全领域深度学习与现代生成式 AI 原理研究库

面向 **“全领域核心机制掌控 + 实际工程架构选型/调优排障 + 基础设施物理边界估算 + LLM 代码静默错误审计”** 的系统化学习工作区。

## 目录结构

- [`STUDY_GUIDE.md`](STUDY_GUIDE.md)：全领域原理研究主指南（四大第一性原理统一地图、基础设施五张物理底牌、七模块精确章节裁剪与 LLM 静默 Bug 审计验收单）。
- [`BOOK_CATALOG_AND_TOC.md`](BOOK_CATALOG_AND_TOC.md)：本地 5 本核心参考书完整机器提取目录索引。
- [`notes/`](notes/)：按模块持续沉淀的高信息密度、零无用推导、强工程决策锚定精讲笔记：
  - [`notes/01A_loss_jacobian_divergences.md`](notes/01A_loss_jacobian_divergences.md)：单元 1A（损失函数最大似然统一构造、雅可比密度变量替换、正/逆 KL vs Wasserstein vs 多尺度加噪分数平滑）。
  - [`notes/01B_spectra_autodiff_gradients_stability.md`](notes/01B_spectra_autodiff_gradients_stability.md)：单元 1B（算子奇异值谱与激活感知低秩近似、自动微分磁带机制与分段重算/$Hv$ 曲率算子、路径重参数化 vs REINFORCE、Online Softmax）。
  - [`notes/01C_latent_elbo_infonce_sampling.md`](notes/01C_latent_elbo_infonce_sampling.md)：单元 1C（指数族与对比学习 InfoNCE $\ln K$ 饱和边界、潜变量 ELBO 与后验坍缩、长序列重要性采样指数方差爆炸与 Langevin 采样）。
  - [`notes/01D_continuous_dynamics_sde_flow_matching.md`](notes/01D_continuous_dynamics_sde_flow_matching.md)：单元 1D 工程决策精简版（连续多解生成选型 `Flow Matching` vs 传统扩散、推理 `ODE vs SDE` 开关、`prediction_type` 故障排障与 10 秒代码审计）。
  - [`notes/02_modern_optimization_and_scaling.md`](notes/02_modern_optimization_and_scaling.md)：模块 2（`AdamW` vs `Muon` 谱正交优化器与分区禁用红线、`WSD` 分支续训调度、稳定性边缘与 `Loss Spike` 抢救、临界 Batch Size 防烧卡定律、`μP` 跨尺度零样本调参）。

## 本地配套参考书清单（已由 `.gitignore` 忽略 `*.pdf`）

在新设备克隆本仓库后，可将以下 5 本 PDF 放入根目录与指南页码一一对应：

1. `Dive-into-Deep-Learning-pytorch.pdf` — *Dive into Deep Learning* (PyTorch 最新版，2026-12 编译，3,251 页)，官方直链：`https://d2l.ai/pdf/Dive-into-Deep-Learning-pytorch.pdf`
2. `UnderstandingDeepLearning_02_09_26_C.pdf` — Simon J.D. Prince, *Understanding Deep Learning* (MIT Press, 2026-02 版)，官方主页：`https://udlbook.github.io/udlbook/`
3. `Deep Learning_ Foundations and Concepts -- Christopher M_ Bishop, Hugh Bishop -- 2023 ... .pdf` — C. M. Bishop & H. Bishop, *Deep Learning: Foundations and Concepts* (Springer, ISBN `978-3-031-45467-7`, 656 页矢量书签版)
4. `generative diffusion modeling a practical handbook.pdf` — Zihan Ding & Chi Jin, *Generative Diffusion Modeling: A Practical Handbook* (48 页)
5. `RLHF-book-Chinese.pdf` — Nathan Lambert, *Reinforcement Learning from Human Feedback (RLHF Book)* 中文版 (113 页)
