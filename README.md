# learn_ai — 全领域深度学习与现代生成式 AI 原理研究库

面向 **“底层核心机制理解 + 架构选型与系统调优决策 + 基础设施物理边界估算 + LLM 生成代码缺陷审计”** 的系统化学习与笔记库。

## 目录结构

- [`STUDY_GUIDE.md`](STUDY_GUIDE.md)：全领域原理研究主指南（四大第一性原理统一框架、基础设施五项物理边界、七模块教材阅读路由与代码审计验收清单）。
- [`BOOK_CATALOG_AND_TOC.md`](BOOK_CATALOG_AND_TOC.md)：本地 5 本核心参考书完整机器提取目录索引。
- [`notes/`](notes/)：按模块沉淀的核心机制与工程决策精讲笔记：
  - [`notes/01A_loss_jacobian_divergences.md`](notes/01A_loss_jacobian_divergences.md)：单元 1A（最大似然损失构造、雅可比密度变量替换、正/逆向 KL 散度、Wasserstein 最优传输与多尺度高斯分数平滑）。
  - [`notes/01B_spectra_autodiff_gradients_stability.md`](notes/01B_spectra_autodiff_gradients_stability.md)：单元 1B（算子奇异值谱与激活感知低秩近似、自动微分计算图与分段激活重算/$Hv$ 二阶算子、路径重参数化与 REINFORCE、Online Softmax 数值稳定机制）。
  - [`notes/01C_latent_elbo_infonce_sampling.md`](notes/01C_latent_elbo_infonce_sampling.md)：单元 1C（指数族最大熵起源与对数配分函数凸性、对比学习 `InfoNCE` $\ln K$ 互信息下界与 `SigLIP` 成对解耦、潜变量 `ELBO` 恒等式与后验坍缩、长序列重要性采样指数方差爆炸与 `Langevin` 动力学）。
  - [`notes/01D_continuous_dynamics_sde_flow_matching.md`](notes/01D_continuous_dynamics_sde_flow_matching.md)：单元 1D（连续生成建模：`Flow Matching / Rectified Flow` 交叉直线后验平均分流机理、`PF-ODE` 与 `Reverse SDE` 朗之万零通量边缘等价、三种 `prediction_type` 端点条件数与 `Logit-Normal` 时间采样、连续流散度迹降维与代码审计）。
  - [`notes/02_modern_optimization_and_scaling.md`](notes/02_modern_optimization_and_scaling.md)：模块 2（`AdamW` 与 `Muon` 谱正交优化器选型及分区规范、`WSD` 学习率调度与检查点分支、稳定性边缘与损失尖峰防护、临界批量定律、`μP` 跨尺度超参迁移与长程训练非饱和稳态机制）。
  - [`notes/03A_tokens_rope_flashattention_circuits.md`](notes/03A_tokens_rope_flashattention_circuits.md)：单元 3A（`Byte-Level BPE` 分词账本与 `Min-p / Top-p` 截断、`RoPE` 二维矩阵消元与 `ABF / YaRN` 分频外推、`FlashAttention` 片上分子分母流式重缩放算例、双层归纳头电路与 `Attention Sink` 流式缓存契约）。
  - [`notes/03B_transformer_kvcache_scaling_moe.md`](notes/03B_transformer_kvcache_scaling_moe.md)：单元 3B（`Pre-RMSNorm` 与 `SwiGLU` 门控块、`KV Cache` 带宽墙与 `GQA / DeepSeek MLA` 矩阵吸收及解耦 `RoPE`、`Chinchilla` 对比推理优先过度训练、`MoE` 路由坍缩与无辅助损失动态偏置均衡）。
  - [`notes/03C_ssm_mamba_deltanet_hybrid.md`](notes/03C_ssm_mamba_deltanet_hybrid.md)：单元 3C（结合律并行前缀扫描、`S4D` 连续离散化与 `Mamba` 选择性步长门控、矩阵状态对偶 `Mamba-2 SSD / GLA` 分块并行、在线回归记忆擦写 `Gated DeltaNet`、固定状态鸽巢原理回溯下界与 `7:1 Hybrid` 混合架构）。
  - [`notes/QA_core_mechanisms_and_intuitions.md`](notes/QA_core_mechanisms_and_intuitions.md)：跨模块核心机制与延伸问答集（全库历史问答索引、三类核心矩阵特征值谱与模型表现、`PPO` 与 `GRPO` 显存机制对比、LoRA 秩维度 $r$ 选型准则、六大经典架构家族淘汰边界与现代系统复用图谱）。

## 本地配套参考书清单（已由 `.gitignore` 忽略 `*.pdf`）

在新设备克隆本仓库后，可将以下 5 本 PDF 放入根目录与指南章节一一对应：

1. `Dive-into-Deep-Learning-pytorch.pdf` — *Dive into Deep Learning* (PyTorch 最新版，2026-12 编译，3,251 页)，官方直链：`https://d2l.ai/pdf/Dive-into-Deep-Learning-pytorch.pdf`
2. `UnderstandingDeepLearning_02_09_26_C.pdf` — Simon J.D. Prince, *Understanding Deep Learning* (MIT Press, 2026-02 版)，官方主页：`https://udlbook.github.io/udlbook/`
3. `Deep Learning_ Foundations and Concepts -- Christopher M_ Bishop, Hugh Bishop -- 2023 ... .pdf` — C. M. Bishop & H. Bishop, *Deep Learning: Foundations and Concepts* (Springer, ISBN `978-3-031-45467-7`, 656 页矢量书签版)
4. `generative diffusion modeling a practical handbook.pdf` — Zihan Ding & Chi Jin, *Generative Diffusion Modeling: A Practical Handbook* (48 页)
5. `RLHF-book-Chinese.pdf` — Nathan Lambert, *Reinforcement Learning from Human Feedback (RLHF Book)* 中文版 (113 页)
