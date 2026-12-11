# 本地资料库完整目录索引 (Machine-Verified Book Catalog & TOC)

本索引由本地 5 份 PDF 的内部书签树与内容流自动提取生成，供原理检索与后续向 LLM 指定精确章节上下文使用。

## 文件清单

- Deep Learning_ Foundations and Concepts -- Christopher M_ Bishop, Hugh Bishop -- 2023 -- Springer International Publishing AG -- isbn13 9783031454677 -- 6d1f851e90bf7847ad9999efadc56d5b -- Anna’s Archive.pdf (27.79 MB)
- Dive-into-Deep-Learning-pytorch.pdf (77.63 MB)
- RLHF-book-Chinese.pdf (4.87 MB)
- UnderstandingDeepLearning_02_09_26_C.pdf (21.31 MB)
- generative diffusion modeling a practical handbook.pdf (5.49 MB)

---

## 1. Dive-into-Deep-Learning-pytorch.pdf (2026-12-03 编译版，3251 页)

- **Preface**
- **Installation**
- **Notation**
- **Introduction**

### 第一部分：基础篇 (Part 1: Basics)


#### Chapter: Preliminaries
- **Data Manipulation**: Tensor Creation | Reshaping and Indexing | Operations | Memory and Conversion
- **Data Preprocessing**: Loading and Inspecting | Cleaning and Encoding | Scaling and Converting
- **Linear Algebra**: Scalars, Vectors, Matrices, and Tensors | Elementwise Operations and Reductions | Products | Norms | Eigenvectors and Eigenvalues
- **Calculus**: Derivatives | Partial Derivatives and Gradients | The Chain Rule
- **Automatic Differentiation**: Computing Gradients | Controlling the Graph | Differentiating Programs | Forward and Reverse Mode
- **Probability and Statistics**: Sampling | Events and Random Variables | Expectation and Variance | Estimation Error | Conditional Probability

#### Chapter: Linear Regression
- **Linear Regression**: The Model and the Loss | Minimizing the Loss | Squared Loss and Gaussian Noise | Linear Regression as a Neural Network
- **Synthetic Data**: Generating the Data | Inspecting the Data | Recovering the Parameters
- **Linear Regression Implementation from Scratch**: Model, Loss, and Gradient | Training from Scratch | Checking the Implementation
- **Object-Oriented Design for Implementation**: Utilities | Models | Data | Training | Training Linear Regression Again
- **Concise Implementation of Linear Regression**: The Fully Connected Layer | The Loss Function | The Optimizer | Training with Framework Components
- **Generalization**: Training Error and Generalization Error | Underfitting and Overfitting | Model Selection
- **Weight Decay**: Norm Penalties | Weight Decay from Scratch | Shrinkage Along Eigenvectors | Concise Implementation

#### Chapter: Linear Classification
- **Softmax Regression**: The Model | The Cross-Entropy Loss | Accuracy and Confidence
- **Image Classification Data**: Loading the Dataset | Reading Minibatches | Inspecting the Images
- **Softmax Regression Implementation**: The Softmax | Loss and Accuracy | The Model and the Loss | Training and Evaluation | Concise Implementation
- **Measuring Classifiers**: The Limits of Accuracy | Calibration
- **Generalization in Classification**: The Test Set | Test Set Reuse | Statistical Learning Theory
- **Environment and Distribution Shift**: Types of Distribution Shift | Covariate Shift Correction | Label Shift Correction | Concept Shift and Feedback

#### Chapter: Multilayer Perceptrons
- **Multilayer Perceptrons**: Limits of Linear Models: The XOR Problem | Hidden Layers | Expressive Power | Activation Functions
- **Implementation**: Implementation from Scratch | Concise Implementation | Comparison with Softmax Regression
- **Backpropagation**: Computational Graphs | Backpropagation through an MLP | Memory and Computation
- **Numerical Stability and Initialization**: Vanishing and Exploding Gradients | Parameter Initialization | Symmetry among Hidden Units
- **Generalization in Deep Learning**: Memorization and Capacity | Double Descent | Implicit Bias of Gradient Descent | Early Stopping
- **Dropout**: Noise in Hidden Layers | Implementation | Effects of Dropout under Label Noise
- **Predicting House Prices on Kaggle**: The Dataset and the Log-RMSE Metric | Leakage-Free Preprocessing | Model Selection via K-Fold Cross-Validation | Submitting Predictions
- **Computation**: Resources and Further Reading
- **Modules and Model Construction**: The Module Abstraction | Module Containers | Forward Computation | Lazy Initialization | Models from a Config
- **Parameters, State, and Memory**: The State Tree | Training Memory | Shared and Frozen Parameters
- **Initialization**: Applying Initializers | Custom Initializers and Direct Edits | Initialization of Residual Networks
- **Custom Layers and Functions**: Layers without Parameters | Layers with Parameters | Layers with Fixed State | Functions with Custom Gradients
- **Numerical Formats**: Floating-Point Formats | Dtype Promotion and Model Casting | Mixed-Precision Training | Numerical Failure Modes
- **Saving, Loading, and Pretrained Weights**: Model State | Pickle and safetensors | Training Checkpoints | Pretrained Weights
- **GPUs, Devices, and Memory**: Devices and Placement | Asynchronous Execution | GPU Memory | Device-Aware Trainer
- **Reproducibility and Inspection**: Seeds and Random Number Generators | Deterministic Arithmetic | Model Inspection with Hooks
- **Convolutional Neural Networks**: Resources and Further Reading
- **From Fully Connected Layers to Convolutions**: Equivariance and Invariance | Constraints on the Fully Connected Layer | Convolution and Cross-Correlation | Channels
- **Convolutions for Images**: Cross-Correlation | Convolutional Layers | Convolution as Matrix Multiplication | Feature Maps and Receptive Fields
- **Padding, Stride, and Dilation**: Padding | Stride | Dilation
- **Multiple Input and Multiple Output Channels**: Multiple Input Channels | Multiple Output Channels | The 1\times 1 Convolution
- **Pooling**: Maximum Pooling and Average Pooling | Tolerance to Small Shifts | Global Pooling | Padding and Stride | Multiple Channels
- **LeNet**: The LeNet Architecture | Layer Shapes | Parameters and Multiply-Adds | Training

#### Chapter: Modern Convolutional Neural Networks
- **AlexNet and Learned Image Representations**: Learned Features, Data, and Hardware | The AlexNet Architecture | Training on Fashion-MNIST
- **Blocks, Bottlenecks, and Branches: VGG, NiN, GoogLeNet**: VGG: Blocks as the Unit of Design | NiN: 1 \times 1 Convolutions and Global Average Pooling | GoogLeNet: Multi-Branch Blocks | Comparing the Networks
- **Normalization Layers**: Batch Normalization | Implementation from Scratch | LeNet with Batch Normalization | Normalization without Batch Statistics
- **Residual Networks**: Function Classes and Depth | Residual Blocks | Plain and Residual Networks Compared | ResNet-18 | ResNeXt and DenseNet
- **Efficient Convnets**: Depthwise-Separable Networks | Scaling and Searching | Structural Re-parameterization
- **Modern Training Recipes for Convnets**: Training Recipes from 2015 to 2022 | Implementing the Ingredients | Two Recipes on One Network
- **ConvNeXt: Modernizing a ResNet Step by Step**: The Modernization Roadmap | Implementation | A Small Roadmap on Fashion-MNIST | Limits and Open Problems
- **Convolutional Network Design Spaces**: The AnyNet Design Space | Comparing Design Spaces | RegNet

#### Chapter: Sequence Models
- **Working with Sequences**: Sequential Data | Autoregressive Models | Markov Models and Stationarity | Forecasting a Noisy Sine Wave
- **From Text to Tokens**: Reading the Dataset | Characters, Words, and Bytes | Byte Pair Encoding | Special Tokens | Tokenizers in the Wild

### 第三部分：旧版 NLP 预训练与应用归档 (Legacy NLP — 建议跳过)

- **Recurrent Neural Networks**: Recurrent Neural Networks with Hidden States | An RNN Language Model from Scratch | Gradient Clipping | Training and Evaluation | Text Generation | Concise Implementation
- **Backpropagation Through Time**: Vanishing and Exploding Gradients | Truncated Backpropagation Through Time
- **Decoding and Generation**: The Decoding Problem | Greedy Decoding | Beam Search | Sampling | Evaluation and Cost

### 第二部分：现代进阶核心篇 (Part 2: Advanced — 2026 核心主战场)


#### Chapter: Optimization Algorithms
- **Landscapes and Gradient Descent**: Optimization Landscapes and the Condition Number | Critical Points, Saddle Points, and Plateaus | The Descent Guarantee and Stability of Minima | The Edge of Stability | Newton's Method and Preconditioning
- **Stochastic and Minibatch Gradient Descent**: Stochastic Gradient Descent | Minibatches
- **Two Test Models**: The Language Model TinyLM | The Image Classifier FashionCNN | Training Harness and Evaluation Helpers | Baseline Minibatch SGD Runs and Experimental Protocol
- **Momentum**: The Momentum Method | Acceleration and Critical Damping | Momentum on Data | Nesterov Momentum
- **Adam and AdamW**: Per-Coordinate Adaptive Learning Rates | Adam on a Language Model | Decoupled Weight Decay (AdamW)
- **Muon**: Norms and Steepest Descent | Orthogonalization by Newton–Schulz | Muon from Scratch
- **Schedules**: Learning-Rate Decay on the Noisy Valley | Decay Shapes on a Language Model | Learning-Rate Warmup | Warmup–Stable–Decay (WSD) and Checkpoint Branching
- **Batch Size**: The Gradient-Noise Scale | Batch Size, Step Efficiency, and Learning-Rate Scaling | Empirical Verification: Steps to Target and Scaling Rules
- **Scaling Up**: Learning Rate and Width Under Standard Parametrization | Maximal Update Parametrization (\mu\text{P}) | Extensions to Transformers and Spectral Optimizers
- **Practice**: Gradient Clipping and Spike Recovery | Weight Averaging (EMA) | A Worked End-to-End Configuration
- **Further Reading**: Foundational Textbooks, Surveys, and Playbooks | The Loss Surface | Classical Second-Order and Variance-Reduced Methods | Matrix and Structural Optimizers | Schedules, Averaging, and Large-Scale Benchmarks

#### Chapter: Attention
- **Queries, Keys, and Values**: Attention as Differentiable Lookup | Attention Pooling with Fixed Kernels | Attention Weights as a Diagnostic
- **Attention Scoring and Masking**: Dot-Product Attention | Masking | Attention for a Minibatch | Attention as Learned Alignment
- **Self-Attention and Multiple Heads**: Self-Attention | Limits of a Single Head | Multi-Head Attention | Cross-Attention
- **Positional Information**: Permutation Equivariance | Absolute Position Embeddings | Rotary Position Embeddings | Distance Penalties and No Encoding | Extrapolation Beyond the Training Length
- **The Cost of Attention**: Quadratic Time and Memory | Exact Attention Without the Matrix
- **Windowed and Linear Attention**: Sliding-Window Attention | Linear Attention | Choosing a Mechanism
- **Attention Circuits**: Circuits and the Residual Stream | Copying and Induction | Evidence for the Circuit | In-Context Learning | Attention Weights as Explanations
- **Further Reading**: The Lookup and Its Normalization | Self-Attention and Heads | Positions | Cost | Circuits in Large Models | Recommended Resources

#### Chapter: Transformers
- **The Transformer Block**: Components of a Transformer Block | Normalization | The Feed-Forward Network: From GELU to SwiGLU | A Configurable TransformerBlock
- **Decoder-Only Language Models (GPT)**: From Blocks to a Language Model | Training a Byte-Level GPT on WikiText-103 | Controlled Comparisons | Sampling from the Model | Loading Pretrained GPT-2 (124M) | The Modern Recipe
- **The KV Cache and Cache Reduction**: From Recomputation to Caching | Memory Capacity and the Hardware Roofline | Shrinking the KV Cache | Comparison of Cache-Reduction Methods
- **Encoders, Decoders, and Cross-Attention**: Encoder, Decoder, and Encoder–Decoder Architectures | Bidirectional Context and Masked-Token Prediction | Cross-Attention in an Encoder–Decoder | Cross-Attention as an Interface: Fixed-Size Latent Bottlenecks | Choosing Among the Three Wirings
- **Vision Transformer (ViT)**: Patches as Tokens (PatchEmbedding) | The Vision Transformer Architecture | Training on Fashion-MNIST | Comparison with a Parameter-Matched Convolutional Network
- **Scaling Laws**: Counting Parameters (N \approx 12 L d^2) and FLOPs (C \approx 6 N D) | A Miniature Scaling Study on WikiText-103 | Compute-Optimal Allocation (Chinchilla Scaling)
- **Mixture of Experts (MoE)**: Conditional Computation: Stored vs. Active Parameters | A Mixture-of-Experts Layer | Routing Collapse and Load Balancing | Mixture-of-Experts Language Models
- **Further Reading**: Normalization Placement and Residual Stream Variants | Feed-Forward Networks and Activation Functions | Long-Context Inference and Cache Compression | Encoders, Cross-Attention, and Vision Backbones | Scaling Laws and Mixture-of-Experts Design

#### Chapter: State Space Models
- **Gated Recurrent Networks**: Gates | Long Short-Term Memory | Gated Recurrent Units | Training Gated Networks
- **Sequence-to-Sequence Learning**: The Encoder–Decoder Abstraction | Scoring Translations | The Fixed-State Bottleneck
- **Linear Recurrences and Parallel Scans**: Linear Recurrences | Parallel Scans | A Linear Recurrent Language Model | Cost against Attention
- **State Space Models**: From Continuous Time to a Recurrence | A Diagonal State Space Layer
- **Selective State Space Models**: Selective Copying | Selective Dynamics | The Mamba Layer | Trained Mamba Models
- **Matrix-State Recurrences**: An Associative Memory | Decay | The Dual Form | A Gated Linear Attention Layer
- **The Delta Rule**: Additive Writes | Writes as Gradient Steps | Gated DeltaNet | Memory as Regression
- **Hybrid Architectures**: Limits of a Fixed-Size State | Recall with One Attention Layer | Language Modeling at Equal Size | Inference Memory | The Chapter's Memories Compared
- **Further Reading**: Recurrence and Attention Together | Writing to a Matrix Memory | State Space Models and Long Convolutions | Beyond Language | Reference Implementations and Tutorials

#### Chapter: Computational Performance
- **The Performance Model**: Arithmetic Intensity and the Roofline | Timing GPU Code | Three Regimes | Profiling a Training Step
- **Hardware**: The Memory Hierarchy | Compute and Memory Bandwidth | The GPU | Data Paths outside the GPU | Workloads on the Roofline
- **Computation Graphs and Compilation**: Graph Capture | Operation Fusion | Compiling a Training Step | Kernel Replay | Limits of Compilation
- **Memory and Precision**: Memory of a Training Step | Mixed Precision | Activation Checkpointing | Gradient Accumulation | Choosing a Memory Technique
- **Multi-GPU from First Principles**: Three Ways to Split | Data Parallelism by Hand | Ring Allreduce | Communication Cost and Scaling
- **Data Parallelism in Practice**: Production Data Parallelism | Scaling on Four GPUs
- **Sharding the Training State**: Partitioning the Optimizer State, Gradients, and Weights | Memory and Communication | Sharded Training on Two GPUs
- **Case Study: Optimizing a Transformer**: Experimental Setup | A Single GPU | Data Parallelism | Results
- **Further Reading**: Measuring and Modeling | Hardware and Number Formats | Compilers and Kernels | Memory | Communication and Scale
- **Reinforcement Learning**: Resources and Further Reading
- **Markov Decision Processes**: The Model | Return, Discount and Horizon | The Choice of State | Reward Design | Two Special Cases
- **Dynamic Programming**: Values and the Bellman Equations | Value Iteration | Policy Evaluation and Policy Iteration | The Optimal Policy on Slippery Ice | Reward Shaping and the Optimal Policy
- **Temporal-Difference Learning**: The Sampled Backup | Q-Learning on the Slippery Lake | Off-Policy Learning | Planning in a Learned Model
- **Exploration**: The Multi-Armed Bandit | Optimism and Posterior Sampling | Exploration in MDPs | Exploration on the Verifier Task
- **Learning from Demonstrations**: Behavior Cloning | Distribution Shift | Compounding Error | Interactive Data Collection
- **Optimal Control, LQR, and Model Predictive Control**: Linear-Quadratic Regulation | Linearizing a Nonlinear System Around an Equilibrium | Nonlinear Trajectory Optimization via Iterative LQR | Receding-Horizon Model Predictive Control
- **Policy Gradient**: Parameterizing the Policy | The Policy Gradient | REINFORCE on the Running Examples | The Policy Gradient Theorem | Costs and Limitations
- **Baselines and Variance Reduction**: The Zero-Mean Identity | Reward-to-Go, Baselines, and Control Variates | Centering, Scaling, and Normalization | Five Estimators Compared
- **Function Approximation in Reinforcement Learning**: Networks in Place of Tables | REINFORCE on CartPole | Continuous Actions | Generalization across States | A Map of the Methods

#### Chapter: Deep Reinforcement Learning
- **Actor-Critic Methods and Multi-Step Returns**: The Temporal-Difference Advantage | The Actor-Critic Update | Multi-Step Returns and GAE | Bias and Variance of the \lambda-Return
- **Trust Regions and Proximal Policy Optimization**: Parameter Space versus Policy Space | Importance Sampling | Trust Regions | PPO in Practice
- **KL-Regularized Policy Optimization**: Learning a Reward from Comparisons | Optimizing a Fitted Reward | The KL-Regularized Objective | The Soft Backup
- **Deep Q-Networks**: Sources of Instability | Replay and Target Networks | Overestimation
- **Soft Actor-Critic**: The Maximum-Entropy Objective | The Squashed Gaussian Policy | The Algorithm | Sample Efficiency and Calibration
- **Learned Models and Planning**: A Dynamics Model from Data | Planning in the Model | Search as Policy Improvement
- **Offline Reinforcement Learning**: Learning from a Fixed Record | Pessimism | Beyond the Table
- **Reinforcement Learning for Sequence Generation**: A Response as a Trajectory | Verifiers, Reward Models and Their Loopholes | The Post-Training Update
- **Further Reading**: Policy Optimization in Practice | Value Learning after DQN | Continuous Control since 2018 | Models, Imagination and Search | Offline Methods at Scale | Post-Training Variants | Beyond the Chapter | Reference Texts, Benchmarks and Codebases | A Project
- **Generative Adversarial Networks**: Notation
- **Generative Adversarial Networks**: From Likelihood to Two-Sample Comparison | The Log-Loss Objective | The Generator's Gradient | Verifying the Theory on a 2D Gaussian | Training an MLP GAN on Fashion-MNIST
- **Adversarial Objectives and Divergences**: A General Template | Classification Losses and f-Divergences | Integral Probability Metrics | Gradients Far from and Near the Data
- **Relativistic Objectives**: Scoring Pairs | The Pairing Divergence | Ranking and Mode Coverage
- **Gradient Penalties and Convergence**: The Dirac-GAN | Zero-Centered Gradient Penalties | Effect of Gradient Penalties on the Value Function | The R3GAN Recipe
- **Adversarial Image Generation**: The DCGAN Architecture | A Normalization-Free Backbone | A Controlled Loss Comparison | Quantitative Evaluation Metrics | Latent Interpolation and Critic Overfitting
- **Conditional Generation**: The Conditional Objective | Conditioning Architectures | Class-Conditional Generation on CIFAR-10 | Evaluating a Conditional Generator
- **Adversarial Losses Beyond GANs**: Conditional Means and Multimodal Targets | Discriminators in Diffusion Distillation | Comparing the Adversarial Objectives of This Chapter
- **Further Reading**: Recommended Entry Points and Codebases | Objectives and Minimax Dynamics | Fixed versus Learned Discrepancies | Architectures, Feature Spaces, and Data Efficiency | Conditioning, Translation, and Modern Hybrid Systems

#### Chapter: Diffusion Models
- **Denoising and the Score**: The Running Example | The Optimal Denoiser | Limits of a Single Noise Level | Denoising Images
- **Gaussian Paths: Diffusion and Flow Matching**: Paths from Data to Noise | Regression onto the Marginal Field
- **Sampling by Integration**: Transport of Probability Mass | Euler's Method on the Probability-Flow ODE | The Ancestral Chain and the Reverse SDE | Samples from Both Samplers
- **Diffusion for Images**: The Denoising U-Net | Training and Sampling | Measuring Sample Quality | Guidance
- **Samplers, Inversion and Editing**: Deterministic and Stochastic Samplers | Fewer Steps | Inversion and Editing
- **Likelihood, Weighting and the Design Space**: The Likelihood Bound | Objectives as Weightings | The Design Space
- **Latent Diffusion and Transformers**: Perceptual Compression | Diffusion in the Latent Space | The Transformer Backbone | Choice of Representation and Backbone
- **Few-Step Generation**: Long Euler Steps | Flow Maps | Training Flow Maps | Distribution Matching
- **Discrete Diffusion**: Corrupting Tokens | The Masked Bound | Sampling by Unmasking | Trained Denoisers | Neighbors and Retrospect
- **Further Reading**: Monographs, Courses and Code | Energy-Based Models and Score Matching | Image Networks and Guidance | Evaluation, Memorization and Generalization | Samplers, Editing and Inverse Problems | Schedules, Weighting and Likelihood | Latents, Text and Video | Few-Step Generation | Discrete Diffusion | Post-Training and Applications Beyond Vision and Text

### 第三部分：旧版 NLP 预训练与应用归档 (Legacy NLP — 建议跳过)


#### Chapter: Natural Language Processing: Pretraining
- **Word Embedding (word2vec)**: One-Hot Vectors Are a Bad Choice | Self-Supervised word2vec | The Skip-Gram Model | The Continuous Bag of Words (CBOW) Model
- **Approximate Training**: Negative Sampling | Hierarchical Softmax
- **The Dataset for Pretraining Word Embeddings**: Reading the Dataset | Subsampling | Extracting Center Words and Context Words | Negative Sampling | Loading Training Examples in Minibatches | Putting It All Together
- **Pretraining word2vec**: The Skip-Gram Model | Training | Applying Word Embeddings
- **Word Embedding with Global Vectors (GloVe)**: Skip-Gram with Global Corpus Statistics | The GloVe Model | Interpreting GloVe from the Ratio of Co-occurrence Probabilities
- **Subword Embedding**: The fastText Model | Byte Pair Encoding
- **Word Similarity and Analogy**: Loading Pretrained Word Vectors | Applying Pretrained Word Vectors
- **Bidirectional Encoder Representations from Transformers (BERT)**: From Context-Independent to Context-Sensitive | From Task-Specific to Task-Agnostic | BERT: Combining the Best of Both Worlds | Input Representation | Pretraining Tasks | Putting It All Together
- **The Dataset for Pretraining BERT**: Defining Helper Functions for Pretraining Tasks | Transforming Text into the Pretraining Dataset
- **Pretraining BERT**: Pretraining BERT | Representing Text with BERT

#### Chapter: Natural Language Processing: Applications
- **Sentiment Analysis and the Dataset**: Reading the Dataset | Preprocessing the Dataset | Creating Data Iterators | Putting It All Together
- **Sentiment Analysis: Using Recurrent Neural Networks**: Representing Single Text with RNNs | Loading Pretrained Word Vectors | Training and Evaluating the Model
- **Sentiment Analysis: Using Convolutional Neural Networks**: One-Dimensional Convolutions | Max-Over-Time Pooling | The textCNN Model
- **Natural Language Inference and the Dataset**: Natural Language Inference | The Stanford Natural Language Inference (SNLI) Dataset
- **Natural Language Inference: Using Attention**: The Model | Training and Evaluating the Model
- **Fine-Tuning BERT for Sequence-Level and Token-Level Applications**: Single Text Classification | Text Pair Classification or Regression | Text Tagging | Question Answering
- **Natural Language Inference: Fine-Tuning BERT**: Loading Pretrained BERT | The Dataset for Fine-Tuning BERT | Fine-Tuning BERT

### 第四部分：旧版 CV 检测与分割归档 (Legacy CV — 建议跳过)


#### Chapter: Computer Vision
- **Image Augmentation**: Common Image Augmentation Methods | Training with Image Augmentation
- **Fine-Tuning**: Steps | Hot Dog Recognition
- **Object Detection and Bounding Boxes**: Bounding Boxes
- **Anchor Boxes**: Generating Multiple Anchor Boxes | Intersection over Union (IoU) | Labeling Anchor Boxes in Training Data | Predicting Bounding Boxes with Non-Maximum Suppression
- **Multiscale Object Detection**: Multiscale Anchor Boxes | Multiscale Detection
- **The Object Detection Dataset**: Downloading the Dataset | Reading the Dataset | Demonstration
- **Single Shot Multibox Detection**: Model | Training | Prediction
- **Region-based CNNs (R-CNNs)**: R-CNNs | Fast R-CNN | Faster R-CNN | Mask R-CNN
- **Semantic Segmentation and the Dataset**: Image Segmentation and Instance Segmentation | The Pascal VOC2012 Semantic Segmentation Dataset
- **Transposed Convolution**: Basic Operation | Padding, Strides, and Multiple Channels | Connection to Matrix Transposition
- **Fully Convolutional Networks**: The Model | Initializing Transposed Convolutional Layers | Reading the Dataset | Training | Prediction
- **Neural Style Transfer**: Method | Reading the Content and Style Images | Preprocessing and Postprocessing | Extracting Features | Defining the Loss Function | Initializing the Synthesized Image | Training
- **Image Classification (CIFAR-10) on Kaggle**: Obtaining and Organizing the Dataset | Image Augmentation | Reading the Dataset | Defining the Model | Defining the Training Function | Training and Validating the Model | Classifying the Testing Set and Submitting Results on Kaggle
- **Dog Breed Identification (ImageNet Dogs) on Kaggle**: Obtaining and Organizing the Dataset | Image Augmentation | Reading the Dataset | Fine-Tuning a Pretrained Model | Defining the Training Function | Training and Validating the Model | Classifying the Testing Set and Submitting Results on Kaggle

### 第五部分：深度学习数学与动力学基础 (Mathematics for Deep Learning — 原理研究核心)


#### Chapter: Linear Algebra
- **Vectors, Angles, and Projections**: Vectors and Their Geometry | Subspaces and Least Squares | Similarity in High Dimensions | Hyperplanes and Decision Boundaries
- **Matrices as Linear Maps**: Linear Maps | Rank and Invertibility | The Determinant
- **Eigendecompositions**: Eigenvalues and Diagonalization | Symmetric Matrices and Quadratic Forms
- **Spectra in Practice**: Locating and Computing Eigenvalues | Iteration and Stability
- **Singular Value Decomposition and Low-Rank Approximation**: The Singular Value Decomposition | Low-Rank Approximation | Solving Linear Systems with the SVD | The SVD in Deep Learning
- **Further Reading**: Geometry and Linear Maps | Eigenvalues and Spectra | Low Rank Beyond the Truncated SVD | Books, Courses, and Notes

#### Chapter: Calculus and Automatic Differentiation
- **Single Variable Calculus**: The Derivative | Computing Derivatives | The Mean Value Theorem | Gradient Descent in One Variable | Curvature and Taylor Series | Nondifferentiable Points
- **Multivariable Calculus**: Partial Derivatives and the Gradient | The Geometry of Gradients | The Hessian | Constrained Optimization and Lagrange Multipliers
- **The Chain Rule on Computational Graphs**: The Chain Rule as a Sum over Paths | Backpropagation
- **Matrix Calculus**: The Jacobian | The Chain Rule for Jacobians | Derivatives with Respect to Vectors and Matrices
- **Automatic Differentiation**: Forward Mode and Dual Numbers | Reverse Mode and the Tape | Composing Jacobian Products
- **Integral Calculus**: The Definite Integral | The Fundamental Theorem | Multiple Integrals
- **Expectations and Their Gradients**: Expectations as Integrals | Differentiation under the Integral Sign | Score-Function and Pathwise Gradients
- **Further Reading**: Derivatives at Kinks | Derivatives of Vector and Matrix Maps | Automatic Differentiation | Integration | Books, Courses, and Tutorials
- **Optimization**: Notation
- **Gradient Descent and Curvature**: Descent Directions and Smoothness | The Quadratic Model and the Condition Number | Momentum and Acceleration
- **Curvature Methods: Newton, Quasi-Newton, and Trust Regions**: Newton's Method | Quasi-Newton Methods | Trust Regions
- **Convexity**: Convex Sets | Convex Functions | Consequences of Convexity | Recognizing Convexity | Beyond Convexity
- **Stochastic Gradient Methods**: Minibatch Gradients | Step-Size Decay | Rates for a Fixed Budget | Variance Reduction
- **Adaptive Methods**: Per-Coordinate Step Sizes | Coordinate Scaling and Its Limits | Decoupled Weight Decay | Warmup | Structured Preconditioners
- **Constrained Optimization**: Equality Constraints and Lagrange Multipliers | Inequality Constraints and the KKT Conditions | Projections and Projected Gradient Descent | Proximal Operators and Coordinate Descent
- **Duality**: The Dual Problem | Strong Duality | Multipliers as Prices | The Convex Conjugate | Worked Examples
- **Numerical Stability and Conditioning**: Floating-Point Arithmetic | Stable Softmax and Cross-Entropy | Catastrophic Cancellation | Conditioning
- **Further Reading**: Gradient Methods | Stochastic and Adaptive Methods | Constraints and Duality | Floating Point | General Optimization Resources

#### Chapter: Probability and Statistical Learning
- **Random Variables**: Densities | Mean and Variance | Tails
- **Joint Distributions and Transformations**: Joint and Conditional Densities | Covariance and Correlation | Transformations of Random Variables
- **Distributions**: Discrete Distributions | Continuous Distributions | The Multivariate Gaussian
- **The Exponential Family**: One Form for Many Distributions | Maximum Entropy | The Log-Partition Function | Origins of the Softmax | Conjugate Priors
- **Statistics**: Estimators and Their Sampling Distribution | Hypothesis Testing | Confidence Intervals | The Bootstrap
- **Maximum Likelihood**: The Maximum Likelihood Principle | Losses as Negative Log-Likelihoods | Accuracy of the Maximum Likelihood Estimate | MAP Estimation and Regularization
- **Latent Variables, EM, and the ELBO**: Mixture Models | The Evidence Lower Bound | Expectation–Maximization
- **Bayesian Computation**: The Posterior of Bayesian Logistic Regression | Rejection and Importance Sampling | Markov Chain Monte Carlo | Variational Inference | Comparison of the Methods
- **Concentration Inequalities**: Exponential Tail Bounds | Probability in High Dimension
- **Uniform Convergence and Generalization**: Uniform Convergence | Rademacher Complexity | Interpolation and Double Descent
- **Naive Bayes**: Bayes' Rule for Classification | Learning by Counting | Fashion-MNIST by Counting | Evaluating the Classifier
- **Further Reading**: Probability Models | Estimation and Testing | Computing with Posteriors | Concentration and Learning Theory | Classifiers from Counts | General Probability and Statistics Resources

#### Chapter: Information Theory and Divergences
- **Entropy, Cross-Entropy, and KL Divergence**: Information and Entropy | KL Divergence and Cross-Entropy | The Classification Loss | Entropy and KL Divergence for Densities
- **Codes, Compression, and Perplexity**: Symbol Codes | Stream Codes and Description Length | Entropy Rate and Typical Sequences | Perplexity
- **f-Divergences**: The f-Divergence Family | Forward and Reverse KL | Total Variation, Pinsker's Inequality, and Data Processing | The Fenchel Conjugate and the Critic Bound
- **Test Functions and Transport**: Integral Probability Metrics and MMD | Optimal Transport and the Wasserstein Distance | Fixed Kernels and Trained Critics
- **Score-Based Comparisons**: The Score and the Fisher Divergence | Stein's Identity | The Kernel Stein Discrepancy | Training Objectives and Their Divergences
- **Mutual Information**: Measures of Dependence | Processing and Prediction | Communication and Compression | The Information Bottleneck
- **Estimating Mutual Information**: A Pair with Known Information | Nonparametric Estimation | Variational Lower Bounds | InfoNCE
- **Further Reading**: Entropy and Losses | Codes and Compression | Comparing Distributions | Mutual Information | Estimating Mutual Information | General Information Theory Resources
- **Dynamics: Differential Equations and Generative Flows**: Notation
- **Ordinary Differential Equations**: Vector Fields and Flows | Linear ODEs and Stability
- **Numerical Solvers**: Forward Euler | Runge–Kutta Methods | Stiffness and Implicit Methods | Gradient Descent as a Solver
- **Neural ODEs, Adjoints, and Continuous Flows**: Neural ODEs | The Adjoint Method | Continuous Normalizing Flows
- **Stochastic Differential Equations**: Brownian Motion | Itô Calculus | The Ornstein–Uhlenbeck Process | Simulation
- **The Fokker–Planck Equation and Probability Flow**: From Paths to Densities | The Fokker–Planck Equation | The Score Function | The Continuity Equation and the Probability-Flow ODE | Time Reversal
- **Score Matching and Diffusion Models**: Learning the Score | Sampling with a Score | Scores Across Noise Levels | Deterministic Sampling and Guidance
- **Flow Matching and Optimal Transport**: Flow Matching | Rectified Flow | Optimal Transport and Straightness | Sampling with a Learned Field
- **Further Reading**: Solvers | Continuous-Time Models | Noise | Learned Generators | General Dynamics and Generative Flow Resources

### 第六部分：深度学习基础设施、分布式训练与推理服务 (Tools & Infrastructure)


### 第六部分：深度学习基础设施、分布式训练与推理服务 (Tools & Infrastructure)

- **Notebooks**: The Notebook Execution Model | Running the Book Locally | Working in an Editor | Remote Machines
- **Colab and Kaggle**: Launching a Book Notebook | Colab | Kaggle | Portable Notebooks
- **Cloud Computing**: The Rental Market | Working on a Rented Machine
- **Hardware**: Workload Requirements | Discrete GPUs for Training | Unified-Memory Machines for Inference | Workstation GPUs | Sources for Current Numbers
- **Ecosystem**: Sources of Models, Data, and Papers | Benchmarks and Leaderboards | Information Sources | Managing External Artifacts
- **Distributed Model Training**: Forms of Parallelism | Software Libraries | Fault Tolerance in Long Runs
- **Model Serving**: Workloads and Latency Metrics | Local Serving | Server Engines | Engine Techniques | Operations
- **Contributor Guide**: The Build | Git Basics | Coding Agents | Submitting Changes

### 第七部分：历史专题阁楼归档 (Attic: GP / HPO / 传统推荐 — 按需查阅)


#### Chapter: Gaussian Processes
- **Introduction to Gaussian Processes**
- **Gaussian Process Priors**: Definition | A Simple Gaussian Process | From Weight Space to Function Space | The Radial Basis Function (RBF) Kernel | The Neural Network Kernel
- **Gaussian Process Inference**: Posterior Inference for Regression | Equations for Making Predictions and Learning Kernel Hyperparameters in GP Regression | Interpreting Equations for Learning and Predictions | Worked Example from Scratch | Making Life Easy with GPyTorch

#### Chapter: Hyperparameter Optimization
- **What Is Hyperparameter Optimization?**: The Optimization Problem | Random Search
- **Hyperparameter Optimization API**: Searcher | Scheduler | Tuner | Bookkeeping the Performance of HPO Algorithms | Example: Optimizing the Hyperparameters of a Convolutional Neural Network | Comparing HPO Algorithms
- **Asynchronous Random Search**: Objective Function | Asynchronous Scheduler | Visualize the Asynchronous Optimization Process
- **Multi-Fidelity Hyperparameter Optimization**: Successive Halving
- **Asynchronous Successive Halving**: Objective Function | Asynchronous Scheduler | Visualize the Optimization Process

#### Chapter: Recommender Systems
- **Overview of Recommender Systems**: Collaborative Filtering | Explicit Feedback and Implicit Feedback | Recommendation Tasks
- **The MovieLens Dataset**: Getting the Data | Statistics of the Dataset | Splitting the dataset | Loading the data
- **Matrix Factorization**: The Matrix Factorization Model | Model Implementation | Evaluation Measures | Training and Evaluating the Model
- **AutoRec: Rating Prediction with Autoencoders**: Model | Implementing the Model | Reimplementing the Evaluator | Training and Evaluating the Model
- **Personalized Ranking for Recommender Systems**: Bayesian Personalized Ranking Loss and its Implementation | Hinge Loss and its Implementation
- **Neural Collaborative Filtering for Personalized Ranking**: The NeuMF model | Model Implementation | Customized Dataset with Negative Sampling | Evaluation on a Chronological Holdout | Training and Evaluating the Model
- **Sequence-Aware Recommender Systems**: Model Architectures | Model Implementation | Sequential Dataset with Negative Sampling | Load the MovieLens 100K dataset | Train the Model
- **Feature-Rich Recommender Systems**: An Online Advertising Dataset | Dataset Wrapper
- **Factorization Machines**: 2-Way Factorization Machines | An Efficient Optimization Criterion | Model Implementation | Load the Advertising Dataset | Train the Model
- **Deep Factorization Machines**: Model Architectures | Implementation of DeepFM | Training and Evaluating the Model
- **References**

---

## 2. UnderstandingDeepLearning_02_09_26_C.pdf (Simon J.D. Prince, MIT Press, 2026-02-09 版，21 章 + 3 附录)

- **Ch 1–4 监督与深层分段线性直觉**：Introduction | Supervised learning | Shallow neural networks | Deep neural networks
- **Ch 5 损失函数统一构造**：Maximum likelihood | Recipe for constructing loss functions | Cross-entropy & Multiple outputs
- **Ch 6–9 模型训练与泛化**：Fitting models (SGD, Momentum, Adam) | Gradients and initialization | Measuring performance (**Double descent**) | Regularization (**Implicit regularization**)
- **Ch 10–13 核心架构与几何等变**：Convolutional networks (**Invariance and equivariance**) | Residual networks (Exploding gradients, BatchNorm) | Transformers (Dot-product attention, BERT/GPT3/ViT/Long sequences) | Graph neural networks (Inductive vs transductive, Edge graphs)
- **Ch 14–18 无监督与生成模型谱系**：Unsupervised learning taxonomy | GANs (StyleGAN, Wasserstein) | Normalizing flows (Invertible layers) | Variational autoencoders (ELBO, Reparameterization trick) | Diffusion models (Forward/Reverse, Loss reparameterization)
- **Ch 19 强化学习概览**：MDPs, Tabular RL, Fitted Q-learning, Policy gradient, Actor-critic, Offline RL
- **Ch 20–21 理论反思与伦理**：Why does deep learning work? (Loss surface, Overparameterization) | Deep learning and ethics (Value alignment)
- **Appendices**：Notation | Mathematics (Matrix calculus) | Probability (Distances between distributions)

---

## 3. Deep Learning: Foundations and Concepts (C. M. Bishop & H. Bishop, 2023/2024，656 页，20 章)

- **Ch 1–5 概率、信息论与单层基础**：1 The Deep Learning Revolution | 2 Probabilities (**2.4 Transformation of Densities, 2.5 Information Theory**) | 3 Standard Distributions (**3.2 Multivariate Gaussian, 3.4 Exponential Family**) | 4 Single-layer Regression | 5 Single-layer Classification
- **Ch 6–10 经典深度网络**：6 Deep Neural Networks | 7 Gradient Descent | 8 Backpropagation | 9 Regularization | 10 Convolutional Networks
- **Ch 11–13 图模型、Transformer 与几何深度学习**：11 Structured Distributions (Directed graphs, D-separation, Markov blanket) | 12 Transformers (Autoregressive, Multimodal) | 13 Graph Neural Networks (Permutation equivariance, Over-smoothing, Geometric DL)
- **Ch 14–16 采样与经典潜变量**：14 Sampling (Rejection/Importance sampling, **MCMC Metropolis-Hastings/Gibbs**, **14.3 Energy-based models & Langevin dynamics**) | 15 Discrete Latent Variables (GMM, EM) | 16 Continuous Latent Variables (PCA, Factor Analysis, ICA, Kalman filters, Four approaches to generative modelling)
- **Ch 17–20 现代深度生成模型**：17 GANs | 18 Normalizing Flows (**18.3 Neural ODEs, Adjoint backpropagation & Continuous flows**) | 19 Autoencoders (**19.1.5 Masked autoencoders**, **19.2 Amortized inference & Reparameterization trick**) | 20 Diffusion Models (ELBO rewriting, Score loss, SDEs, Classifier-free guidance)

---

## 4. generative diffusion modeling a practical handbook.pdf (Zihan Ding & Chi Jin, 48 页)

- **Sec 1 Introduction & Notations**：统一概率与去噪符号规范
- **Sec 2 Diffusion Model Basics**：
  - `2.1` Problem Formulation (ELBO vs Flow vs Energy/Diffusion)
  - `2.2` Diffusion Model (DDPM Markov chain, Score-based SDE, Explicit/Implicit/Denoising Score Matching 等价证明, Reverse SDE & Probability Flow ODE 采样)
  - `2.3` Consistency Model (自洽边界条件、训练与单步/多步采样)
  - `2.4` Rectified Flow (直线插值流、InstaFlow、Reflow 蒸馏与速度场映射)
  - `2.5` TrigFlow (三角参数化统一框架)
  - `2.6–2.7` **Prediction Parameterization & Unified Formulation** ($\epsilon$-prediction / $x_0$-prediction / $v$-prediction / $f$-prediction 精确代数互转与统一信噪比加权)
- **Sec 3 Diffusion Generation (Pre-training & Post-training)**：
  - `3.1` Pre-training (DDPM / Consistency / Rectified Flow / TrigFlow 条件引导 CFG)
  - `3.2` **Distillation** (Progressive Distillation | SDS | VSD | **Distribution Matching Distillation DMD** | **Adversarial Diffusion Distillation ADD** | Consistency Distillation)
  - `3.3` **Reward-based Fine-tuning** (Direct Reward Gradient | Gradient-free RL Optimization)

---

## 5. RLHF-book-Chinese.pdf (Nathan Lambert《RLHF Book》中文版，113 页)

- **基础定义与形式化**：RLHF 解决的核心矛盾 | 历史演进 | 问题形式化（标准 RL 与语言模型后训练的本质差异）| 训练流程概览
- **数据与奖励建模**：偏好的本质与量化（Bradley-Terry）| 偏好数据收集偏差 | **奖励建模**（Preference Margin Loss、K-wise Loss、**结果奖励 ORM vs 过程奖励 PRM vs 价值函数 vs 生成式裁判 RM**）
- **正则化、SFT 与采样基线**：**KL 距离蒙特卡洛估计与正则化** | 指令微调（SFT）与聊天模板契约 | 拒绝采样（Rejection Sampling）与 Best-of-N
- **在线策略梯度 vs 离线直接对齐**：REINFORCE & GAE | **PPO 与 GRPO 实现契约（含损失聚合长度偏差陷阱）** | **直接偏好优化（DPO 公式推导、数值局限、On-policy vs Off-policy 本质鸿沟）** | 宪法 AI（CAI）与 AI 反馈（RLAIF）
- **前沿推理、失效模式与评测**：**推理训练（RLVR）与推理时扩展（Test-Time Scaling）** | 合成数据与蒸馏 | 评测体系与数据污染（Contamination）| **过度优化（Goodhart 定律、过度拒绝、“话痨悖论”长度偏置）** | 角色训练（Character Training）与模型规范（Model Spec）
