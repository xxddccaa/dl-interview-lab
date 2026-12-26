# 深度学习与大模型面试双专栏规划

> 定位：以**大模型算法岗（预训练 / 架构 / 后训练对齐 / 推理加速）**为主轴（~70%），同时完整覆盖 **RAG / Agent / 评测应用工程**（~30%），适配当下“算法 + 工程全栈通吃”的真实面试要求。
> 风格标准：每篇由总控把关文字审美与节奏，拒绝八股水文，10 分钟读透。

---

## 专栏一：《深度学习与大模型面试通关手册》（28 讲）

### 模块 1：深度学习必考地基（5 讲）
- **01** · 反向传播、梯度消失与梯度爆炸：从残差连接到归一化，面试官到底在考什么？
- **02** · 优化器演进全解析：SGD、Momentum、Adam 到 AdamW（为什么 Weight Decay ≠ L2 正则）
- **03** · 归一化三兄弟：BatchNorm、LayerNorm 与 RMSNorm（为什么现代 LLM 全选 Pre-RMSNorm）
- **04** · Softmax 数值稳定、Cross-Entropy 与温度系数 Temperature（为什么一算指数就 NaN）
- **05** · 激活函数演进与初始化玄学：ReLU、GELU 到 SwiGLU，以及 Xavier / Kaiming 初始化直觉

### 模块 2：Transformer 与现代 LLM 架构（7 讲）
- **06** · Self-Attention 全拆解：为什么除以 $\sqrt{d_k}$？复杂度瓶颈在哪？Causal Mask 怎么画？
- **07** · 位置编码进化论：Sinusoidal、ALiBi 到 RoPE 旋转位置编码与长上下文外推（NTK / YaRN）
- **08** · 注意力瘦身史：MHA → MQA → GQA → DeepSeek MLA（为什么都在卷 KV Cache）
- **09** · KV Cache 原理与显存手算公式：面试官让你现场算 7B / 70B 推理占多少显存怎么办？
- **10** · MoE（混合专家）核心机制：路由 Top-k、负载均衡 Auxiliary Loss 与 DeepSeek 共享专家
- **11** · Decoder-only 为什么一统天下？对比 Encoder-only / Encoder-Decoder 与 Scaling Laws
- **12** · Tokenizer 面试必问：BPE / Byte-level BPE 原理、词表大小权衡与中文压缩率坑

### 模块 3：后训练、微调与对齐（6 讲）
- **13** · 大模型三阶段全景：Pre-training、SFT 与 Post-training 各自改变模型什么能力？
- **14** · 参数高效微调（PEFT）：LoRA / QLoRA 原理、秩 $r$ 与 $\alpha$ 怎么选、为什么 $B$ 必须全零初始化
- **15** · RLHF 与 PPO 全链路拆解：Actor / Critic / Reference / Reward 四个模型怎么配合，KL 惩罚防什么？
- **16** · DPO 为什么能干掉 Reward Model？公式直觉、与 PPO 的优劣边界及常见变体（SimPO / ORPO）
- **17** · GRPO 与推理模型（R1 范式）：组内相对优势怎么算、为什么能省掉 Critic 模型？
- **18** · 后训练实战避坑：幻觉治理、灾难性遗忘、数据配比（混域 vs 分域合并）与合成数据

### 模块 4：分布式训练与推理部署加速（5 讲）
- **19** · 训练显存精确拆解与 DeepSpeed ZeRO 1 / 2 / 3（模型参数、梯度、优化器状态各占多少字节）
- **20** · 大规模 3D 并行直觉：DP / TP / PP / SP（Sequence Parallel）与通信瓶颈对比
- **21** · FlashAttention 为什么又快又省显存？从 GPU HBM / SRAM 访存墙讲透 Online Softmax
- **22** · 推理系统核心：Prefill vs Decode 瓶颈差异、Continuous Batching 与 vLLM PagedAttention
- **23** · 推理加速双翼：大模型量化（INT8 / AWQ / GPTQ / FP8）与投机解码（Speculative Decoding / EAGLE）

### 模块 5：RAG、Agent 与评测工程（5 讲）
- **24** · RAG 系统端到端调优：分块策略、混合检索（BM25 + Dense）、Rerank 与上下文忠实度
- **25** · Agent 核心范式：Function Calling、ReAct、Plan-and-Execute 与确定性状态机编排
- **26** · 长会话上下文工程：Context 压缩、摘要策略与 Agent Memory 架构设计
- **27** · 模型评测与幻觉评估：离线 Benchmark、LLM-as-a-Judge 偏差治理与线上指标体系
- **28** · 面试项目深挖与反问套路：如何把一个微调 / RAG / Agent 项目讲出“算法深度”？

---

## 专栏二：《大模型面试手撕 PyTorch 代码 15 讲》

- **Code 01** · 手撕 Multi-Head Attention（MHA）与 Causal Mask
- **Code 02** · 手撕 Grouped-Query Attention（GQA）与 KV 广播
- **Code 03** · 手撕 RoPE 旋转位置编码（复数版 & 实数 cos/sin 面试速写版）
- **Code 04** · 手撕 LayerNorm 与 RMSNorm（含精度 float32 累加细节）
- **Code 05** · 手撕 SwiGLU FFN 与完整单层 Transformer Block（Pre-Norm）
- **Code 06** · 手撕 KV Cache 增量自回归解码循环
- **Code 07** · 手撕 LoRA Linear 层（含正确初始化与权重合并 `merge_weights`）
- **Code 08** · 手撕数值稳定 Softmax 与 Cross-Entropy Loss（带 `ignore_index`）
- **Code 09** · 手撕 Temperature + Top-k + Top-p（Nucleus）采样与 Beam Search
- **Code 10** · 手撕 DPO Loss（含 Reference Log-Prob 与 $\beta$ 缩放）
- **Code 11** · 手撕 GRPO Group-Relative Advantage 与 Clipped Surrogate Loss
- **Code 12** · 手撕极简 MoE Top-k Router 与负载均衡 Auxiliary Loss
- **Code 13** · 手撕极简 BPE Tokenizer（训练合并规则 + Encode / Decode）
- **Code 14** · 手撕 Online Softmax 与分块 Attention（FlashAttention 核心思想教学版）
- **Code 15** · 手撕 AdamW 优化器核心更新步骤（对比 L2 正则与 Decoupled Weight Decay）
