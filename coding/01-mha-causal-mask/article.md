# Code 01 · 手撕 Multi-Head Attention（MHA）与 Causal Mask

> **配套可运行代码与 52 条单测**：[coding/01-mha-causal-mask](https://github.com/xxddccaa/dl-interview-lab/tree/main/coding/01-mha-causal-mask)（`pytest` 0.96 秒全绿，逐元素对齐 `F.scaled_dot_product_attention`；文末附 **NVIDIA A800-80GB** 实测 Eager MHA vs FlashAttention 显存与延迟对比）

---

## 🎯 一、面试现场怎么考？

大模型算法岗白板 coding 的**第一高频题**，没有之一。面试官通常会让你在 10～15 分钟内徒手写出 `MultiHeadAttention`，并紧接着抛出一连串工程追问：

1. 怎么拆多头？`view` 和 `transpose` 顺序写反会怎样？
2. 为什么要除以 $\sqrt{d_k}$，而不是 $\sqrt{d_{\text{model}}}$？
3. Causal Mask（因果掩码）填 `0` 还是填 `-inf`？如果某一行被 Mask 得**全都是 `-inf`**，`softmax` 炸出 `NaN` 怎么办？
4. 为什么生产环境一定要换 `F.scaled_dot_product_attention`（FlashAttention）？手写版在 4K 上下文下到底有多费显存？

---

## 🧠 二、先背下这张张量 Shape 变换图（永不写错维度）

手撕 MHA 最核心的只有一条数据流水线——把每个步骤的 Shape 刻进肌肉记忆，代码闭着眼都能敲对：

```mermaid
flowchart LR
    X["输入 x<br/>[B, T, D]"] --> PROJ["Q/K/V 线性投影<br/>[B, T, D]"]
    PROJ --> SPLIT["view 拆头<br/>[B, T, H, d_k]"]
    SPLIT --> TR1["transpose(1, 2)<br/>[B, H, T, d_k]"]
    TR1 --> SCORE["Q @ K^T / sqrt(d_k)<br/>[B, H, T, T]"]
    SCORE --> MASK["Causal + Padding Mask<br/>→ Softmax → Dropout"]
    MASK --> AV["Attn @ V<br/>[B, H, T, d_k]"]
    AV --> TR2["transpose(1, 2).contiguous()<br/>[B, T, H, d_k]"]
    TR2 --> MERGE["view 拼头 → out_proj<br/>[B, T, D]"]
```

记住符号约定：$B$ = `batch_size`，$T$ = `seq_len`，$D$ = `d_model`，$H$ = `num_heads`，$d_k = D / H$。

---

## ✍️ 三、面试 10 分钟速写满分代码（带关键细节）

下面这份精简版保留了所有面试加分点（Shape 注释、FP32 防半精度溢出、Causal + Padding Mask 组合、全 `-inf` 行防 `NaN`），完整工业级校验版见仓库 [mha.py](https://github.com/xxddccaa/dl-interview-lab/blob/main/coding/01-mha-causal-mask/mha.py)：

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0, bias: bool = False):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.dropout = dropout

        self.q_proj = nn.Linear(d_model, d_model, bias=bias)
        self.k_proj = nn.Linear(d_model, d_model, bias=bias)
        self.v_proj = nn.Linear(d_model, d_model, bias=bias)
        self.out_proj = nn.Linear(d_model, d_model, bias=bias)

    def forward(
        self,
        x: torch.Tensor,                      # [B, T, D]
        attention_mask: torch.Tensor | None = None,  # bool [B, T] (True=keep) or broadcastable
        is_causal: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        H, d_k = self.num_heads, self.head_dim

        # 1. 线性投影 + 拆头 + 换维：[B, T, D] -> [B, H, T, d_k]
        q = self.q_proj(x).view(B, T, H, d_k).transpose(1, 2)
        k = self.k_proj(x).view(B, T, H, d_k).transpose(1, 2)
        v = self.v_proj(x).view(B, T, H, d_k).transpose(1, 2)

        # 2. 缩放点积（半精度训练下升到 fp32 算分数与 softmax 更稳）
        out_dtype = q.dtype
        compute_dtype = torch.promote_types(out_dtype, torch.float32)
        q_c, k_c, v_c = q.to(compute_dtype), k.to(compute_dtype), v.to(compute_dtype)

        scores = (q_c @ k_c.transpose(-2, -1)) / math.sqrt(d_k)  # [B, H, T, T]

        # 3. Causal Mask：屏蔽上三角 j > i（只允许看当前及历史 token）
        if is_causal:
            allowed = torch.ones((T, T), device=x.device, dtype=torch.bool).tril(diagonal=0)
            scores = scores.masked_fill(~allowed, float("-inf"))

        # 4. 可选 Padding Mask（[B, T_k] -> [B, 1, 1, T_k]）
        if attention_mask is not None:
            mask = attention_mask[:, None, None, :] if attention_mask.ndim == 2 else attention_mask
            if mask.dtype == torch.bool:
                scores = scores.masked_fill(~mask, float("-inf"))
            else:
                scores = scores + mask.to(compute_dtype)

        # 5. 全 -inf 行防 NaN：先把全屏蔽行置 0 过 softmax，再把权重清零（且不吞掉真正的 NaN）
        all_masked = torch.isneginf(scores).all(dim=-1, keepdim=True)
        scores = torch.where(all_masked, torch.zeros_like(scores), scores)
        attn_weights = torch.softmax(scores, dim=-1).masked_fill(all_masked, 0.0)

        if self.dropout > 0.0 and self.training:
            attn_weights = F.dropout(attn_weights, p=self.dropout, training=True)

        # 6. 加权聚合 + 拼头：[B, H, T, d_k] -> [B, T, H, d_k] -> [B, T, D]
        context = (attn_weights @ v_c).to(out_dtype)
        context = context.transpose(1, 2).contiguous().view(B, T, D)
        return self.out_proj(context), attn_weights.to(out_dtype)
```

> **仓库工程加分点**：在 [mha.py](https://github.com/xxddccaa/dl-interview-lab/blob/main/coding/01-mha-causal-mask/mha.py) 中，我们还在 `scaled_dot_product_attention_manual` 外包裹了 `torch.autocast(..., enabled=False)`，防止外部开启 AMP 自动混合精度时把显式提升的 `fp32` 矩阵乘重新降回半精度。面试时顺嘴提一句，专业度直接拉满。

---

## ⚠️ 四、面试官最爱抓的 4 个手写致命 Bug

1. **Bug 1：直接 `view(B, H, T, d_k)` 而不先 `view(B, T, H, d_k).transpose(1, 2)`**
   - 直接 `view(B, H, T, d_k)` 会把不同 token 位置的特征错位混进不同 head 里，**Shape 完全不报错，但语义全毁、模型根本学不出来**！必须先在最后一个维度拆开 `(T, H, d_k)`，再用 `transpose(1, 2)` 把 `H` 换到前面。
2. **Bug 2：拼头时忘了 `.contiguous()` 直接 `.view(B, T, D)`**
   - `transpose(1, 2)` 只改张量 stride 不搬内存，返回的张量不连续；直接调 `.view()` 会当场抛出 `RuntimeError: view size is not compatible with input tensor's size and stride`（用 `.contiguous().view(...)` 或 `.reshape(...)` 解决）。
3. **Bug 3：Mask 填了 `0` 而不是 `-inf`（或者没处理整行全 `-inf`）**
   - 填 `0` 经过 `softmax` 后 $e^0 = 1$，被屏蔽的未来 token 依然会分走非零注意力权重，**直接造成未来信息泄漏**；
   - 反之，如果某一行因为 padding + causal 叠加变成全 `-inf`，直接 `softmax` 会算成 `0/0 = NaN` 并且反向传播污染全网梯度——必须用 `all_masked` 兜底归零。
4. **Bug 4：除以 `math.sqrt(d_model)` 而不是 `math.sqrt(head_dim)`**
   - 每个 head 内做点积的向量长度是 $d_k = d_{\text{model}} / H$。假设 $q, k$ 各分量独立零均值单位方差，点积方差正好是 $d_k$；只有除以 $\sqrt{d_k}$ 才能把点积方差拉回 $1$，防止 `softmax` 过早进入饱和区导致梯度消失。

---

## 🧪 五、NVIDIA A800-80GB 真机实测：手写 Eager MHA vs FlashAttention (SDPA)

为什么要懂手写 MHA，但线上绝不能直接拿手写版跑长文本？

手写 MHA 的核心瓶颈在于**必须显式物化一张 `[B, H, T, T]` 的注意力分数与权重矩阵**——时间和显存复杂度都是 **$O(T^2)$**。我们直接用仓库里的 [`benchmark_gpu.py`](https://github.com/xxddccaa/dl-interview-lab/blob/main/coding/01-mha-causal-mask/benchmark_gpu.py) 在 **NVIDIA A800-SXM4-80GB（`BF16`, `B=2`, `d_model=512`, `num_heads=8`, `head_dim=64`）** 上跑了一组从 512 到 4096 的真实对比：

| 序列长度 `Seq Len` | 实现方式 | 前向延迟 (ms) | 峰值显存 (MiB) | 差距对比 |
| ---: | :--- | ---: | ---: | :--- |
| `512` | Eager MHA（手写 $O(T^2)$） | `0.565` | `57.26` | 基准 |
| `512` | PyTorch SDPA（A800 融合核） | **`0.126`** | **`5.00`** | **4.5× 更快 · 11.5× 省显存** |
| `1024` | Eager MHA | `1.690` | `211.02` | 基准 |
| `1024` | PyTorch SDPA | **`0.125`** | **`10.00`** | **13.5× 更快 · 21.1× 省显存** |
| `2048` | Eager MHA | `5.421` | `808.03` | 基准 |
| `2048` | PyTorch SDPA | **`0.215`** | **`20.00`** | **25.2× 更快 · 40.4× 省显存** |
| `4096` | Eager MHA | `18.640` | **`3,160.06`** | 基准（仅 B=2 就吃掉 3.16 GB！） |
| `4096` | PyTorch SDPA | **`0.430`** | **`40.00`** | **43.3× 更快 · 79.0× 省显存** |

**看一眼峰值显存那列，这辈子都不会忘 $O(T^2)$ vs $O(T)$**：
- 手写 Eager MHA 序列每翻一倍，显存精准暴涨 **4 倍**（`57 → 211 → 808 → 3160 MiB`）；
- PyTorch SDPA（底层走 FlashAttention 分块 Online Softmax，不在 HBM 落盘 $T\times T$ 矩阵）序列每翻一倍，显存只**线性涨 2 倍**（`5 → 10 → 20 → 40 MiB`），在 4K 长度下快了 **43 倍**、省了 **79 倍显存**！

---

## ✅ 六、单测验证清单（52 / 52 PASSED）

仓库内的 [`test_mha.py`](https://github.com/xxddccaa/dl-interview-lab/blob/main/coding/01-mha-causal-mask/test_mha.py) 已对这份手写实现做了 52 项严格回归验证（本地 0.96s 全过）：
- 与 PyTorch 官方 `F.scaled_dot_product_attention(..., is_causal=True)` 在 `atol=1e-5` 精度下逐元素数值对齐；
- **严格因果隔离**：扰动未来位置 `t+1` 的输入，`<= t` 位置输出误差严格为 `0.0`；
- 四组权重（`q_proj/k_proj/v_proj/out_proj`）梯度反传完整且有限；
- `padding + causal` 组合掩码、整行全 `-inf` 防 `NaN`、不吞掉真实 `NaN`、以及 `T_q != T_k` 交叉注意力场景全覆盖。

> **下一讲预告（Code 02）**：把这份 MHA 改造成现代大模型标配的 **Grouped-Query Attention（GQA）**，看看怎么只改 6 行代码就把 KV Cache 显存直接砍成 1/4～1/8。
