# 手撕 Multi-Head Attention（MHA）与 Causal Mask

> 专栏二《大模型面试手撕 PyTorch 代码 15 讲》· Code 01
> 配套代码：`coding/01-mha-causal-mask/mha.py`、`test_mha.py`、`benchmark_gpu.py`

Multi-Head Attention（MHA）几乎是大模型算法岗手撕代码的第一道门槛：题面看起来只有几个矩阵乘法，真正拉开差距的是 **shape 变换是否一次写对、causal mask 的边界是否精确、全 masked 行会不会在前向或反向炸出 NaN，以及能不能顺手回答面试官的三连追问**。本文给出可以白板 10 分钟默写的 40 行核心实现，并用确定性 pytest 单测与 PyTorch SDPA 逐元素对齐，再补上 CPU/A800 基准脚本与复杂度拆解。

## 1. 面试高频要求与追问

### 1.1 常见题面与时间要求

典型题面：**不借助 `nn.MultiheadAttention` 和 `F.scaled_dot_product_attention`，用 PyTorch 实现 Multi-Head Self-Attention，支持 causal mask、可选 padding mask 与 dropout，返回输出和 attention weights。**

本文代码固定使用以下接口约定，后文白板版、生产版 `mha.py` 与单测完全一致：

- 输入 `x`：`[B, T, D]`，其中 `B` 为 batch，`T` 为序列长度，`D = d_model`，`H = num_heads`，`d_k = D / H`。
- 输出：`output` 为 `[B, T, D]`，`attn_weights` 为 `[B, H, T, T]`。
- `scaled_dot_product_attention_manual(q, k, v, attention_mask=None, is_causal=False, dropout_p=0.0, training=False) -> (context, attn_weights)`：纯函数对照版，输入 `q: [B, H, T_q, d_k]`、`k/v: [B, H, T_k, d_k]`，返回 `context: [B, H, T_q, d_k]`、`attn_weights: [B, H, T_q, T_k]`。
- `MultiHeadAttention(d_model, num_heads, dropout=0.0, bias=False)`：封装四个 `nn.Linear(d_model, d_model, bias=bias)` 投影，`forward(x, attention_mask=None, is_causal=True)` 返回 `(output, attn_weights)`。

时间要求通常分三档：

1. **10 分钟白板**：写出投影、拆头、缩放点积、causal mask、softmax、加权求和、合并头与输出投影，shape 注释齐全，能跑通。
2. **5 分钟加细节**：补上 bool / float 加性 mask 语义、padding 与 causal 组合、全 masked 行防 NaN、dropout 开关。
3. **口头追问**：为什么除以 $\sqrt{d_k}$？参数量与 KV Cache 怎么算？FlashAttention 为什么省显存？手写实现怎么和 PyTorch SDPA 对拍？

白板默写顺序建议固定成肌肉记忆：**先写 shape 注释 → 投影 → view 拆头 → transpose 换轴 → $QK^\top/\sqrt{d_k}$ → mask → softmax → dropout → $AV$ → transpose + contiguous + view 合头 → out_proj**。

### 1.2 二连/三连追问速查

| 追问 | 回答抓手 |
|---|---|
| 为什么除以 $\sqrt{d_k}$，不除以 `d_model`？ | 点积方差随 $d_k$ 线性增长，不缩放会让 logits 过大、softmax 饱和、梯度消失；除 $\sqrt{d_k}$ 后方差回到 $O(1)$。详细推导见 Bug 4。 |
| MHA 参数量是多少？ | 四个 $D \times D$ 投影：`q_proj`、`k_proj`、`v_proj`、`out_proj`，参数量 $4D^2$（`bias=True` 时再加 $4D$）。 |
| 与 KV Cache 什么关系？ | 每层每 token 需缓存 K、V 各 $D$ 个元素，共 $2D$ 个值；fp16/bf16 下每层每 token $4D$ 字节。$L$ 层、batch $B$、缓存长度 $T$ 的 KV Cache 为 $2BLTD$ 个元素。MHA 的 KV 头数等于查询头数 $H$，GQA/MQA 通过减少 KV 头数把缓存按 $H_{kv}/H$ 缩小；MLA 则把 K/V 联合压缩成低秩潜变量（latent）缓存并额外缓存解耦的 RoPE 分量，机制不是简单减少 KV 头数。 |
| FlashAttention 为什么省显存？ | Eager attention 会在 HBM 物化 $[B,H,T,T]$ 的 scores/weights，注意力矩阵本身占 $O(BHT^2)$，加上 Q/K/V/context 等 $O(BTD)$，总激活为 $O(BHT^2+BTD)$；FlashAttention 把 Q/K/V 分块搬进 SRAM，用 online softmax 分块累加，不物化完整 $T \times T$ 矩阵，反向重算注意力，激活降到 $O(BHTd_k)=O(BTD)$ 级别，同时减少 HBM 读写。 |
| Causal mask 的 `diagonal` 怎么取？$T_q \ne T_k$ 呢？ | 保留位置满足 $j \le i$：`torch.ones((T_q, T_k), dtype=torch.bool).tril(diagonal=0)`；等价于把 `diagonal=1` 的上三角全部置为 $-\infty$。PyTorch SDPA 的 `is_causal=True` 在非方阵下也遵循同一规则，本文单测覆盖了 $T_q \ne T_k$ 的逐元素对拍。 |
| bool mask 与 float mask 分别是什么语义？ | bool：`True`=保留可关注、`False`=屏蔽（与 PyTorch SDPA 对齐）；float 加性：`0.0`=保留、$-\infty$=屏蔽。2D `[B, T_k]` 优先按 key padding mask 解释，作用于所有 head 和 query 位置；其余任意形状只要可广播到 `[B, H, T_q, T_k]`（如 `[T_k]`、`[T_q, T_k]`、`[H, T_q, T_k]`、`[B, 1, T_q, T_k]`）都支持。 |
| 手写实现与 SDPA 数值一致吗？ | 数学定义一致。fp32 下，causal 与普通 bool padding mask 在纯函数和 `MultiHeadAttention` 两条路径都直接对拍 PyTorch SDPA（`atol=1e-5, rtol=0`）；padding+causal 组合的直接对拍在模块测试，通用可广播 bool mask 的直接对拍在纯函数测试（同样 `atol=1e-5, rtol=0`）。模块与可广播用例中的 float 加性 mask 只做手写 float 路径 vs 手写 bool 路径对拍（`atol=1e-6`），不直接对 SDPA；半精度纯函数回归对 SDPA 的容差按 dtype 区分：加性偏置精度用例用 fp16 `atol=1e-3`、bf16 `atol=1e-2`，大分数/全屏蔽用例两者均用 `atol=1e-3, rtol=0`。计算区禁用外层 autocast，使手写版在 `torch.autocast` 下仍按 fp32 工作精度计算并保持输入 dtype 返回。本机 PyTorch 2.16 CPU 上 profiler 对 $T=64/128$ 记录到的是 `aten::_scaled_dot_product_flash_attention_for_cpu`（CPU 融合内核，不是 CUDA FlashAttention 的 HBM/SRAM 路径），差异来自内核选择、浮点舍入与累加顺序。 |

## 2. 张量 Shape 变换全图

下面这张图把一次完整前向的 shape 变化串起来。默认 self-attention 的 $T_q = T_k = T$；如果是 cross-attention，把中间对应的 $T$ 换成 $T_q$ 或 $T_k$ 即可。

```mermaid
flowchart LR
    X["输入 x<br/>[B, T, D]"] --> QKV["q_proj / k_proj / v_proj<br/>[B, T, D]"]
    QKV --> SPLIT["view(B, T, H, d_k)<br/>[B, T, H, d_k]"]
    SPLIT --> TRANS["transpose(1, 2)<br/>[B, H, T, d_k]"]
    TRANS --> SCORES["Q K^T / sqrt(d_k)<br/>scores [B, H, T, T]"]
    SCORES --> MASK["causal + padding mask<br/>softmax(dim=-1)"]
    MASK --> WEIGHTS["attn_weights<br/>[B, H, T, T]"]
    WEIGHTS --> CTX["attn_weights @ V<br/>context [B, H, T, d_k]"]
    CTX --> MERGE["transpose(1, 2) + contiguous().view(B, T, D)<br/>[B, T, D]"]
    MERGE --> OUT["out_proj<br/>output [B, T, D]"]
```

对应到每一步的操作与轴含义：

| 步骤 | 操作 | 输出 shape | 关键点 |
|---|---|---|---|
| 输入 | `x` | `[B, T, D]` | 最后一维是完整 hidden size `D = H * d_k` |
| 线性投影 | `q_proj(x)` / `k_proj(x)` / `v_proj(x)` | `[B, T, D]` | 三个投影分别学 Query / Key / Value 表示 |
| 拆头 | `.view(B, T, H, d_k)` | `[B, T, H, d_k]` | 把最后一维 `D` 拆成 `H` 个 head，每个 head `d_k` 维 |
| 换轴 | `.transpose(1, 2)` | `[B, H, T, d_k]` | 把 `H` 放到 `T` 前面，方便每个 head 独立做 `T×T` 注意力；通常变为非连续（`H=1` 或 `T=1` 等退化情形除外） |
| 打分 | `q @ k.transpose(-2, -1) / sqrt(d_k)` | `[B, H, T_q, T_k]` | 半精度输入的 Q/K/V 先提升到 fp32 再计算；内层维度是 `d_k`，缩放因子只与 `d_k` 有关 |
| 掩码 + Softmax | mask 置 $-\infty$，`softmax(dim=-1)` | `[B, H, T_q, T_k]` | float mask 与 softmax 保持 fp32 工作精度；归一化发生在最后一维（key 维）；全 masked 行单独处理 |
| 加权求和 | `attn_weights @ v` | `[B, H, T_q, d_k]` | 仅当未应用 dropout 且该行至少有一个有效 key 时，`attn_weights` 行和为 1，才是对所有 key value 的凸组合；全屏蔽行行和为 0，训练态 dropout 会改变行和（如单 key、`dropout_p=0.5` 时可为 0 或 2）；$T_q$ 与 $T_k$ 可不同 |
| 合头 | `.transpose(1, 2).contiguous().view(B, T, D)` | `[B, T, D]` | 先换回 `[B, T, H, d_k]`，再合并 `H` 与 `d_k`；是否必须拷贝取决于 stride，`H>1 且 T>1` 时通常需要 `contiguous()`，`H=1` 或 `T=1` 等可能无需拷贝 |
| 输出投影 | `out_proj(context)` | `[B, T, D]` | 把不同 head 的信息混合后映射回模型维度，便于残差连接 |

如果只记一句话：**拆头是 `view(B, T, H, d_k)` 再 `transpose(1, 2)`；合头是 `transpose(1, 2)` 再 `contiguous().view(B, T, D)`。** 前半段先拆 `d_k` 再换轴，后半段先换轴再合 `D`，方向正好相反。

## 3. 40 行白板满分代码逐块精讲

下面是面向白板的精简主干（约 40 行核心逻辑，不含 import 与空行，省略防御性参数校验）。它与 `mha.py` 使用完全相同的函数名、参数名、返回顺序、shape 约定、工作精度与 mask 语义；生产版 `mha.py` 只是在此基础上补齐了 `ValueError` 校验与 `_validate_attention_mask`，并在 `MultiHeadAttention` 里把调用关系展开成清晰的英文 shape 注释。

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
def scaled_dot_product_attention_manual(q, k, v, attention_mask=None, is_causal=False, dropout_p=0.0, training=False):
    d_k = q.shape[-1]
    out_dtype = q.dtype
    compute_dtype = torch.promote_types(out_dtype, torch.float32)  # half inputs -> fp32
    with torch.autocast(device_type=q.device.type, enabled=False):  # keep fp32 under outer autocast
        q, k, v = q.to(compute_dtype), k.to(compute_dtype), v.to(compute_dtype)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(d_k)        # [B, H, T_q, T_k]
        if is_causal:
            allowed = torch.ones((q.shape[-2], k.shape[-2]), device=q.device, dtype=torch.bool).tril(diagonal=0)
            scores = scores.masked_fill(~allowed, float("-inf"))
        if attention_mask is not None:
            if attention_mask.ndim == 2 and attention_mask.shape == (q.shape[0], k.shape[-2]):
                mask = attention_mask[:, None, None, :]  # [B, T_k] padding mask first
            else:
                mask = attention_mask                    # broadcast to [B, H, T_q, T_k]
            if mask.dtype == torch.bool:
                scores = scores.masked_fill(~mask, float("-inf"))
            else:
                scores = scores + mask.to(compute_dtype)
        all_masked = torch.isneginf(scores).all(dim=-1, keepdim=True)
        scores = torch.where(all_masked, torch.zeros_like(scores), scores)
        attn_weights = torch.softmax(scores, dim=-1).masked_fill(all_masked, 0.0)
        if dropout_p > 0.0 and training:
            attn_weights = F.dropout(attn_weights, p=dropout_p, training=True)
        context = (attn_weights @ v).to(out_dtype)  # [B, H, T_q, d_k]
        return context, attn_weights.to(out_dtype)  # [B, H, T_q, T_k]

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.0, bias=False):
        super().__init__()
        self.d_model, self.num_heads = d_model, num_heads
        self.head_dim, self.dropout = d_model // num_heads, dropout
        self.q_proj = nn.Linear(d_model, d_model, bias=bias)
        self.k_proj = nn.Linear(d_model, d_model, bias=bias)
        self.v_proj = nn.Linear(d_model, d_model, bias=bias)
        self.out_proj = nn.Linear(d_model, d_model, bias=bias)

    def forward(self, x, attention_mask=None, is_causal=True):
        B, T, D = x.shape
        H, d_k = self.num_heads, self.head_dim
        q = self.q_proj(x).view(B, T, H, d_k).transpose(1, 2)  # [B, H, T, d_k]
        k = self.k_proj(x).view(B, T, H, d_k).transpose(1, 2)  # [B, H, T, d_k]
        v = self.v_proj(x).view(B, T, H, d_k).transpose(1, 2)  # [B, H, T, d_k]
        context, attn_weights = scaled_dot_product_attention_manual(
            q, k, v, attention_mask=attention_mask, is_causal=is_causal, dropout_p=self.dropout, training=self.training,
        )                                                      # [B, H, T, d_k], [B, H, T, T]
        context = context.transpose(1, 2).contiguous().view(B, T, D)
        return self.out_proj(context), attn_weights            # [B, T, D], [B, H, T, T]
```

### 3.1 投影与拆头：`[B, T, D] → [B, H, T, d_k]`

`q_proj`、`k_proj`、`v_proj` 都是 `nn.Linear(D, D, bias=bias)`，对每个 token 独立做线性变换，所以输入输出都是 `[B, T, D]`。随后 `.view(B, T, H, d_k)` 把最后一维 `D` 拆成 `H × d_k`，语义是“第 `t` 个 token 的第 `h` 个 head 的 `d_k` 维向量”。但此时轴顺序是 `B, T, H, d_k`，序列维 `T` 夹在 batch 与 head 之间；必须 `.transpose(1, 2)` 交换 `T` 与 `H`，得到 `[B, H, T, d_k]`，才能让每个 head 独立完成 `[T, d_k] @ [d_k, T]` 的注意力计算。

这里有两个细节值得在白板上主动说明：

- `nn.Linear` 的输出在最后一维连续，因此 `view(B, T, H, d_k)` 一定合法；`transpose(1, 2)` 只交换 stride 元数据、不搬数据，通常使张量变为非连续（`H=1` 或 `T=1` 时转置后仍可能连续）。
- `self.head_dim = d_model // num_heads`，头部维度 `d_k` 与模型总维度 `D = H * d_k` 是两个不同概念，后面缩放只能使用 `d_k`。

### 3.2 缩放点积：`scores = QK^T / sqrt(d_k)`

`q @ k.transpose(-2, -1)` 把 `[B, H, T_q, d_k]` 与 `[B, H, d_k, T_k]` 相乘，得到 `[B, H, T_q, T_k]` 的原始打分。除以 `math.sqrt(d_k)` 后得到缩放后的 logits。注意这里用的是 `q.shape[-1]`，即每个 head 的维度 `d_k`，而不是 `D`。如果做 cross-attention，`q` 的序列长度 `T_q` 与 `k/v` 的 `T_k` 可以不同，`scores` 与 `attn_weights` 相应变成 `[B, H, T_q, T_k]`，矩阵乘自动处理，不需要额外改代码。

**工作精度与返回 dtype**：`mha.py` 与白板版先取 `out_dtype = q.dtype`、`compute_dtype = torch.promote_types(out_dtype, torch.float32)`（fp64 保持 fp64，fp32/fp16/bf16 统一提升到 fp32），把 Q/K/V 转到 `compute_dtype` 后再算 `QK^T / sqrt(d_k)`、加 mask、softmax 与 `AV`，返回前把 `context` 与 `attn_weights` 转回 `out_dtype`。整个计算区包在 `with torch.autocast(device_type=q.device.type, enabled=False):` 中：否则即使操作数显式转成了 fp32，外层 `torch.autocast`（例如 `torch.autocast("cpu", dtype=torch.float16)`）仍会把 fp32 矩阵乘降回 fp16，导致 $QK^T$ 与 $AV$ 重新溢出。这样半精度输入不会在 `QK^T` 阶段因点积超过半精度上限而溢出（例如 $d_k=64$、$Q=K=32$ 时未缩放点积为 $64 \times 32 \times 32 = 65536$，已超过 fp16 最大值 65504），也不会提前把 fp32 加性 mask 降到半精度而损失偏置精度；接口返回的 dtype 仍与输入一致。

### 3.3 Mask 语义与组合：causal、padding 与广播

`mha.py` 与单测统一采用下面的 mask 规则：

| Mask 类型 | 取值语义 | 支持形状 | 组合方式 |
|---|---|---|---|
| `is_causal=True` | 保留 $j \le i$，屏蔽 $j > i$ | 内部生成 `[T_q, T_k]` 的 `tril(diagonal=0)` bool 掩码 | 与 `attention_mask` 取逻辑与（对 bool）或叠加 $-\infty$（对 float） |
| bool `attention_mask` | `True` = 保留可关注，`False` = 屏蔽（与 PyTorch SDPA 一致） | `[B, T_k]` 优先解释为 key padding mask（所有 head、所有 query 共享）；其余任意形状只要可广播到 `[B, H, T_q, T_k]` 即可，例如 `[T_k]`、`[T_q, T_k]`、`[H, T_q, T_k]`、`[B, 1, T_q, T_k]`、`[B, H, T_q, T_k]` | `scores.masked_fill(~mask, -inf)` |
| float 加性 `attention_mask` | `0.0` = 保留，$-\infty$ = 屏蔽 | 同上：`[B, T_k]` 优先按 key padding 解释，其余可广播到 `[B, H, T_q, T_k]` 的形状（包括 `[T_k]`、`[T_q, T_k]`、`[H, T_q, T_k]`、`[B, 1, T_q, T_k]` 等） | `scores = scores + mask.to(compute_dtype)` |

非法 dtype（既不是 bool 也不是浮点）或形状不能广播到 `[B, H, T_q, T_k]` 都会在 `mha.py` 的 `_validate_attention_mask` 中抛出 `ValueError`。以单测维度 `B=2, H=3, T_q=4, T_k=5` 为例，非法形状包括 `[T_k+1]=[6]`、`[B, T_k+1]=[2, 6]`、`[B+1, T_k]=[3, 5]`、`[H+1, T_q, T_k]=[4, 4, 5]`、`[B, 2, T_q, T_k]=[2, 2, 4, 5]`、`[B, 1, 1, T_q, T_k]=[2, 1, 1, 4, 5]`；注意非法与否取决于实际维度，例如若 `T_q=B+1`，`[B+1, T_k]` 就会恰好对齐 `[T_q, T_k]` 而成为合法广播 mask。形状校验顺序是：若 `attention_mask.ndim == 2` 且形状恰为 `(B, T_k)`，先按 key padding 语义扩成 `[B, 1, 1, T_k]`（即使形状同时满足 `B == T_q` 等歧义条件，也优先保持 padding 语义，单测 `test_2d_batch_key_padding_mask_keeps_priority` 覆盖）；其余形状统一用 `torch.broadcast_shapes(shape, (B, H, T_q, T_k))` 校验，只有广播结果恰好等于 `[B, H, T_q, T_k]` 才合法。白板版用 `attention_mask.ndim == 2 and attention_mask.shape == (q.shape[0], k.shape[-2])` 做同样的特判，其余形状直接依赖 PyTorch 广播；生产版把同样的归一化逻辑与校验集中到 helper 中，保证 `mha.py` 与白板版的数值路径一致。对应单测：`test_broadcastable_attention_mask_shapes_match_sdpa`、`test_2d_batch_key_padding_mask_keeps_priority`、`test_invalid_attention_mask_shape_and_dtype`。

组合时的顺序是：先按 `is_causal` 把上三角置为 $-\infty$，再叠加 `attention_mask`。对于 bool mask，布尔运算等价于“合法位置 = causal 下三角 ∩ mask 为 True”；对于 float 加性 mask，合法位置保持原分数（加 `0.0`），被屏蔽位置变成 $-\infty$（有限数加 $-\infty$ 仍是 $-\infty$）。如果某个 query 行的所有 key 都被屏蔽，该行就会变成全 $-\infty$，进入下一节的防 NaN 处理。

### 3.4 Softmax、全 masked 行防 NaN 与 Dropout

普通行直接做 `softmax(dim=-1)` 即可；分数与 softmax 都在 `compute_dtype`（半精度输入时为 fp32）下完成，避免半精度溢出。真正容易翻车的是**整行全被屏蔽**的情况，例如：

- 一个 batch 样本全是 padding，key padding mask 全为 `False`；
- causal mask 叠加左侧 padding：某个 query 位置之前（含自身）没有任何有效 key，整行允许位置为空；
- 用户传入的加性 mask 在某个 query 行全部为 $-\infty$。

如果直接对全 $-\infty$ 行做 softmax，数值稳定实现会先减去行最大值：$-\infty - (-\infty)$ 在 IEEE 754 中产生 `NaN`，于是前向输出 NaN，反向梯度也 NaN。`mha.py` 的处理分四步，且全部使用非原地操作：

1. 检测整行是否全为 $-\infty$：`all_masked = torch.isneginf(scores).all(dim=-1, keepdim=True)`，形状 `[B, H, T_q, 1]`。
2. 只把这些整行替换成 `0.0`：`scores = torch.where(all_masked, torch.zeros_like(scores), scores)`。注意用 `torch.where` 而不是原地修改，避免破坏 autograd 需要的中间量。
3. 在 `compute_dtype` 下做 softmax：`attn_weights = torch.softmax(scores, dim=-1)`。第 3.2 节已把 `scores` 提升到 `compute_dtype`（半精度输入为 fp32，避免 exp 与累加在 fp16/bf16 下溢出），再做 `attn_weights.masked_fill(all_masked, 0.0)` 把这整行的权重精确置零，返回前才转回 `q.dtype`。
4. 乘以 `V`：在 Q/K/V 有限、未溢出（无 NaN/Inf）、上游梯度有限，且 mask 只包含合法 bool 值、有限加性值或 $-\infty$ 屏蔽值（不含 NaN 或 $+\infty$）的前提下，全 masked 行的 `attn_weights` 严格为 `0.0`，所以 `context` 该行严格为 `0.0`。反向传播时，`masked_fill` 之后这些位置的上游梯度为 0，`torch.where` 在 `all_masked` 为 True 时选择常量 0 分支，梯度不会回传到 `scores`，因此 `q` 在该行的梯度、以及 `k/v` 来自该行的梯度贡献均为有限值 `0.0`，不会出现 NaN/Inf。若 V 本身含 NaN/Inf，则 $0 \times \text{NaN}$ 仍是 NaN，零输出的前提不再成立。

这里还有一个容易忽略的边界：**全 masked 防 NaN 只处理“整行 $-\infty$”这一种情况，不能把真正的 NaN 输入静默吞掉，也要区分 logits 中的 NaN 与 V 中的 NaN**：

- Q/K 中的 NaN 会进入 `scores`（logits）。`torch.isneginf(nan)` 为 `False`，因此未屏蔽位置的 NaN logit 不会被 `all_masked` 命中，而会穿过 softmax 让该行权重与 context 变成 NaN（`test_nan_inputs_are_not_silently_masked`）。若该位置被 bool mask 屏蔽，`masked_fill(~mask, -inf)` 会把被屏蔽 Q/K 产生的 NaN 分数直接覆盖成 $-\infty$，NaN 可以不外显；float 加性 mask 与 NaN 相加仍是 NaN，既不会隐藏它，也不会被识别为整行 $-\infty$。
- V 不经过 mask 与 softmax：即使 `attn_weights` 全有限、mask 完全正确，`attn_weights @ V` 也会把 V 的 NaN 直接带进 context（`test_v_nan_is_not_swallowed_by_softmax`），softmax 的防 NaN 逻辑无法覆盖这种情况。

半精度回归：`test_low_precision_large_scores_and_fully_masked_do_not_overflow`（fp16/bf16 参数化）覆盖 $d_k=64$、$Q=K=32$、$V=1$ 时 causal 前向与梯度不溢出、以及全 $-\infty$ 浮点 mask 下输出与 Q/K/V 梯度有限且严格为零；`test_low_precision_keeps_float32_additive_mask_precision`（fp16/bf16 参数化）覆盖分数 512 叠加 fp32 偏置 `[0, 0.2]` 时仍保留 $0.5498$ 附近的概率，不会像旧实现那样提前降精度成 $0.5$。

autocast 回归：`test_autocast_keeps_large_score_and_fully_masked_work_precision`（fp32/fp16 参数化）与 `test_multihead_attention_autocast_keeps_fp32_work_precision` 在外层 `torch.autocast("cpu", dtype=torch.float16)` 内复跑同组大分数 causal、全 $-\infty$ 浮点 mask 与 FP32 参数 MHA，并结合非零上游梯度反传；验证计算区禁用 autocast 后，`QK^T`、softmax 与 `AV` 仍按声明精度执行且梯度有限。`test_autocast_keeps_av_matmul_fp32_precision` 另以单 key、FP32 `V=1.0001` 检验外层 CPU FP16 autocast 下 `AV` 仍输出 `1.0001`（若把 `AV` 移出禁用区会退化为 `1.0`）。

Dropout 只在 `dropout_p > 0.0 and training` 时通过 `F.dropout(attn_weights, p=dropout_p, training=True)` 作用在 softmax 之后的权重上，随后再与 `V` 相乘；`eval()` 或 `dropout=0.0` 时完全关闭，保证数值对齐测试可复现。由于 dropout 作用在 softmax 之后且不重新归一化，训练态该行权重和不再保证为 1（单 key 时可为 0 或 2）；只有未应用 dropout 且至少有一个有效 key 的行权重和为 1，全屏蔽行权重和为 0。生产版 `mha.py` 额外校验 `0.0 <= dropout_p < 1.0` 与 `0.0 <= dropout < 1.0`，越界抛出 `ValueError`。

### 3.5 加权求和、合头与输出投影

`context = attn_weights @ v` 在 `compute_dtype` 中完成加权求和，再转回 `out_dtype`，得到 `[B, H, T_q, d_k]`。随后 `context.transpose(1, 2)` 变回 `[B, T, H, d_k]`，再用 `.contiguous().view(B, T, D)` 合并 head 维与 `d_k` 维，得到 `[B, T, D]`。最后 `out_proj(context)` 学习不同 head 之间的线性混合，输出 `[B, T, D]`。对于全 masked 的 query 行，在输入有限未溢出的前提下，`out_proj` 在默认 `bias=False` 时输出行也严格为 `0.0`；若显式设置 `bias=True`，attention context 仍严格为 `0.0`，最终输出行等于 `out_proj.bias`，这是线性层偏置的正常语义。

`contiguous()` 不是可有可无的装饰，但是否真的发生拷贝取决于 stride：`transpose(1, 2)` 只改变 size/stride，不搬运数据；当 `H>1` 且 `T>1` 时，同一 token 的不同 head 在内存中通常不相邻，直接 `.view(B, T, D)` 会因为 stride 不兼容而报错（详见 Bug 2）。当 `H=1` 或 `T=1` 等退化维度使转置后的 stride 恰好兼容时，直接 `.view(B, T, D)` 也能成功且不产生拷贝；通用实现仍保留 `.contiguous().view(...)`，避免依赖这种特例。

### 3.6 白板精简版与 `mha.py` 生产版对照

两者的核心数学、API 命名、shape 约定、工作精度、mask 语义和全 masked 防 NaN 逻辑完全一致；差异只在防御性校验与封装可读性：

| 项目 | 白板精简版（本文代码块） | `mha.py` 生产版 |
|---|---|---|
| 函数名与参数 | `scaled_dot_product_attention_manual(q, k, v, attention_mask=None, is_causal=False, dropout_p=0.0, training=False)`；`MultiHeadAttention(d_model, num_heads, dropout=0.0, bias=False)` 与 `forward(x, attention_mask=None, is_causal=True)` | 完全一致 |
| 返回顺序 | `(context, attn_weights)` / `(output, attn_weights)` | 完全一致 |
| 超参数校验 | 省略 | `d_model > 0`、`num_heads > 0`、`d_model % num_heads == 0`、`0 <= dropout < 1`，否则 `ValueError` |
| 输入校验 | 省略 | `x.ndim == 3`、`x.shape[-1] == d_model`、`q/k/v` 4D、shape/dtype/device 一致性、`dropout_p` 范围，否则 `ValueError` |
| Mask 校验 | `[B, T_k]` 特判扩展，其余形状直接依赖广播，展示 bool/float 分支 | `_validate_attention_mask` 校验 dtype、device；`[B, T_k]` 优先 padding，其余按 `torch.broadcast_shapes` 校验可广播到 `[B, H, T_q, T_k]`，非法形状/dtype 抛 `ValueError` |
| 工作精度与返回 dtype | `out_dtype = q.dtype`，计算区用 `with torch.autocast(device_type=q.device.type, enabled=False):` 禁止外层 autocast 降精度；Q/K/V 提升到 `compute_dtype = torch.promote_types(out_dtype, torch.float32)` 后算 scores、mask、softmax 与 `AV`，返回前转回 `out_dtype` | 完全一致 |
| 全 masked 行 | `isneginf(...).all` + `torch.where` + `masked_fill(..., 0.0)` | 完全一致 |
| Dropout | `F.dropout(..., training=True)` 仅训练且 `dropout_p > 0` | 完全一致 |

## 4. 面试官最常抓的 4 个手写 Bug

### Bug 1：忘了 `.transpose(1, 2)`，直接把 `[B, T, H, d_k]` `.view(B, H, T, d_k)`

错误写法：

```python
# 错：view 不会交换维度语义，只会按内存顺序重新切块
q = self.q_proj(x).view(B, H, T, d_k)
```

为什么危险：`[B, T, H, d_k]` 与 `[B, H, T, d_k]` 的元素总数都是 `B * T * H * d_k`，所以 `.view` 不会报错，输出 shape 也“看起来正确”。但 `[B, T, H, d_k]` 的内存顺序是 **token 优先**（先排完一个 token 的 `H` 个 head），而 `[B, H, T, d_k]` 期望的内存顺序是 **head 优先**（先排完一个 head 的所有 token）。直接 `view` 会把不同 token、不同 head 的切片重新拼接：例如 `T=2, H=2, d_k=2` 时，错误实现里 head 0 的第二个 token 实际拿到的是原 token 0、head 1 的数值。结果还能继续算、不抛异常，但每个 head 看到的“序列”已经错位，属于最典型的静默语义错误。

正确写法：

```python
q = self.q_proj(x).view(B, T, H, d_k).transpose(1, 2)  # [B, H, T, d_k]
```

如何抓出来：单测 `test_multihead_attention_matches_sdpa` 与 `test_sequence_lengths_match_sdpa_and_causal_weights` 会把整个 `MultiHeadAttention` 输出与 `F.scaled_dot_product_attention` 参考实现按 `atol=1e-5` 对拍；Bug 1 在随机权重下会立刻产生明显误差。

### Bug 2：`.transpose(1, 2)` 后忘了 `.contiguous()`，直接 `.view(B, T, D)`

错误写法：

```python
# 错：[B, H, T, d_k] -> transpose 后是 [B, T, H, d_k]，但 stride 不连续
context = context.transpose(1, 2).view(B, T, D)
```

为什么可能报错：`transpose` 只是交换 size/stride，不移动底层数据。当转置后的 stride 不兼容把 `H` 与 `d_k` 合并时，PyTorch 的 `.view` 无法在不拷贝的前提下完成，于是抛出类似 `RuntimeError: view size is not compatible with input tensor's size and stride (at least one dimension spans across two contiguous subspaces). Use .reshape(...) instead.` 的错误；典型情况是 `H>1` 且 `T>1`（转置成 `[B, T, H, d_k]` 后，同一 token 的不同 head 在内存中并不相邻）。失败与否取决于 stride，而不是只看 `H`：例如 `H=1` 或 `T=1` 时转置后的 stride 仍兼容，直接 `.view(B, T, D)` 可以成功且不拷贝；不要依赖这些退化特例。

正确写法：

```python
context = context.transpose(1, 2).contiguous().view(B, T, D)
```

当 stride 不兼容时，`contiguous()` 会按目标逻辑顺序拷贝成连续张量，之后 `.view` 就能安全合并。也可以用 `context.transpose(1, 2).reshape(B, T, D)`：`.reshape` 在无法直接 view 时会隐式拷贝一份，效果相同，但 `.contiguous().view` 把“这里可能发生一次显存拷贝”写得更显式，面试时更容易解释清楚。注意前半段 `nn.Linear(x).view(B, T, H, d_k)` 通常不需要 `contiguous()`，因为线性层输出本身连续；`transpose` 换轴之后是否需要拷贝取决于 stride（`H>1` 且 `T>1` 通常需要，`H=1` 或 `T=1` 可能无需拷贝），通用写法保留 `.contiguous().view` 或 `.reshape` 最稳妥。

### Bug 3：mask 填 `0` 而不是 `-inf`

错误写法常见有两种：

```python
# 错法 A：在 softmax 前把被屏蔽位置填成 0
scores = scores.masked_fill(~allowed, 0.0)

# 错法 B：softmax 后把被屏蔽位置乘 0，但不重新归一化
attn_weights = attn_weights * allowed
```

错法 A 中，被屏蔽位置的 logit 是 `0`，经过 softmax 后 $e^0 = 1$，仍然会分到非零概率；例如 causal mask 下未来 token 依然会泄漏进当前 token 的输出，而且 mask 本身反而把原本的负分数拉到了 0，语义完全变了。错法 B 虽然把屏蔽位置权重置 0，但有效位置的权重之和不再为 1，且未来 token 在 softmax 分母里仍然参与了归一化，输出幅度会被系统性缩小。

正确做法是在 softmax **之前**把被屏蔽位置置为精确的 $-\infty$：$e^{-\infty}=0$，有效位置重新归一化后和为 1，被屏蔽位置权重严格为 `0.0`。实现上先用 bool mask 或加性 float mask 把 `scores` 中对应位置变成 $-\infty$，再做 softmax。不要用 `-1e9` 之类“近似负无穷”代替：在 fp16 下直接 `masked_fill(..., -1e9)` 会因超出半精度表示范围抛出 `RuntimeError: value cannot be converted to type c10::Half without overflow`，并不会自动变成 $-\infty$（需要显式写 `float("-inf")`）；在 fp32/bf16 下 `-1e9` 虽然是有限值，但遇到整行全 masked 时会得到近似均匀分布而不是全零权重，仍会悄悄泄漏权重。

接着就是全 $-\infty$ 行的 Softmax NaN 陷阱：如果一行所有位置都被屏蔽，直接 softmax 会因 $-\infty - (-\infty)$ 产生 NaN。修复方式见 3.4 节：用 `torch.isneginf(scores).all(dim=-1, keepdim=True)` 找出整行被屏蔽的位置，用非原地 `torch.where(all_masked, torch.zeros_like(scores), scores)` 替换后在 `compute_dtype`（半精度输入为 fp32）下 softmax，并用 `masked_fill(all_masked, 0.0)` 把整行权重清零（返回前转回输入 dtype）。在 Q/K/V 有限、未溢出（无 NaN/Inf）、上游梯度有限，且 mask 只含合法 bool 值、有限加性值或 $-\infty$ 屏蔽值（不含 NaN/+Inf）的前提下，前向输出行严格为 `0.0`，反向梯度为有限值 `0.0`；同时不会吞掉真正的 NaN 输入（logits NaN 与 V NaN 的区别见 3.4）。对应单测：`test_fully_masked_rows_are_finite_and_zero[bool]`、`test_fully_masked_rows_are_finite_and_zero[float]`、`test_multihead_attention_fully_masked_rows_gradients_are_finite`、`test_low_precision_large_scores_and_fully_masked_do_not_overflow`（fp16/bf16 参数化，同时覆盖半精度 causal 大分数不溢出与全 $-\infty$ 浮点 mask 零输出/零梯度）、`test_autocast_keeps_large_score_and_fully_masked_work_precision`（fp32/fp16 参数化，外层 autocast 下同组验证）。

### Bug 4：除以 `d_model` 或 `sqrt(d_model)`，而不是 `sqrt(d_k)`

错误写法：

```python
scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_model)  # 错
scores = (q @ k.transpose(-2, -1)) / self.d_model            # 也错
```

先看正确缩放 $\sqrt{d_k}$ 的方差推导。假设 $q_i, k_i$（$i=1,\dots,d_k$）独立同分布，均值 0、方差为 1（若方差为 $\sigma^2$，则下文 $\operatorname{Var}(s)$ 变为 $d_k\sigma^4$，缩放后仍与 $d_k$ 无关，结论不变）。点积

$$
s = \sum_{i=1}^{d_k} q_i k_i
$$

的均值为 0，且由于各维独立，方差为

$$
\operatorname{Var}(s) = \sum_{i=1}^{d_k} \operatorname{Var}(q_i k_i) = d_k.
$$

也就是说，点积的标准差是 $\sqrt{d_k}$。当 $d_k$ 从 64 增到 128 时，logits 的典型幅度会随 $\sqrt{d_k}$ 增大，softmax 很容易进入饱和区（某一个位置概率接近 1，其余接近 0）。此时 softmax 的雅可比矩阵

$$
\frac{\partial p_i}{\partial s_j} = p_i(\delta_{ij} - p_j)
$$

几乎全部趋近于 0，反向传播到 $Q/K$ 的梯度随之消失，这就是大 $d_k$ 下不缩放导致梯度饱和的原因。除以 $\sqrt{d_k}$ 后，缩放后 logits 的方差变为

$$
\operatorname{Var}\!\left(\frac{s}{\sqrt{d_k}}\right) = \frac{d_k}{d_k} = 1,
$$

softmax 的输入幅度与 $d_k$ 无关，训练更稳定。

再看两种错误缩放。因为 $D = d_{\text{model}} = H \cdot d_k$：

- 除以 $\sqrt{D}=\sqrt{H d_k}$ 时，logits 标准差变成 $\frac{\sqrt{d_k}}{\sqrt{H d_k}} = \frac{1}{\sqrt{H}}$。例如 $H=8$ 时标准差只有 $0.354$，分布被过度压平，attention 接近均匀分布，query/key 之间的区分度与梯度信号都被削弱。
- 除以 $D = H d_k$ 时，标准差变成 $\frac{\sqrt{d_k}}{H d_k} = \frac{1}{H\sqrt{d_k}}$，压平得更厉害；而且同样的 $d_k$ 会随 head 数 $H$ 改变缩放系数，明显违背“缩放只由每个 head 的点积维度 $d_k$ 决定”的统计规律。

单测 `test_pure_function_shapes_and_causal_mask` 里直接用 `(q @ k.transpose(-2, -1)) / math.sqrt(d_k)` 计算参考权重并逐元素比对，任何错除 `d_model` 或 `sqrt(d_model)` 的实现都会被立刻抓出来。

## 5. 实跑单测、CPU 基准与时间/空间复杂度分析

### 5.1 实跑单测：52 passed

测试环境为 Python 3.12.12、PyTorch 2.16.0、pytest 9.2.0，本机无 CUDA，全部用例在 CPU 上确定性运行（每组随机用例均固定 `torch.manual_seed`）。在仓库根目录执行：

```bash
pytest -v coding/01-mha-causal-mask/test_mha.py
```

真实输出如下（`platform` 与 `rootdir` 中的本机解释器/仓库绝对路径已用 `<venv>`、`<repo-root>` 脱敏，测试项、进度与耗时保持原样；耗时随机器负载略有浮动）：

```text
============================= test session starts ==============================
platform darwin -- Python 3.12.12, pytest-9.2.0, pluggy-1.7.0 -- <venv>/bin/python
cachedir: .pytest_cache
rootdir: <repo-root>
collecting ... collected 52 items

coding/01-mha-causal-mask/test_mha.py::test_pure_function_shapes_and_causal_mask PASSED [  1%]
coding/01-mha-causal-mask/test_mha.py::test_multihead_attention_output_shapes PASSED [  3%]
coding/01-mha-causal-mask/test_mha.py::test_backward_gradients_complete[False] PASSED [  5%]
coding/01-mha-causal-mask/test_mha.py::test_backward_gradients_complete[True] PASSED [  7%]
coding/01-mha-causal-mask/test_mha.py::test_pure_function_matches_sdpa[False] PASSED [  9%]
coding/01-mha-causal-mask/test_mha.py::test_pure_function_matches_sdpa[True] PASSED [ 11%]
coding/01-mha-causal-mask/test_mha.py::test_multihead_attention_matches_sdpa[False-False] PASSED [ 13%]
coding/01-mha-causal-mask/test_mha.py::test_multihead_attention_matches_sdpa[False-True] PASSED [ 15%]
coding/01-mha-causal-mask/test_mha.py::test_multihead_attention_matches_sdpa[True-False] PASSED [ 17%]
coding/01-mha-causal-mask/test_mha.py::test_multihead_attention_matches_sdpa[True-True] PASSED [ 19%]
coding/01-mha-causal-mask/test_mha.py::test_bool_padding_mask_matches_sdpa PASSED [ 21%]
coding/01-mha-causal-mask/test_mha.py::test_multihead_attention_matches_sdpa_with_bool_padding_mask PASSED [ 23%]
coding/01-mha-causal-mask/test_mha.py::test_multihead_attention_causal_isolation_is_exact[0] PASSED [ 25%]
coding/01-mha-causal-mask/test_mha.py::test_multihead_attention_causal_isolation_is_exact[2] PASSED [ 26%]
coding/01-mha-causal-mask/test_mha.py::test_multihead_attention_causal_isolation_is_exact[5] PASSED [ 28%]
coding/01-mha-causal-mask/test_mha.py::test_pure_function_causal_isolation_is_exact PASSED [ 30%]
coding/01-mha-causal-mask/test_mha.py::test_padding_and_causal_mask_combination PASSED [ 32%]
coding/01-mha-causal-mask/test_mha.py::test_float_additive_mask_matches_bool_mask PASSED [ 34%]
coding/01-mha-causal-mask/test_mha.py::test_fully_masked_rows_are_finite_and_zero[bool] PASSED [ 36%]
coding/01-mha-causal-mask/test_mha.py::test_fully_masked_rows_are_finite_and_zero[float] PASSED [ 38%]
coding/01-mha-causal-mask/test_mha.py::test_multihead_attention_fully_masked_rows_gradients_are_finite PASSED [ 40%]
coding/01-mha-causal-mask/test_mha.py::test_sequence_lengths_match_sdpa_and_causal_weights[1] PASSED [ 42%]
coding/01-mha-causal-mask/test_mha.py::test_sequence_lengths_match_sdpa_and_causal_weights[7] PASSED [ 44%]
coding/01-mha-causal-mask/test_mha.py::test_sequence_lengths_match_sdpa_and_causal_weights[16] PASSED [ 46%]
coding/01-mha-causal-mask/test_mha.py::test_sequence_lengths_match_sdpa_and_causal_weights[33] PASSED [ 48%]
coding/01-mha-causal-mask/test_mha.py::test_pure_function_cross_attention_tq_ne_tk PASSED [ 50%]
coding/01-mha-causal-mask/test_mha.py::test_dropout_training_vs_eval PASSED [ 51%]
coding/01-mha-causal-mask/test_mha.py::test_broadcastable_attention_mask_shapes_match_sdpa PASSED [ 53%]
coding/01-mha-causal-mask/test_mha.py::test_2d_batch_key_padding_mask_keeps_priority PASSED [ 55%]
coding/01-mha-causal-mask/test_mha.py::test_invalid_multihead_attention_hyperparameters[0-2-0.0] PASSED [ 57%]
coding/01-mha-causal-mask/test_mha.py::test_invalid_multihead_attention_hyperparameters[-8-2-0.0] PASSED [ 59%]
coding/01-mha-causal-mask/test_mha.py::test_invalid_multihead_attention_hyperparameters[16-0-0.0] PASSED [ 61%]
coding/01-mha-causal-mask/test_mha.py::test_invalid_multihead_attention_hyperparameters[16--2-0.0] PASSED [ 63%]
coding/01-mha-causal-mask/test_mha.py::test_invalid_multihead_attention_hyperparameters[10-3-0.0] PASSED [ 65%]
coding/01-mha-causal-mask/test_mha.py::test_invalid_multihead_attention_hyperparameters[16-4--0.1] PASSED [ 67%]
coding/01-mha-causal-mask/test_mha.py::test_invalid_multihead_attention_hyperparameters[16-4-1.0] PASSED [ 69%]
coding/01-mha-causal-mask/test_mha.py::test_invalid_multihead_attention_hyperparameters[16-4-1.5] PASSED [ 71%]
coding/01-mha-causal-mask/test_mha.py::test_invalid_forward_input_shape[x_shape0] PASSED [ 73%]
coding/01-mha-causal-mask/test_mha.py::test_invalid_forward_input_shape[x_shape1] PASSED [ 75%]
coding/01-mha-causal-mask/test_mha.py::test_invalid_forward_input_shape[x_shape2] PASSED [ 76%]
coding/01-mha-causal-mask/test_mha.py::test_invalid_attention_mask_shape_and_dtype PASSED [ 78%]
coding/01-mha-causal-mask/test_mha.py::test_invalid_pure_function_inputs PASSED [ 80%]
coding/01-mha-causal-mask/test_mha.py::test_nan_inputs_are_not_silently_masked PASSED [ 82%]
coding/01-mha-causal-mask/test_mha.py::test_v_nan_is_not_swallowed_by_softmax PASSED [ 84%]
coding/01-mha-causal-mask/test_mha.py::test_low_precision_large_scores_and_fully_masked_do_not_overflow[fp16] PASSED [ 86%]
coding/01-mha-causal-mask/test_mha.py::test_low_precision_large_scores_and_fully_masked_do_not_overflow[bf16] PASSED [ 88%]
coding/01-mha-causal-mask/test_mha.py::test_low_precision_keeps_float32_additive_mask_precision[fp16] PASSED [ 90%]
coding/01-mha-causal-mask/test_mha.py::test_low_precision_keeps_float32_additive_mask_precision[bf16] PASSED [ 92%]
coding/01-mha-causal-mask/test_mha.py::test_autocast_keeps_large_score_and_fully_masked_work_precision[fp32] PASSED [ 94%]
coding/01-mha-causal-mask/test_mha.py::test_autocast_keeps_large_score_and_fully_masked_work_precision[fp16] PASSED [ 96%]
coding/01-mha-causal-mask/test_mha.py::test_multihead_attention_autocast_keeps_fp32_work_precision PASSED [ 98%]
coding/01-mha-causal-mask/test_mha.py::test_autocast_keeps_av_matmul_fp32_precision PASSED [100%]

============================== 52 passed in 0.95s ==============================
```

这 52 个用例覆盖了：输出 shape、`bias=True/False` 下四个投影权重的非零有限梯度（`k_proj.bias` 只要求有限且近零，因为共享 key bias 给同一行加常数、softmax 后数学梯度为零）、纯函数与 `MultiHeadAttention`（含 `out_proj`）在 fp32 下对 PyTorch SDPA 的逐元素对齐（`atol=1e-5, rtol=0`）——causal 与普通 bool padding mask 在纯函数、模块两条路径均直接对拍，padding+causal 组合的直接对拍在模块测试，通用可广播 bool mask 的直接对拍在纯函数测试；模块与可广播用例中的 float 加性 mask 只与手写 bool 路径对拍（`atol=1e-6`，不直接对 SDPA），半精度纯函数回归对 SDPA 的容差为 fp16 `1e-3` / bf16 `1e-2`（加性偏置）以及两者均 `1e-3`（大分数/全屏蔽）；覆盖 `[T_k]` / `[T_q, T_k]` / `[H, T_q, T_k]` / `[B, 1, T_q, T_k]` / `[B, H, T_q, T_k]` 等可广播 mask 及 `[B, T_k]` padding 优先语义、扰动未来 token 时前缀输出严格 `torch.equal` 的因果隔离、bool 与 float 全 masked 行的前向/反向有限性与严格零输出、`T=1/7/16/33` 与 $T_q \ne T_k$、dropout 训练/推理差异、Q/K NaN 与 V NaN 的不同传播路径、fp16/bf16 下 $d_k=64$ 大分数 causal 与全 $-\infty$ 浮点 mask 不溢出且梯度有限、fp32 加性 mask 偏置精度保持、外层 `torch.autocast("cpu", dtype=torch.float16)` 下大分数 causal / 全屏蔽 / FP32 参数 MHA 的精度与梯度回归（含非零上游梯度）与单 key FP32 `V=1.0001` 的 `AV` 精度回归，以及所有 `ValueError` 校验。

### 5.2 CPU 基准实跑：`--seq-lens 64,128`

基准脚本自动检测 CUDA；没有 CUDA 时回退到 CPU，不调用任何 CUDA 专有 API，峰值显存列显示 `N/A (CPU)`。执行：

```bash
python coding/01-mha-causal-mask/benchmark_gpu.py --seq-lens 64,128
```

本机（CPU、fp32、batch=2、d_model=512、num_heads=8、warmup=3、iters=10）的真实输出：

```text
## Environment

- Python: 3.12.12
- PyTorch: 2.16.0
- Device: cpu
- Dtype: fp32
- Batch size: 2
- d_model: 512, num_heads: 8, head_dim: 64
- Warmup: 3, Iters: 10
- SDPA selection: auto (CPU default dispatch)

| Seq Len | Implementation | Latency (ms) | Peak Mem (MiB) |
|---:|---|---:|---:|
| 64 | Eager MHA | 0.662 | N/A (CPU) |
| 64 | PyTorch SDPA | 0.381 | N/A (CPU) |
| 128 | Eager MHA | 0.982 | N/A (CPU) |
| 128 | PyTorch SDPA | 0.636 | N/A (CPU) |
```

整条命令从解释器启动到退出本次实测 0.72 秒，满足 CPU 上 2 秒内退出的要求（表内延迟为一次真实执行结果，随机器负载略有浮动）。这里两条路径共享完全相同的 `q_proj/k_proj/v_proj/out_proj` 权重与投影，测的是包含投影和输出投影的端到端前向，而非同输出契约的纯注意力内核对比：Eager 路径仍构造并返回 `attn_weights`（随后由基准包装器丢弃），而 SDPA 路径只返回 `context`。因此这组数字适合观察两条实现端到端前向的差异，不应解读为只替换注意力内核的等输出微基准。需要注意，本机 CPU 上 SDPA 并不是“走数学内核”：同一台机器用 `torch.profiler` 跑 CPU SDPA（$T=64/128$）记录到的是 `aten::_scaled_dot_product_flash_attention_for_cpu`（PyTorch 的 CPU 融合内核，不是 CUDA FlashAttention 的 HBM/SRAM 分块路径）以及 `aten::scaled_dot_product_attention`。不同内核的差异来自浮点舍入与累加顺序，这组 CPU 数字不代表 A800 上的 FlashAttention 加速比。

脚本在 CUDA 模式下会用 `torch.cuda.synchronize()`、`torch.cuda.reset_peak_memory_stats()`、`torch.cuda.max_memory_allocated()` 测量前向延迟与相对基线的激活峰值显存，显存列单位为 MiB（按 $1024^2$ 字节换算）。`torch.backends.cuda.flash_sdp_enabled()` 只是控制调度是否允许 Flash 的开关，不能证明某次 SDPA 实际选中了 Flash 内核；默认自动模式下脚本仅打印该开关，传入 `--flash-only` 时改用 `torch.nn.attention.sdpa_kernel(SDPBackend.FLASH_ATTENTION)` 强制 SDPA 只能选择 FlashAttention（该后端配置只在 SDPA 的预热与计时外设置一次，Eager 仍在原始后端环境下测量，配置成本不计入 SDPA 前向延迟），无法使用时会直接报错，不会静默回退到其它后端（如 math、memory-efficient、cuDNN attention 等）。`--dtype auto` 在 CUDA 上默认选择 bf16（不支持时回退 fp16），也可用 `fp32/fp16/bf16` 显式覆盖。

### 5.3 A800 数据占位（待实跑）

本机没有 CUDA，因此本文**不填写任何 GPU 数字，也不编造 A800 基准结果**。拿到 A800 后执行同一脚本即可回填：

```bash
python coding/01-mha-causal-mask/benchmark_gpu.py --seq-lens 512,1024,2048,4096 --flash-only
```

加 `--flash-only` 是为了让 SDPA 在所有候选后端中仅允许 `SDPBackend.FLASH_ATTENTION`（`sdpa_kernel` 同时禁用 math、memory-efficient、cuDNN attention 等其它后端）：如果当前 PyTorch/GPU 组合无法使用 FlashAttention，命令会直接报错且不会回退到其它后端，从而确认回填的 SDPA 数据确实来自 FlashAttention（脚本输出中的 `SDPA selection` 行也会标注 `forced FlashAttention ... no fallback`）。脚本把 `sdpa_kernel` 配置放在每个序列长度的 SDPA 预热 + 计时区块之外一次性生效，Eager 保持原后端环境，因此 SDPA 延迟只统计前向本身，不含后端配置成本。默认自动模式只打印 `flash_sdp_enabled()` 开关，不能单独证明实际选中的内核，因此 A800 回填数据应以 `--flash-only` 的输出为准。

| Seq Len | Eager MHA Latency (ms) | Eager Peak Mem (MiB) | PyTorch SDPA Latency (ms) | SDPA Peak Mem (MiB) |
|---:|---:|---:|---:|---:|
| 512 | 待实跑 | 待实跑 | 待实跑 | 待实跑 |
| 1024 | 待实跑 | 待实跑 | 待实跑 | 待实跑 |
| 2048 | 待实跑 | 待实跑 | 待实跑 | 待实跑 |
| 4096 | 待实跑 | 待实跑 | 待实跑 | 待实跑 |

按理论预期，随着序列长度增大，Eager 路径的峰值显存应按 $O(T^2)$ 增长，长序列下会显著高于走 FlashAttention 核的 SDPA 路径；延迟差距也会随 $T$ 增大而拉大。这里仅陈述复杂度预期，实际数值以 A800 上跑出的输出为准。

### 5.4 时间与空间复杂度

记 batch 为 $B$、序列长度为 $T$（cross-attention 用 $T_q, T_k$）、模型维度 $D=d_{\text{model}}$、head 数 $H$、每头维度 $d_k = D/H$：

**1. 线性投影（时间 $O(BTD^2)$）**

`q_proj`、`k_proj`、`v_proj`、`out_proj` 都是 `[B, T, D] @ [D, D]`，单个投影约 $B T D^2$ 次乘加，四个加起来仍是 $O(BTD^2)$。参数量每个投影 $D^2 + D$（含 bias），总计 $4D^2$（`bias=False`）或 $4D^2 + 4D$（`bias=True`）。这部分与序列长度成线性关系，是自回归解码阶段和短序列场景的主要开销之一。

**2. 注意力计算（时间 $O(BT^2D)$）**

- 打分 $QK^\top$：$B \cdot H \cdot T_q \cdot T_k \cdot d_k = B T_q T_k D$ 次乘加；
- Softmax：对 $B H T_q T_k$ 个元素做归一化；固定 $d_k$ 时它同样随序列长度呈二次增长，只是工作量比两次矩阵乘少 $d_k$ 因子（每个 $(b,h,i,j)$ 元素只需 $O(1)$ 而非 $d_k$ 次乘加）；
- 加权求和 $AV$：$B \cdot H \cdot T_q \cdot T_k \cdot d_k = B T_q T_k D$ 次乘加。

因此 self-attention（$T_q=T_k=T$）的注意力部分时间为 $O(BT^2D)$，总前向时间为

$$
O(BTD^2 + BT^2D).
$$

投影项与注意力项的相对大小由 $T$ 与 $D$ 的比值决定：$T \ll D$ 时投影占主导；$T \gg D$ 时二次项 $BT^2D$ 占主导。以 $D=512$ 为例，$T$ 从 512 增长到 4096 时，注意力相对投影的比重会明显上升，这也是长上下文场景里 FlashAttention、GQA、稀疏注意力等优化集中发力在注意力项的原因。

**3. 显存（Eager 注意力矩阵为 $O(BHT^2)$、总激活为 $O(BHT^2+BTD)$；FlashAttention 激活为 $O(BTD)$）**

Eager 实现必须显式物化 `[B, H, T, T]` 的 `scores` 与 `attn_weights`（以及 softmax 中间量和反向传播保存的激活），**单个注意力矩阵**的元素数为 $B H T^2$，空间为 $O(BHT^2)$；整个 Eager 前向还要保存 Q/K/V/context 等 $O(BTD)$ 的张量，所以**总激活空间**是 $O(BHT^2 + BTD)$，不能只写成 $O(BHT^2)$。按公式估算，当 $B=2, H=8, T=4096$、fp16（每元素 2 字节）时，仅一张完整的 attention 权重矩阵就需要

$$
2 \times 8 \times 4096^2 \times 2\ \text{bytes} = 512\ \text{MiB}
$$

（这是复杂度公式的算术示例，不是实测 GPU 显存数据；实际 Eager 还会叠加 scores、softmax 中间张量与反向保存，开销更大。）

FlashAttention 的核心不是减少 FLOPs（注意力时间仍是 $O(BT^2D)$），而是把 $Q/K/V$ 分块搬入 GPU SRAM，用 online softmax 在块内累加并直接写出 $O$，不把完整 $T\times T$ 矩阵写回 HBM；反向传播时重算注意力块，用额外计算换显存与 HBM 带宽，因此激活显存降到 $O(BTD)$，消掉了 $O(BHT^2)$ 的注意力矩阵项。此外，KV Cache 的显存是另一条独立公式：每层每 token 缓存 K、V 各 $D$ 个元素，$L$ 层、batch $B$、缓存长度 $T_{\text{cache}}$ 共 $2 B L T_{\text{cache}} D$ 个元素。为压缩这份缓存，MQA/GQA 走的是减少 KV 头数的路线（缓存按 $H_{kv}/H$ 缩小，MQA 即 $H_{kv}=1$）；MLA 则把 K/V 联合压缩成低秩潜变量（latent）缓存，并额外缓存解耦的 RoPE 分量，通过低秩投影重建 K/V，并不是简单共享或减少 KV 头数。

**面试速记**：投影 $O(BTD^2)$、注意力 $O(BT^2D)$（固定 $d_k$ 时 Softmax 与矩阵乘同为序列长度二次，但工作量少 $d_k$ 因子）、Eager 注意力矩阵 $O(BHT^2)$、Eager 总激活 $O(BHT^2+BTD)$、FlashAttention 激活 $O(BTD)$；缩放除 $\sqrt{d_k}$；causal 保留 $j \le i$；mask 用 $-\infty$ 而非 0；全 masked 行用 `torch.where` + `masked_fill(..., 0.0)`，在输入有限未溢出时保证前向零输出、反向零梯度无 NaN。
