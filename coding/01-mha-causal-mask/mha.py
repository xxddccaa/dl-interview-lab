import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _validate_attention_mask(
    attention_mask: torch.Tensor,
    batch_size: int,
    num_heads: int,
    q_len: int,
    k_len: int,
    device: torch.device,
) -> torch.Tensor:
    if attention_mask.dtype != torch.bool and not attention_mask.is_floating_point():
        raise ValueError(
            "attention_mask must be a bool mask (True=keep) or a float additive mask "
            "(0.0=keep, -inf=mask)"
        )
    if attention_mask.device != device:
        raise ValueError("attention_mask must be on the same device as q/k/v")
    if attention_mask.ndim == 2 and attention_mask.shape == (batch_size, k_len):
        # Preserve [B, T_k] key-padding semantics before generic broadcasting.
        return attention_mask[:, None, None, :]
    target_shape = (batch_size, num_heads, q_len, k_len)
    try:
        broadcast_shape = torch.broadcast_shapes(attention_mask.shape, target_shape)
    except RuntimeError as exc:
        raise ValueError(
            f"attention_mask shape {tuple(attention_mask.shape)} is not broadcastable "
            f"to [B, H, T_q, T_k] = {target_shape}"
        ) from exc
    if broadcast_shape != target_shape:
        raise ValueError(
            f"attention_mask shape {tuple(attention_mask.shape)} broadcasts to "
            f"{tuple(broadcast_shape)}, expected {target_shape}"
        )
    return attention_mask


def scaled_dot_product_attention_manual(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    is_causal: bool = False,
    dropout_p: float = 0.0,
    training: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scaled dot-product attention returning both context and attention weights.

    Args:
        q: [B, H, T_q, d_k]
        k: [B, H, T_k, d_k]
        v: [B, H, T_k, d_k]
        attention_mask: bool mask (True=keep) or float additive mask (0.0=keep, -inf=mask).
            [B, T_k] is prioritized as a key-padding mask; any other shape must be
            broadcastable to [B, H, T_q, T_k].
        is_causal: mask keys j > i (upper triangle, diagonal=1) to -inf.
        dropout_p: dropout probability applied to attention weights.
        training: apply dropout only when True.

    Returns:
        context [B, H, T_q, d_k], attn_weights [B, H, T_q, T_k]
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("q, k, and v must all be 4D tensors [B, H, T, d_k]")
    if q.shape[-1] == 0:
        raise ValueError("head dimension d_k must be positive")
    if q.shape[:2] != k.shape[:2] or q.shape[-1] != k.shape[-1]:
        raise ValueError(
            "q and k must share batch, head, and head_dim sizes; "
            f"got {tuple(q.shape)} and {tuple(k.shape)}"
        )
    if k.shape != v.shape:
        raise ValueError(
            f"k and v must have the same shape; got {tuple(k.shape)} and {tuple(v.shape)}"
        )
    if not (q.dtype == k.dtype == v.dtype):
        raise ValueError("q, k, and v must have the same dtype")
    if not (q.device == k.device == v.device):
        raise ValueError("q, k, and v must be on the same device")
    if not 0.0 <= dropout_p < 1.0:
        raise ValueError(f"dropout_p must be in [0.0, 1.0), got {dropout_p}")

    batch_size, num_heads, q_len, d_k = q.shape
    k_len = k.shape[-2]

    # Compute scores and mask arithmetic in fp32 (fp64 stays fp64) to avoid half overflow
    # and premature precision loss; cast outputs back to the input dtype on return.
    out_dtype = q.dtype
    compute_dtype = torch.promote_types(out_dtype, torch.float32)

    # Outer autocast would downcast even explicit fp32 matmuls back to half; disable it
    # across scores, softmax, and AV so the declared compute_dtype is honored end to end.
    with torch.autocast(device_type=q.device.type, enabled=False):
        q_compute = q.to(compute_dtype)
        k_compute = k.to(compute_dtype)
        v_compute = v.to(compute_dtype)

        # Scale by sqrt(d_k), not d_model, to keep logit variance O(1) as d_k grows.
        scores = (q_compute @ k_compute.transpose(-2, -1)) / math.sqrt(d_k)  # [B, H, T_q, T_k]

        if is_causal:
            allowed = torch.ones((q_len, k_len), device=q.device, dtype=torch.bool).tril(diagonal=0)
            scores = scores.masked_fill(~allowed, float("-inf"))

        if attention_mask is not None:
            mask = _validate_attention_mask(
                attention_mask, batch_size, num_heads, q_len, k_len, q.device
            )
            if mask.dtype == torch.bool:
                scores = scores.masked_fill(~mask, float("-inf"))
            else:
                scores = scores + mask.to(compute_dtype)

        # Replace only rows that are entirely -inf; unmasked NaN scores stay visible.
        all_masked = torch.isneginf(scores).all(dim=-1, keepdim=True)  # [B, H, T_q, 1]
        scores = torch.where(all_masked, torch.zeros_like(scores), scores)
        attn_weights = torch.softmax(scores, dim=-1)  # compute_dtype, fp32 for half inputs
        attn_weights = attn_weights.masked_fill(all_masked, 0.0)  # [B, H, T_q, T_k]

        if dropout_p > 0.0 and training:
            attn_weights = F.dropout(attn_weights, p=dropout_p, training=True)

        context = (attn_weights @ v_compute).to(out_dtype)  # [B, H, T_q, d_k]
        attn_weights = attn_weights.to(out_dtype)

    return context, attn_weights


class MultiHeadAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout: float = 0.0,
        bias: bool = False,
    ) -> None:
        super().__init__()
        if d_model <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}")
        if num_heads <= 0:
            raise ValueError(f"num_heads must be positive, got {num_heads}")
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout}")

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
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        is_causal: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if x.ndim != 3:
            raise ValueError(f"x must be 3D [B, T, D], got shape {tuple(x.shape)}")
        if x.shape[-1] != self.d_model:
            raise ValueError(f"x last dim must equal d_model ({self.d_model}), got {x.shape[-1]}")

        batch_size, seq_len, _ = x.shape
        num_heads, head_dim = self.num_heads, self.head_dim

        # [B, T, D] -> [B, T, H, d_k] -> transpose(1, 2) -> [B, H, T, d_k]
        q = self.q_proj(x).view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)

        context, attn_weights = scaled_dot_product_attention_manual(
            q,
            k,
            v,
            attention_mask=attention_mask,
            is_causal=is_causal,
            dropout_p=self.dropout,
            training=self.training,
        )  # context [B, H, T, d_k], attn_weights [B, H, T, T]

        # [B, H, T, d_k] -> transpose(1, 2) -> [B, T, H, d_k] -> contiguous copy -> [B, T, D]
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        output = self.out_proj(context)  # [B, T, D]
        return output, attn_weights
