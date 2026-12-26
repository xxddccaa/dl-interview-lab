import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mha import MultiHeadAttention, scaled_dot_product_attention_manual


def _causal_allowed(q_len: int, k_len: int) -> torch.Tensor:
    return torch.ones((q_len, k_len), dtype=torch.bool).tril(diagonal=0)


def _reference_sdpa_mha(
    model: MultiHeadAttention,
    x: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    is_causal: bool = False,
) -> torch.Tensor:
    batch_size, seq_len, _ = x.shape
    num_heads, head_dim = model.num_heads, model.head_dim
    q = model.q_proj(x).view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)
    k = model.k_proj(x).view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)
    v = model.v_proj(x).view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)
    context = F.scaled_dot_product_attention(
        q, k, v, attn_mask=attention_mask, is_causal=is_causal
    )
    context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, model.d_model)
    return model.out_proj(context)


def _fully_masked_rows(key_mask: torch.Tensor, is_causal: bool = True) -> torch.Tensor:
    allowed = key_mask[:, None, :].expand(-1, key_mask.shape[-1], -1)
    if is_causal:
        allowed = allowed & _causal_allowed(key_mask.shape[-1], key_mask.shape[-1])[None]
    return ~allowed.any(dim=-1)


def test_pure_function_shapes_and_causal_mask():
    torch.manual_seed(0)
    batch_size, num_heads, q_len, k_len, d_k = 2, 3, 4, 5, 8
    q = torch.randn(batch_size, num_heads, q_len, d_k)
    k = torch.randn(batch_size, num_heads, k_len, d_k)
    v = torch.randn(batch_size, num_heads, k_len, d_k)

    context, weights = scaled_dot_product_attention_manual(q, k, v, is_causal=True)
    assert context.shape == (batch_size, num_heads, q_len, d_k)
    assert weights.shape == (batch_size, num_heads, q_len, k_len)

    allowed = _causal_allowed(q_len, k_len)
    assert torch.equal(weights[:, :, ~allowed], torch.zeros_like(weights[:, :, ~allowed]))
    torch.testing.assert_close(
        weights.sum(dim=-1),
        torch.ones(batch_size, num_heads, q_len),
        atol=1e-6,
        rtol=0.0,
    )

    scores = (q @ k.transpose(-2, -1)) / math.sqrt(d_k)
    scores = scores.masked_fill(~allowed, float("-inf"))
    expected_weights = torch.softmax(scores, dim=-1)
    torch.testing.assert_close(weights, expected_weights, atol=1e-6, rtol=0.0)
    torch.testing.assert_close(context, expected_weights @ v, atol=1e-6, rtol=0.0)

    context_nc, weights_nc = scaled_dot_product_attention_manual(q, k, v, is_causal=False)
    assert context_nc.shape == (batch_size, num_heads, q_len, d_k)
    assert weights_nc.shape == (batch_size, num_heads, q_len, k_len)
    torch.testing.assert_close(
        weights_nc.sum(dim=-1),
        torch.ones(batch_size, num_heads, q_len),
        atol=1e-6,
        rtol=0.0,
    )


def test_multihead_attention_output_shapes():
    torch.manual_seed(1)
    batch_size, seq_len, d_model, num_heads = 2, 7, 32, 4
    model = MultiHeadAttention(d_model=d_model, num_heads=num_heads).eval()
    x = torch.randn(batch_size, seq_len, d_model)

    output, weights = model(x, is_causal=True)
    assert output.shape == (batch_size, seq_len, d_model)
    assert weights.shape == (batch_size, num_heads, seq_len, seq_len)


@pytest.mark.parametrize("bias", [False, True])
def test_backward_gradients_complete(bias):
    torch.manual_seed(2)
    model = MultiHeadAttention(d_model=24, num_heads=4, bias=bias)
    x = torch.randn(2, 9, 24, requires_grad=True)

    output, attn_weights = model(x, is_causal=True)
    loss = output.square().mean() + attn_weights.square().mean()
    loss.backward()

    for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
        layer = getattr(model, name)
        assert layer.weight.grad is not None
        assert torch.isfinite(layer.weight.grad).all()
        assert layer.weight.grad.abs().sum().item() > 0.0
        if bias:
            assert layer.bias.grad is not None
            assert torch.isfinite(layer.bias.grad).all()
            if name == "k_proj":
                # A shared key bias adds a row-wise constant to every logit, which softmax
                # cancels exactly; only tiny floating-point rounding noise remains.
                assert layer.bias.grad.abs().max().item() < 1e-6
            else:
                assert layer.bias.grad.abs().sum().item() > 0.0
        else:
            assert layer.bias is None

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    assert x.grad.abs().sum().item() > 0.0


@pytest.mark.parametrize("is_causal", [False, True])
def test_pure_function_matches_sdpa(is_causal):
    torch.manual_seed(3)
    batch_size, num_heads, seq_len, d_k = 2, 3, 6, 8
    q = torch.randn(batch_size, num_heads, seq_len, d_k)
    k = torch.randn(batch_size, num_heads, seq_len, d_k)
    v = torch.randn(batch_size, num_heads, seq_len, d_k)

    context, _ = scaled_dot_product_attention_manual(q, k, v, is_causal=is_causal)
    expected = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
    torch.testing.assert_close(context, expected, atol=1e-5, rtol=0.0)


@pytest.mark.parametrize("is_causal", [False, True])
@pytest.mark.parametrize("bias", [False, True])
def test_multihead_attention_matches_sdpa(is_causal, bias):
    torch.manual_seed(4)
    batch_size, seq_len, d_model, num_heads = 2, 7, 32, 4
    model = MultiHeadAttention(
        d_model=d_model, num_heads=num_heads, dropout=0.0, bias=bias
    ).eval()
    x = torch.randn(batch_size, seq_len, d_model)

    output, _ = model(x, is_causal=is_causal)
    expected = _reference_sdpa_mha(model, x, is_causal=is_causal)
    torch.testing.assert_close(output, expected, atol=1e-5, rtol=0.0)


def test_bool_padding_mask_matches_sdpa():
    torch.manual_seed(5)
    batch_size, num_heads, q_len, k_len, d_k = 2, 3, 4, 6, 8
    q = torch.randn(batch_size, num_heads, q_len, d_k)
    k = torch.randn(batch_size, num_heads, k_len, d_k)
    v = torch.randn(batch_size, num_heads, k_len, d_k)
    key_mask = torch.tensor(
        [
            [True, True, True, True, False, False],
            [True, True, False, True, True, True],
        ]
    )

    context, weights = scaled_dot_product_attention_manual(
        q, k, v, attention_mask=key_mask, is_causal=False
    )
    expected = F.scaled_dot_product_attention(
        q, k, v, attn_mask=key_mask[:, None, None, :], is_causal=False
    )
    torch.testing.assert_close(context, expected, atol=1e-5, rtol=0.0)

    masked = ~key_mask[:, None, None, :].expand(batch_size, num_heads, q_len, k_len)
    assert torch.equal(weights[masked], torch.zeros_like(weights[masked]))
    torch.testing.assert_close(
        weights.sum(dim=-1),
        torch.ones(batch_size, num_heads, q_len),
        atol=1e-6,
        rtol=0.0,
    )


def test_multihead_attention_matches_sdpa_with_bool_padding_mask():
    torch.manual_seed(6)
    batch_size, seq_len, d_model, num_heads = 2, 7, 32, 4
    model = MultiHeadAttention(d_model=d_model, num_heads=num_heads, dropout=0.0).eval()
    x = torch.randn(batch_size, seq_len, d_model)
    key_mask = torch.tensor(
        [
            [True, True, True, True, False, False, False],
            [True, True, True, True, True, True, False],
        ]
    )

    output, weights = model(x, attention_mask=key_mask, is_causal=False)
    expected = _reference_sdpa_mha(
        model, x, attention_mask=key_mask[:, None, None, :], is_causal=False
    )
    torch.testing.assert_close(output, expected, atol=1e-5, rtol=0.0)
    masked = ~key_mask[:, None, None, :].expand(batch_size, num_heads, seq_len, seq_len)
    assert torch.equal(weights[masked], torch.zeros_like(weights[masked]))


@pytest.mark.parametrize("t", [0, 2, 5])
def test_multihead_attention_causal_isolation_is_exact(t):
    torch.manual_seed(7)
    batch_size, seq_len, d_model, num_heads = 2, 7, 24, 4
    model = MultiHeadAttention(d_model=d_model, num_heads=num_heads, dropout=0.0).eval()
    x1 = torch.randn(batch_size, seq_len, d_model)
    x2 = x1.clone()
    x2[:, t + 1 :, :] = x2[:, t + 1 :, :] + 10.0 * torch.randn_like(x2[:, t + 1 :, :])

    output1, _ = model(x1, is_causal=True)
    output2, _ = model(x2, is_causal=True)

    assert torch.equal(output1[:, : t + 1], output2[:, : t + 1])
    assert (output1[:, : t + 1] - output2[:, : t + 1]).abs().max().item() == 0.0
    assert not torch.equal(output1[:, t + 1 :], output2[:, t + 1 :])


def test_pure_function_causal_isolation_is_exact():
    torch.manual_seed(8)
    batch_size, num_heads, seq_len, d_k, t = 2, 3, 6, 8, 2
    q = torch.randn(batch_size, num_heads, seq_len, d_k)
    k = torch.randn(batch_size, num_heads, seq_len, d_k)
    v = torch.randn(batch_size, num_heads, seq_len, d_k)
    q2, k2, v2 = q.clone(), k.clone(), v.clone()
    q2[:, :, t + 1 :, :] += 10.0 * torch.randn_like(q2[:, :, t + 1 :, :])
    k2[:, :, t + 1 :, :] += 10.0 * torch.randn_like(k2[:, :, t + 1 :, :])
    v2[:, :, t + 1 :, :] += 10.0 * torch.randn_like(v2[:, :, t + 1 :, :])

    context1, _ = scaled_dot_product_attention_manual(q, k, v, is_causal=True)
    context2, _ = scaled_dot_product_attention_manual(q2, k2, v2, is_causal=True)

    assert torch.equal(context1[:, :, : t + 1], context2[:, :, : t + 1])
    assert (context1[:, :, : t + 1] - context2[:, :, : t + 1]).abs().max().item() == 0.0
    assert not torch.equal(context1[:, :, t + 1 :], context2[:, :, t + 1 :])


def test_padding_and_causal_mask_combination():
    torch.manual_seed(9)
    batch_size, seq_len, d_model, num_heads = 2, 7, 32, 4
    model = MultiHeadAttention(d_model=d_model, num_heads=num_heads, dropout=0.0).eval()
    x = torch.randn(batch_size, seq_len, d_model)
    key_mask = torch.tensor(
        [
            [True, True, True, True, True, False, False],
            [True, True, True, False, False, False, False],
        ]
    )

    output, weights = model(x, attention_mask=key_mask, is_causal=True)
    combined_allowed = _causal_allowed(seq_len, seq_len)[None] & key_mask[:, None, :]
    masked = ~combined_allowed[:, None, :, :].expand(batch_size, num_heads, seq_len, seq_len)
    assert torch.equal(weights[masked], torch.zeros_like(weights[masked]))
    torch.testing.assert_close(
        weights.sum(dim=-1),
        torch.ones(batch_size, num_heads, seq_len),
        atol=1e-6,
        rtol=0.0,
    )

    expected = _reference_sdpa_mha(
        model, x, attention_mask=combined_allowed[:, None, :, :], is_causal=False
    )
    torch.testing.assert_close(output, expected, atol=1e-5, rtol=0.0)


def test_float_additive_mask_matches_bool_mask():
    torch.manual_seed(10)
    batch_size, seq_len, d_model, num_heads = 2, 7, 32, 4
    model = MultiHeadAttention(d_model=d_model, num_heads=num_heads, dropout=0.0).eval()
    x = torch.randn(batch_size, seq_len, d_model)
    key_mask = torch.tensor(
        [
            [True, True, True, True, True, False, False],
            [True, True, True, False, False, False, False],
        ]
    )
    additive_mask = torch.where(
        key_mask,
        torch.zeros_like(key_mask, dtype=torch.float32),
        torch.full_like(key_mask, float("-inf"), dtype=torch.float32),
    )[:, None, None, :]

    output_bool, weights_bool = model(x, attention_mask=key_mask, is_causal=True)
    output_float, weights_float = model(x, attention_mask=additive_mask, is_causal=True)
    torch.testing.assert_close(output_float, output_bool, atol=1e-6, rtol=0.0)
    torch.testing.assert_close(weights_float, weights_bool, atol=1e-6, rtol=0.0)


@pytest.mark.parametrize("mask_kind", ["bool", "float"])
def test_fully_masked_rows_are_finite_and_zero(mask_kind):
    torch.manual_seed(11)
    batch_size, num_heads, seq_len, d_k = 2, 3, 7, 8
    q = torch.randn(batch_size, num_heads, seq_len, d_k, requires_grad=True)
    k = torch.randn(batch_size, num_heads, seq_len, d_k, requires_grad=True)
    v = torch.randn(batch_size, num_heads, seq_len, d_k, requires_grad=True)
    key_mask = torch.tensor(
        [
            [False, False, False, False, False, False, False],
            [False, False, True, True, True, False, False],
        ]
    )
    if mask_kind == "bool":
        attention_mask = key_mask
    else:
        attention_mask = torch.where(
            key_mask,
            torch.zeros_like(key_mask, dtype=torch.float32),
            torch.full_like(key_mask, float("-inf"), dtype=torch.float32),
        )[:, None, None, :]

    context, weights = scaled_dot_product_attention_manual(
        q, k, v, attention_mask=attention_mask, is_causal=True
    )
    allowed = key_mask[:, None, :] & _causal_allowed(seq_len, seq_len)[None]
    fully_masked = ~allowed.any(dim=-1)
    fully_masked_context = fully_masked[:, None, :, None].expand_as(context)
    fully_masked_weights = fully_masked[:, None, :, None].expand_as(weights)

    assert torch.isfinite(context).all()
    assert torch.isfinite(weights).all()
    assert torch.equal(
        context[fully_masked_context], torch.zeros_like(context[fully_masked_context])
    )
    assert torch.equal(
        weights[fully_masked_weights], torch.zeros_like(weights[fully_masked_weights])
    )

    masked = ~allowed[:, None, :, :].expand(batch_size, num_heads, seq_len, seq_len)
    assert torch.equal(weights[masked], torch.zeros_like(weights[masked]))
    valid_row_sums = weights.sum(dim=-1)[(~fully_masked)[:, None, :].expand(-1, num_heads, -1)]
    torch.testing.assert_close(valid_row_sums, torch.ones_like(valid_row_sums), atol=1e-6, rtol=0.0)

    loss = context.square().sum() + weights.square().sum()
    loss.backward()
    for tensor in (q, k, v):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()
    assert torch.equal(
        q.grad[fully_masked_context], torch.zeros_like(q.grad[fully_masked_context])
    )
    assert torch.equal(k.grad[0], torch.zeros_like(k.grad[0]))
    assert torch.equal(v.grad[0], torch.zeros_like(v.grad[0]))


def test_multihead_attention_fully_masked_rows_gradients_are_finite():
    torch.manual_seed(12)
    batch_size, seq_len, d_model, num_heads = 2, 5, 16, 4
    model = MultiHeadAttention(d_model=d_model, num_heads=num_heads, bias=False)
    x = torch.randn(batch_size, seq_len, d_model, requires_grad=True)
    key_mask = torch.tensor(
        [
            [False, False, False, False, False],
            [False, False, True, True, True],
        ]
    )

    output, weights = model(x, attention_mask=key_mask, is_causal=True)
    fully_masked = _fully_masked_rows(key_mask, is_causal=True)
    assert torch.isfinite(output).all()
    assert torch.isfinite(weights).all()
    assert torch.equal(output[fully_masked], torch.zeros_like(output[fully_masked]))

    loss = output.square().sum() + weights.square().sum()
    loss.backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


@pytest.mark.parametrize("seq_len", [1, 7, 16, 33])
def test_sequence_lengths_match_sdpa_and_causal_weights(seq_len):
    torch.manual_seed(13)
    batch_size, d_model, num_heads = 2, 16, 4
    model = MultiHeadAttention(d_model=d_model, num_heads=num_heads, dropout=0.0).eval()
    x = torch.randn(batch_size, seq_len, d_model)

    output, weights = model(x, is_causal=True)
    assert output.shape == (batch_size, seq_len, d_model)
    assert weights.shape == (batch_size, num_heads, seq_len, seq_len)
    assert torch.isfinite(output).all()
    assert torch.isfinite(weights).all()

    allowed = _causal_allowed(seq_len, seq_len)
    assert torch.equal(weights[:, :, ~allowed], torch.zeros_like(weights[:, :, ~allowed]))
    torch.testing.assert_close(
        weights.sum(dim=-1),
        torch.ones(batch_size, num_heads, seq_len),
        atol=1e-6,
        rtol=0.0,
    )

    expected = _reference_sdpa_mha(model, x, is_causal=True)
    torch.testing.assert_close(output, expected, atol=1e-5, rtol=0.0)


def test_pure_function_cross_attention_tq_ne_tk():
    torch.manual_seed(14)
    batch_size, num_heads, q_len, k_len, d_k = 2, 2, 3, 5, 8
    q = torch.randn(batch_size, num_heads, q_len, d_k)
    k = torch.randn(batch_size, num_heads, k_len, d_k)
    v = torch.randn(batch_size, num_heads, k_len, d_k)

    context_nc, weights_nc = scaled_dot_product_attention_manual(q, k, v, is_causal=False)
    expected_nc = F.scaled_dot_product_attention(q, k, v, is_causal=False)
    assert context_nc.shape == (batch_size, num_heads, q_len, d_k)
    assert weights_nc.shape == (batch_size, num_heads, q_len, k_len)
    torch.testing.assert_close(context_nc, expected_nc, atol=1e-5, rtol=0.0)

    context_c, weights_c = scaled_dot_product_attention_manual(q, k, v, is_causal=True)
    expected_c = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    allowed = _causal_allowed(q_len, k_len)
    assert torch.equal(weights_c[:, :, ~allowed], torch.zeros_like(weights_c[:, :, ~allowed]))
    torch.testing.assert_close(
        weights_c.sum(dim=-1),
        torch.ones(batch_size, num_heads, q_len),
        atol=1e-6,
        rtol=0.0,
    )
    torch.testing.assert_close(context_c, expected_c, atol=1e-5, rtol=0.0)

    key_mask = torch.tensor(
        [
            [True, True, False, True, True],
            [True, False, False, True, False],
        ]
    )
    context_p, weights_p = scaled_dot_product_attention_manual(
        q, k, v, attention_mask=key_mask, is_causal=False
    )
    expected_p = F.scaled_dot_product_attention(
        q, k, v, attn_mask=key_mask[:, None, None, :], is_causal=False
    )
    torch.testing.assert_close(context_p, expected_p, atol=1e-5, rtol=0.0)
    masked = ~key_mask[:, None, None, :].expand(batch_size, num_heads, q_len, k_len)
    assert torch.equal(weights_p[masked], torch.zeros_like(weights_p[masked]))


def test_dropout_training_vs_eval():
    torch.manual_seed(15)
    batch_size, seq_len, d_model, num_heads = 2, 5, 16, 4
    x = torch.randn(batch_size, seq_len, d_model)

    model = MultiHeadAttention(d_model=d_model, num_heads=num_heads, dropout=0.5)
    model.eval()
    eval_out_1, eval_weights_1 = model(x, is_causal=True)
    eval_out_2, eval_weights_2 = model(x, is_causal=True)
    assert torch.equal(eval_out_1, eval_out_2)
    assert torch.equal(eval_weights_1, eval_weights_2)

    model.train()
    train_out_1, train_weights_1 = model(x, is_causal=True)
    train_out_2, train_weights_2 = model(x, is_causal=True)
    assert not torch.equal(train_out_1, train_out_2)
    assert not torch.equal(train_weights_1, train_weights_2)
    assert torch.isfinite(train_out_1).all()
    assert torch.isfinite(train_weights_1).all()

    no_dropout_model = MultiHeadAttention(d_model=d_model, num_heads=num_heads, dropout=0.0)
    no_dropout_model.train()
    det_out_1, det_weights_1 = no_dropout_model(x, is_causal=True)
    det_out_2, det_weights_2 = no_dropout_model(x, is_causal=True)
    assert torch.equal(det_out_1, det_out_2)
    assert torch.equal(det_weights_1, det_weights_2)


def test_broadcastable_attention_mask_shapes_match_sdpa():
    torch.manual_seed(16)
    batch_size, num_heads, q_len, k_len, d_k = 2, 3, 4, 5, 8
    q = torch.randn(batch_size, num_heads, q_len, d_k)
    k = torch.randn(batch_size, num_heads, k_len, d_k)
    v = torch.randn(batch_size, num_heads, k_len, d_k)

    mask_k = torch.tensor([True, False, True, True, False])
    mask_qk = torch.tensor(
        [
            [True, True, False, True, False],
            [True, False, True, True, True],
            [False, True, True, False, True],
            [True, True, True, False, False],
        ]
    )
    mask_hqk = mask_qk.unsqueeze(0).expand(num_heads, q_len, k_len).clone()
    mask_hqk[1, :, 0] = False
    mask_bk = torch.tensor(
        [
            [True, True, False, True, True],
            [True, False, True, True, False],
        ]
    )
    mask_1k = torch.tensor([[True, False, True, True, True]])
    masks = [
        (mask_k, mask_k[None, None, None, :]),
        (mask_qk, mask_qk[None, None, :, :]),
        (mask_hqk, mask_hqk[None, :, :, :]),
        (mask_bk, mask_bk[:, None, None, :]),
        (mask_1k, mask_1k[None, None, :, :]),
        (mask_qk[None, None, :, :], mask_qk[None, None, :, :]),
        (mask_bk[:, None, None, :], mask_bk[:, None, None, :]),
        (
            mask_bk[:, None, None, :].expand(batch_size, 1, q_len, k_len),
            mask_bk[:, None, None, :].expand(batch_size, 1, q_len, k_len),
        ),
        (
            mask_bk[:, None, None, :].expand(batch_size, num_heads, q_len, k_len),
            mask_bk[:, None, None, :].expand(batch_size, num_heads, q_len, k_len),
        ),
    ]

    for mask, expanded_mask in masks:
        context, weights = scaled_dot_product_attention_manual(
            q, k, v, attention_mask=mask, is_causal=False
        )
        expected = F.scaled_dot_product_attention(
            q, k, v, attn_mask=expanded_mask, is_causal=False
        )
        torch.testing.assert_close(context, expected, atol=1e-5, rtol=0.0)
        torch.testing.assert_close(
            weights.sum(dim=-1),
            torch.ones(batch_size, num_heads, q_len),
            atol=1e-6,
            rtol=0.0,
        )

    float_mask = torch.where(
        mask_qk,
        torch.zeros_like(mask_qk, dtype=torch.float32),
        torch.full_like(mask_qk, float("-inf"), dtype=torch.float32),
    )
    float_context, float_weights = scaled_dot_product_attention_manual(
        q, k, v, attention_mask=float_mask, is_causal=False
    )
    bool_context, bool_weights = scaled_dot_product_attention_manual(
        q, k, v, attention_mask=mask_qk, is_causal=False
    )
    torch.testing.assert_close(float_context, bool_context, atol=1e-6, rtol=0.0)
    torch.testing.assert_close(float_weights, bool_weights, atol=1e-6, rtol=0.0)


def test_2d_batch_key_padding_mask_keeps_priority():
    torch.manual_seed(19)
    batch_size, num_heads, seq_len, d_k = 3, 3, 3, 4
    q = torch.randn(batch_size, num_heads, seq_len, d_k)
    k = torch.randn(batch_size, num_heads, seq_len, d_k)
    v = torch.randn(batch_size, num_heads, seq_len, d_k)
    key_mask = torch.tensor(
        [[True, True, False], [True, False, False], [False, True, True]]
    )

    context, weights = scaled_dot_product_attention_manual(
        q, k, v, attention_mask=key_mask, is_causal=False
    )
    expected_context, expected_weights = scaled_dot_product_attention_manual(
        q, k, v, attention_mask=key_mask[:, None, None, :], is_causal=False
    )
    torch.testing.assert_close(context, expected_context, atol=1e-6, rtol=0.0)
    torch.testing.assert_close(weights, expected_weights, atol=1e-6, rtol=0.0)
    masked = ~key_mask[:, None, None, :].expand(batch_size, num_heads, seq_len, seq_len)
    assert torch.equal(weights[masked], torch.zeros_like(weights[masked]))


@pytest.mark.parametrize(
    ("d_model", "num_heads", "dropout"),
    [
        (0, 2, 0.0),
        (-8, 2, 0.0),
        (16, 0, 0.0),
        (16, -2, 0.0),
        (10, 3, 0.0),
        (16, 4, -0.1),
        (16, 4, 1.0),
        (16, 4, 1.5),
    ],
)
def test_invalid_multihead_attention_hyperparameters(d_model, num_heads, dropout):
    with pytest.raises(ValueError):
        MultiHeadAttention(d_model=d_model, num_heads=num_heads, dropout=dropout)


@pytest.mark.parametrize(
    "x_shape",
    [
        (2, 16),
        (2, 2, 4, 16),
        (2, 5, 15),
    ],
)
def test_invalid_forward_input_shape(x_shape):
    model = MultiHeadAttention(d_model=16, num_heads=4)
    x = torch.randn(*x_shape)
    with pytest.raises(ValueError):
        model(x)


def test_invalid_attention_mask_shape_and_dtype():
    torch.manual_seed(17)
    batch_size, num_heads, q_len, k_len, d_k = 2, 3, 4, 5, 8
    q = torch.randn(batch_size, num_heads, q_len, d_k)
    k = torch.randn(batch_size, num_heads, k_len, d_k)
    v = torch.randn(batch_size, num_heads, k_len, d_k)
    bad_masks = [
        torch.ones(k_len + 1, dtype=torch.bool),
        torch.ones(batch_size, k_len + 1, dtype=torch.bool),
        torch.ones(batch_size + 1, k_len, dtype=torch.bool),
        torch.ones(num_heads + 1, q_len, k_len, dtype=torch.bool),
        torch.ones(batch_size, 1, q_len + 1, k_len, dtype=torch.bool),
        torch.ones(batch_size, num_heads, q_len, k_len + 1, dtype=torch.bool),
        torch.ones(batch_size, 2, q_len, k_len, dtype=torch.bool),
        torch.ones(batch_size, 1, 1, q_len, k_len, dtype=torch.bool),
        torch.ones(batch_size, q_len, k_len, dtype=torch.bool),
        torch.ones(batch_size, k_len, dtype=torch.int64),
        torch.ones(batch_size, 1, 1, k_len, dtype=torch.int32),
    ]
    for mask in bad_masks:
        with pytest.raises(ValueError):
            scaled_dot_product_attention_manual(q, k, v, attention_mask=mask)


def test_invalid_pure_function_inputs():
    q = torch.randn(2, 3, 4, 8)
    k = torch.randn(2, 3, 5, 8)
    v = torch.randn(2, 3, 5, 8)

    with pytest.raises(ValueError):
        scaled_dot_product_attention_manual(torch.randn(2, 3, 4), k, v)
    with pytest.raises(ValueError):
        scaled_dot_product_attention_manual(q, torch.randn(2, 3, 4, 4), v)
    with pytest.raises(ValueError):
        scaled_dot_product_attention_manual(q, k, torch.randn(2, 3, 5, 4))
    with pytest.raises(ValueError):
        scaled_dot_product_attention_manual(q, k, v, dropout_p=-0.1)
    with pytest.raises(ValueError):
        scaled_dot_product_attention_manual(q, k, v, dropout_p=1.0)


def test_nan_inputs_are_not_silently_masked():
    torch.manual_seed(18)
    q = torch.randn(1, 2, 4, 8)
    k = torch.randn(1, 2, 4, 8)
    v = torch.randn(1, 2, 4, 8)
    q[0, 0, 0, 0] = float("nan")

    context, weights = scaled_dot_product_attention_manual(q, k, v, is_causal=True)
    assert torch.isnan(context[0, 0, 0]).any()
    assert torch.isnan(weights[0, 0, 0]).any()
    assert torch.isfinite(context[0, 1]).all()
    assert torch.isfinite(weights[0, 1]).all()


def test_v_nan_is_not_swallowed_by_softmax():
    torch.manual_seed(20)
    q = torch.randn(1, 1, 3, 4)
    k = torch.randn(1, 1, 3, 4)
    v = torch.randn(1, 1, 3, 4)
    v[0, 0, 0, 0] = float("nan")

    context, weights = scaled_dot_product_attention_manual(q, k, v, is_causal=True)
    assert torch.isfinite(weights).all()
    assert torch.isnan(context[0, 0, :, 0]).all()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
def test_low_precision_large_scores_and_fully_masked_do_not_overflow(dtype):
    torch.manual_seed(21)
    batch_size, num_heads, seq_len, d_k = 1, 1, 2, 64
    q = torch.full(
        (batch_size, num_heads, seq_len, d_k), 32.0, dtype=dtype, requires_grad=True
    )
    k = torch.full(
        (batch_size, num_heads, seq_len, d_k), 32.0, dtype=dtype, requires_grad=True
    )
    v = torch.ones(
        (batch_size, num_heads, seq_len, d_k), dtype=dtype, requires_grad=True
    )

    context, weights = scaled_dot_product_attention_manual(q, k, v, is_causal=True)
    assert context.dtype == dtype
    assert weights.dtype == dtype
    assert torch.isfinite(context).all()
    assert torch.isfinite(weights).all()
    expected_causal = F.scaled_dot_product_attention(
        q.detach(), k.detach(), v.detach(), is_causal=True
    )
    assert torch.isfinite(expected_causal).all()
    torch.testing.assert_close(context, expected_causal, atol=1e-3, rtol=0.0)
    torch.testing.assert_close(
        context.float(), torch.ones_like(context, dtype=torch.float32), atol=1e-3, rtol=0.0
    )

    (context.square().sum() + weights.square().sum()).backward()
    for tensor in (q, k, v):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()

    all_masked = torch.full(
        (batch_size, num_heads, 1, seq_len), float("-inf"), dtype=torch.float32
    )
    q2 = q.detach().clone().requires_grad_(True)
    k2 = k.detach().clone().requires_grad_(True)
    v2 = v.detach().clone().requires_grad_(True)
    context_masked, weights_masked = scaled_dot_product_attention_manual(
        q2, k2, v2, attention_mask=all_masked
    )
    assert context_masked.dtype == dtype
    assert weights_masked.dtype == dtype
    assert torch.isfinite(context_masked).all()
    assert torch.isfinite(weights_masked).all()
    assert torch.equal(context_masked, torch.zeros_like(context_masked))
    assert torch.equal(weights_masked, torch.zeros_like(weights_masked))
    expected_masked = F.scaled_dot_product_attention(
        q2.detach(), k2.detach(), v2.detach(), attn_mask=all_masked
    )
    assert torch.isfinite(expected_masked).all()
    torch.testing.assert_close(context_masked, expected_masked, atol=1e-3, rtol=0.0)

    (context_masked.square().sum() + weights_masked.square().sum()).backward()
    for tensor in (q2, k2, v2):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()
        assert torch.equal(tensor.grad, torch.zeros_like(tensor.grad))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
def test_low_precision_keeps_float32_additive_mask_precision(dtype):
    q = torch.full((1, 1, 1, 64), 8.0, dtype=dtype)
    k = torch.full((1, 1, 2, 64), 8.0, dtype=dtype)
    v = torch.zeros((1, 1, 2, 64), dtype=dtype)
    v[:, :, 1, :] = 1.0
    attention_mask = torch.tensor([[[[0.0, 0.2]]]], dtype=torch.float32)

    context, weights = scaled_dot_product_attention_manual(
        q, k, v, attention_mask=attention_mask
    )
    assert context.dtype == dtype
    assert weights.dtype == dtype
    expected_prob = 1.0 / (1.0 + math.exp(-0.2))
    tolerance = 1e-3 if dtype == torch.float16 else 1e-2
    assert context[0, 0, 0, 0].float().item() == pytest.approx(expected_prob, abs=tolerance)
    assert weights[0, 0, 0, 1].float().item() == pytest.approx(expected_prob, abs=tolerance)
    expected_sdpa = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask)
    torch.testing.assert_close(context, expected_sdpa, atol=tolerance, rtol=0.0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16], ids=["fp32", "fp16"])
def test_autocast_keeps_large_score_and_fully_masked_work_precision(dtype):
    torch.manual_seed(22)
    batch_size, num_heads, seq_len, d_k = 1, 1, 2, 64
    with torch.autocast("cpu", dtype=torch.float16):
        q = torch.full(
            (batch_size, num_heads, seq_len, d_k), 32.0, dtype=dtype, requires_grad=True
        )
        k = torch.full(
            (batch_size, num_heads, seq_len, d_k), 32.0, dtype=dtype, requires_grad=True
        )
        v = torch.ones(
            (batch_size, num_heads, seq_len, d_k), dtype=dtype, requires_grad=True
        )

        context, weights = scaled_dot_product_attention_manual(q, k, v, is_causal=True)
        assert context.dtype == dtype
        assert weights.dtype == dtype
        assert torch.isfinite(context).all()
        assert torch.isfinite(weights).all()
        torch.testing.assert_close(
            context.float(),
            torch.ones_like(context, dtype=torch.float32),
            atol=1e-3,
            rtol=0.0,
        )

        upstream_weights = torch.tensor([[[[1.0, -1.0], [1.0, -1.0]]]], dtype=torch.float32)
        loss = (context.float() * 1.5).sum() + (weights.float() * upstream_weights).sum()
        loss.backward()
        for tensor in (q, k, v):
            assert tensor.grad is not None
            assert torch.isfinite(tensor.grad).all()
        assert k.grad.float().abs().sum().item() > 0.0
        assert v.grad.float().abs().sum().item() > 0.0

        all_masked = torch.full(
            (batch_size, num_heads, 1, seq_len), float("-inf"), dtype=torch.float32
        )
        q2 = q.detach().clone().requires_grad_(True)
        k2 = k.detach().clone().requires_grad_(True)
        v2 = v.detach().clone().requires_grad_(True)
        context_masked, weights_masked = scaled_dot_product_attention_manual(
            q2, k2, v2, attention_mask=all_masked
        )
        assert context_masked.dtype == dtype
        assert weights_masked.dtype == dtype
        assert torch.isfinite(context_masked).all()
        assert torch.isfinite(weights_masked).all()
        assert torch.equal(context_masked, torch.zeros_like(context_masked))
        assert torch.equal(weights_masked, torch.zeros_like(weights_masked))

        upstream_context = torch.linspace(
            0.5, 1.5, context_masked.numel(), dtype=torch.float32
        ).reshape_as(context_masked)
        (context_masked.float() * upstream_context).sum().backward()
        for tensor in (q2, k2, v2):
            assert tensor.grad is not None
            assert torch.isfinite(tensor.grad).all()
            assert torch.equal(tensor.grad, torch.zeros_like(tensor.grad))


def test_multihead_attention_autocast_keeps_fp32_work_precision():
    d_model, num_heads, seq_len = 64, 1, 2
    model = MultiHeadAttention(
        d_model=d_model, num_heads=num_heads, dropout=0.0, bias=False
    ).eval()
    with torch.no_grad():
        model.q_proj.weight.copy_(torch.eye(d_model) * 32.0)
        model.k_proj.weight.copy_(torch.eye(d_model) * 32.0)
        model.v_proj.weight.copy_(torch.eye(d_model))
        model.out_proj.weight.copy_(torch.eye(d_model))
    all_masked = torch.full((1, 1, 1, seq_len), float("-inf"), dtype=torch.float32)

    with torch.autocast("cpu", dtype=torch.float16):
        x = torch.ones(1, seq_len, d_model, requires_grad=True)
        output, weights = model(x, is_causal=True)
        assert torch.isfinite(output).all()
        assert torch.isfinite(weights).all()
        torch.testing.assert_close(
            output.float(),
            torch.ones_like(output, dtype=torch.float32),
            atol=1e-2,
            rtol=0.0,
        )
        output.sum().backward()
        assert x.grad is not None
        assert torch.isfinite(x.grad).all()
        for parameter in model.parameters():
            assert parameter.grad is not None
            assert torch.isfinite(parameter.grad).all()

        model.zero_grad(set_to_none=True)
        x_masked = torch.ones(1, seq_len, d_model, requires_grad=True)
        output_masked, weights_masked = model(
            x_masked, attention_mask=all_masked, is_causal=False
        )
        assert torch.isfinite(output_masked).all()
        assert torch.isfinite(weights_masked).all()
        assert torch.equal(output_masked, torch.zeros_like(output_masked))
        assert torch.equal(weights_masked, torch.zeros_like(weights_masked))
        output_masked.sum().backward()
        assert x_masked.grad is not None
        assert torch.isfinite(x_masked.grad).all()
        for parameter in model.parameters():
            assert parameter.grad is not None
            assert torch.isfinite(parameter.grad).all()


def test_autocast_keeps_av_matmul_fp32_precision():
    value = 1.0001
    q = torch.zeros((1, 1, 1, 1), dtype=torch.float32, requires_grad=True)
    k = torch.zeros((1, 1, 1, 1), dtype=torch.float32, requires_grad=True)
    v = torch.full((1, 1, 1, 1), value, dtype=torch.float32, requires_grad=True)

    with torch.autocast("cpu", dtype=torch.float16):
        context, weights = scaled_dot_product_attention_manual(q, k, v)
        assert context.dtype == torch.float32
        assert weights.dtype == torch.float32
        torch.testing.assert_close(weights, torch.ones_like(weights), atol=0.0, rtol=0.0)
        torch.testing.assert_close(
            context, torch.full_like(context, value), atol=1e-6, rtol=0.0
        )

        (context * 1.5).sum().backward()
        assert v.grad is not None
        assert torch.isfinite(v.grad).all()
        torch.testing.assert_close(v.grad, torch.full_like(v.grad, 1.5), atol=1e-6, rtol=0.0)
