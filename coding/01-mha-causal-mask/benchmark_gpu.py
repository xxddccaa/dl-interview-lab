import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mha import MultiHeadAttention


def _parse_seq_lens(value: str) -> list[int]:
    try:
        seq_lens = [int(part.strip()) for part in value.split(",") if part.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "seq-lens must be comma-separated positive integers, e.g. 512,1024,2048,4096"
        ) from exc
    if not seq_lens or any(seq_len <= 0 for seq_len in seq_lens):
        raise argparse.ArgumentTypeError(
            "seq-lens must be comma-separated positive integers, e.g. 512,1024,2048,4096"
        )
    return seq_lens


def _resolve_dtype(name: str, device: torch.device) -> torch.dtype:
    if name == "fp32":
        return torch.float32
    if name == "fp16":
        return torch.float16
    if name == "bf16":
        return torch.bfloat16
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def _eager_forward(model: MultiHeadAttention, x: torch.Tensor) -> torch.Tensor:
    output, _ = model(x, is_causal=True)
    return output


def _sdpa_forward(model: MultiHeadAttention, x: torch.Tensor) -> torch.Tensor:
    batch_size, seq_len, d_model = x.shape
    num_heads, head_dim = model.num_heads, model.head_dim
    q = model.q_proj(x).view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)
    k = model.k_proj(x).view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)
    v = model.v_proj(x).view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)
    context = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)
    return model.out_proj(context)


def _measure_sdpa(
    model: MultiHeadAttention,
    x: torch.Tensor,
    device: torch.device,
    warmup: int,
    iters: int,
    flash_only: bool,
) -> tuple[float, float | None]:
    if not flash_only:
        return _measure(lambda: _sdpa_forward(model, x), device, warmup, iters)
    # Configure the SDPA backend once around the whole SDPA warmup + timed block so the
    # per-forward sdpa_kernel enter/restore cost is not charged to SDPA latency.
    # Eager is measured separately and keeps the ambient backend environment.
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        return _measure(lambda: _sdpa_forward(model, x), device, warmup, iters)


def _measure(
    forward_fn,
    device: torch.device,
    warmup: int,
    iters: int,
) -> tuple[float, float | None]:
    for _ in range(warmup):
        forward_fn()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        baseline_bytes = torch.cuda.memory_allocated(device)
        start = time.perf_counter()
        for _ in range(iters):
            forward_fn()
        torch.cuda.synchronize(device)
        elapsed_ms = (time.perf_counter() - start) * 1000.0 / iters
        peak_mib = (torch.cuda.max_memory_allocated(device) - baseline_bytes) / (1024.0**2)
        return elapsed_ms, peak_mib

    start = time.perf_counter()
    for _ in range(iters):
        forward_fn()
    elapsed_ms = (time.perf_counter() - start) * 1000.0 / iters
    return elapsed_ms, None


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark eager MHA vs PyTorch SDPA (FlashAttention on CUDA)."
    )
    parser.add_argument(
        "--seq-lens",
        type=_parse_seq_lens,
        default=[512, 1024, 2048, 4096],
        help="Comma-separated sequence lengths (default: 512,1024,2048,4096).",
    )
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument(
        "--dtype",
        choices=("auto", "fp32", "fp16", "bf16"),
        default="auto",
        help="auto: fp32 on CPU, bf16/fp16 on CUDA.",
    )
    parser.add_argument(
        "--flash-only",
        action="store_true",
        help=(
            "Force PyTorch SDPA to use FlashAttention via SDPBackend.FLASH_ATTENTION; "
            "fails instead of falling back to math or memory-efficient kernels."
        ),
    )
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if args.warmup < 0:
        parser.error("--warmup must be non-negative")
    if args.iters <= 0:
        parser.error("--iters must be positive")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = _resolve_dtype(args.dtype, device)
    dtype_name = {
        torch.float32: "fp32",
        torch.float16: "fp16",
        torch.bfloat16: "bf16",
    }[dtype]

    torch.manual_seed(0)
    try:
        model = MultiHeadAttention(args.d_model, args.num_heads, dropout=0.0, bias=False)
    except ValueError as exc:
        parser.error(str(exc))
    model = model.to(device=device, dtype=dtype).eval()

    device_desc = (
        f"cuda ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else "cpu"
    )
    if args.flash_only:
        sdpa_desc = "forced FlashAttention via sdpa_kernel(SDPBackend.FLASH_ATTENTION), no fallback"
    elif device.type == "cuda":
        sdpa_desc = (
            f"auto (flash_sdp_enabled()={torch.backends.cuda.flash_sdp_enabled()} is only a "
            "dispatch switch, not proof of the selected kernel)"
        )
    else:
        sdpa_desc = "auto (CPU default dispatch)"

    print("## Environment")
    print()
    print(f"- Python: {sys.version.split()[0]}")
    print(f"- PyTorch: {torch.__version__}")
    print(f"- Device: {device_desc}")
    print(f"- Dtype: {dtype_name}")
    print(f"- Batch size: {args.batch_size}")
    print(
        f"- d_model: {args.d_model}, num_heads: {args.num_heads}, "
        f"head_dim: {args.d_model // args.num_heads}"
    )
    print(f"- Warmup: {args.warmup}, Iters: {args.iters}")
    print(f"- SDPA selection: {sdpa_desc}")
    print()
    print("| Seq Len | Implementation | Latency (ms) | Peak Mem (MiB) |")
    print("|---:|---|---:|---:|")

    with torch.no_grad():
        for seq_len in args.seq_lens:
            x = torch.randn(args.batch_size, seq_len, args.d_model, device=device, dtype=dtype)
            eager_ms, eager_peak = _measure(
                lambda: _eager_forward(model, x), device, args.warmup, args.iters
            )
            sdpa_ms, sdpa_peak = _measure_sdpa(
                model, x, device, args.warmup, args.iters, args.flash_only
            )
            eager_mem = "N/A (CPU)" if eager_peak is None else f"{eager_peak:.2f}"
            sdpa_mem = "N/A (CPU)" if sdpa_peak is None else f"{sdpa_peak:.2f}"
            print(f"| {seq_len} | Eager MHA | {eager_ms:.3f} | {eager_mem} |")
            print(f"| {seq_len} | PyTorch SDPA | {sdpa_ms:.3f} | {sdpa_mem} |")


if __name__ == "__main__":
    main()
