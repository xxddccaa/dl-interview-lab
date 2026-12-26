"""24 层网络梯度流对照实验（专栏一第 01 讲）。

实验在固定随机种子、固定输入与 MSE loss 下，记录三组 24 层模型各层
权重梯度的 L2 范数：

1. 24 层纯 MLP + Sigmoid（Xavier 初始化）：展示梯度消失；
2. 24 层纯 MLP + ReLU（大权重初始化）：展示梯度爆炸到 inf/nan；
3. 24 层 Pre-RMSNorm + Residual 残差块 + SiLU：展示梯度稳定传播。

脚本同时演示 ``torch.nn.utils.clip_grad_norm_`` 的裁剪上界，以及它对
已经溢出为 inf/nan 的梯度无能为力。
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from typing import Iterable, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

NUM_LAYERS = 24
HIDDEN_DIM = 32
BATCH_SIZE = 8
DEFAULT_SEED = 42
DEFAULT_DATA_SEED = DEFAULT_SEED + NUM_LAYERS
DEFAULT_MAX_NORM = 1.0
KEY_LAYERS: tuple[int, ...] = (1, 6, 12, 18, 24)
VALID_DEVICES: tuple[str, ...] = ("auto", "cpu", "cuda")
MODEL_ORDER: tuple[str, ...] = (
    "mlp_sigmoid",
    "mlp_large_init",
    "pre_rmsnorm_residual",
)
GROUP_LABELS: dict[str, str] = {
    "mlp_sigmoid": "24 层 MLP + Sigmoid（Xavier 初始化）",
    "mlp_large_init": "24 层 MLP + 大权重初始化（ReLU，std=2.0）",
    "pre_rmsnorm_residual": "24 层 Pre-RMSNorm + Residual + SiLU",
}

LARGE_INIT_STD = 2.0
RESIDUAL_INIT_SCALE = 0.25
CLIP_DEMO_LAYERS = 2
CLIP_DEMO_STD = 1.5
CLIP_DEMO_TARGET_SCALE = 100.0


def derive_data_seed(seed: int, num_layers: int = NUM_LAYERS) -> int:
    """派生与模型初始化不重叠的数据种子。

    第 offset 层（0 起）的权重使用 seed + offset，共占用
    seed .. seed + num_layers - 1；因此输入/目标使用 seed + num_layers，
    避免与初始化逐元素复用同一段随机序列。
    """
    return seed + num_layers


def resolve_device(
    requested: str = "auto",
    *,
    cuda_available: bool | None = None,
) -> torch.device:
    """解析设备选项：auto 优先 CUDA，否则回退 CPU；显式 cuda 不可用时抛错。"""
    if requested not in VALID_DEVICES:
        raise ValueError(
            f"不支持的设备选项: {requested!r}，可选值为 {', '.join(VALID_DEVICES)}"
        )
    if cuda_available is None:
        cuda_available = torch.cuda.is_available()
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not cuda_available:
            raise RuntimeError(
                "指定了 --device cuda，但当前环境 CUDA 不可用；"
                "请改用 --device cpu 或 --device auto。"
            )
        return torch.device("cuda")
    return torch.device("cuda" if cuda_available else "cpu")


def seed_everything(seed: int) -> None:
    """固定 PyTorch 随机种子。"""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _init_linear(layer: nn.Linear, *, seed: int, std: float) -> None:
    """使用独立 CPU Generator 按固定正态分布初始化权重，偏置置零。"""
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    with torch.no_grad():
        layer.weight.copy_(
            torch.randn(layer.weight.shape, generator=generator) * std
        )
        if layer.bias is not None:
            layer.bias.zero_()


class MLP(nn.Module):
    """每层为 Linear + 激活函数的纯 MLP。"""

    def __init__(self, layers: Sequence[nn.Linear], activation: nn.Module) -> None:
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.activation = activation

    def forward(self, x: Tensor) -> Tensor:
        for layer in self.layers:
            x = self.activation(layer(x))
        return x


class PreRMSNormResidualBlock(nn.Module):
    """Pre-RMSNorm 残差块：x + SiLU(Linear(RMSNorm(x)))。"""

    def __init__(self, dim: int, *, seed: int, weight_std: float) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(dim)
        self.fc = nn.Linear(dim, dim)
        self.activation = nn.SiLU()
        _init_linear(self.fc, seed=seed, std=weight_std)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.activation(self.fc(self.norm(x)))


class PreRMSNormResidualNet(nn.Module):
    """由若干 Pre-RMSNorm 残差块堆叠而成的网络。"""

    def __init__(
        self,
        dim: int,
        num_layers: int,
        *,
        seed: int,
        residual_scale: float = RESIDUAL_INIT_SCALE,
    ) -> None:
        super().__init__()
        weight_std = residual_scale / math.sqrt(dim)
        self.blocks = nn.ModuleList(
            PreRMSNormResidualBlock(dim, seed=seed + offset, weight_std=weight_std)
            for offset in range(num_layers)
        )

    def forward(self, x: Tensor) -> Tensor:
        for block in self.blocks:
            x = block(x)
        return x


def build_model(
    model_name: str,
    *,
    seed: int = DEFAULT_SEED,
    num_layers: int = NUM_LAYERS,
    dim: int = HIDDEN_DIM,
    device: str | torch.device = "cpu",
) -> nn.Module:
    """按组别构建 24 层模型，并移动到指定设备。"""
    if model_name not in GROUP_LABELS:
        raise ValueError(
            f"未知模型组别: {model_name!r}，可选值为 {', '.join(MODEL_ORDER)}"
        )
    if num_layers <= 0 or dim <= 0:
        raise ValueError("num_layers 与 dim 必须为正整数")

    if model_name == "mlp_sigmoid":
        xavier_std = math.sqrt(2.0 / (dim + dim))
        layers = [nn.Linear(dim, dim) for _ in range(num_layers)]
        for offset, layer in enumerate(layers):
            _init_linear(layer, seed=seed + offset, std=xavier_std)
        model: nn.Module = MLP(layers, nn.Sigmoid())
    elif model_name == "mlp_large_init":
        layers = [nn.Linear(dim, dim) for _ in range(num_layers)]
        for offset, layer in enumerate(layers):
            _init_linear(layer, seed=seed + offset, std=LARGE_INIT_STD)
        model = MLP(layers, nn.ReLU())
    else:
        model = PreRMSNormResidualNet(dim=dim, num_layers=num_layers, seed=seed)

    return model.to(torch.device(device))


def make_inputs(
    *,
    seed: int = DEFAULT_DATA_SEED,
    batch_size: int = BATCH_SIZE,
    dim: int = HIDDEN_DIM,
    device: str | torch.device = "cpu",
) -> tuple[Tensor, Tensor]:
    """生成固定且可复现的输入与回归目标（默认使用独立数据种子）。"""
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    inputs = torch.randn(batch_size, dim, generator=generator)
    target = torch.randn(batch_size, dim, generator=generator)
    torch_device = torch.device(device)
    return inputs.to(torch_device), target.to(torch_device)


def get_layer_linears(model: nn.Module) -> list[nn.Linear]:
    """按前向顺序返回用于统计逐层梯度的 24 个 Linear 层。"""
    if isinstance(model, MLP):
        return list(model.layers)
    if isinstance(model, PreRMSNormResidualNet):
        return [block.fc for block in model.blocks]
    raise TypeError(f"不支持的模型类型: {type(model).__name__}")


def _tensor_l2_norm(tensor: Tensor) -> float:
    detached = tensor.detach()
    if torch.isnan(detached).any():
        return math.nan
    if torch.isinf(detached).any():
        return math.inf
    return float(detached.to(torch.float64).norm().item())


def total_grad_norm(parameters: Iterable[nn.Parameter]) -> float:
    """在 float64 中计算全部参数梯度的全局 L2 范数。"""
    grads = [p.grad.detach() for p in parameters if p.grad is not None]
    if any(torch.isnan(grad).any().item() for grad in grads):
        return math.nan
    if any(torch.isinf(grad).any().item() for grad in grads):
        return math.inf
    total_sq = sum(
        float(grad.to(torch.float64).pow(2).sum().item()) for grad in grads
    )
    return math.sqrt(total_sq)


def has_nonfinite_grads(model: nn.Module) -> bool:
    """判断任意参数梯度中是否出现 inf 或 nan。"""
    return any(
        p.grad is not None and not bool(torch.isfinite(p.grad).all().item())
        for p in model.parameters()
    )


@dataclass(frozen=True)
class LayerGradStats:
    """逐层权重梯度范数与全局统计。"""

    layer_norms: tuple[float, ...]
    total_norm: float
    has_nonfinite: bool

    @property
    def num_layers(self) -> int:
        return len(self.layer_norms)

    @property
    def finite(self) -> bool:
        return not self.has_nonfinite

    def layer_norm(self, layer: int) -> float:
        if not 1 <= layer <= len(self.layer_norms):
            raise IndexError(
                f"层号必须在 1..{len(self.layer_norms)} 之间，收到 {layer}"
            )
        return self.layer_norms[layer - 1]

    def key_layer_norms(
        self, key_layers: Sequence[int] = KEY_LAYERS
    ) -> dict[int, float]:
        return {layer: self.layer_norm(layer) for layer in key_layers}

    @property
    def ratio_l1_l24(self) -> float:
        """首层与末层权重梯度范数之比（24 层下即 L1/L24）。"""
        if len(self.layer_norms) < 2:
            return math.nan
        first, last = self.layer_norms[0], self.layer_norms[-1]
        if math.isnan(first) or math.isnan(last):
            return math.nan
        if last == 0.0:
            return math.inf if first > 0 else math.nan
        return first / last


def collect_grad_stats(model: nn.Module) -> LayerGradStats:
    """收集执行 backward 后各层 Linear 的权重梯度 L2 范数。"""
    linears = get_layer_linears(model)
    missing = [
        index
        for index, layer in enumerate(linears, start=1)
        if layer.weight.grad is None
    ]
    if missing:
        raise RuntimeError(f"第 {missing} 层尚未计算梯度，请先执行 loss.backward()")
    layer_norms = tuple(_tensor_l2_norm(layer.weight.grad) for layer in linears)
    return LayerGradStats(
        layer_norms=layer_norms,
        total_norm=total_grad_norm(model.parameters()),
        has_nonfinite=has_nonfinite_grads(model),
    )


@dataclass(frozen=True)
class ExperimentResult:
    """单组梯度流实验的结果。"""

    model_name: str
    label: str
    stats: LayerGradStats
    loss: float
    device: str
    data_seed: int


def run_gradient_experiment(
    model_name: str,
    *,
    seed: int = DEFAULT_SEED,
    num_layers: int = NUM_LAYERS,
    dim: int = HIDDEN_DIM,
    batch_size: int = BATCH_SIZE,
    device: str | torch.device = "cpu",
) -> ExperimentResult:
    """构建模型，执行一次前向与反向传播，返回梯度统计。"""
    torch_device = torch.device(device)
    data_seed = derive_data_seed(seed, num_layers)
    seed_everything(seed)
    model = build_model(
        model_name,
        seed=seed,
        num_layers=num_layers,
        dim=dim,
        device=torch_device,
    )
    inputs, target = make_inputs(
        seed=data_seed,
        batch_size=batch_size,
        dim=dim,
        device=torch_device,
    )
    model.zero_grad(set_to_none=True)
    output = model(inputs)
    loss = F.mse_loss(output, target)
    loss.backward()
    stats = collect_grad_stats(model)
    return ExperimentResult(
        model_name=model_name,
        label=GROUP_LABELS[model_name],
        stats=stats,
        loss=float(loss.detach().item()),
        device=str(torch_device),
        data_seed=data_seed,
    )


@dataclass(frozen=True)
class ClippingScenario:
    """一次梯度裁剪对照场景的结果。"""

    name: str
    label: str
    max_norm: float
    pre_norm: float
    post_norm: float
    pre_has_nonfinite: bool
    post_has_nonfinite: bool


@dataclass(frozen=True)
class ClippingDemo:
    """有限大梯度与已溢出梯度两组裁剪对照。"""

    finite_large: ClippingScenario
    overflow: ClippingScenario
    data_seed: int


def _run_clipping_scenario(
    model: nn.Module,
    inputs: Tensor,
    target: Tensor,
    *,
    max_norm: float,
    target_scale: float = 1.0,
) -> tuple[float, float, bool, bool]:
    model.zero_grad(set_to_none=True)
    loss = F.mse_loss(model(inputs), target * target_scale)
    loss.backward()
    params = list(model.parameters())
    pre_norm = total_grad_norm(params)
    pre_has_nonfinite = has_nonfinite_grads(model)
    torch.nn.utils.clip_grad_norm_(
        params,
        max_norm=max_norm,
        error_if_nonfinite=False,
    )
    post_norm = total_grad_norm(params)
    post_has_nonfinite = has_nonfinite_grads(model)
    return pre_norm, post_norm, pre_has_nonfinite, post_has_nonfinite


def run_clipping_demo(
    *,
    seed: int = DEFAULT_SEED,
    max_norm: float = DEFAULT_MAX_NORM,
    dim: int = HIDDEN_DIM,
    batch_size: int = BATCH_SIZE,
    device: str | torch.device = "cpu",
) -> ClippingDemo:
    """运行梯度裁剪对照：有限大梯度可被约束，已溢出 inf/nan 无法恢复。"""
    if max_norm <= 0:
        raise ValueError("max_norm 必须为正数")
    torch_device = torch.device(device)
    data_seed = derive_data_seed(seed, NUM_LAYERS)
    seed_everything(seed)
    inputs, target = make_inputs(
        seed=data_seed,
        batch_size=batch_size,
        dim=dim,
        device=torch_device,
    )

    large_layers = [nn.Linear(dim, dim) for _ in range(CLIP_DEMO_LAYERS)]
    for offset, layer in enumerate(large_layers):
        _init_linear(layer, seed=seed + offset, std=CLIP_DEMO_STD)
    finite_large_model = MLP(large_layers, nn.ReLU()).to(torch_device)
    pre_norm, post_norm, pre_has_nonfinite, post_has_nonfinite = (
        _run_clipping_scenario(
            finite_large_model,
            inputs,
            target,
            max_norm=max_norm,
            target_scale=CLIP_DEMO_TARGET_SCALE,
        )
    )
    finite_large = ClippingScenario(
        name="finite_large",
        label=(
            f"有限大梯度（{CLIP_DEMO_LAYERS} 层 ReLU MLP，"
            f"目标 ×{int(CLIP_DEMO_TARGET_SCALE)}）"
        ),
        max_norm=max_norm,
        pre_norm=pre_norm,
        post_norm=post_norm,
        pre_has_nonfinite=pre_has_nonfinite,
        post_has_nonfinite=post_has_nonfinite,
    )

    overflow_model = build_model(
        "mlp_large_init",
        seed=seed,
        num_layers=NUM_LAYERS,
        dim=dim,
        device=torch_device,
    )
    pre_norm, post_norm, pre_has_nonfinite, post_has_nonfinite = (
        _run_clipping_scenario(
            overflow_model,
            inputs,
            target,
            max_norm=max_norm,
        )
    )
    overflow = ClippingScenario(
        name="overflow",
        label="已溢出梯度（24 层 MLP + 大权重）",
        max_norm=max_norm,
        pre_norm=pre_norm,
        post_norm=post_norm,
        pre_has_nonfinite=pre_has_nonfinite,
        post_has_nonfinite=post_has_nonfinite,
    )
    return ClippingDemo(
        finite_large=finite_large,
        overflow=overflow,
        data_seed=data_seed,
    )


def format_scalar(value: float) -> str:
    """格式化表格数值：非有限值原样显示 inf/nan，其余用科学计数法。"""
    if math.isnan(value):
        return "nan"
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    return f"{value:.3e}"


def _format_nonfinite_flag(has_nonfinite: bool) -> str:
    return "是" if has_nonfinite else "否"


def render_markdown_report(
    results: Sequence[ExperimentResult],
    clipping: ClippingDemo,
    *,
    seed: int = DEFAULT_SEED,
    device: str = "cpu",
) -> str:
    """渲染主实验与梯度裁剪对照的 Markdown 表格。"""
    num_layers = results[0].stats.num_layers if results else NUM_LAYERS
    lines = [
        "## 24 层网络梯度流对照实验",
        "",
        (
            f"- 配置：`seed={seed}`，`device={device}`，层数 `{num_layers}`，"
            f"隐藏维度 `{HIDDEN_DIM}`，batch={BATCH_SIZE}，loss 为 `MSELoss`"
        ),
        (
            "- 指标：`Lk` 为第 k 层 Linear 的权重梯度 L2 范数；"
            "总梯度范数为全部参数梯度拼接后的 L2 范数"
        ),
        (
            "- 组别 3：每个残差块为 `x + SiLU(Linear(RMSNorm(x)))`，"
            f"共 {num_layers} 个残差块"
        ),
        "",
        "| 模型组别 | L1 | L6 | L12 | L18 | L24 | L1/L24 | 总梯度范数 | 含 inf/nan |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]

    for result in results:
        key_norms = result.stats.key_layer_norms()
        columns = [result.label]
        columns.extend(format_scalar(key_norms[layer]) for layer in KEY_LAYERS)
        columns.append(format_scalar(result.stats.ratio_l1_l24))
        columns.append(format_scalar(result.stats.total_norm))
        columns.append(_format_nonfinite_flag(result.stats.has_nonfinite))
        lines.append("| " + " | ".join(columns) + " |")

    lines.extend(
        [
            "",
            "## 梯度裁剪（`clip_grad_norm_`）效果对比",
            "",
            (
                f"- 裁剪阈值：`max_norm={format_scalar(clipping.finite_large.max_norm)}`；"
                "裁剪前后总范数均按全部参数梯度计算"
            ),
            "",
            "| 场景 | 裁剪前总范数 | 裁剪后总范数 | 裁剪后含 inf/nan | 结论 |",
            "| --- | ---: | ---: | :---: | --- |",
        ]
    )
    for scenario in (clipping.finite_large, clipping.overflow):
        if scenario.pre_has_nonfinite or scenario.post_has_nonfinite:
            conclusion = "已出现的 inf/nan 无法靠裁剪恢复"
        else:
            conclusion = (
                "总范数在浮点容差内 <= "
                f"max_norm={format_scalar(scenario.max_norm)}"
            )
        lines.append(
            "| "
            + " | ".join(
                [
                    scenario.label,
                    format_scalar(scenario.pre_norm),
                    format_scalar(scenario.post_norm),
                    _format_nonfinite_flag(scenario.post_has_nonfinite),
                    conclusion,
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="24 层网络梯度消失、梯度爆炸与 Pre-RMSNorm Residual 对照实验"
    )
    parser.add_argument(
        "--device",
        choices=VALID_DEVICES,
        default="auto",
        help="运行设备：cpu / cuda / auto（auto 优先 cuda，否则回退 cpu）",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"随机种子（默认 {DEFAULT_SEED}）",
    )
    args = parser.parse_args(argv)

    try:
        device = resolve_device(args.device)
    except (RuntimeError, ValueError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2

    seed_everything(args.seed)
    results = [
        run_gradient_experiment(name, seed=args.seed, device=device)
        for name in MODEL_ORDER
    ]
    clipping = run_clipping_demo(seed=args.seed, device=device)
    print(
        render_markdown_report(
            results,
            clipping,
            seed=args.seed,
            device=str(device),
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
