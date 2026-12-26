"""专栏一第 01 讲实验脚本的确定性单元测试。"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import experiment


@pytest.fixture(scope="module")
def sigmoid_result() -> experiment.ExperimentResult:
    return experiment.run_gradient_experiment(
        "mlp_sigmoid", seed=experiment.DEFAULT_SEED
    )


@pytest.fixture(scope="module")
def large_init_result() -> experiment.ExperimentResult:
    return experiment.run_gradient_experiment(
        "mlp_large_init", seed=experiment.DEFAULT_SEED
    )


@pytest.fixture(scope="module")
def residual_result() -> experiment.ExperimentResult:
    return experiment.run_gradient_experiment(
        "pre_rmsnorm_residual", seed=experiment.DEFAULT_SEED
    )


@pytest.fixture(scope="module")
def clipping_demo() -> experiment.ClippingDemo:
    return experiment.run_clipping_demo(
        seed=experiment.DEFAULT_SEED,
        max_norm=experiment.DEFAULT_MAX_NORM,
    )


def test_fixed_seed_reproducibility() -> None:
    first = experiment.run_gradient_experiment("mlp_sigmoid", seed=123)
    second = experiment.run_gradient_experiment("mlp_sigmoid", seed=123)

    assert first.data_seed == experiment.derive_data_seed(123)
    assert first.stats.layer_norms == second.stats.layer_norms
    assert first.stats.total_norm == second.stats.total_norm
    assert first.loss == second.loss

    inputs_a, target_a = experiment.make_inputs(seed=123)
    inputs_b, target_b = experiment.make_inputs(seed=123)
    assert torch.equal(inputs_a, inputs_b)
    assert torch.equal(target_a, target_b)

    model_a = experiment.build_model("pre_rmsnorm_residual", seed=7)
    model_b = experiment.build_model("pre_rmsnorm_residual", seed=7)
    model_c = experiment.build_model("pre_rmsnorm_residual", seed=8)
    for param_a, param_b in zip(model_a.parameters(), model_b.parameters()):
        assert torch.equal(param_a, param_b)
    assert any(
        not torch.equal(param_a, param_c)
        for param_a, param_c in zip(model_a.parameters(), model_c.parameters())
    )


def test_inputs_and_weight_init_use_separate_random_streams(
    sigmoid_result: experiment.ExperimentResult,
    large_init_result: experiment.ExperimentResult,
    residual_result: experiment.ExperimentResult,
    clipping_demo: experiment.ClippingDemo,
) -> None:
    data_seed = experiment.derive_data_seed(experiment.DEFAULT_SEED)
    assert data_seed == experiment.DEFAULT_DATA_SEED == 66
    init_seeds = set(
        range(
            experiment.DEFAULT_SEED,
            experiment.DEFAULT_SEED + experiment.NUM_LAYERS,
        )
    )
    assert data_seed not in init_seeds

    assert (
        sigmoid_result.data_seed
        == large_init_result.data_seed
        == residual_result.data_seed
        == clipping_demo.data_seed
        == data_seed
    )

    inputs, target = experiment.make_inputs(seed=data_seed)
    batch_size, dim = inputs.shape
    weight_stds = {
        "mlp_sigmoid": math.sqrt(2.0 / (dim + dim)),
        "mlp_large_init": experiment.LARGE_INIT_STD,
        "pre_rmsnorm_residual": experiment.RESIDUAL_INIT_SCALE / math.sqrt(dim),
    }
    for group_name, weight_std in weight_stds.items():
        model = experiment.build_model(group_name, seed=experiment.DEFAULT_SEED)
        first_weight = experiment.get_layer_linears(model)[0].weight.detach()

        generator = torch.Generator(device="cpu").manual_seed(experiment.DEFAULT_SEED)
        expected = torch.randn(first_weight.shape, generator=generator) * weight_std
        assert torch.equal(first_weight, expected)

        assert not torch.equal(first_weight[:batch_size], inputs * weight_std)
        assert not torch.equal(
            first_weight[batch_size : 2 * batch_size], target * weight_std
        )


def test_mlp_sigmoid_shows_vanishing_gradients(
    sigmoid_result: experiment.ExperimentResult,
) -> None:
    stats = sigmoid_result.stats

    assert stats.num_layers == experiment.NUM_LAYERS == 24
    assert stats.finite
    assert all(math.isfinite(norm) and norm > 0 for norm in stats.layer_norms)
    assert stats.layer_norms[0] < stats.layer_norms[5]
    assert stats.layer_norms[5] < stats.layer_norms[11]
    assert stats.layer_norms[11] < stats.layer_norms[-1]
    assert stats.ratio_l1_l24 < 1e-8
    assert stats.layer_norms[0] < stats.layer_norms[-1] * 1e-8


def test_mlp_large_init_detects_exploding_gradients(
    large_init_result: experiment.ExperimentResult,
) -> None:
    stats = large_init_result.stats

    assert stats.num_layers == 24
    assert stats.has_nonfinite
    assert not stats.finite
    assert not math.isfinite(stats.layer_norms[-1])
    assert not math.isfinite(stats.total_norm)
    assert not math.isfinite(stats.ratio_l1_l24)
    assert sum(not math.isfinite(norm) for norm in stats.layer_norms) >= 12


def test_pre_rmsnorm_residual_keeps_gradients_healthy(
    residual_result: experiment.ExperimentResult,
    sigmoid_result: experiment.ExperimentResult,
) -> None:
    stats = residual_result.stats

    assert stats.num_layers == 24
    assert stats.finite
    assert all(math.isfinite(norm) and norm > 0 for norm in stats.layer_norms)
    assert all(0.1 < norm < 10.0 for norm in stats.layer_norms)
    assert 0.1 <= stats.ratio_l1_l24 <= 10.0
    assert stats.ratio_l1_l24 > sigmoid_result.stats.ratio_l1_l24 * 1e6
    assert math.isfinite(stats.total_norm) and stats.total_norm > 0


def test_clip_grad_norm_bounds_finite_gradients_and_cannot_fix_nonfinite(
    clipping_demo: experiment.ClippingDemo,
) -> None:
    finite_large = clipping_demo.finite_large
    assert math.isfinite(finite_large.pre_norm)
    assert not finite_large.pre_has_nonfinite
    assert finite_large.pre_norm > finite_large.max_norm * 100
    assert not finite_large.post_has_nonfinite
    assert math.isfinite(finite_large.post_norm)
    assert finite_large.post_norm <= finite_large.max_norm + 1e-5
    assert finite_large.post_norm == pytest.approx(
        finite_large.max_norm, rel=1e-5
    )
    assert finite_large.post_norm < finite_large.pre_norm

    overflow = clipping_demo.overflow
    assert overflow.pre_has_nonfinite
    assert overflow.post_has_nonfinite
    assert not math.isfinite(overflow.pre_norm)
    assert not math.isfinite(overflow.post_norm)


def test_resolve_device_auto_fallback_and_cuda_validation() -> None:
    assert experiment.resolve_device("cpu", cuda_available=False) == torch.device(
        "cpu"
    )
    assert experiment.resolve_device("cpu", cuda_available=True) == torch.device(
        "cpu"
    )
    assert experiment.resolve_device("auto", cuda_available=False) == torch.device(
        "cpu"
    )
    assert experiment.resolve_device("auto", cuda_available=True) == torch.device(
        "cuda"
    )
    assert experiment.resolve_device("cuda", cuda_available=True) == torch.device(
        "cuda"
    )
    with pytest.raises(RuntimeError, match="CUDA"):
        experiment.resolve_device("cuda", cuda_available=False)
    with pytest.raises(ValueError):
        experiment.resolve_device("mps", cuda_available=False)


def test_cli_reports_clear_error_when_cuda_unavailable(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    exit_code = experiment.main(["--device", "cuda"])
    captured = capsys.readouterr()

    assert exit_code != 0
    assert "CUDA 不可用" in captured.err
    assert captured.out == ""


def test_markdown_report_contains_required_columns_and_groups(
    sigmoid_result: experiment.ExperimentResult,
    large_init_result: experiment.ExperimentResult,
    residual_result: experiment.ExperimentResult,
    clipping_demo: experiment.ClippingDemo,
) -> None:
    report = experiment.render_markdown_report(
        [sigmoid_result, large_init_result, residual_result],
        clipping_demo,
        seed=experiment.DEFAULT_SEED,
        device="cpu",
    )

    assert "| 模型组别 | L1 | L6 | L12 | L18 | L24 | L1/L24 | 总梯度范数 | 含 inf/nan |" in report
    for group_name in experiment.MODEL_ORDER:
        assert experiment.GROUP_LABELS[group_name] in report
    assert "| 场景 | 裁剪前总范数 | 裁剪后总范数 | 裁剪后含 inf/nan | 结论 |" in report
    assert "有限大梯度" in report
    assert "已溢出梯度" in report
