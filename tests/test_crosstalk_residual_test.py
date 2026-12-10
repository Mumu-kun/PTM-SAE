"""scripts/crosstalk_residual_test.py: the models and the bootstrap, on synthetic residuals with and without product structure."""

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.fixture(scope="module")
def crosstalk():
    sys.path.insert(0, str(SCRIPTS))
    try:
        spec = importlib.util.spec_from_file_location("crosstalk_residual_test", SCRIPTS / "crosstalk_residual_test.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(SCRIPTS))
    return module


def _held_out_r2(crosstalk, h, r, quadratic):
    train = torch.arange(len(h)) < int(0.8 * len(h))
    model = crosstalk.fit(h, r, train, quadratic, rank=8, epochs=60, lr=5e-3, weight_decay=1e-3)
    with torch.no_grad():
        error = (r[~train] - model(h[~train])).pow(2).sum()
        baseline = (r[~train] - r[train].mean(0)).pow(2).sum()
    return 1 - (error / baseline).item()


def _sparse_codes(n, width):
    torch.manual_seed(0)
    return (torch.rand(n, width) < 0.15).float() * torch.rand(n, width)


def test_the_quadratic_model_recovers_a_product_of_latents_that_the_matched_linear_control_cannot(crosstalk):
    h = _sparse_codes(3000, 40)
    r = torch.stack([h[:, 0] * h[:, 1], h[:, 2] * h[:, 3], h[:, 4] * h[:, 5]], dim=1) * 8  # pure pairwise structure

    quad, linear = _held_out_r2(crosstalk, h, r, True), _held_out_r2(crosstalk, h, r, False)

    assert quad > 0.35 and quad > linear + 0.25  # a pair is active together in about 2% of tokens, so the signal is rare


def test_the_two_models_tie_when_the_residual_is_linear_in_the_latents(crosstalk):
    h = _sparse_codes(3000, 40)
    r = h @ torch.randn(40, 6)

    quad, linear = _held_out_r2(crosstalk, h, r, True), _held_out_r2(crosstalk, h, r, False)

    assert linear > 0.9 and abs(quad - linear) < 0.1


def test_the_two_models_have_nearly_the_same_number_of_parameters(crosstalk):
    count = lambda q: sum(p.numel() for p in crosstalk.ResidualModel(4096, 1280, 16, q).parameters())  # noqa: E731
    linear, full = count(False), count(True)

    assert abs(linear - full) / full < 0.02  # the rank is an integer


def test_bootstrap_interval_brackets_the_pooled_value_and_widens_with_fewer_clusters(crosstalk):
    torch.manual_seed(0)
    many = {i: torch.tensor([1.0, float(torch.rand(1) > 0.4)]) for i in range(400)}
    few = {i: many[i] for i in range(20)}
    ratio = lambda s: (s[1] / s[0]).item()  # noqa: E731

    wide, narrow = crosstalk.bootstrap_interval(few, ratio), crosstalk.bootstrap_interval(many, ratio)

    assert narrow[0] < sum(v[1] for v in many.values()).item() / 400 < narrow[1]
    assert wide[1] - wide[0] > narrow[1] - narrow[0]
