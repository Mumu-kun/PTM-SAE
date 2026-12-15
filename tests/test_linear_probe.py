"""Scoring and fitting helpers of the linear-probe script (the pool and corpus are not needed)."""

import importlib.util
from pathlib import Path

import pytest
import torch

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "linear_probe.py"


@pytest.fixture(scope="module")
def probe():
    spec = importlib.util.spec_from_file_location("linear_probe", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_auroc_is_one_half_and_zero_for_perfect_random_and_inverted_rankings(probe):
    positive = torch.tensor([True, True, False, False])
    assert probe.auroc(torch.tensor([0.9, 0.8, 0.2, 0.1]), positive) == 1.0
    assert probe.auroc(torch.tensor([0.1, 0.2, 0.8, 0.9]), positive) == 0.0
    assert probe.auroc(torch.tensor([0.9, 0.1, 0.8, 0.2]), positive) == 0.5


def test_ties_count_one_half_whatever_the_row_order(probe):
    # every score tied: chance, even with the positives listed first (as the probe's rows are)
    positive = torch.tensor([True] * 10 + [False] * 30)
    assert probe.auroc(torch.zeros(40), positive) == 0.5
    many = torch.tensor([True] * 1000 + [False] * 3000)
    assert abs(probe.average_precision(torch.zeros(4000), many) - 0.25) < 0.02  # prevalence, not 1.0 (positives-first row order)
    # a sparse feature: on for half the positives, off (tied at zero) for everything else
    scores = torch.zeros(40)
    scores[:5] = 1.0
    assert probe.auroc(scores, positive) == pytest.approx((5 * 30 + 5 * 30 * 0.5) / 300)


def test_auroc_columns_matches_the_scalar_version(probe):
    torch.manual_seed(0)
    x = torch.randn(200, 5)
    positive = torch.rand(200) < 0.3
    expected = torch.tensor([probe.auroc(x[:, d], positive) for d in range(5)], dtype=torch.float64)
    assert torch.allclose(probe.auroc_columns(x, positive, chunk=2), expected)


def test_average_precision_rewards_ranking_positives_first(probe):
    positive = torch.tensor([True, False, True, False])
    assert probe.average_precision(torch.tensor([0.9, 0.1, 0.8, 0.2]), positive) == 1.0
    assert probe.average_precision(torch.tensor([0.9, 0.8, 0.2, 0.1]), positive) == pytest.approx((1 + 2 / 3) / 2)


def test_score_features_finds_a_planted_direction_and_ignores_noise(probe):
    torch.manual_seed(0)
    y = torch.rand(2000) < 0.3
    signal = torch.randn(2000, 8)
    signal[:, 0] += 2.0 * y  # one informative dimension among eight
    held_out = torch.arange(1500) % 5 == 0
    informative = probe.score_features(signal[:1500], y[:1500], held_out, signal[1500:], y[1500:])
    noise = probe.score_features(torch.randn(1500, 8), y[:1500], held_out, torch.randn(500, 8), y[1500:])
    assert informative[0] > 0.8
    assert abs(noise[0] - 0.5) < 0.1


def test_window_features_one_hot_the_neighbours_and_pad_the_ends(probe):
    import pandas as pd

    features = probe.window_features({"P": "ACD"}, pd.Series(["P"]), pd.Series([1]), half_window=1)
    # window = (pad, A, C): 3 slots of 21 symbols each
    assert features.shape == (1, 63)
    assert features.sum().item() == 3
    assert features[0, probe.PAD] == 1  # left of the first residue is padding
    assert features[0, 21 + probe.SYMBOL["A"]] == 1
    assert features[0, 42 + probe.SYMBOL["C"]] == 1
