"""Scoring and fitting helpers of the linear-probe script (the pool and corpus are not needed)."""

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "linear_probe.py"


@pytest.fixture(scope="module")
def probe():
    sys.path.insert(0, str(SCRIPT.parent))  # encode_sae and load_saes import analyze_checkpoints, as running the script does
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


def _codes(probe, seed=0, n=300, width=12, k=3):
    """Random TopKCodes and the dense matrix they stand for."""
    torch.manual_seed(seed)
    idx = torch.stack([torch.randperm(width)[:k] for _ in range(n)])
    val = torch.rand(n, k) + 0.1
    dense = torch.zeros(n, width).scatter_(1, idx, val)
    return probe.TopKCodes(idx, val, width), dense


def test_sparse_codes_behave_like_the_dense_matrix_they_stand_for(probe):
    codes, dense = _codes(probe)
    weights = torch.randn(12)
    rows = torch.rand(300) < 0.5
    assert torch.allclose(probe.matvec(codes, weights), dense @ weights, atol=1e-5)
    mean, std = probe.column_moments(codes, rows)
    assert torch.allclose(mean, dense[rows].mean(0), atol=1e-5)
    assert torch.allclose(std, dense[rows].std(0, unbiased=False), atol=1e-4)
    columns = torch.tensor([7, 2, 11])
    assert torch.equal(probe.dense_columns(codes, columns), dense[:, columns])
    assert torch.equal(probe.dense_columns(codes[rows], columns), dense[rows][:, columns])


def test_standardizing_sparse_codes_scales_without_centring_so_absent_latents_stay_zero(probe):
    codes, dense = _codes(probe)
    scaled_train, _ = probe.standardize(codes, codes)
    expected = dense / dense.std(0, unbiased=False).clamp_min(1e-6)
    assert torch.allclose(probe.dense_columns(scaled_train, torch.arange(12)), expected, atol=1e-4)


def test_sparse_probe_ranks_the_planted_latent_first_and_reads_it_with_one_feature(probe):
    torch.manual_seed(1)
    y = torch.rand(2000) < 0.3
    idx = torch.stack([torch.randperm(40)[:4] for _ in range(2000)])
    val = torch.rand(2000, 4) + 0.1
    idx[y, 0], val[y, 0] = 5, 3.0  # positives carry latent 5, strongly
    codes = probe.TopKCodes(idx, val, 40)
    held_out = torch.arange(1500) % 5 == 0
    assert probe.ranked_features(codes[:1500], y[:1500])[0].item() == 5
    scores = probe.sparse_probe(codes[:1500], y[:1500], held_out, codes[1500:], y[1500:], [1, 2, 64])
    assert set(scores) == {1, 2}  # n above the feature count is skipped
    assert scores[1][0] > 0.95
    full = probe.score_features(codes[:1500], y[:1500], held_out, codes[1500:], y[1500:])
    assert full[0] > 0.95


def test_encode_sae_keeps_each_rows_active_latents_and_twins_are_untrained(probe, tmp_path):
    from ptm_sae.models import TopKSAEConfig, TopKSAEModel

    torch.manual_seed(2)
    model = TopKSAEModel(TopKSAEConfig(d_in=8, d_hidden=16, k=4)).eval()
    model.save_pretrained(tmp_path / "plain")
    x = torch.randn(50, 8)
    models = probe.load_saes([f"plain={tmp_path / 'plain'}"], True, torch.randn(100, 8), torch.zeros(100, dtype=torch.long), "cpu")
    assert set(models) == {"plain", "plain__random"}
    codes = probe.encode_sae(models["plain"], x, torch.zeros(50, dtype=torch.long), "cpu", chunk=16)
    with torch.no_grad():
        latents = model(x).latents
    assert torch.allclose(probe.dense_columns(codes, torch.arange(16)), latents, atol=1e-6)
    assert not torch.allclose(models["plain__random"].W_enc, model.W_enc)


def test_mlp_reads_an_interaction_that_no_linear_probe_can(probe):
    torch.manual_seed(3)
    x = torch.randn(4000, 6)
    y = (x[:, 0] * x[:, 1]) > 0.3  # positive only when two dimensions agree: invisible to a linear readout
    held_out = torch.arange(3000) % 5 == 0
    linear = probe.score_features(x[:3000], y[:3000], held_out, x[3000:], y[3000:])
    mlp = probe.fit_mlp(x[:3000], y[:3000], held_out, x[3000:], y[3000:], hidden=32, max_epochs=20, batch=512)
    assert abs(linear[0] - 0.5) < 0.1
    assert mlp[0] > 0.85
    assert 1 <= mlp[2] <= 20
