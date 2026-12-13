"""scripts/analyze_checkpoints.py: the ranking metrics and the seed-matching score (the parts that need no network)."""

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.fixture(scope="module")
def analyze():
    sys.path.insert(0, str(SCRIPTS))  # the script imports its sibling diagnose_activations
    try:
        spec = importlib.util.spec_from_file_location("analyze_checkpoints", SCRIPTS / "analyze_checkpoints.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(SCRIPTS))
    return module


def test_ap_and_best_f1_are_one_for_a_perfect_ranking_and_near_the_base_rate_for_noise(analyze):
    torch.manual_seed(0)
    positive = torch.zeros(1000, dtype=torch.bool)
    positive[:100] = True
    perfect = positive.float()[:, None] * 5.0 + torch.zeros(1000, 1)
    noise = torch.rand(1000, 1)

    ap, f1 = analyze.ap_and_best_f1(torch.cat([perfect, noise], dim=1), positive)

    assert ap[0] == pytest.approx(1.0, abs=1e-3) and f1[0] == pytest.approx(1.0, abs=1e-3)
    assert ap[1] < 0.2  # base rate is 0.1


def test_ap_ties_are_broken_at_random_so_an_all_zero_latent_scores_the_base_rate(analyze):
    torch.manual_seed(0)
    positive = torch.zeros(2000, dtype=torch.bool)
    positive[:200] = True  # the positives come first: a stable sort over ties would flatter or punish this

    ap, _ = analyze.ap_and_best_f1(torch.zeros(2000, 1), positive)

    assert ap[0] == pytest.approx(0.1, abs=0.03)


def test_excluded_rows_change_the_score_exactly_as_deleting_them_would(analyze):
    torch.manual_seed(0)
    positive = torch.zeros(600, dtype=torch.bool)
    positive[:60] = True
    other_types = torch.zeros(600, dtype=torch.bool)
    other_types[torch.randperm(540)[:200] + 60] = True  # rows of another PTM type: negatives for one score, absent for the other
    scores = torch.randn(600, 3) + 2.0 * positive.float()[:, None] * torch.tensor([0.0, 1.0, 2.0])  # includes negative scores, as raw dimensions do

    excluded_ap, excluded_f1 = analyze.ap_and_best_f1(scores, positive, exclude=other_types)
    deleted_ap, deleted_f1 = analyze.ap_and_best_f1(scores[~other_types], positive[~other_types])
    kept_ap, _ = analyze.ap_and_best_f1(scores, positive)

    assert torch.allclose(excluded_ap, deleted_ap, atol=1e-4) and torch.allclose(excluded_f1, deleted_f1, atol=1e-4)
    assert not torch.allclose(excluded_ap, kept_ap, atol=1e-3)  # the exclusion does something


def test_seed_match_fraction_is_one_for_identical_dictionaries_and_low_for_random_ones(analyze):
    torch.manual_seed(0)
    decoder = torch.randn(200, 64)

    same = analyze.seed_match_fraction(decoder, decoder.clone())
    different = analyze.seed_match_fraction(decoder, torch.randn(200, 64))

    assert same["matched_070"] == same["matched_090"] == same["mutual_070"] == 1.0 and same["latents_compared"] == 200
    assert different["matched_090"] == 0.0 and different["matched_070"] < 0.1 and different["mutual_070"] == 0.0


def test_seed_match_fraction_compares_only_alive_latents_and_counts_crowding_as_unmutual(analyze):
    torch.manual_seed(0)
    decoder = torch.randn(10, 64)
    other = decoder.clone()
    other[9] = torch.randn(64)  # latent 9 has no counterpart ...
    alive = torch.ones(10, dtype=torch.bool)
    alive[9] = False  # ... but it is dead, so it must not count against the match rate

    result = analyze.seed_match_fraction(decoder, other, alive, alive)

    assert result["latents_compared"] == 9 and result["matched_070"] == 1.0

    crowded = torch.cat([decoder, decoder[:1] * 1.01])  # a second copy of latent 0 in B: A's latent 0 still matches, B's best is shared
    split = analyze.seed_match_fraction(crowded, decoder)

    assert split["matched_070"] == 1.0 and split["mutual_070"] < 1.0


def test_activation_recurrence_finds_a_permuted_copy_and_not_an_unrelated_model(analyze):
    import copy

    from ptm_sae.models import TopKSAEConfig, TopKSAEModel
    torch.manual_seed(0)
    x, codes = torch.randn(600, 16), torch.zeros(600, dtype=torch.long)
    model = TopKSAEModel(TopKSAEConfig(d_in=16, d_hidden=32, k=4)).eval()
    permuted = copy.deepcopy(model)
    order = torch.randperm(32)  # permuted latent j is the original latent order[j]
    with torch.no_grad():
        permuted.W_enc.copy_(model.W_enc[:, order])
        permuted.b_enc.copy_(model.b_enc[order])
        permuted.W_dec.copy_(model.W_dec[order])
    unrelated = TopKSAEModel(TopKSAEConfig(d_in=16, d_hidden=32, k=4)).eval()
    where_in_permuted = int((order == 3).nonzero())
    ptm_a, ptm_b = {"K/ubiquitination": {"best_latent": 3}}, {"K/ubiquitination": {"best_latent": where_in_permuted}}

    corr, corr_null, rate_a, _ = analyze.latent_correlations(model, permuted, x, codes, torch.device("cpu"))
    same = analyze.recurrence_metrics(corr, corr_null, rate_a, ptm_a, ptm_b)
    corr, corr_null, rate_a, _ = analyze.latent_correlations(model, unrelated, x, codes, torch.device("cpu"))
    different = analyze.recurrence_metrics(corr, corr_null, rate_a, ptm_a, ptm_b)

    assert same["matched_corr_090"] == 1.0 and same["mutual_corr_070"] == 1.0 and same["null_matched_corr_070"] < 0.2
    assert same["ptm_best_latents"]["K/ubiquitination"]["corr_with_partner_best_latent"] == pytest.approx(1.0, abs=1e-3)
    assert same["ptm_best_latents"]["K/ubiquitination"]["best_partner_is_best_latent"]
    assert different["matched_corr_070"] < 0.2
    assert sum(row["latents"] for row in same["by_firing_rate"].values()) == same["latents_compared"]


def test_forward_passes_residue_codes_only_to_models_that_route_by_residue(analyze):
    from ptm_sae.models import (
        StratifiedTopKSAEConfig,
        StratifiedTopKSAEModel,
        TopKSAEConfig,
        TopKSAEModel,
    )
    torch.manual_seed(0)
    x, codes = torch.randn(10, 6), torch.randint(0, 3, (10,))
    plain = TopKSAEModel(TopKSAEConfig(d_in=6, d_hidden=8, k=2)).eval()
    assert torch.equal(analyze.forward(plain, x, codes).latents, plain(x).latents)
    routed = StratifiedTopKSAEModel(StratifiedTopKSAEConfig(d_in=6, head_widths=[4, 4], residue_head=[0, 1] + [0] * 19, k=2)).eval()
    assert torch.equal(analyze.forward(routed, x, codes).latents, routed(x, codes).latents)
