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


def test_seed_match_fraction_is_one_for_identical_dictionaries_and_low_for_random_ones(analyze):
    torch.manual_seed(0)
    decoder = torch.randn(200, 64)

    same = analyze.seed_match_fraction(decoder, decoder.clone())
    different = analyze.seed_match_fraction(decoder, torch.randn(200, 64))

    assert same == {"matched_070": 1.0, "matched_090": 1.0, "mutual_best": 1.0}
    assert different["matched_090"] == 0.0 and different["matched_070"] < 0.1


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
