"""Stratified (hard-routed) TopK SAE: one small TopK dictionary per residue head, a token goes through its own head only."""

import pytest
import torch

from ptm_sae.models.configuration_sae import StratifiedTopKSAEConfig, TopKSAEConfig
from ptm_sae.models.modeling_sae import (
    StratifiedTopKSAEModel,
    TopKSAEModel,
    _geometric_median,
)

D_IN = 6
NUM_CODES = 21  # 20 amino acids and one shared "unknown", as in ptm_sae.training.residue_dominance


def _config(head_widths=(8, 4, 4), k=2, **kwargs) -> StratifiedTopKSAEConfig:
    residue_head = [0] * NUM_CODES
    residue_head[1], residue_head[2] = 1, 2  # code 1 -> head 1, code 2 -> head 2, everything else -> head 0
    return StratifiedTopKSAEConfig(d_in=D_IN, head_widths=list(head_widths), residue_head=residue_head, k=k, **kwargs)


def test_width_is_the_sum_of_the_head_widths():
    model = StratifiedTopKSAEModel(_config())
    assert model.config.d_hidden == 16
    assert model.W_dec.shape == (16, D_IN) and model.W_enc.shape == (D_IN, 16) and model.b_dec.shape == (3, D_IN)


def test_a_token_only_activates_latents_of_its_own_head():
    torch.manual_seed(0)
    model = StratifiedTopKSAEModel(_config()).eval()
    x = torch.randn(30, D_IN)
    codes = torch.randint(0, 3, (30,))
    latents = model(x, codes).latents
    slices = {0: slice(0, 8), 1: slice(8, 12), 2: slice(12, 16)}
    for row, code in enumerate(codes.tolist()):
        outside = torch.ones(16, dtype=torch.bool)
        outside[slices[code]] = False
        assert (latents[row, outside] == 0).all()
        assert (latents[row] > 0).sum() <= 2  # k = 2 at most
    assert (latents > 0).any()


def test_codes_map_through_the_residue_head_table():
    torch.manual_seed(0)
    model = StratifiedTopKSAEModel(_config()).eval()
    x = torch.randn(5, D_IN)
    latents = model(x, torch.tensor([5, 7, 20, 1, 2])).latents  # codes 5, 7, 20 are not listed: all go to head 0
    assert (latents[:3, 8:] == 0).all()
    assert (latents[3, :8] == 0).all() and (latents[3, 12:] == 0).all()
    assert (latents[4, :12] == 0).all()


def test_with_one_head_it_is_the_plain_topk_sae():
    torch.manual_seed(0)
    plain = TopKSAEModel(TopKSAEConfig(d_in=D_IN, d_hidden=12, k=3, activation_scale=0.5)).eval()
    stratified = StratifiedTopKSAEModel(
        StratifiedTopKSAEConfig(d_in=D_IN, head_widths=[12], residue_head=[0] * NUM_CODES, k=3, activation_scale=0.5)
    ).eval()
    with torch.no_grad():
        stratified.W_enc.copy_(plain.W_enc)
        stratified.b_enc.copy_(plain.b_enc)
        stratified.W_dec.copy_(plain.W_dec)
        stratified.b_dec[0].copy_(plain.b_dec)
    x = torch.randn(20, D_IN)
    expected, got = plain(x), stratified(x, torch.randint(0, NUM_CODES, (20,)))
    assert torch.allclose(got.latents, expected.latents, atol=1e-6)
    assert torch.allclose(got.reconstruction, expected.reconstruction, atol=1e-5)
    assert torch.allclose(got.mse_loss, expected.mse_loss, atol=1e-6)
    assert got.l0 == expected.l0


def test_a_head_missing_from_the_batch_is_skipped_and_the_others_still_get_gradients():
    torch.manual_seed(0)
    model = StratifiedTopKSAEModel(_config())
    x = torch.randn(16, D_IN)
    out = model(x, torch.tensor([0, 2] * 8))  # no token for head 1
    out.mse_loss.backward()
    assert model.W_dec.grad[8:12].abs().sum() == 0  # head 1's rows saw nothing
    assert model.W_dec.grad[:8].abs().sum() > 0 and model.W_dec.grad[12:].abs().sum() > 0
    assert model.b_dec.grad[1].abs().sum() == 0 and model.b_dec.grad[0].abs().sum() > 0


def test_each_head_bias_starts_at_the_geometric_median_of_its_own_scaled_tokens():
    torch.manual_seed(0)
    scale = 0.25
    model = StratifiedTopKSAEModel(_config(activation_scale=scale))
    x = torch.randn(300, D_IN) + 5.0
    x[100:200] += 3.0  # head 1 tokens sit somewhere else
    codes = torch.zeros(300, dtype=torch.long)
    codes[100:200] = 1
    codes[200:] = 2
    model.initialize_bias_from_data(x, codes)
    for head, rows in enumerate((slice(0, 100), slice(100, 200), slice(200, 300))):
        assert torch.allclose(model.b_dec[head], _geometric_median(x[rows] * scale), atol=1e-5)


def test_a_head_without_tokens_in_the_sample_starts_at_the_overall_median():
    torch.manual_seed(0)
    model = StratifiedTopKSAEModel(_config())
    x = torch.randn(100, D_IN)
    model.initialize_bias_from_data(x, torch.zeros(100, dtype=torch.long))
    assert torch.allclose(model.b_dec[1], _geometric_median(x), atol=1e-5)


def test_save_and_load_keep_the_head_layout(tmp_path):
    torch.manual_seed(0)
    model = StratifiedTopKSAEModel(_config(activation_scale=0.1)).eval()
    model.save_pretrained(tmp_path)
    loaded = StratifiedTopKSAEModel.from_pretrained(tmp_path).eval()
    assert loaded.config.head_widths == [8, 4, 4] and loaded.config.activation_scale == 0.1
    x, codes = torch.randn(10, D_IN), torch.randint(0, 3, (10,))
    assert torch.allclose(model(x, codes).latents, loaded(x, codes).latents, atol=1e-6)  # the loaded matrix has another memory layout


def test_k_cannot_exceed_the_smallest_head_and_auxk_is_not_supported():
    with pytest.raises(ValueError, match="smallest head"):
        StratifiedTopKSAEModel(_config(head_widths=(8, 4, 4), k=5))
    with pytest.raises(ValueError, match="AuxK"):
        StratifiedTopKSAEModel(_config(auxk_coefficient=0.1))
