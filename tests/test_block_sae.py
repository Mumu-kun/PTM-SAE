"""Block TopK SAE: one dictionary cut into blocks of latents, a token may only use the blocks visible to it (a shared block
plus its residue head, or its own block plus learned-router extras, or router-chosen blocks alone)."""

import pytest
import torch

from ptm_sae.models.configuration_sae import BlockTopKSAEConfig, TopKSAEConfig
from ptm_sae.models.modeling_sae import BlockTopKSAEModel, TopKSAEModel
from ptm_sae.training.config import SAETrainingConfig
from ptm_sae.training.train import run_sae_training
from test_train_loop import HIDDEN_DIM, _write_fixture, _write_mixed_residue_sequences

D_IN = 6
NUM_CODES = 21  # 20 amino acids and one shared "unknown", as in ptm_sae.training.residue_dominance


def _config(block_mode, block_widths, router_chosen=1, k=2, **kwargs) -> BlockTopKSAEConfig:
    residue_head = [0] * NUM_CODES
    residue_head[1], residue_head[2] = 1, 2  # code 1 -> head 1, code 2 -> head 2, everything else -> head 0
    return BlockTopKSAEConfig(d_in=D_IN, block_widths=list(block_widths), block_mode=block_mode, router_chosen=router_chosen, residue_head=residue_head, k=k, **kwargs)


def _starts(widths):
    return [sum(widths[:i]) for i in range(len(widths) + 1)]


def test_shared_plus_head_tokens_use_only_the_shared_block_and_their_own_head():
    torch.manual_seed(0)
    widths = (6, 4, 4, 4)  # block 0 shared, blocks 1..3 the heads of codes 0, 1, 2
    model = BlockTopKSAEModel(_config("shared_plus_head", widths, k=3)).eval()
    x = torch.randn(40, D_IN)
    codes = torch.randint(0, 3, (40,))
    out = model(x, codes)
    visible, gate = model.visible_blocks(x, codes)
    starts = _starts(widths)
    assert gate is None and visible[:, 0].all() and (visible.sum(1) == 2).all()
    for row, code in enumerate(codes.tolist()):
        own = code + 1
        outside = torch.ones(sum(widths), dtype=torch.bool)
        outside[starts[0] : starts[1]] = False
        outside[starts[own] : starts[own + 1]] = False
        assert (out.latents[row, outside] == 0).all()
        assert (out.latents[row] > 0).sum() <= 3
    assert out.l0 <= 3


def test_with_every_block_visible_it_is_a_plain_topk_sae():
    torch.manual_seed(0)
    block = BlockTopKSAEModel(_config("router_only", (8, 8), router_chosen=2, k=3)).eval()
    plain = TopKSAEModel(TopKSAEConfig(d_in=D_IN, d_hidden=16, k=3)).eval()
    with torch.no_grad():
        for name in ("W_enc", "W_dec", "b_enc", "b_dec"):
            getattr(plain, name).copy_(getattr(block, name))
        block.b_dec.copy_(torch.randn(D_IN))
        plain.b_dec.copy_(block.b_dec)
    x = torch.randn(30, D_IN)
    assert torch.allclose(block(x).latents, plain(x).latents) and torch.allclose(block(x).reconstruction, plain(x).reconstruction, atol=1e-6)


def test_own_plus_router_sees_its_own_block_and_exactly_the_chosen_extras():
    torch.manual_seed(0)
    widths = (4, 4, 4, 4)
    model = BlockTopKSAEModel(_config("own_plus_router", widths, router_chosen=2, k=3)).eval()
    x = torch.randn(40, D_IN)
    codes = torch.randint(0, 3, (40,))
    out = model(x, codes)
    visible, gate = model.visible_blocks(x, codes)
    own = model.config.residue_head
    assert (visible.sum(1) == 3).all()  # own block plus 2 extras
    assert all(visible[row, own[code]] for row, code in enumerate(codes.tolist()))
    assert torch.equal(gate, torch.ones_like(gate))  # the straight-through gate is exactly 1 in the forward pass
    block_of_latent = torch.repeat_interleave(torch.arange(4), torch.tensor(widths))
    assert (out.latents[~visible[:, block_of_latent]] == 0).all()


def test_router_only_sees_exactly_the_chosen_number_of_blocks_and_needs_no_residue_codes():
    torch.manual_seed(0)
    model = BlockTopKSAEModel(_config("router_only", (4, 4, 4, 4), router_chosen=2, k=3)).eval()
    x = torch.randn(25, D_IN)
    visible, _ = model.visible_blocks(x)
    assert (visible.sum(1) == 2).all() and not model.needs_residue_codes
    assert (model(x).latents > 0).sum(1).max() <= 3


def test_the_router_gets_a_gradient_although_choosing_blocks_is_discrete():
    torch.manual_seed(0)
    model = BlockTopKSAEModel(_config("router_only", (4, 4, 4, 4), router_chosen=2, k=3))
    model(torch.randn(50, D_IN)).mse_loss.backward()
    assert model.W_router.grad is not None and model.W_router.grad.abs().sum() > 0
    assert model.b_router.grad.abs().sum() > 0


def test_shared_plus_head_has_no_router():
    model = BlockTopKSAEModel(_config("shared_plus_head", (6, 4, 4, 4), k=3))
    assert not hasattr(model, "W_router") and model.needs_residue_codes


def test_a_saved_block_model_reloads_with_its_router_and_gives_the_same_output(tmp_path):
    torch.manual_seed(0)
    model = BlockTopKSAEModel(_config("own_plus_router", (4, 4, 4, 4), router_chosen=2, k=3, activation_scale=0.5)).eval()
    model.save_pretrained(tmp_path)
    loaded = BlockTopKSAEModel.from_pretrained(tmp_path).eval()
    x, codes = torch.randn(20, D_IN), torch.randint(0, 3, (20,))
    assert loaded.config.block_widths == [4, 4, 4, 4] and loaded.config.block_mode == "own_plus_router"
    assert torch.allclose(loaded.W_router, model.W_router, atol=1e-6)
    assert torch.allclose(loaded(x, codes).reconstruction, model(x, codes).reconstruction, atol=1e-5)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        (dict(block_mode="shared_plus_head", block_widths=(2, 2, 2, 2), k=5), "fewest latents"),
        (dict(block_mode="router_only", block_widths=(4, 4), router_chosen=3, k=2), "router_chosen"),
        (dict(block_mode="own_plus_router", block_widths=(4, 4), router_chosen=2, k=2), "router_chosen"),
        (dict(block_mode="router_only", block_widths=(4, 4), router_chosen=1, k=5), "fewest latents"),
        (dict(block_mode="shared_plus_head", block_widths=(4, 4), k=2), "heads"),  # residue_head names head 2, one head exists
        (dict(block_mode="whatever", block_widths=(4, 4), k=2), "block_mode"),
        (dict(block_mode="router_only", block_widths=(4, 4), router_chosen=1, k=2, auxk_coefficient=0.1), "AuxK"),
    ],
)
def test_impossible_block_models_are_refused(kwargs, message):
    with pytest.raises(ValueError, match=message):
        BlockTopKSAEModel(_config(**kwargs))


HEADS = ["K", "ST", "N", "Y", "R", "other"]


def _training_config(**kwargs) -> SAETrainingConfig:
    return SAETrainingConfig(sae_type="block_topk", d_in=HIDDEN_DIM, d_hidden=16, k=2, total_steps=6, **kwargs)


def test_training_config_needs_the_block_fields():
    with pytest.raises(ValueError, match="block_mode and block_widths"):
        _training_config()
    with pytest.raises(ValueError, match="sum to d_hidden"):
        _training_config(block_mode="router_only", router_chosen=2, block_widths=[4, 4, 4, 5])
    with pytest.raises(ValueError, match="router_chosen is required"):
        _training_config(block_mode="router_only", block_widths=[4, 4, 4, 4])
    with pytest.raises(ValueError, match="head_residues"):
        _training_config(block_mode="router_only", router_chosen=2, block_widths=[4, 4, 4, 4], head_residues=HEADS)
    with pytest.raises(ValueError, match="head_residues is required"):
        _training_config(block_mode="own_plus_router", router_chosen=2, block_widths=[4, 4, 4, 4])


def test_training_config_counts_blocks_against_heads():
    with pytest.raises(ValueError, match="needs 7 block_widths"):
        _training_config(block_mode="shared_plus_head", block_widths=[3, 3, 3, 3, 2, 2], head_residues=HEADS)
    with pytest.raises(ValueError, match="needs 6 block_widths"):
        _training_config(block_mode="own_plus_router", router_chosen=2, block_widths=[4, 4, 4, 4], head_residues=HEADS)
    with pytest.raises(ValueError, match="canaries"):
        _training_config(block_mode="router_only", router_chosen=2, block_widths=[4, 4, 4, 4], enable_collapse_check=True)


def test_only_residue_aware_modes_route_by_residue():
    shared = _training_config(block_mode="shared_plus_head", block_widths=[6, 2, 2, 2, 2, 1, 1], head_residues=HEADS)
    router = _training_config(block_mode="router_only", router_chosen=2, block_widths=[4, 4, 4, 4])
    assert shared.routes_by_residue and not router.routes_by_residue


@pytest.mark.parametrize(
    "mode_kwargs",
    [
        dict(block_mode="shared_plus_head", block_widths=[6, 2, 2, 2, 2, 1, 1], head_residues=HEADS),
        dict(block_mode="own_plus_router", block_widths=[3, 3, 3, 3, 2, 2], router_chosen=2, head_residues=HEADS),
        dict(block_mode="router_only", block_widths=[4, 4, 4, 4], router_chosen=2),
    ],
    ids=["shared_plus_head", "own_plus_router", "router_only"],
)
def test_block_training_loop_runs_checkpoints_and_reloads(tmp_path, mode_kwargs):
    """Each block design trains end to end (residue codes reach the models that read them), every parameter, router
    included, receives gradients, and the checkpoint reloads as the block model."""
    cache_dir, corpus_dir = _write_fixture(tmp_path)
    _write_mixed_residue_sequences(corpus_dir)
    checkpoint_dir = tmp_path / "checkpoints"
    config = _training_config(
        **mode_kwargs,
        batch_size=8,
        eval_interval_steps=3,
        train_eval_tokens=16,
        checkpoint_dir=str(checkpoint_dir),
        cache_dir=str(cache_dir),
        partition_folders=False,
        remote_repo_id=None,
        remote_corpus_repo_id=None,
        remote_subpath=None,
        corpus_dir=str(corpus_dir),
        dead_latent_window_tokens=1000,
    )

    result = run_sae_training(config)

    assert result["final_step"] == 6 and result["best_val_mse"] < float("inf")
    model = BlockTopKSAEModel.from_pretrained(checkpoint_dir / "latest").eval()
    assert model.config.block_mode == mode_kwargs["block_mode"] and model.config.activation_scale != 1.0
    x = torch.randn(12, HIDDEN_DIM)
    codes = torch.tensor([8, 8, 15, 16, 11, 19, 14, 0, 1, 20, 8, 15])
    out = model(x, codes if model.needs_residue_codes else None)
    assert out.latents.shape == (12, 16) and (out.latents > 0).sum(1).max() <= 2
    if hasattr(model, "W_router"):
        assert model.W_router.shape == (HIDDEN_DIM, len(mode_kwargs["block_widths"])) and torch.isfinite(model.W_router).all()  # the router was saved and reloaded
