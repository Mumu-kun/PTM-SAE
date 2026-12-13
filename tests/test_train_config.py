"""Unit tests for SAETrainingConfig data-root anchoring and key=value overrides."""

import pytest

from ptm_sae.training.config import SAETrainingConfig


def _config(**kwargs) -> SAETrainingConfig:
    return SAETrainingConfig(total_steps=100, **kwargs)


def test_with_data_root_anchors_relative_paths_only(tmp_path):
    absolute_cache = tmp_path / "fast_disk" / "cache"
    config = _config(
        cache_dir=str(absolute_cache),
        checkpoint_dir="checkpoints/run",
        corpus_dir="data/processed",
        resume_from="checkpoints/previous",
    ).with_data_root(tmp_path / "root")

    root = tmp_path / "root"
    assert config.cache_dir == str(absolute_cache)
    assert config.checkpoint_dir == str(root / "checkpoints" / "run")
    assert config.corpus_dir == str(root / "data" / "processed")
    assert config.resume_from == str(root / "checkpoints" / "previous")


def test_with_data_root_leaves_missing_resume_from_alone(tmp_path):
    assert _config().with_data_root(tmp_path).resume_from is None


def test_with_overrides_parses_yaml_values_and_nested_keys():
    config = _config().with_overrides(
        ["total_steps=2000", "dtype=bf16", "wandb.enabled=true", "wandb.tags=[a, b]"]
    )

    assert config.total_steps == 2000
    assert config.dtype == "bf16"
    assert config.wandb.enabled is True
    assert config.wandb.tags == ["a", "b"]


def test_with_overrides_rederives_collapse_cadence_from_eval_interval():
    config = _config().with_overrides(["eval_interval_steps=100"])
    assert config.collapse_check_interval_steps == 500

    pinned = _config().with_overrides(
        ["eval_interval_steps=100", "collapse_check_interval_steps=300"]
    )
    assert pinned.collapse_check_interval_steps == 300


@pytest.mark.parametrize(
    "bad_override", ["no_equals_sign", "not_a_field=1", "wandb.not_a_field=1", "dtype=fp64"]
)
def test_with_overrides_rejects_bad_input(bad_override):
    with pytest.raises(ValueError):
        _config().with_overrides([bad_override])


def test_gpu_memory_fraction_defaults_to_no_cap_and_is_overridable():
    assert _config().gpu_memory_fraction is None
    assert _config().with_overrides(["gpu_memory_fraction=0.5"]).gpu_memory_fraction == 0.5


@pytest.mark.parametrize("bad", [0, -0.1, 1.5])
def test_gpu_memory_fraction_must_be_in_the_unit_interval(bad):
    with pytest.raises(ValueError, match="gpu_memory_fraction"):
        _config(gpu_memory_fraction=bad)


def test_train_exclusions_default_to_none_and_accept_only_known_rules():
    assert _config().train_exclusions == []
    assert _config(train_exclusions=["partner_related", "site_window"]).train_exclusions == [
        "partner_related",
        "site_window",
    ]
    with pytest.raises(ValueError):
        _config(train_exclusions=["unknown_rule"])


def _stratified(**overrides):
    base = dict(sae_type="stratified_topk", d_hidden=16, k=2, total_steps=10, head_residues=["K", "ST", "other"], head_widths=[6, 6, 4])
    return SAETrainingConfig(**(base | overrides))


def test_stratified_config_maps_every_residue_to_a_head():
    table = _stratified().residue_head_table()
    amino_acids = "ACDEFGHIKLMNPQRSTVWY"
    assert len(table) == 21
    assert table[amino_acids.index("K")] == 0 and table[amino_acids.index("S")] == 1 and table[amino_acids.index("T")] == 1
    assert table[amino_acids.index("A")] == 2 and table[20] == 2  # "other" takes every unlisted residue and the unknown code


def test_stratified_config_rejects_inconsistent_heads():
    with pytest.raises(ValueError, match="head_widths"):
        _stratified(head_widths=[6, 6, 6])  # sums to 18, d_hidden is 16
    with pytest.raises(ValueError, match="same length"):
        _stratified(head_widths=[8, 8])
    with pytest.raises(ValueError, match="exactly one 'other'"):
        _stratified(head_residues=["K", "ST", "N"])
    with pytest.raises(ValueError, match="listed twice"):
        _stratified(head_residues=["K", "KS", "other"])
    with pytest.raises(ValueError, match="amino acid"):
        _stratified(head_residues=["K", "S!", "other"])
    with pytest.raises(ValueError, match="head_residues and head_widths"):
        SAETrainingConfig(sae_type="stratified_topk", d_hidden=16, k=2, total_steps=10)


def test_stratified_config_rejects_the_canaries_that_need_per_token_residue_codes():
    with pytest.raises(ValueError, match="canaries"):
        _stratified(enable_collapse_check=True)
    with pytest.raises(ValueError, match="canaries"):
        _stratified(enable_residue_dominance_check=True)
