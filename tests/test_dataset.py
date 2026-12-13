"""Test suite for the partition-scoped streaming SafeTensors activation DataLoader."""

import json
import warnings
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import safetensors.torch
import torch

from ptm_sae.training.dataset import (
    ActivationPartitionDataset,
    build_partition_dataloader,
    corpus_fingerprint,
    load_partition_ids,
)

HIDDEN_DIM = 4
MIXED = {"partition_folders": False}  # these fixtures write one mixed-layout shard set


def _write_fixture(tmp_path: Path) -> tuple[Path, Path]:
    """Builds a synthetic shard manifest (proteinA, proteinB in shard_0000; proteinC in
    shard_0001) plus a partition manifest assigning proteinA/proteinC to discovery_train,
    proteinB to discovery_val, and proteinD (never extracted) to held_out.

    Rows are filled with a per-protein constant marker value so tests can verify which
    protein's rows were actually streamed.
    """
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    corpus_dir = tmp_path / "processed"
    corpus_dir.mkdir()

    shard_0 = torch.cat(
        [
            torch.full((3, HIDDEN_DIM), 1.0),  # proteinA: discovery_train
            torch.full((2, HIDDEN_DIM), 2.0),  # proteinB: discovery_val
        ]
    )
    shard_1 = torch.full((4, HIDDEN_DIM), 3.0)  # proteinC: discovery_train

    safetensors.torch.save_file(
        {"activations": shard_0}, cache_dir / "shard_0000.safetensors"
    )
    safetensors.torch.save_file(
        {"activations": shard_1}, cache_dir / "shard_0001.safetensors"
    )

    manifest = {
        "version": "1.0",
        "total_tokens": 9,
        "shards": ["shard_0000.safetensors", "shard_0001.safetensors"],
        "entries": {
            "proteinA": {
                "uniprot_id": "proteinA",
                "length": 3,
                "shard_file": "shard_0000.safetensors",
                "start_offset": 0,
                "end_offset": 3,
            },
            "proteinB": {
                "uniprot_id": "proteinB",
                "length": 2,
                "shard_file": "shard_0000.safetensors",
                "start_offset": 3,
                "end_offset": 5,
            },
            "proteinC": {
                "uniprot_id": "proteinC",
                "length": 4,
                "shard_file": "shard_0001.safetensors",
                "start_offset": 0,
                "end_offset": 4,
            },
        },
    }
    with open(cache_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f)

    partitions = [
        {"uniprot_id": "proteinA", "partition": "discovery_train", "sequence": "AAA"},
        {"uniprot_id": "proteinB", "partition": "discovery_val", "sequence": "BB"},
        {"uniprot_id": "proteinC", "partition": "discovery_train", "sequence": "CCCC"},
        {"uniprot_id": "proteinD", "partition": "held_out", "sequence": "D"},
    ]
    table = pa.Table.from_pylist(partitions)
    pq.write_table(table, corpus_dir / "corpus.parquet")

    return cache_dir, corpus_dir


def test_load_partition_ids_discovery_train(tmp_path):
    """Verify partition manifest filtering keeps only discovery_train UniProt IDs."""
    _, corpus_dir = _write_fixture(tmp_path)
    ids = load_partition_ids("discovery_train", corpus_dir=corpus_dir)
    assert ids == {"proteinA", "proteinC"}


def test_load_partition_ids_discovery_val(tmp_path):
    """Verify partition manifest filtering keeps only discovery_val UniProt IDs."""
    _, corpus_dir = _write_fixture(tmp_path)
    ids = load_partition_ids("discovery_val", corpus_dir=corpus_dir)
    assert ids == {"proteinB"}


def test_dataset_excludes_discovery_val_and_held_out(tmp_path):
    """Verify a discovery_train dataset streams strictly discovery_train rows, excluding
    discovery_val (proteinB, marker 2.0) entirely despite sharing a shard with discovery_train
    data."""
    cache_dir, corpus_dir = _write_fixture(tmp_path)
    dataset = ActivationPartitionDataset(
        "discovery_train", cache_dir=cache_dir, corpus_dir=corpus_dir, **MIXED, shuffle=False
    )

    assert dataset.total_tokens == 7
    assert set(dataset.shard_files) == {
        "shard_0000.safetensors",
        "shard_0001.safetensors",
    }

    rows = list(dataset)
    assert len(rows) == 7

    markers = sorted(row[0].item() for row in rows)
    assert markers == [1.0, 1.0, 1.0, 3.0, 3.0, 3.0, 3.0]


def test_dataset_discovery_val_partition(tmp_path):
    """Verify a discovery_val dataset streams strictly proteinB's rows."""
    cache_dir, corpus_dir = _write_fixture(tmp_path)
    dataset = ActivationPartitionDataset(
        "discovery_val", cache_dir=cache_dir, corpus_dir=corpus_dir, **MIXED, shuffle=False
    )

    assert dataset.total_tokens == 2
    rows = list(dataset)
    markers = sorted(row[0].item() for row in rows)
    assert markers == [2.0, 2.0]


def test_dataset_shuffle_preserves_multiset(tmp_path):
    """Shuffling must reorder rows without dropping or duplicating any partition row."""
    cache_dir, corpus_dir = _write_fixture(tmp_path)
    dataset = ActivationPartitionDataset(
        "discovery_train",
        cache_dir=cache_dir,
        corpus_dir=corpus_dir, **MIXED,
        shuffle=True,
        shuffle_buffer_size=2,
        seed=42,
    )

    rows = list(dataset)
    assert len(rows) == 7
    markers = sorted(row[0].item() for row in rows)
    assert markers == [1.0, 1.0, 1.0, 3.0, 3.0, 3.0, 3.0]


def test_dataset_epoch_reseeds_shard_order(tmp_path):
    """Verify set_epoch changes the deterministic shard/row shuffle seed between epochs."""
    cache_dir, corpus_dir = _write_fixture(tmp_path)
    dataset = ActivationPartitionDataset(
        "discovery_train",
        cache_dir=cache_dir,
        corpus_dir=corpus_dir, **MIXED,
        shuffle=True,
        shuffle_buffer_size=8,
        seed=0,
    )

    epoch_0 = [row.clone() for row in dataset]
    dataset.set_epoch(1)
    epoch_1 = [row.clone() for row in dataset]

    assert len(epoch_0) == len(epoch_1) == 7
    order_0 = [row[0].item() for row in epoch_0]
    order_1 = [row[0].item() for row in epoch_1]
    assert order_0 != order_1


def test_build_partition_dataloader_batches(tmp_path):
    """Verify the DataLoader convenience builder stacks rows into (batch, hidden_dim) tensors."""
    cache_dir, corpus_dir = _write_fixture(tmp_path)
    dataset, loader = build_partition_dataloader(
        "discovery_train",
        batch_size=4,
        cache_dir=cache_dir,
        corpus_dir=corpus_dir, **MIXED,
        shuffle=False,
    )

    batches = list(loader)
    total_rows = sum(b.shape[0] for b in batches)
    assert total_rows == 7
    assert all(b.shape[1] == HIDDEN_DIM for b in batches)
    assert dataset.total_tokens == 7


def test_batch_mode_yields_full_batches_then_the_remainder_and_keeps_every_row(tmp_path):
    cache_dir, corpus_dir = _write_fixture(tmp_path)
    dataset = ActivationPartitionDataset(
        "discovery_train", cache_dir=cache_dir, corpus_dir=corpus_dir, **MIXED,
        shuffle=True, shuffle_buffer_size=2, seed=1, batch_size=3,
    )

    batches = list(dataset)

    assert [len(b) for b in batches] == [3, 3, 1]
    assert sorted(row[0].item() for b in batches for row in b) == [1.0, 1.0, 1.0, 3.0, 3.0, 3.0, 3.0]


def test_batch_mode_without_shuffle_keeps_stream_order(tmp_path):
    cache_dir, corpus_dir = _write_fixture(tmp_path)
    dataset = ActivationPartitionDataset(
        "discovery_train", cache_dir=cache_dir, corpus_dir=corpus_dir, **MIXED,
        shuffle=False, batch_size=2,
    )

    batches = list(dataset)

    assert [len(b) for b in batches] == [2, 2, 2, 1]
    stream = [row[0].item() for b in batches for row in b]
    assert stream == [1.0, 1.0, 1.0, 3.0, 3.0, 3.0, 3.0]  # protein A's rows, then C's: nothing reordered


def test_batch_mode_mixes_rows_across_proteins_within_a_batch(tmp_path):
    """A buffer holding several proteins must interleave them, or batches would be single-protein runs."""
    cache_dir, corpus_dir = _write_fixture(tmp_path)
    dataset = ActivationPartitionDataset(
        "discovery_train", cache_dir=cache_dir, corpus_dir=corpus_dir, **MIXED,
        shuffle=True, shuffle_buffer_size=7, seed=0, batch_size=7,
    )

    (batch,) = list(dataset)

    assert sorted(batch[:, 0].tolist()) == [1.0, 1.0, 1.0, 3.0, 3.0, 3.0, 3.0]
    assert batch[:, 0].tolist() != [1.0, 1.0, 1.0, 3.0, 3.0, 3.0, 3.0]
    assert batch[:, 0].tolist() != [3.0, 3.0, 3.0, 3.0, 1.0, 1.0, 1.0]


def _stamp_manifest(cache_dir: Path, fingerprint: str | None) -> None:
    manifest_path = cache_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["corpus_fingerprint"] = fingerprint
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


def test_corpus_fingerprint_tracks_discovery_rows_only(tmp_path):
    _, corpus_dir = _write_fixture(tmp_path)
    corpus_path = corpus_dir / "corpus.parquet"
    base = corpus_fingerprint(corpus_path)

    def rewrite(mutate):
        rows = pq.read_table(corpus_path).to_pylist()
        mutate(rows)
        out = tmp_path / "variant.parquet"
        pq.write_table(pa.Table.from_pylist(rows), out)
        return corpus_fingerprint(out)

    # held_out edits, unrelated columns and train<->val moves do not change it...
    assert rewrite(lambda rows: rows[3].update(sequence="DDDD", note="x")) == base
    assert rewrite(lambda rows: rows[0].update(partition="discovery_val")) == base
    # ...a discovery sequence or the discovery set itself does.
    assert rewrite(lambda rows: rows[0].update(sequence="AAT")) != base
    assert rewrite(lambda rows: rows[0].update(partition="held_out")) != base
    assert rewrite(lambda rows: rows[3].update(partition="discovery_train")) != base


def test_dataset_rejects_activations_from_a_different_corpus(tmp_path):
    cache_dir, corpus_dir = _write_fixture(tmp_path)
    _stamp_manifest(cache_dir, "0" * 64)

    with pytest.raises(ValueError, match="different corpus"):
        ActivationPartitionDataset("discovery_train", cache_dir, corpus_dir=corpus_dir, **MIXED)


def test_dataset_accepts_matching_corpus_stamp(tmp_path):
    cache_dir, corpus_dir = _write_fixture(tmp_path)
    _stamp_manifest(cache_dir, corpus_fingerprint(corpus_dir / "corpus.parquet"))

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        dataset = ActivationPartitionDataset(
            "discovery_train", cache_dir, corpus_dir=corpus_dir, **MIXED
        )
    assert dataset.total_tokens == 7


def test_exclusions_drop_only_proteins_flagged_by_the_requested_rules(tmp_path):
    cache_dir, corpus_dir = _write_fixture(tmp_path)
    # proteinA (3 tokens) is on the partner list, proteinC (4 tokens) only near a held-out site,
    # proteinB is a validation protein flagged by both.
    pq.write_table(
        pa.Table.from_pylist(
            [
                {"uniprot_id": "proteinA", "partner_related": True, "site_window": False},
                {"uniprot_id": "proteinB", "partner_related": True, "site_window": True},
                {"uniprot_id": "proteinC", "partner_related": False, "site_window": True},
            ]
        ),
        corpus_dir / "train_exclusions.parquet",
    )

    def tokens(partition: str, *rules: str) -> int:
        dataset = ActivationPartitionDataset(
            partition, cache_dir, corpus_dir=corpus_dir, exclusions=rules, **MIXED
        )
        return dataset.total_tokens

    assert tokens("discovery_train") == 7
    assert tokens("discovery_train", "partner_related") == 4
    assert tokens("discovery_train", "site_window") == 3
    with pytest.raises(ValueError, match="No discovery_train activation entries"):
        tokens("discovery_train", "partner_related", "site_window")
    # the filter is a property of the loader call, so validation stays whole unless asked
    assert tokens("discovery_val") == 2


def test_dataset_warns_on_partial_coverage_of_legacy_manifest(tmp_path):
    cache_dir, corpus_dir = _write_fixture(tmp_path)
    manifest_path = cache_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    del manifest["entries"]["proteinC"]  # discovery_train protein with no activations
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.warns(UserWarning, match=r"1/2 discovery_train.*predates corpus stamping"):
        ActivationPartitionDataset("discovery_train", cache_dir, corpus_dir=corpus_dir, **MIXED)


def test_dataset_refuses_a_partition_covered_below_the_minimum(tmp_path):
    cache_dir, corpus_dir = _write_fixture(tmp_path)
    manifest_path = cache_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    del manifest["entries"]["proteinC"]  # 1 of the 2 discovery_train proteins has no activations
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match=r"1/2 discovery_train.*min_partition_coverage=75%"):
        ActivationPartitionDataset("discovery_train", cache_dir, corpus_dir=corpus_dir, min_coverage=0.75, **MIXED)


def test_partition_root_switches_between_the_per_partition_and_mixed_layouts():
    from pathlib import Path

    from ptm_sae.training.dataset import partition_root

    assert partition_root("cache/a", "act/m/l24", "discovery_val", False) == (Path("cache/a"), "act/m/l24")
    assert partition_root("cache/a", "act/m/l24/", "discovery_val", True) == (
        Path("cache/a/discovery_val"),
        "act/m/l24/discovery_val",
    )
    assert partition_root("cache/a", None, "discovery_train", True) == (Path("cache/a/discovery_train"), "discovery_train")


def test_residue_codes_travel_with_their_rows_through_the_shuffle(tmp_path):
    """With residue_codes the loader yields (activations, codes): proteinA (marker 1.0, "AAA") is code 0 and proteinC
    (marker 3.0, "CCCC") is code 1, however the rows are mixed."""
    cache_dir, corpus_dir = _write_fixture(tmp_path)
    dataset = ActivationPartitionDataset(
        "discovery_train", cache_dir=cache_dir, corpus_dir=corpus_dir, **MIXED, shuffle=True, shuffle_buffer_size=4, batch_size=3, residue_codes=True
    )
    pairs = [(acts, codes) for acts, codes in dataset]
    assert sum(len(codes) for _, codes in pairs) == 7
    for acts, codes in pairs:
        assert acts.shape[1] == HIDDEN_DIM and acts.dtype == torch.float32 and codes.dtype == torch.long
        assert torch.equal(codes, torch.where(acts[:, 0] == 1.0, 0, 1))
    assert sorted(torch.cat([codes for _, codes in pairs]).tolist()) == [0, 0, 0, 1, 1, 1, 1]


def test_letters_outside_the_twenty_amino_acids_share_the_unknown_code(tmp_path):
    cache_dir, corpus_dir = _write_fixture(tmp_path)
    dataset = ActivationPartitionDataset(
        "discovery_val", cache_dir=cache_dir, corpus_dir=corpus_dir, **MIXED, shuffle=False, batch_size=8, residue_codes=True
    )
    ((_, codes),) = list(dataset)
    assert codes.tolist() == [20, 20]  # "BB": B is not one of the 20


def test_residue_codes_need_a_sequence_as_long_as_the_activations(tmp_path):
    cache_dir, corpus_dir = _write_fixture(tmp_path)
    table = pq.read_table(corpus_dir / "corpus.parquet").to_pylist()
    table[0]["sequence"] = "AA"  # proteinA has 3 activation rows
    pq.write_table(pa.Table.from_pylist(table), corpus_dir / "corpus.parquet")
    dataset = ActivationPartitionDataset(
        "discovery_train", cache_dir=cache_dir, corpus_dir=corpus_dir, **MIXED, shuffle=False, batch_size=4, residue_codes=True
    )
    with pytest.raises(ValueError, match="proteinA"):
        list(dataset)


def test_residue_codes_need_batch_mode(tmp_path):
    cache_dir, corpus_dir = _write_fixture(tmp_path)
    with pytest.raises(ValueError, match="batch_size"):
        ActivationPartitionDataset("discovery_train", cache_dir=cache_dir, corpus_dir=corpus_dir, **MIXED, residue_codes=True)
