"""Maintenance of an already-built corpus: `verify_outputs` (publish gates), `resplit` (the joint
three-way partition), `resplit_to_external_holdout` (the same split with another party's held-out
set pinned in place; `--external-split`) and `upload_to_hf`. Runnable as
`python -m ptm_sae.corpus.pipeline [--skip-audit]`, which re-splits the corpus in
`CorpusPaths.processed_dir`.

The build itself (M1 acquisition, M2 clustering, M3 label cascade, the N1 two-way split and the
`--mock` smoke mode) was archived: the code lives on the git branch `archive/corpus-build`
(restore with `git checkout archive/corpus-build -- src/ptm_sae/corpus/`), and the published corpus is
the Hub dataset `mustafa-muhaimin/ptm-sae-corpus`. Emits/consumes, under `CorpusPaths.processed_dir`:
corpus.parquet, labels_stratified.parquet, stratum_counts.json, split_manifest.json,
exclusion_mask.parquet, gold_negatives_nglyco.parquet.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from ptm_sae import runtime
from ptm_sae.corpus import clustering
from ptm_sae.corpus.config import CFG, CorpusPaths
from ptm_sae.data.splitting import (
    PARTITIONS,
    SPLIT_VERSION,
    SplitSettings,
    balance_report,
    build_cluster_features,
    partition_clusters,
)
from ptm_sae.extraction.hub import HfSyncClient

# verify_outputs tolerances. The splitter alone reaches ~0.1% mean / ~1% max, but the homology audit
# merges hundreds of clusters into a few giant indivisible ones, which moves whole large families to
# one side: on the real corpus the share of tokens in clusters >10 proteins ends 59-65% off in val and
# held-out. That drift is a consequence of homology closure, not a split defect, so the cluster-size
# bins (`size_*`) stay in the manifest as reported numbers and the gate covers the other features
# (residue and PTM-type composition: ~2% mean in val, ~0.6% in held-out, max 17%). It only has to catch
# what matters: a regression to the old heuristic (31% mean / 100% max), with the per-type site floors
# and exact token windows enforced separately by the splitter.
MAX_MEAN_DEVIATION = 0.03
MAX_FEATURE_DEVIATION = 0.6
REPORTED_ONLY_FEATURE_PREFIX = "size_"
# Residual cross-boundary homologs tolerated per audited partition. 1% of proteins biases a held-out
# estimate by well under its sampling noise (for 200+ sites, about 7% relative), while the unmerged
# CD-HIT@40% split leaked ~10%. cd-hit-2d is itself a heuristic, so "zero" would be false precision.
MAX_LEAK_FRACTION = 0.01

ARTIFACT_FILENAMES = [
    "corpus.parquet",
    "labels_stratified.parquet",
    "stratum_counts.json",
    "split_manifest.json",
    "exclusion_mask.parquet",
    "gold_negatives_nglyco.parquet",
]


def upload_to_hf(paths: CorpusPaths, repo_id: str, subpath: str) -> None:
    hub = HfSyncClient()
    for filename in ARTIFACT_FILENAMES:
        file_path = paths.processed_dir / filename
        if not file_path.exists():
            print(f"  [HF] {filename}: not produced this run, skipping")
            continue
        result = hub.upload_shard(repo_id, subpath, file_path)
        print(f"  [HF] {filename}: {'uploaded' if result else 'already up to date'}")


def _split_settings(audit: bool = True) -> SplitSettings:
    """CFG.split, with the cd-hit-2d homology audit optionally switched off."""
    return dataclasses.replace(CFG.split, homology_audit=audit and CFG.split.homology_audit)


def _apply_split(
    corpus: pd.DataFrame, sites: pd.DataFrame, settings: SplitSettings
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Assigns the canonical `partition` (discovery_train / discovery_val / held_out) to the
    corpus and its labels via the joint split in `clustering.assign_partitions`. Expects the
    canonical `uniprot_id` schema. Clusters may come back merged by the homology audit."""
    cluster_of, partition_of_cluster, report = clustering.assign_partitions(
        corpus, sites, CFG.stratum_residues, settings, CFG.cdhit_identity
    )
    corpus = corpus.assign(cluster_id=corpus["uniprot_id"].map(cluster_of))
    corpus["partition"] = corpus["cluster_id"].map(partition_of_cluster)
    sites = sites.assign(cluster_id=sites["uniprot_id"].map(cluster_of))
    sites["partition"] = sites["cluster_id"].map(partition_of_cluster)

    assert set(corpus["partition"]) <= set(PARTITIONS), "protein without a partition"
    assert not sites["partition"].isna().any(), "labelled site without a partition"
    assert (corpus.groupby("cluster_id")["partition"].nunique() == 1).all(), (
        "a homology cluster was split across partitions -- leakage bug"
    )
    report["cluster_to_partition"] = {int(c): p for c, p in partition_of_cluster.items()}
    return corpus, sites, report


def _write_split_outputs(
    paths: CorpusPaths, corpus: pd.DataFrame, sites: pd.DataFrame, report: dict
) -> None:
    """Writes corpus.parquet / labels_stratified.parquet and adds the split provenance to
    split_manifest.json, keeping any keys an earlier build wrote there."""
    corpus.to_parquet(paths.corpus_parquet, index=False)
    sites.to_parquet(paths.labels_stratified, index=False)
    manifest = (
        json.loads(paths.split_manifest.read_text())
        if paths.split_manifest.exists()
        else {}
    )
    manifest.update(
        {
            key: report[key]
            for key in ("split_version", "balance", "homology_audit", "cluster_to_partition")
        }
    )
    paths.split_manifest.write_text(json.dumps(manifest, indent=2, default=str))


def verify_outputs(paths: CorpusPaths | None = None) -> list[str]:
    """Checks the finalized corpus against everything a publish must be able to promise and
    returns the problems found (empty = safe to publish): all three partitions present, every
    homology cluster inside one partition, the final homology audit clean, per-feature balance
    within tolerance, and each primary PTM type above the headline bar in discovery."""
    paths = paths or CorpusPaths.from_env()
    problems: list[str] = []
    corpus = pd.read_parquet(paths.corpus_parquet)
    sites = pd.read_parquet(paths.labels_stratified)
    manifest = json.loads(paths.split_manifest.read_text())

    # 1. Structure
    present = set(corpus["partition"].dropna())
    if present != set(PARTITIONS):
        problems.append(f"partitions present {sorted(present)}, expected {list(PARTITIONS)}")
    if corpus["partition"].isna().any():
        problems.append("proteins without a partition")
    if (corpus.groupby("cluster_id")["partition"].nunique() > 1).any():
        problems.append("a homology cluster spans several partitions")
    if sites["partition"].isna().any():
        problems.append("labelled sites without a partition")

    # 2. Homology audit: the last pass must have run, with the residual leak fraction within tolerance
    final_pass = (manifest.get("homology_audit") or [{}])[-1]
    if final_pass.get("skipped"):
        problems.append("homology audit was skipped")
    elif "leaks" in final_pass:
        for name, leaks in final_pass["leaks"].items():
            fraction = leaks / max(final_pass["queries"][name], 1)
            if fraction > MAX_LEAK_FRACTION:
                problems.append(f"{leaks} of {final_pass['queries'][name]} {name} proteins ({fraction:.2%}) still have a homolog across the boundary (tolerance {MAX_LEAK_FRACTION:.1%})")
    elif final_pass.get("cross_partition_pairs", 1) > 0:  # manifests written before per-boundary counts
        problems.append(f"{final_pass.get('cross_partition_pairs')} cross-partition pairs remain after the last audit pass")

    # 3. Balance
    gated = {
        name: feature["relative_deviation"]
        for name, feature in manifest["balance"]["features"].items()
        if not name.startswith(REPORTED_ONLY_FEATURE_PREFIX)
    }
    for part in manifest["balance"]["summary"]:
        deviations = [by_part[part] for by_part in gated.values()]
        stats = {
            "mean_relative_deviation": sum(deviations) / len(deviations),
            "max_relative_deviation": max(deviations),
            "features_over_25pct": sum(d > 0.25 for d in deviations),
        }
        if stats["mean_relative_deviation"] > MAX_MEAN_DEVIATION or stats["max_relative_deviation"] > MAX_FEATURE_DEVIATION:
            problems.append(f"{part} balance off target: {stats}")

    # 4. Headline bar per primary type, in discovery
    in_discovery = sites[sites["partition"] != "held_out"]
    for ptm_type in CFG.primary_types:
        n_sites = int((in_discovery["ptm_type"] == ptm_type).sum())
        if n_sites < CFG.min_sites_headline:
            problems.append(f"{ptm_type}: {n_sites} discovery sites < headline bar {CFG.min_sites_headline}")
    return problems


def resplit(paths: CorpusPaths | None = None, audit: bool = True) -> dict:
    """Re-runs only the final three-way split on an already-built corpus in
    `paths.processed_dir`: no downloads, no CD-HIT clustering, no label cascade -- the clusters
    and labels are already in corpus.parquet / labels_stratified.parquet. `audit=False` skips the
    cd-hit-2d homology audit (recorded in the manifest) for machines without CD-HIT."""
    paths = paths or CorpusPaths.from_env()
    corpus = pd.read_parquet(paths.corpus_parquet)
    sites = pd.read_parquet(paths.labels_stratified)
    corpus, sites, report = _apply_split(
        corpus.drop(columns=["partition"]),
        sites.drop(columns=["partition"]),
        _split_settings(audit=audit),
    )
    _write_split_outputs(paths, corpus, sites, report)

    print(f"Partitions: {corpus['partition'].value_counts().to_dict()}")
    print(f"Balance (mean/max relative deviation): {report['balance']['summary']}")
    print(f"Homology audit: {report['homology_audit']}")
    return report


def resplit_to_external_holdout(
    corpus: pd.DataFrame,
    sites: pd.DataFrame,
    external: pd.DataFrame,
    force_train_groups: tuple[int, ...] = (),
    settings: SplitSettings | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Rebuilds the partitions around a held-out set someone else fixed. `external` has one row per
    protein: uniprot_id, homology_group and side ("discovery" or "holdout"). The held-out side is
    taken as is (`held_out`); discovery is split into train and validation by whole units with the
    same optimiser as `resplit`, the held-out clusters pinned.

    A discovery protein that shares an external homology group or one of our clusters with a held-out
    protein is `excluded` (not in train or validation). The rest is grouped into units, every protein
    linked by one of the two definitions, so neither is split between train and validation.
    Groups in `force_train_groups` go to train only. The cd-hit-2d audit is not run: the units
    already hold both clusterings, and the cross-boundary leak against the held-out set is handled
    by the exclusion filter at training time. Returns (corpus, sites, report); `corpus` gains
    homology_group, unit_id and the new `partition`."""
    settings = settings or CFG.split
    frame = corpus.drop(columns=["partition"]).merge(external, on="uniprot_id", validate="one_to_one")
    assert len(frame) == len(corpus), "protein missing from the external split"

    # 1. Held-out is fixed; discovery proteins sharing a group or a cluster with a held-out protein are set aside
    is_holdout = frame["side"] == "holdout"
    holdout = frame[is_holdout]
    related = frame["homology_group"].isin(holdout["homology_group"]) | frame["cluster_id"].isin(holdout["cluster_id"])
    frame["partition"] = np.where(is_holdout, "held_out", np.where(related, "excluded", "pending"))

    # 2. Units over the rest: connected components over shared external group or shared cluster. Nothing
    #    left links a discovery protein to a held-out one, so no unit mixes the two.
    live = frame[frame["partition"] != "excluded"]
    keys = [live[column].to_numpy() for column in ("homology_group", "cluster_id")]
    edges = []
    for key in keys:
        order = key.argsort(kind="stable")
        same = key[order][1:] == key[order][:-1]
        edges.append(np.column_stack([order[:-1][same], order[1:][same]]))
    edges = np.vstack(edges)
    graph = sp.coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(len(live),) * 2)
    frame["unit_id"] = -1
    frame.loc[live.index, "unit_id"] = connected_components(graph, directed=False)[1]
    live = frame[frame["partition"] != "excluded"]

    # 3. Optimise train/val over the units, held-out units pinned
    unit_sites = sites[sites["uniprot_id"].isin(live["uniprot_id"])].merge(
        live[["uniprot_id", "unit_id"]], on="uniprot_id"
    )
    features = build_cluster_features(
        live.assign(cluster_id=live["unit_id"]),
        unit_sites.assign(cluster_id=unit_sites["unit_id"]),
        CFG.stratum_residues,
        settings,
    )
    unit_ids = pd.Index(features.cluster_ids)
    held_unit = unit_ids.isin(live.loc[live["partition"] == "held_out", "unit_id"])
    forced_unit = unit_ids.isin(live.loc[live["homology_group"].isin(force_train_groups), "unit_id"])
    allowed = np.ones((len(unit_ids), 3), bool)
    allowed[~held_unit, 2] = False
    allowed[held_unit] = [False, False, True]
    allowed[forced_unit & ~held_unit] = [True, False, False]
    held_share = features.tokens[held_unit].sum() / features.tokens.sum()
    settings = dataclasses.replace(
        settings,
        fractions=(1 - settings.fractions[1] - held_share, settings.fractions[1], held_share),
        held_min_sites=0,  # the held-out set is given, not optimised
        homology_audit=False,
    )
    codes = partition_clusters(features, settings, allowed=allowed)
    partition_of_unit = dict(zip(unit_ids, (PARTITIONS[c] for c in codes), strict=True))

    pending = frame["partition"] == "pending"
    frame.loc[pending, "partition"] = frame.loc[pending, "unit_id"].map(partition_of_unit)
    assert (frame["partition"] == "held_out").eq(is_holdout).all(), "held-out set changed"
    assert (frame[frame["partition"] != "excluded"].groupby("unit_id")["partition"].nunique() == 1).all()
    sites = sites.drop(columns=["partition"]).merge(frame[["uniprot_id", "partition"]], on="uniprot_id")

    tokens_by_partition = frame.groupby("partition")["length"].sum()
    report = {
        "split_version": f"pinned-holdout-v1/{SPLIT_VERSION}",
        "balance": balance_report(features, codes, settings),
        "homology_audit": [{"skipped": True, "reason": "units hold both clusterings; cd-hit-2d not run"}],
        "proteins": frame["partition"].value_counts().to_dict(),
        "tokens": {name: int(count) for name, count in tokens_by_partition.items()},
        "excluded_proteins": sorted(frame.loc[frame["partition"] == "excluded", "uniprot_id"]),
        "forced_train_groups": list(force_train_groups),
        "unit_to_partition": {int(unit): name for unit, name in partition_of_unit.items()},
    }
    return frame.drop(columns=["side"]), sites, report


def main() -> None:
    runtime.ensure_utf8_output()
    parser = argparse.ArgumentParser(
        description="Re-run the final train/val/held-out split on the corpus in CorpusPaths.processed_dir "
        "(no downloads, no CD-HIT clustering)."
    )
    parser.add_argument(
        "--skip-audit",
        action="store_true",
        help="Skip the cd-hit-2d homology audit (for machines without CD-HIT).",
    )
    parser.add_argument(
        "--external-split",
        help="Parquet of uniprot_id, homology_group, side (discovery/holdout): rebuild the partitions "
        "around that held-out set instead, writing to --out-dir.",
    )
    parser.add_argument("--out-dir", help="Where --external-split writes the new corpus tables.")
    parser.add_argument(
        "--force-train-group", type=int, action="append", default=[],
        help="External homology group that must land in train (repeatable).",
    )
    args = parser.parse_args()
    if not args.external_split:
        resplit(audit=not args.skip_audit)
        return

    paths = CorpusPaths.from_env()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    external = pd.read_parquet(args.external_split)
    corpus, sites, report = resplit_to_external_holdout(
        pd.read_parquet(paths.corpus_parquet),
        pd.read_parquet(paths.labels_stratified),
        external,
        tuple(args.force_train_group),
    )
    corpus.to_parquet(out / "corpus.parquet", index=False)
    sites.to_parquet(out / "labels_stratified.parquet", index=False)
    external.to_parquet(out / "external_split.parquet", index=False)
    (out / "split_manifest.json").write_text(json.dumps(report, indent=2, default=str))
    print(f"Partitions: {report['proteins']}")
    print(f"Tokens: {report['tokens']}")
    print(f"Balance (mean/max relative deviation): {report['balance']['summary']}")


if __name__ == "__main__":
    main()
