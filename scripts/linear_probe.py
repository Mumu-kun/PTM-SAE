"""Linear-probe ceiling and sequence-window baseline (goal S2): how well can a PTM site be told apart from an
unlabelled residue of the same kind, from ESM-2 layer-24 activations versus from the local amino-acid sequence alone?

For every (stratum, pooled PTM type) with enough validation positives:
    positives   residues carrying that PTM
    negatives   residues of the same stratum (K, ST, N, Y, R) with no label of ANY PTM type; residues carrying only
                other types are left out, so the task is "this PTM against an unlabelled residue of the same amino acids"
                and residue identity cannot help. Labels are incomplete, so "unlabelled" is not "unmodified": the scores
                are lower bounds on what a perfect labelling would give
    probe       logistic regression (class-balanced, L2) on the 1,280 activations at the residue; L2 chosen on a held-out
                fifth of the training clusters, refit on all of discovery_train, scored on discovery_val
    window      the same regression on a one-hot of the +-W amino acids around the residue (no ESM-2)
    best dim    the single raw activation dimension with the best training AUROC, scored on discovery_val
Scores are AUROC and average precision (AP) on ALL validation negatives (natural prevalence), so AP is read against the
`prevalence` column. Training negatives are capped per stratum. The probe sees every training protein (no exclusion filter).

Needs the flat activation pool and corpus tables on disk (it is a box job; the pool is 15 GB):

    uv run python scripts/linear_probe.py --cache-dir cache/activations/esm2_650m_l24_pool --corpus-dir data/processed_v2 \
        --out runs/linear_probe/probe.parquet
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from safetensors import safe_open

from ptm_sae.corpus.config import CFG

STRATA = ("K", "ST", "N", "Y", "R")
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
PAD = len(AMINO_ACIDS)  # symbol for positions beyond either end of the sequence and for non-standard residues
SYMBOL = {a: i for i, a in enumerate(AMINO_ACIDS)}
L2_GRID = (1e-4, 1e-3, 1e-2, 1e-1)


def auroc(scores: torch.Tensor, positive: torch.Tensor) -> float:
    """Area under the ROC curve of `scores` (n,) as a ranking of the `positive` rows, by the rank-sum formula. Tied scores
    share their average rank (a tie counts one half), which matters for sparse features: most residues score exactly the same."""
    n_positive = int(positive.sum())
    n_negative = len(positive) - n_positive
    if n_positive == 0 or n_negative == 0:
        return float("nan")
    ordered, order = scores.double().sort()
    _, group, counts = ordered.unique_consecutive(return_inverse=True, return_counts=True)
    first = counts.cumsum(0) - counts  # 0-based position of each run of equal scores
    ranks = torch.empty(len(scores), dtype=torch.float64)
    ranks[order] = (first + (counts + 1) / 2).double()[group]
    return float((ranks[positive].sum() - n_positive * (n_positive + 1) / 2) / (n_positive * n_negative))


def auroc_columns(x: torch.Tensor, positive: torch.Tensor, chunk: int = 128) -> torch.Tensor:
    """`auroc` of every column of `x` (n, d), ranked in column chunks to bound memory."""
    n_positive = int(positive.sum())
    n_negative = len(positive) - n_positive
    ranks_sum = [
        (x[:, start : start + chunk].argsort(0).argsort(0).double() + 1)[positive].sum(0) for start in range(0, x.shape[1], chunk)
    ]
    return (torch.cat(ranks_sum) - n_positive * (n_positive + 1) / 2) / (n_positive * n_negative)


def average_precision(scores: torch.Tensor, positive: torch.Tensor) -> float:
    """Average precision: the mean, over the positives, of the precision at their rank when sorted by decreasing score. Ties
    are broken in a fixed random order, not by row order (the rows list positives first)."""
    n_positive = int(positive.sum())
    if n_positive == 0:
        return float("nan")
    shuffle = torch.randperm(len(scores), generator=torch.Generator().manual_seed(0))
    hits = positive[shuffle][scores[shuffle].argsort(descending=True, stable=True)].double()
    return float(((hits.cumsum(0) / torch.arange(1, len(hits) + 1, dtype=torch.float64)) * hits).sum() / n_positive)


def fit_logistic(x: torch.Tensor, y: torch.Tensor, l2: float, iterations: int = 100) -> tuple[torch.Tensor, torch.Tensor]:
    """Class-balanced L2 logistic regression by L-BFGS on standardized features; returns (weights, bias)."""
    weights = torch.zeros(x.shape[1], requires_grad=True)
    bias = torch.zeros(1, requires_grad=True)
    pos_weight = (len(y) - y.sum()) / y.sum()
    optimizer = torch.optim.LBFGS([weights, bias], lr=1.0, max_iter=iterations, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(x @ weights + bias, y, pos_weight=pos_weight) + l2 * (weights**2).sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    return weights.detach(), bias.detach()


def score_features(x_train, y_train, held_out, x_val, y_val) -> tuple[float, float, float]:
    """(val AUROC, val AP, chosen L2) of a probe on `x_*` (float32): L2 picked by AUROC on the `held_out` fifth of the
    training rows (bool mask, grouped by cluster), then refit on every training row."""
    mean, std = x_train.mean(0), x_train.std(0).clamp_min(1e-6)
    x_train, x_val = (x_train - mean) / std, (x_val - mean) / std
    y = y_train.float()
    best_l2 = max(L2_GRID, key=lambda l2: auroc(x_train[held_out] @ fit_logistic(x_train[~held_out], y[~held_out], l2)[0], y_train[held_out]))
    weights, _ = fit_logistic(x_train, y, best_l2)
    scores = x_val @ weights
    return auroc(scores, y_val), average_precision(scores, y_val), best_l2


def window_features(sequences: dict[str, str], proteins: pd.Series, positions: pd.Series, half_window: int) -> torch.Tensor:
    """One-hot (n, (2W+1) * 21) of the amino acids at positions - W .. + W (1-based positions)."""
    symbols = np.full((len(proteins), 2 * half_window + 1), PAD, dtype=np.int64)
    for row, (protein, position) in enumerate(zip(proteins, positions, strict=True)):
        sequence = sequences[protein]
        for offset in range(-half_window, half_window + 1):
            index = position - 1 + offset
            if 0 <= index < len(sequence):
                symbols[row, offset + half_window] = SYMBOL.get(sequence[index], PAD)
    return torch.nn.functional.one_hot(torch.from_numpy(symbols), PAD + 1).flatten(1).float()


def gather_activations(cache_dir: Path, requests: dict[str, np.ndarray], n_rows: int) -> torch.Tensor:
    """Activation rows (n_rows, 1280, fp16) for `requests` = protein -> int array of (row index, 1-based position) pairs,
    reading each shard of the pool once."""
    manifest = json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8"))
    out = torch.zeros(n_rows, 1280, dtype=torch.float16)
    by_shard: dict[str, list[tuple[str, int]]] = {}
    for protein in requests:
        entry = manifest["entries"][protein]
        by_shard.setdefault(entry["shard_file"], []).append((protein, entry["start_offset"]))
    for shard_file, proteins in sorted(by_shard.items()):
        with safe_open(str(cache_dir / shard_file), "pt") as shard:
            tensor = shard.get_tensor("activations")
        for protein, start in proteins:
            pairs = requests[protein]
            out[torch.from_numpy(pairs[:, 0])] = tensor[start + torch.from_numpy(pairs[:, 1]) - 1]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--corpus-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--half-window", type=int, default=10)
    parser.add_argument("--min-positives", type=int, default=100, help="types with fewer validation positives in a stratum are skipped")
    parser.add_argument("--max-train-negatives", type=int, default=250_000, help="unlabelled training residues kept per stratum")
    parser.add_argument("--strata", default=",".join(STRATA), help="comma-separated subset of K,ST,N,Y,R")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    corpus = pd.read_parquet(args.corpus_dir / "corpus.parquet", columns=["uniprot_id", "sequence", "partition", "cluster_id"])
    corpus = corpus[corpus.partition.isin(["discovery_train", "discovery_val"])]
    sequences = dict(zip(corpus.uniprot_id, corpus.sequence, strict=True))
    cluster_of = dict(zip(corpus.uniprot_id, corpus.cluster_id, strict=True))
    partition_of = dict(zip(corpus.uniprot_id, corpus.partition, strict=True))
    labels = pd.read_parquet(args.corpus_dir / "labels_stratified.parquet", columns=["uniprot_id", "position", "type_pooled", "stratum"])
    labels = labels[labels.uniprot_id.isin(sequences)]
    labels = labels[(labels.position >= 1) & (labels.position <= labels.uniprot_id.map(lambda p: len(sequences[p])))]
    labelled = set(zip(labels.uniprot_id, labels.position, strict=True))

    results = []
    for stratum in args.strata.split(","):
        residues = CFG.stratum_residues[stratum]
        sites = labels[labels.stratum == stratum]
        types = pd.crosstab([sites.uniprot_id, sites.position], sites.type_pooled).astype(bool)
        positive_rows = types.reset_index()

        # Unlabelled residues of the stratum: every one in validation, a capped random draw in training.
        unlabelled = []
        for protein, sequence in sequences.items():
            unlabelled += [(protein, i + 1) for i, aa in enumerate(sequence) if aa in residues and (protein, i + 1) not in labelled]
        negative_rows = pd.DataFrame(unlabelled, columns=["uniprot_id", "position"])
        negative_rows["partition"] = negative_rows.uniprot_id.map(partition_of)
        train_negatives = negative_rows[negative_rows.partition == "discovery_train"]
        if len(train_negatives) > args.max_train_negatives:
            train_negatives = train_negatives.iloc[rng.choice(len(train_negatives), args.max_train_negatives, replace=False)]
        negative_rows = pd.concat([train_negatives, negative_rows[negative_rows.partition == "discovery_val"]], ignore_index=True)

        rows = pd.concat([positive_rows, negative_rows[["uniprot_id", "position"]]], ignore_index=True)
        rows[types.columns] = rows[types.columns].fillna(False).astype(bool)
        rows["partition"] = rows.uniprot_id.map(partition_of)
        rows["is_negative"] = ~rows[types.columns].any(axis=1)
        print(f"[{stratum}] {len(rows):,} rows ({int(rows.is_negative.sum()):,} unlabelled), {len(types.columns)} PTM types", flush=True)

        requests = {p: np.stack([group.index.to_numpy(), group.position.to_numpy()], axis=1) for p, group in rows.groupby("uniprot_id")}
        activations = gather_activations(args.cache_dir, requests, len(rows))
        windows = window_features(sequences, rows.uniprot_id, rows.position, args.half_window)
        is_train = (rows.partition == "discovery_train").to_numpy()
        held_out_cluster = (rows.uniprot_id.map(cluster_of).to_numpy() % 5) == 0

        for ptm_type in types.columns:
            positive = rows[ptm_type].to_numpy()
            used = positive | rows.is_negative.to_numpy()
            train, val = used & is_train, used & ~is_train
            n_val_positive = int((positive & ~is_train).sum())
            if n_val_positive < args.min_positives:
                continue
            y_train, y_val = torch.from_numpy(positive[train]), torch.from_numpy(positive[val])
            held_out = torch.from_numpy(held_out_cluster[train])
            x_train, x_val = activations[torch.from_numpy(train)].float(), activations[torch.from_numpy(val)].float()

            probe_auroc, probe_ap, probe_l2 = score_features(x_train, y_train, held_out, x_val, y_val)
            window_auroc, window_ap, window_l2 = score_features(windows[torch.from_numpy(train)], y_train, held_out, windows[torch.from_numpy(val)], y_val)
            column_auroc = auroc_columns(x_train, y_train)
            best_dim = int((column_auroc - 0.5).abs().argmax())
            sign = 1.0 if column_auroc[best_dim] >= 0.5 else -1.0
            record = {
                "stratum": stratum,
                "ptm_type": ptm_type,
                "n_pos_train": int(y_train.sum()),
                "n_pos_val": n_val_positive,
                "n_neg_val": int((~y_val).sum()),
                "prevalence": n_val_positive / len(y_val),
                "auroc_probe": probe_auroc,
                "ap_probe": probe_ap,
                "auroc_window": window_auroc,
                "ap_window": window_ap,
                "auroc_best_dim": auroc(sign * x_val[:, best_dim], y_val),
                "ap_best_dim": average_precision(sign * x_val[:, best_dim], y_val),
                "best_dim": best_dim,
                "l2_probe": probe_l2,
                "l2_window": window_l2,
            }
            results.append(record)
            print(
                f"  {stratum}/{ptm_type}: pos {record['n_pos_train']:,}/{n_val_positive:,}  AUROC probe {probe_auroc:.3f} window {window_auroc:.3f} "
                f"best-dim {record['auroc_best_dim']:.3f}  AP probe {probe_ap:.3f} window {window_ap:.3f} (prevalence {record['prevalence']:.3f})",
                flush=True,
            )
        del activations, windows

    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_parquet(args.out, index=False)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
