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

The readout ladder (journal O25), written to <out>_ladder.parquet, one row per (stratum, PTM type, features, n):
    features    `raw` (the 1,280 activations), `window`, and for every --sae NAME=DIR the SAE's codes of the same residues
                (`NAME`, and `NAME__random` for an untrained twin with --sae-twins)
    n           0: the probe on every feature (rung 5 for an SAE: does the code keep what the raw probe finds);
                1, 2, 4, ...: a sparse probe on the n features whose standardized mean differs most between positives and
                unlabelled residues in TRAINING (rung 4: how many latents a PTM needs), refit with the same L2 choice
With --mlp, rung 7 is added (`raw_mlp`): a one-hidden-layer network on the same raw activations, to test whether the linear probe is
really the ceiling. Epochs are chosen on the same held-out fifth of training clusters, then it is refit on all training rows.
SAE codes are kept sparse (the k active latents per residue) and scaled by each latent's training standard deviation without
centring, so absent latents stay exactly zero.

Needs the flat activation pool and corpus tables on disk (it is a box job; the pool is 15 GB):

    uv run python scripts/linear_probe.py --cache-dir cache/activations/esm2_650m_l24_pool --corpus-dir data/processed_v2 \
        --out runs/linear_probe/probe.parquet [--sae plain=<run>/latest --sae-twins]
"""

import argparse
import json
from dataclasses import dataclass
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
SPARSE_N = (1, 2, 4, 8, 16, 32, 64)


@dataclass
class TopKCodes:
    """SAE codes kept sparse: the `idx` (n, k) of each row's active latents and their `val` (n, k), out of `width` latents."""

    idx: torch.Tensor
    val: torch.Tensor
    width: int

    def __getitem__(self, rows) -> "TopKCodes":
        return TopKCodes(self.idx[rows], self.val[rows], self.width)

    def __len__(self) -> int:
        return len(self.idx)

    def to(self, device) -> "TopKCodes":
        return TopKCodes(self.idx.to(device), self.val.to(device), self.width)


def matvec(x, weights: torch.Tensor) -> torch.Tensor:
    return (x.val * weights[x.idx]).sum(1) if isinstance(x, TopKCodes) else x @ weights


def column_moments(x, rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(mean, std) of every feature over the `rows` (bool mask) of `x`, dense or sparse (absent latents count as zeros)."""
    if not isinstance(x, TopKCodes):
        return x[rows].mean(0), x[rows].std(0)
    part = x[rows]
    total = torch.zeros(x.width, dtype=torch.float64, device=part.val.device).index_add_(0, part.idx.flatten(), part.val.flatten().double())
    squares = torch.zeros_like(total).index_add_(0, part.idx.flatten(), part.val.flatten().double() ** 2)
    mean = total / len(part)
    return mean.float(), (squares / len(part) - mean**2).clamp_min(0).sqrt().float()


def standardize(x_train, x_val):
    """Dense features: centred and scaled by the training moments. Sparse codes: scaled only, so they stay sparse."""
    mean, std = column_moments(x_train, torch.ones(len(x_train), dtype=torch.bool, device=_device(x_train)))
    std = std.clamp_min(1e-6)
    if isinstance(x_train, TopKCodes):
        return (TopKCodes(x.idx, x.val / std[x.idx], x.width) for x in (x_train, x_val))
    return (x_train - mean) / std, (x_val - mean) / std


def _device(x):
    return x.val.device if isinstance(x, TopKCodes) else x.device


def ranked_features(x_train, y_train: torch.Tensor) -> torch.Tensor:
    """Features ordered by |mean over positives - mean over negatives| / training std (the sparse-probing filter score)."""
    y = y_train.to(_device(x_train))
    mean_pos, _ = column_moments(x_train, y)
    mean_neg, _ = column_moments(x_train, ~y)
    _, std = column_moments(x_train, torch.ones_like(y))
    return ((mean_pos - mean_neg).abs() / std.clamp_min(1e-6)).argsort(descending=True)


def dense_columns(x, columns: torch.Tensor) -> torch.Tensor:
    """The chosen `columns` of `x` as a dense (n, len(columns)) float tensor."""
    if not isinstance(x, TopKCodes):
        return x[:, columns].float()
    slot = torch.full((x.width,), -1, dtype=torch.long, device=x.idx.device)
    slot[columns] = torch.arange(len(columns), device=x.idx.device)
    where = slot[x.idx]
    out = torch.zeros(len(x), len(columns), device=x.val.device)
    keep = where >= 0
    rows = torch.arange(len(x), device=x.idx.device).unsqueeze(1).expand_as(where)
    out.index_put_((rows[keep], where[keep]), x.val[keep].float(), accumulate=True)
    return out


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
    device = _device(x)
    weights = torch.zeros(x.width if isinstance(x, TopKCodes) else x.shape[1], device=device, requires_grad=True)
    bias = torch.zeros(1, device=device, requires_grad=True)
    pos_weight = (len(y) - y.sum()) / y.sum()
    optimizer = torch.optim.LBFGS([weights, bias], lr=1.0, max_iter=iterations, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(matvec(x, weights) + bias, y, pos_weight=pos_weight) + l2 * (weights**2).sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    return weights.detach(), bias.detach()


def score_features(x_train, y_train, held_out, x_val, y_val, device="cpu") -> tuple[float, float, float]:
    """(val AUROC, val AP, chosen L2) of a probe on `x_*` (float32 tensors or TopKCodes): L2 picked by AUROC on the `held_out`
    fifth of the training rows (bool mask, grouped by cluster), then refit on every training row. Fitting runs on `device`."""
    x_train, x_val = (x.to(device) for x in (x_train, x_val))
    x_train, x_val = standardize(x_train, x_val)
    y, held = y_train.float().to(device), held_out.to(device)
    best_l2 = max(L2_GRID, key=lambda l2: auroc(matvec(x_train[held], fit_logistic(x_train[~held], y[~held], l2)[0]).cpu(), y_train[held_out]))
    weights, _ = fit_logistic(x_train, y, best_l2)
    scores = matvec(x_val, weights).cpu()
    return auroc(scores, y_val), average_precision(scores, y_val), best_l2


def sparse_probe(x_train, y_train, held_out, x_val, y_val, ns, device="cpu") -> dict[int, tuple[float, float, float]]:
    """`score_features` on the top n features of `ranked_features`, for every n in `ns` (capped at the feature count)."""
    x_train, x_val = x_train.to(device), x_val.to(device)
    order = ranked_features(x_train, y_train)
    return {n: score_features(dense_columns(x_train, order[:n]), y_train, held_out, dense_columns(x_val, order[:n]), y_val, device) for n in ns if n <= len(order)}


@torch.no_grad()
def encode_sae(model, activations: torch.Tensor, residue_codes: torch.Tensor, device, chunk: int = 8192) -> TopKCodes:
    """The SAE's active latents for every row of `activations` (n, 1280), kept as the k largest per row."""
    from analyze_checkpoints import forward

    idx, val = [], []
    for start in range(0, len(activations), chunk):
        latents = forward(model, activations[start : start + chunk].float().to(device), residue_codes[start : start + chunk].to(device)).latents
        top = latents.topk(model.k, dim=-1)
        idx.append(top.indices.cpu())
        val.append(top.values.cpu())
    return TopKCodes(torch.cat(idx), torch.cat(val), latents.shape[1])


def load_saes(specs: list[str], twins: bool, bias_sample: torch.Tensor, bias_codes: torch.Tensor, device) -> dict:
    """NAME=DIR checkpoints (folders holding config.json and model.safetensors), plus NAME__random untrained twins whose
    b_dec is set from `bias_sample` as training does."""
    from analyze_checkpoints import MODEL_BY_TYPE

    from ptm_sae.models import BlockTopKSAEModel, StratifiedTopKSAEModel

    models = {}
    for spec in specs:
        name, _, folder = spec.partition("=")
        model_class = MODEL_BY_TYPE[json.loads((Path(folder) / "config.json").read_text(encoding="utf-8"))["model_type"]]
        models[name] = model_class.from_pretrained(folder).to(device).eval()
        if not twins:
            continue
        twin = model_class(model_class.config_class.from_pretrained(folder))
        if issubclass(model_class, StratifiedTopKSAEModel | BlockTopKSAEModel):
            twin.initialize_bias_from_data(bias_sample.float(), bias_codes)
        else:
            twin.initialize_bias_from_data(bias_sample.float())
        models[f"{name}__random"] = twin.to(device).eval()
    return models


def fit_mlp(x_train: torch.Tensor, y_train: torch.Tensor, held_out: torch.Tensor, x_val: torch.Tensor, y_val: torch.Tensor, device="cpu", hidden: int = 256, max_epochs: int = 30, batch: int = 4096) -> tuple[float, float, int]:
    """(val AUROC, val AP, chosen epochs) of a one-hidden-layer ReLU network (class-balanced loss, AdamW) on standardized
    features. The number of epochs is the one with the best AUROC on the `held_out` fifth of training rows when trained on the
    rest; the network is then refit on every training row for that many epochs."""
    x_train, x_val = standardize(x_train.to(device), x_val.to(device))
    y, held = y_train.float().to(device), held_out.to(device)
    pos_weight = (len(y) - y.sum()) / y.sum()

    def train(rows: torch.Tensor, epochs: int, watch: torch.Tensor | None = None):
        torch.manual_seed(0)
        net = torch.nn.Sequential(torch.nn.Linear(x_train.shape[1], hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, 1)).to(device)
        optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
        curve = []
        for _ in range(epochs):
            net.train()
            for chunk in rows[torch.randperm(len(rows), device=device)].split(batch):
                optimizer.zero_grad()
                loss = torch.nn.functional.binary_cross_entropy_with_logits(net(x_train[chunk]).squeeze(1), y[chunk], pos_weight=pos_weight)
                loss.backward()
                optimizer.step()
            if watch is not None:
                net.eval()
                with torch.no_grad():
                    curve.append(auroc(net(x_train[watch]).squeeze(1).cpu(), y_train[held_out]))
        return net, curve

    _, curve = train((~held).nonzero().squeeze(1), max_epochs, held.nonzero().squeeze(1))
    epochs = 1 + max(range(len(curve)), key=curve.__getitem__)
    net, _ = train(torch.arange(len(y), device=device), epochs)
    net.eval()
    with torch.no_grad():
        scores = net(x_val).squeeze(1).cpu()
    return auroc(scores, y_val), average_precision(scores, y_val), epochs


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
    parser.add_argument("--sae", action="append", default=[], metavar="NAME=DIR", help="also probe this SAE's codes (repeatable); DIR holds config.json and model.safetensors")
    parser.add_argument("--sae-twins", action="store_true", help="also probe an untrained twin of every --sae (NAME__random)")
    parser.add_argument("--sparse-n", default=",".join(map(str, SPARSE_N)), help="feature counts of the sparse probe (comma-separated; empty: none)")
    parser.add_argument("--mlp", action="store_true", help="also fit the one-hidden-layer network on the raw activations (rung 7)")
    parser.add_argument("--mlp-hidden", type=int, default=256)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    sparse_n = [int(n) for n in args.sparse_n.split(",") if n]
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

    from ptm_sae.training.residue_dominance import _AA_TO_INDEX, _UNKNOWN_INDEX

    def residue_codes(proteins: pd.Series, positions: pd.Series) -> torch.Tensor:
        return torch.tensor([_AA_TO_INDEX.get(sequences[p][q - 1], _UNKNOWN_INDEX) for p, q in zip(proteins, positions, strict=True)])

    models = {}
    if args.sae:
        # Untrained twins take b_dec from residues of every kind, like training's data sample (the stratum rows alone would bias it).
        train_ids = sorted(p for p in sequences if partition_of[p] == "discovery_train")
        picks = [(p, int(q)) for p in rng.choice(train_ids, min(2000, len(train_ids)), replace=False) for q in rng.integers(1, len(sequences[p]) + 1, 10)]
        sample = pd.DataFrame(picks, columns=["uniprot_id", "position"])
        requests = {p: np.stack([group.index.to_numpy(), group.position.to_numpy()], axis=1) for p, group in sample.groupby("uniprot_id")}
        models = load_saes(args.sae, args.sae_twins, gather_activations(args.cache_dir, requests, len(sample)), residue_codes(sample.uniprot_id, sample.position), args.device)
        print(f"SAEs: {', '.join(f'{n} (width {m.W_dec.shape[0]}, k {m.k})' for n, m in models.items())}", flush=True)

    results, ladder = [], []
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
        codes_by_sae = {name: encode_sae(model, activations, residue_codes(rows.uniprot_id, rows.position), args.device) for name, model in models.items()}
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

            probe_auroc, probe_ap, probe_l2 = score_features(x_train, y_train, held_out, x_val, y_val, args.device)
            window_auroc, window_ap, window_l2 = score_features(windows[torch.from_numpy(train)], y_train, held_out, windows[torch.from_numpy(val)], y_val, args.device)
            rung = {"stratum": stratum, "ptm_type": ptm_type, "prevalence": n_val_positive / len(y_val)}
            ladder += [{**rung, "features": "raw", "n": 0, "auroc": probe_auroc, "ap": probe_ap, "l2": probe_l2},
                       {**rung, "features": "window", "n": 0, "auroc": window_auroc, "ap": window_ap, "l2": window_l2}]  # fmt: skip
            if args.mlp:
                mlp_auroc, mlp_ap, mlp_epochs = fit_mlp(x_train, y_train, held_out, x_val, y_val, args.device, args.mlp_hidden)
                ladder.append({**rung, "features": "raw_mlp", "n": 0, "auroc": mlp_auroc, "ap": mlp_ap, "l2": float("nan")})
                print(f"    {'raw_mlp':>24s}  n=all {mlp_auroc:.3f}/{mlp_ap:.3f} ({mlp_epochs} epochs)", flush=True)
            feature_sets = {"raw": (x_train, x_val)} | {name: (c[torch.from_numpy(train)], c[torch.from_numpy(val)]) for name, c in codes_by_sae.items()}
            for features, (f_train, f_val) in feature_sets.items():
                scored = {} if features == "raw" else {0: score_features(f_train, y_train, held_out, f_val, y_val, args.device)}
                scored |= sparse_probe(f_train, y_train, held_out, f_val, y_val, sparse_n, args.device)
                ladder += [{**rung, "features": features, "n": n, "auroc": a, "ap": p, "l2": l2} for n, (a, p, l2) in scored.items()]
                print(f"    {features:>24s}  " + "  ".join(f"n={n or 'all'} {a:.3f}/{p:.3f}" for n, (a, p, _) in sorted(scored.items())), flush=True)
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
        del activations, windows, codes_by_sae

    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_parquet(args.out, index=False)
    ladder_out = args.out.with_name(f"{args.out.stem}_ladder.parquet")
    pd.DataFrame(ladder).to_parquet(ladder_out, index=False)
    print(f"wrote {args.out} and {ladder_out} (AUROC/AP per rung)")


if __name__ == "__main__":
    main()
