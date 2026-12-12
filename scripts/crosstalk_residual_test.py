"""Go/no-go for PolySAE: is there non-additive structure left in a trained SAE's reconstruction residual?

PolySAE adds low-rank pairwise terms sum_ij T_ij h_i h_j to the decoder. Before building one, this fits that term on the residual of a
frozen, trained SAE and asks whether it explains more of the residual than an equally large purely linear map of the same latent code, and
whether the gain is concentrated on the tokens PolySAE is meant for: lysines carrying more than one PTM type (same-residue crosstalk).

    tokens     lysine residues of proteins that carry at least one labelled lysine PTM, in three groups: `multi` (two or more PTM types on
               the residue), `single` (one type), `none` (no label; they may still be modified, unannotated). The controls come from the
               same proteins, so heavily studied proteins do not separate the groups.
    models     quad:   residual ~ U1 (C h) + U2 ((A h) * (B h)) + b   a rank-R linear part plus the PolySAE pairwise term (rank R),
                       as PolySAE keeps its linear decoder and adds the interaction
               linear: residual ~ U (C h) + b                        a linear map of the rank that gives the same number of
                       parameters, so any gain is the interaction, not capacity
    folds      homology clusters are split across folds (cross-validation by cluster), so held-out proteins are never homologs of the
               training ones; every number below is held out.
    decision   fixed in advance. GO (worth building a PolySAE) only if, at every checkpoint given, (a) the bootstrap 95% interval over
               clusters of (quad - linear) held-out residual R^2 on all tokens is above zero, and (b) the same interval for the
               difference in that gain between `multi` and `single` tokens is above zero. Otherwise NO-GO. A GO says the structure is
               there, not that PolySAE will improve PTM selectivity.

Uses only locally cached activation shards (discovery_val plus whichever discovery_train shards are on disk), so it runs offline:

    uv run python scripts/crosstalk_residual_test.py --checkpoint k64=runs/kaggle_canary/sweeps/topk_canary_read/w4096_k64/latest \
        --checkpoint k256=runs/kaggle_canary/sweeps/topk_canary_read/w4096_k256/latest
"""

import argparse
import json
import random
from pathlib import Path

import pyarrow.parquet as pq
import torch
from analyze_checkpoints import CHUNK, MODEL_BY_TYPE
from diagnose_activations import ACTIVATIONS_SUBPATH, CORPUS_REPO

from ptm_sae.extraction.reader import SafeTensorsReader
from ptm_sae.runtime import resolve_data_root
from ptm_sae.training.dataset import hydrate_corpus_file, partition_root

GROUPS = ("multi", "single", "none")


def load_tokens(cache_dir: Path, corpus_dir: Path):
    """Lysine tokens of labelled-lysine proteins from the locally cached shards: activations (N, d) float16, group per token (0 multi,
    1 single, 2 none), homology cluster per token."""
    corpus = hydrate_corpus_file("corpus.parquet", corpus_dir, CORPUS_REPO, "corpus")
    proteins = {r["uniprot_id"]: r for r in pq.read_table(corpus, columns=["uniprot_id", "sequence", "cluster_id", "partition"]).to_pylist()}
    labels = pq.read_table(hydrate_corpus_file("labels_stratified.parquet", corpus_dir, CORPUS_REPO, "corpus"), columns=["uniprot_id", "position", "type_pooled", "stratum"]).to_pandas()
    types_at = labels[labels.stratum == "K"].groupby(["uniprot_id", "position"]).type_pooled.nunique()
    labelled = {u for u, _ in types_at.index}

    activations, groups, clusters = [], [], []
    for partition in ("discovery_val", "discovery_train"):
        root, _ = partition_root(cache_dir, ACTIVATIONS_SUBPATH, partition, True)
        if not (root / "manifest.json").is_file():
            continue
        reader = SafeTensorsReader(cache_dir=root, remote_repo_id=None)
        for uniprot_id, entry in reader.entries.items():
            row = proteins.get(uniprot_id)
            if row is None or row["partition"] != partition or uniprot_id not in labelled or not (root / entry["shard_file"]).is_file():
                continue
            x = reader.get_protein_activations(uniprot_id)
            lysines = [i for i, aa in enumerate(row["sequence"][: len(x)]) if aa == "K"]
            activations.append(x[lysines].half())
            n_types = [types_at.get((uniprot_id, i + 1), 0) for i in lysines]
            groups += [0 if n >= 2 else 1 if n == 1 else 2 for n in n_types]
            clusters += [row["cluster_id"]] * len(lysines)
        reader.close()
    return torch.cat(activations), torch.tensor(groups), torch.tensor(clusters)


class ResidualModel(torch.nn.Module):
    def __init__(self, d_hidden: int, d_out: int, rank: int, quadratic: bool):
        super().__init__()
        self.quadratic = quadratic
        # The full model has 3R input maps (C, A, B) and 2R output columns; the linear control gets the rank that equalises the
        # parameter counts: R * (3 * d_hidden + 2 * d_out) = r * (d_hidden + d_out).
        width = rank if quadratic else round(rank * (3 * d_hidden + 2 * d_out) / (d_hidden + d_out))
        self.first = torch.nn.Linear(d_hidden, width, bias=False)  # C
        self.out = torch.nn.Linear(2 * width if quadratic else width, d_out)
        self.pair_a = torch.nn.Linear(d_hidden, rank, bias=False) if quadratic else None
        self.pair_b = torch.nn.Linear(d_hidden, rank, bias=False) if quadratic else None
        for layer in (self.first, self.pair_a, self.pair_b):
            if layer is not None:
                torch.nn.init.normal_(layer.weight, std=1 / d_hidden**0.5)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        features = self.first(h)
        if self.quadratic:
            features = torch.cat([features, self.pair_a(h) * self.pair_b(h)], dim=1)
        return self.out(features)


def fit(h, r, train, quadratic: bool, rank: int, epochs: int, lr: float, weight_decay: float) -> ResidualModel:
    torch.manual_seed(0)
    model = ResidualModel(h.shape[1], r.shape[1], rank, quadratic)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    rows = train.nonzero().squeeze(1)
    for _ in range(epochs):
        for batch in rows[torch.randperm(len(rows))].split(1024):
            loss = (model(h[batch].float()) - r[batch].float()).pow(2).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model


def bootstrap_interval(values_by_cluster: dict[int, torch.Tensor], statistic, draws: int = 1000) -> list[float]:
    """95% interval of `statistic(sums)` over resamples of homology clusters; `values_by_cluster[c]` holds that cluster's summed
    quantities."""
    keys = list(values_by_cluster)
    stacked = torch.stack([values_by_cluster[k] for k in keys])
    generator = torch.Generator().manual_seed(0)
    results = [statistic(stacked[torch.randint(len(keys), (len(keys),), generator=generator)].sum(0)) for _ in range(draws)]
    return torch.quantile(torch.tensor(results), torch.tensor([0.025, 0.975])).tolist()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", action="append", required=True, metavar="NAME=DIR", help="a save_pretrained checkpoint (repeatable)")
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--corpus-dir", type=Path, default=None)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--out", type=Path, default=Path("runs/diagnosis/crosstalk_residual_test.json"))
    args = parser.parse_args()

    root = resolve_data_root()
    cache_dir = args.cache_dir or root / "cache" / "activations" / "esm2_650m_l24"
    corpus_dir = args.corpus_dir or root / "data" / "processed"

    x, group, cluster = load_tokens(cache_dir, corpus_dir)
    unique_clusters = cluster.unique().tolist()
    random.Random(0).shuffle(unique_clusters)
    fold_of = {c: i % args.folds for i, c in enumerate(unique_clusters)}
    fold = torch.tensor([fold_of[int(c)] for c in cluster])
    counts = {name: int((group == i).sum()) for i, name in enumerate(GROUPS)}
    print(f"{len(x):,} lysine tokens in {len(unique_clusters):,} clusters: {counts}", flush=True)
    report: dict = {"tokens": counts, "clusters": len(unique_clusters), "rank": args.rank, "checkpoints": {}}

    for spec in args.checkpoint:
        name, path = spec.split("=", 1)
        config = json.loads((Path(path) / "config.json").read_text(encoding="utf-8"))
        sae = MODEL_BY_TYPE[config["model_type"]].from_pretrained(path).eval()
        hidden, residual = [], []
        with torch.no_grad():
            for start in range(0, len(x), CHUNK):
                batch = x[start : start + CHUNK].float()
                out = sae(batch)
                hidden.append(out.latents.half())
                residual.append((batch - out.reconstruction).half())
        h, r = torch.cat(hidden), torch.cat(residual)
        scale = r.float().pow(2).mean().sqrt()
        r = (r.float() / scale).half()
        mean_x = x.mean(0, dtype=torch.float32)
        total_energy = sum(((x[s : s + CHUNK].float() - mean_x) / scale).pow(2).sum().item() for s in range(0, len(x), CHUNK))  # the activations' variance, same units

        # held-out squared errors per token: the baseline (the training mean residual), the linear control and the quadratic term
        errors = torch.zeros(len(x), 3, dtype=torch.float64)
        for f in range(args.folds):
            train, test = fold != f, fold == f
            baseline = r[train].float().mean(0)
            models = {q: fit(h, r, train, q, args.rank, args.epochs, args.lr, args.weight_decay) for q in (False, True)}
            with torch.no_grad():
                truth = r[test].float()
                errors[test, 0] = (truth - baseline).pow(2).sum(1).double()
                for column, q in ((1, False), (2, True)):
                    errors[test, column] = (truth - models[q](h[test].float())).pow(2).sum(1).double()
            print(f"  {name} fold {f + 1}/{args.folds} done", flush=True)

        def r_squared(sums: torch.Tensor, column: int) -> float:
            return 1 - sums[column].item() / sums[0].item()

        # per cluster, the summed (baseline, linear, quad) errors over [0:3] all tokens, [3:6] multi, [6:9] single, [9:12] none
        features = torch.cat([errors] + [errors * (group == i).double()[:, None] for i in range(3)], dim=1).float()
        index_of = {c: i for i, c in enumerate(unique_clusters)}
        rows_of_cluster = torch.tensor([index_of[int(c)] for c in cluster])
        per_cluster = torch.zeros(len(unique_clusters), 12).index_add_(0, rows_of_cluster, features)
        by_cluster = {c: per_cluster[i] for c, i in index_of.items()}
        def gain(sums: torch.Tensor, offset: int) -> float:
            return (1 - sums[offset + 2] / sums[offset]).item() - (1 - sums[offset + 1] / sums[offset]).item()

        pooled = torch.stack(list(by_cluster.values())).sum(0)
        result = {
            "residual_r2_held_out": {g: {"linear": 1 - (pooled[3 + 3 * i + 1] / pooled[3 + 3 * i]).item(), "quad": 1 - (pooled[3 + 3 * i + 2] / pooled[3 + 3 * i]).item()} for i, g in enumerate(GROUPS)},
            "residual_r2_held_out_all": {"linear": r_squared(pooled[:3], 1), "quad": r_squared(pooled[:3], 2)},
            "gain_quad_minus_linear": {"all": gain(pooled, 0), **{g: gain(pooled, 3 + 3 * i) for i, g in enumerate(GROUPS)}},
            "gain_95ci": {"all": bootstrap_interval(by_cluster, lambda s: gain(s, 0)), **{g: bootstrap_interval(by_cluster, lambda s, o=3 + 3 * i: gain(s, o)) for i, g in enumerate(GROUPS)}},
            "gain_multi_minus_single": gain(pooled, 3) - gain(pooled, 6),
            "gain_multi_minus_single_95ci": bootstrap_interval(by_cluster, lambda s: gain(s, 3) - gain(s, 6)),
            "sae_ev_on_these_tokens": 1 - pooled[0].item() / total_energy,
            "ev_if_quad_term_added": 1 - pooled[2].item() / total_energy,
        }
        result["go"] = result["gain_95ci"]["all"][0] > 0 and result["gain_multi_minus_single_95ci"][0] > 0
        report["checkpoints"][name] = result
        print(json.dumps(result, indent=1), flush=True)

    report["go"] = all(c["go"] for c in report["checkpoints"].values())
    print("\nDECISION:", "GO" if report["go"] else "NO-GO")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
