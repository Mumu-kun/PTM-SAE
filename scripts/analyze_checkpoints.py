"""Post-hoc analysis of trained SAE checkpoints on discovery_val: the first draft of the scorecard.

For every run folder under --runs-dir that holds `latest/` (a `save_pretrained` checkpoint), it reports:

    firing collapse     per latent, which amino acids it fires on: how many latents put at least 50/70/90% of their firing on
                        one amino acid, against what independent draws from the background frequencies would give, plus the
                        normalized entropy and KL divergence from the background (continuous, no top-10 cutoff)
    without the giant   explained variance and firing collapse again with the largest homology cluster of discovery_val left
    cluster             out (431 proteins, 18% of its tokens): a family of near-identical sequences gives its conserved
                        residues the same amino acid at the top of a family-specific latent, which a collapse score reads as
                        residue-identity collapse
    decoder alignment   per latent, the largest cosine between its decoder direction and an amino-acid mean direction,
                        against random directions
    PTM selectivity     per (stratum, PTM type): the best single latent's average precision (AP) and best F1 over residues of
                        that stratum, against the positive rate and against the best single raw activation dimension.
                        EXPLORATORY: no permutation null, no ambiguity masks, every unlabelled residue of the stratum is a
                        negative; the permutation-null pipeline of Member 2 is the real test
    seed stability      with --seed-group a,b,c: how many latents of one run have a decoder direction matched (cosine >= 0.7 /
                        0.9) in another run that differs only by seed, against two random dictionaries

With --random-baseline every run is also scored as an untrained model of the same architecture (`<run>__random`), through the
identical pipeline: the difference between a run and its untrained twin is what training added. With --flat-pool the data comes
from the rebuilt layout (flat activation pool, corpus_v2).

Needs the activation shards and corpus tables of the public Hub datasets (no token). Runs on CPU or GPU:

    uv run python scripts/analyze_checkpoints.py --runs-dir runs/kaggle_canary/sweeps/topk_canary_read \
        --seed-group w4096_k128,w4096_k128_s1,w4096_k128_s2
"""

import argparse
import gc
import itertools
import json
import random
from pathlib import Path

import pyarrow.parquet as pq
import torch
from diagnose_activations import (
    ACTIVATIONS_REPO,
    ACTIVATIONS_SUBPATH,
    CORPUS_REPO,
)

from ptm_sae.corpus.config import CFG
from ptm_sae.extraction.reader import SafeTensorsReader
from ptm_sae.models import StratifiedTopKSAEModel
from ptm_sae.runtime import resolve_data_root
from ptm_sae.training.dataset import hydrate_corpus_file, partition_root
from ptm_sae.training.residue_dominance import (
    _AA_TO_INDEX,
    _UNKNOWN_INDEX,
    NUM_RESIDUE_CLASSES,
)
from ptm_sae.training.train import MODEL_CLASS_BY_TYPE

FLAT_POOL_SUBPATH = "activations/esm2_t33_650M_UR50D/layer_24_flat_v2"
STRATA = ("K", "ST", "N", "Y", "R")
SHARE_THRESHOLDS = (0.5, 0.7, 0.9)
CHUNK = 8192
CHANCE_DRAWS = 20_000
MODEL_BY_TYPE = {cls.config_class.model_type: cls for cls in MODEL_CLASS_BY_TYPE.values()}


def forward(model, batch: torch.Tensor, residue_codes: torch.Tensor):
    """The model's output on `batch`: a stratified SAE routes each token to its head by residue code, the others ignore it."""
    return model(batch, residue_codes) if isinstance(model, StratifiedTopKSAEModel) else model(batch)


def ap_and_best_f1(scores: torch.Tensor, positive: torch.Tensor, chunk: int = 256) -> tuple[torch.Tensor, torch.Tensor]:
    """Average precision and best F1 of each column of `scores` (n, L) as a ranking of the `positive` rows (n,).
    Ties are broken at random, so a mostly-zero latent is not rewarded for the order its zeros happen to be in."""
    positive = positive.to(scores.device)
    n_positive = positive.sum().item()
    ranks = torch.arange(1, len(scores) + 1, dtype=torch.float32, device=scores.device)[:, None]
    averages, f1s = [], []
    for start in range(0, scores.shape[1], chunk):
        block = scores[:, start : start + chunk].float()
        block = block + 1e-7 * torch.rand_like(block)
        hits = positive[block.argsort(dim=0, descending=True)].float()
        true_positives = hits.cumsum(0)
        precision = true_positives / ranks
        recall = true_positives / n_positive
        averages.append((precision * hits).sum(0) / n_positive)
        f1s.append((2 * precision * recall / (precision + recall).clamp_min(1e-9)).max(0).values)
    return torch.cat(averages), torch.cat(f1s)


def firing_collapse(fires: torch.Tensor, background: torch.Tensor, min_firing: int) -> dict[str, float]:
    """Collapse statistics from `fires` (latents, amino-acid classes): how often each latent fires on each amino acid."""
    total = fires.sum(1)
    scored = total >= min_firing
    share = fires[scored] / total[scored, None]
    top_share = share.max(1).values
    draws = [min(int(t), CHANCE_DRAWS) for t in total[scored]]  # a dense latent's top share has converged long before its firing count
    chance = torch.stack([torch.multinomial(background, m, replacement=True).bincount(minlength=NUM_RESIDUE_CLASSES).max() / m for m in draws])
    entropy = -(share * share.clamp_min(1e-12).log()).sum(1) / torch.log(torch.tensor(float(NUM_RESIDUE_CLASSES)))
    kl = (share * (share.clamp_min(1e-12) / background.clamp_min(1e-12)).log()).sum(1)
    return {
        "n_scored": int(scored.sum()),
        **{f"share_ge_{int(t * 100)}": (top_share >= t).float().mean().item() for t in SHARE_THRESHOLDS},
        **{f"chance_share_ge_{int(t * 100)}": (chance >= t).float().mean().item() for t in SHARE_THRESHOLDS},
        "mean_normalized_entropy": entropy.mean().item(),
        "mean_kl_from_background": kl.mean().item(),
    }


def seed_match_fraction(decoder_a: torch.Tensor, decoder_b: torch.Tensor) -> dict[str, float]:
    """Share of `decoder_a`'s directions whose best cosine to a `decoder_b` direction reaches 0.7 / 0.9, and the share that
    are mutual best matches."""
    cosine = torch.nn.functional.normalize(decoder_a, dim=-1) @ torch.nn.functional.normalize(decoder_b, dim=-1).T
    best, partner = cosine.max(dim=1)
    mutual = cosine.argmax(dim=0)[partner] == torch.arange(len(decoder_a))
    return {"matched_070": (best >= 0.7).float().mean().item(), "matched_090": (best >= 0.9).float().mean().item(), "mutual_best": mutual.float().mean().item()}


def load_validation(cache_dir: Path, corpus_dir: Path, protein_fraction: float, flat_pool: bool):
    """discovery_val tokens (all proteins, or a fixed random `protein_fraction` of them): activations (N, d) float16, amino-acid
    codes (N,), homology cluster per token (N,), the first row of each protein, and the labels. The activation buffer is allocated
    once, so the peak is the buffer itself (about 2 GB for the whole partition). `flat_pool`: the rebuilt layout (one manifest
    over all discovery proteins, corpus_v2) instead of the older per-partition folders."""
    corpus_subpath = "corpus_v2" if flat_pool else "corpus"
    corpus = hydrate_corpus_file("corpus.parquet", corpus_dir, CORPUS_REPO, corpus_subpath)
    rows = pq.read_table(corpus, columns=["uniprot_id", "sequence", "cluster_id"], filters=[("partition", "==", "discovery_val")]).to_pylist()
    sequences = {r["uniprot_id"]: r["sequence"] for r in rows}
    cluster_of = {r["uniprot_id"]: r["cluster_id"] for r in rows}
    root, remote = partition_root(cache_dir, FLAT_POOL_SUBPATH if flat_pool else ACTIVATIONS_SUBPATH, "discovery_val", not flat_pool)
    reader = SafeTensorsReader(cache_dir=root, remote_repo_id=ACTIVATIONS_REPO, remote_subpath=remote)
    ids = [u for u in sequences if u in reader.entries]
    if protein_fraction < 1:
        chosen = set(random.Random(0).sample(ids, int(len(ids) * protein_fraction)))
        ids = [u for u in ids if u in chosen]
    lengths = {u: min(reader.entries[u]["length"], len(sequences[u])) for u in ids}
    x, codes, clusters, starts, offset = None, [], [], {}, 0
    for uniprot_id in ids:
        activations = reader.get_protein_activations(uniprot_id)
        length = lengths[uniprot_id]
        if x is None:
            x = torch.empty(sum(lengths.values()), activations.shape[1], dtype=torch.float16)
        x[offset : offset + length] = activations[:length]
        codes.append(torch.tensor([_AA_TO_INDEX.get(aa, _UNKNOWN_INDEX) for aa in sequences[uniprot_id][:length]]))
        clusters.append(torch.full((length,), cluster_of[uniprot_id]))
        starts[uniprot_id] = (offset, length)
        offset += length
    reader.close()
    labels = pq.read_table(hydrate_corpus_file("labels_stratified.parquet", corpus_dir, CORPUS_REPO, corpus_subpath), columns=["uniprot_id", "position", "type_pooled", "stratum"]).to_pandas()
    return x, torch.cat(codes), torch.cat(clusters), starts, labels[labels.uniprot_id.isin(sequences)]


def total_variance(x: torch.Tensor, mask: torch.Tensor) -> float:
    """Sum over dimensions of the squared deviation from the mean of the masked rows, in float64 chunk by chunk (a float64 copy of
    the partition would be 8 GB)."""
    total = torch.zeros(x.shape[1], dtype=torch.float64)
    squares = torch.zeros(x.shape[1], dtype=torch.float64)
    count = 0
    for start in range(0, len(x), CHUNK):
        block = x[start : start + CHUNK][mask[start : start + CHUNK]].double()
        total += block.sum(0)
        squares += block.pow(2).sum(0)
        count += len(block)
    return (squares - total.pow(2) / count).sum().item()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-dir", type=Path, required=True, help="folder with one subfolder per run, each holding latest/")
    parser.add_argument("--seed-group", action="append", default=[], metavar="A,B,C", help="runs that differ only by seed (repeatable)")
    parser.add_argument("--cache-dir", type=Path, default=None, help="default: <data root>/cache/activations/esm2_650m_l24")
    parser.add_argument("--corpus-dir", type=Path, default=None, help="default: <data root>/data/processed")
    parser.add_argument("--flat-pool", action="store_true", help="read the rebuilt layout (flat activation pool, corpus_v2) instead of the older per-partition folders")
    parser.add_argument("--random-baseline", action="store_true", help="also score an untrained model of each run's architecture (random weights, b_dec seeded from the data as training does), reported as <run>__random")
    parser.add_argument("--out", type=Path, default=Path("runs/diagnosis/checkpoint_analysis.json"))
    parser.add_argument("--protein-fraction", type=float, default=1.0, help="score a fixed random share of the validation proteins (a PC with little memory: 0.5)")
    parser.add_argument("--min-firing", type=int, default=50, help="a latent is scored for collapse only if it fires at least this often")
    parser.add_argument("--min-positives", type=int, default=100, help="PTM types with fewer validation positives in a stratum are skipped")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    root = resolve_data_root()
    cache_dir = args.cache_dir or root / "cache" / "activations" / "esm2_650m_l24"
    corpus_dir = args.corpus_dir or root / "data" / "processed"
    device = torch.device(args.device)
    torch.manual_seed(0)

    print("loading discovery_val...", flush=True)
    x, codes, clusters, starts, labels = load_validation(cache_dir, corpus_dir, args.protein_fraction, args.flat_pool)
    n = len(x)
    giant = clusters.bincount().argmax().item()
    keep = clusters != giant  # tokens outside the largest homology cluster
    print(f"{n:,} tokens, {len(starts):,} proteins; the largest cluster ({giant}) holds {1 - keep.float().mean().item():.1%} of the tokens", flush=True)
    variance_sum = {"all": total_variance(x, torch.ones(n, dtype=torch.bool)), "without_largest_cluster": total_variance(x, keep)}

    # Row sets per stratum, positives per (stratum, PTM type), the background amino-acid frequencies and the amino-acid mean directions.
    stratum_mask = {s: torch.isin(codes, torch.tensor([_AA_TO_INDEX[a] for a in CFG.stratum_residues[s]])) for s in STRATA}
    stratum_rows = {s: stratum_mask[s].nonzero().squeeze(1) for s in STRATA}
    local_index = {s: stratum_mask[s].long().cumsum(0) - 1 for s in STRATA}
    positives: dict[tuple[str, str], torch.Tensor] = {}
    for (stratum, ptm_type), group in labels[labels.stratum.isin(STRATA)].groupby(["stratum", "type_pooled"]):
        rows = torch.tensor([starts[u][0] + p - 1 for u, p in zip(group.uniprot_id, group.position, strict=True) if u in starts and 1 <= p <= starts[u][1]])
        rows = rows[stratum_mask[stratum][rows]] if len(rows) else rows
        if len(rows) >= args.min_positives:
            positives[(stratum, ptm_type)] = rows
    background = torch.bincount(codes, minlength=NUM_RESIDUE_CLASSES).float()
    background /= background.sum()
    class_means = torch.stack([x[codes == i].float().mean(0) for i in range(NUM_RESIDUE_CLASSES) if (codes == i).any()])
    amino_directions = torch.nn.functional.normalize(class_means - x.mean(0, dtype=torch.float32), dim=-1)

    def positive_flags(stratum: str, rows: torch.Tensor) -> torch.Tensor:
        flags = torch.zeros(len(stratum_rows[stratum]), dtype=torch.bool)
        flags[local_index[stratum][rows]] = True
        return flags

    # Raw-dimension baseline: the best single activation dimension (either sign) at each PTM selection, no SAE.
    raw_ap: dict[tuple[str, str], float] = {}
    for stratum in STRATA:
        keys = [key for key in positives if key[0] == stratum]
        if not keys:
            continue
        stratum_x = x[stratum_rows[stratum]].float().to(device)
        for key in keys:
            flags = positive_flags(stratum, positives[key])
            raw_ap[key] = max(ap_and_best_f1(stratum_x, flags)[0].max().item(), ap_and_best_f1(-stratum_x, flags)[0].max().item())
        del stratum_x

    # The report is written after every run and an existing one is resumed: a crash (a PC short of memory dies in the
    # allocator) costs one run, not all of them.
    report: dict = {"tokens": n, "protein_fraction": args.protein_fraction, "raw_best_dimension_ap": {f"{s}/{t}": v for (s, t), v in raw_ap.items()}, "runs": {}}
    if args.out.is_file():
        previous = json.loads(args.out.read_text(encoding="utf-8"))
        if previous.get("protein_fraction") == args.protein_fraction:
            report["runs"] = previous["runs"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    run_dirs = sorted(p for p in args.runs_dir.iterdir() if (p / "latest" / "config.json").is_file())
    jobs = [(p.name, p, False) for p in run_dirs] + [(f"{p.name}__random", p, True) for p in run_dirs if args.random_baseline]
    for name, run_dir, untrained in jobs:
        if name in report["runs"]:
            print(f"{name}: already in {args.out}, skipped", flush=True)
            continue
        config = json.loads((run_dir / "latest" / "config.json").read_text(encoding="utf-8"))
        model_class = MODEL_BY_TYPE[config["model_type"]]
        if untrained:
            model = model_class(model_class.config_class.from_pretrained(run_dir / "latest"))
            sample = torch.randperm(n)[:20_000]
            if model_class is StratifiedTopKSAEModel:
                model.initialize_bias_from_data(x[sample].float(), codes[sample])
            else:
                model.initialize_bias_from_data(x[sample].float())
        else:
            model = model_class.from_pretrained(run_dir / "latest")
        model = model.to(device).eval()
        if untrained and hasattr(model, "running_threshold"):
            # BatchTopK only learns its eval-time cutoff while training; at zero the twin would fire on about half its latents.
            # Give it the cutoff that leaves k active latents per token on a data sample, like the trained model's budget.
            sample = x[torch.randperm(n)[:5_000]].float().to(device)
            with torch.no_grad():
                model.running_threshold.copy_(torch.topk(torch.relu(model.encode_pre_activation(sample)).flatten(), len(sample) * model.k).values[-1])
        d_hidden = model.W_dec.shape[0]
        print(f"\n{name}: width {d_hidden}", flush=True)

        fires = {"all": torch.zeros(d_hidden, NUM_RESIDUE_CLASSES), "without_largest_cluster": torch.zeros(d_hidden, NUM_RESIDUE_CLASSES)}
        squared_error = {"all": 0.0, "without_largest_cluster": 0.0}
        with torch.no_grad():
            for start in range(0, n, CHUNK):
                batch = x[start : start + CHUNK].float().to(device)
                out = forward(model, batch, codes[start : start + CHUNK].to(device))
                latents = out.latents.cpu()
                error = (out.reconstruction - batch).double().pow(2).sum(1).cpu()
                chunk_keep = keep[start : start + CHUNK]
                one_hot = torch.nn.functional.one_hot(codes[start : start + CHUNK], NUM_RESIDUE_CLASSES).float()
                fires["all"] += (latents > 0).float().T @ one_hot
                fires["without_largest_cluster"] += (latents[chunk_keep] > 0).float().T @ one_hot[chunk_keep]
                squared_error["all"] += error.sum().item()
                squared_error["without_largest_cluster"] += error[chunk_keep].sum().item()
        alive = fires["all"].sum(1) > 0
        decoder = model.W_dec.detach().float().cpu()
        explained_variance = {key: 1 - squared_error[key] / variance_sum[key] for key in squared_error}

        # firing collapse, against independent draws from the background frequencies
        firing = firing_collapse(fires["all"], background, args.min_firing)
        firing_without_giant = firing_collapse(fires["without_largest_cluster"], background, args.min_firing)

        # decoder alignment with amino-acid mean directions, against random directions
        alive_decoder = decoder[alive]
        aligned = (torch.nn.functional.normalize(alive_decoder, dim=-1) @ amino_directions.T).max(1).values
        random_unit = torch.nn.functional.normalize(torch.randn_like(alive_decoder), dim=-1)
        random_aligned = (random_unit @ amino_directions.T).max(1).values
        alignment = {"mean_max_cosine": aligned.mean().item(), "p90_max_cosine": aligned.quantile(0.9).item(), "random_mean_max_cosine": random_aligned.mean().item()}

        # PTM selectivity (exploratory): one stratum's latents in memory at a time. Dead latents stay in as all-zero columns, which
        # score the positive rate by chance and so never win.
        ptm: dict[str, dict[str, float]] = {}
        for stratum in STRATA:
            keys = [key for key in positives if key[0] == stratum]
            if not keys:
                continue
            rows_in_stratum = stratum_rows[stratum]
            with torch.no_grad():
                matrix = torch.cat([forward(model, x[rows_in_stratum[s : s + CHUNK]].float().to(device), codes[rows_in_stratum[s : s + CHUNK]].to(device)).latents.half() for s in range(0, len(rows_in_stratum), CHUNK)])
            for key in keys:
                flags = positive_flags(stratum, positives[key])
                ap, f1 = ap_and_best_f1(matrix, flags)
                base_rate = flags.float().mean().item()
                ptm[f"{key[0]}/{key[1]}"] = {
                    "positives": int(flags.sum()), "base_rate": base_rate,
                    "best_latent_ap": ap.max().item(), "best_latent_ap_lift": ap.max().item() / base_rate, "best_latent_f1": f1.max().item(),
                    "n_latents_ap_over_2x_base": int((ap > 2 * base_rate).sum()), "best_raw_dimension_ap": raw_ap[key],
                }
            del matrix
        del model
        gc.collect()
        report["runs"][name] = {"width": d_hidden, "mean_active_latents": fires["all"].sum().item() / n, "alive_fraction": alive.float().mean().item(), "explained_variance": explained_variance, "firing_collapse": firing, "firing_collapse_without_largest_cluster": firing_without_giant, "decoder_alignment": alignment, "ptm_selectivity": ptm}
        print("explained variance:", json.dumps(explained_variance))
        print("firing collapse:", json.dumps(firing))
        print("firing collapse without the largest cluster:", json.dumps(firing_without_giant))
        print(json.dumps(alignment))
        for key, row in ptm.items():
            print(f"  {key:34s} n={row['positives']:5d} base={row['base_rate']:.3f} latent AP={row['best_latent_ap']:.3f} (lift {row['best_latent_ap_lift']:.1f}x) F1={row['best_latent_f1']:.3f}  raw-dim AP={row['best_raw_dimension_ap']:.3f}", flush=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # seed stability across runs that differ only by seed, against two random dictionaries (decoders read from the checkpoints)
    def decoder_of(name: str) -> torch.Tensor:
        config = json.loads((args.runs_dir / name / "latest" / "config.json").read_text(encoding="utf-8"))
        return MODEL_BY_TYPE[config["model_type"]].from_pretrained(args.runs_dir / name / "latest").W_dec.detach().float().cpu()

    report["seed_stability"] = {}
    for group in args.seed_group:
        names = group.split(",")
        group_decoders = {name: decoder_of(name) for name in names}
        for a, b in itertools.permutations(names, 2):
            report["seed_stability"][f"{a} -> {b}"] = seed_match_fraction(group_decoders[a], group_decoders[b])
        width, d_in = group_decoders[names[0]].shape
        report["seed_stability_random_reference"] = seed_match_fraction(torch.randn(width, d_in), torch.randn(width, d_in))
    for pair, result in report["seed_stability"].items():
        print(f"seed stability {pair}: {json.dumps(result)}")

    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
