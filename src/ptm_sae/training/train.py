"""Training loop for baseline TopK / JumpReLU / BatchTopK / Gated SAEs.

Streams discovery_train via ActivationPartitionDataset, trains with AdamW under each
architecture's literature-matched recipe (TopK/BatchTopK: constant LR, Gao et al. 2024/
Bussmann 2024; JumpReLU: warmup+cosine LR plus a separately warmed-up L0 coefficient,
Rajamanoharan et al. 2024; Gated: constant LR, Rajamanoharan et al. 2024a), maintains the
unit-norm decoder constraint each step, tracks a token-windowed dead-latent census, and
periodically evaluates on discovery_val with local-only checkpointing (`latest` + `best`,
matching a run's own `checkpoint_dir`).
"""

import argparse
import json
import os
import time
from pathlib import Path

import torch

try:
    import resource  # POSIX only: peak host RAM of this process
except ImportError:  # Windows
    resource = None
from transformers import get_cosine_schedule_with_warmup

from ptm_sae import runtime
from ptm_sae.extraction.hub import resolve_wandb_api_key
from ptm_sae.extraction.progress import PipelineProgressManager
from ptm_sae.models import (
    BatchTopKSAEConfig,
    BatchTopKSAEModel,
    BlockTopKSAEConfig,
    BlockTopKSAEModel,
    GatedSAEConfig,
    GatedSAEModel,
    JumpReLUSAEConfig,
    JumpReLUSAEModel,
    SAEOutput,
    StratifiedTopKSAEConfig,
    StratifiedTopKSAEModel,
    TopKSAEConfig,
    TopKSAEModel,
)
from ptm_sae.training.collapse_check import (
    load_discovery_val_labels,
    run_ptm_concentration_check,
)
from ptm_sae.training.config import SAETrainingConfig
from ptm_sae.training.dataset import build_partition_dataloader
from ptm_sae.training.residue_dominance import (
    load_discovery_val_sequences,
    run_residue_dominance_check,
)

SAEModel = TopKSAEModel | JumpReLUSAEModel | BatchTopKSAEModel | GatedSAEModel | StratifiedTopKSAEModel | BlockTopKSAEModel

# Architectures whose forward() accepts dead_latent_mask (AuxK support) — everything else
# (JumpReLU, Gated) doesn't take that keyword at all.
_AUXK_ARCHITECTURES = ("topk", "batchtopk")

# Architectures built on visibility of latents: no AuxK and no sparsity term, and forward() takes residue codes.
_RESIDUE_ARCHITECTURES = ("stratified_topk", "block_topk")

MODEL_CLASS_BY_TYPE = {
    "topk": TopKSAEModel,
    "batchtopk": BatchTopKSAEModel,
    "gated": GatedSAEModel,
    "jumprelu": JumpReLUSAEModel,
    "stratified_topk": StratifiedTopKSAEModel,
    "block_topk": BlockTopKSAEModel,
}


def _build_model(config: SAETrainingConfig) -> SAEModel:
    if config.sae_type in _AUXK_ARCHITECTURES:
        # None means "let TopKSAEConfig/BatchTopKSAEConfig's own published default apply" —
        # off for TopK, on at 1/32 for BatchTopK. Only override when the user set one.
        shared_kwargs = {}
        if config.auxk_coefficient is not None:
            shared_kwargs["auxk_coefficient"] = config.auxk_coefficient
        if config.k_aux is not None:
            shared_kwargs["k_aux"] = config.k_aux

        if config.sae_type == "topk":
            return TopKSAEModel(
                TopKSAEConfig(
                    d_in=config.d_in, d_hidden=config.d_hidden, k=config.k, **shared_kwargs
                )
            )
        return BatchTopKSAEModel(
            BatchTopKSAEConfig(
                d_in=config.d_in,
                d_hidden=config.d_hidden,
                k=config.k,
                threshold_ema_decay=config.threshold_ema_decay,
                **shared_kwargs,
            )
        )

    if config.sae_type == "stratified_topk":
        return StratifiedTopKSAEModel(
            StratifiedTopKSAEConfig(
                d_in=config.d_in,
                head_widths=config.head_widths,
                residue_head=config.residue_head_table(),
                head_names=config.head_residues,
                k=config.k,
            )
        )

    if config.sae_type == "block_topk":
        return BlockTopKSAEModel(
            BlockTopKSAEConfig(
                d_in=config.d_in,
                block_widths=config.block_widths,
                block_mode=config.block_mode,
                router_chosen=config.router_chosen or 1,
                residue_head=config.residue_head_table() if config.routes_by_residue else None,
                head_names=config.head_residues,
                k=config.k,
            )
        )

    if config.sae_type == "gated":
        return GatedSAEModel(GatedSAEConfig(d_in=config.d_in, d_hidden=config.d_hidden))

    # activation_scale stays at its default (1.0) here — run_sae_training sets it separately,
    # once a real activation sample is available, right before initialize_bias_from_data.
    return JumpReLUSAEModel(
        JumpReLUSAEConfig(
            d_in=config.d_in,
            d_hidden=config.d_hidden,
            bandwidth=config.bandwidth,
            init_threshold=config.init_threshold,
        )
    )


def _save_resume_state(
    latest_dir: Path,
    step: int,
    epoch: int,
    optimizer: torch.optim.Optimizer,
    scheduler,
    tokens_since_fired: torch.Tensor,
    best_val_mse: float,
    wandb_run_id: str | None,
) -> None:
    """Written inside checkpoint_dir/latest/ (not the checkpoint_dir root) so a single
    wandb.Artifact.add_dir(latest/) call bundles the whole resume bundle alongside the HF
    weights in one upload. checkpoint_dir/best/ never gets this file — it stays pure HF
    weights, since that's the one that gets promoted to the Hub or shared, and optimizer
    moment buffers have no business riding along with a result checkpoint."""
    torch.save(
        {
            "step": step,
            "epoch": epoch,
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
            "tokens_since_fired": tokens_since_fired,
            "best_val_mse": best_val_mse,
            "wandb_run_id": wandb_run_id,
        },
        latest_dir / "resume_state.pt",
    )


def _load_resume_state(latest_dir: Path, device: torch.device) -> dict:
    return torch.load(latest_dir / "resume_state.pt", map_location=device, weights_only=False)


def _log_checkpoint_artifact(wandb_run, checkpoint_dir: Path, sae_type: str, alias: str) -> None:
    """Logs a checkpoint dir as a W&B Artifact. Artifacts are natively attached to the run
    that created them (shown on the run's page), which is what makes a checkpoint "paired
    with its run" without any manifest file of our own to maintain."""
    import wandb

    artifact = wandb.Artifact(name=f"sae-{sae_type}", type="model")
    artifact.add_dir(str(checkpoint_dir))
    wandb_run.log_artifact(artifact, aliases=[alias])


def _unpack(batch, device: torch.device) -> tuple[torch.Tensor, torch.Tensor | None]:
    """A loader batch is an activation tensor, or (activations, residue codes) when the architecture routes by residue."""
    if isinstance(batch, tuple | list):  # a DataLoader turns the dataset's tuple into a list
        return batch[0].to(device), batch[1].to(device)
    return batch.to(device), None


def _forward(
    config: SAETrainingConfig,
    model: SAEModel,
    batch: torch.Tensor,
    dead_latent_mask: torch.Tensor,
    residue_codes: torch.Tensor | None = None,
) -> SAEOutput:
    """Dispatches to the right forward() signature — only TopK/BatchTopK accept
    dead_latent_mask at all (passing it to JumpReLU/Gated would raise a TypeError), and only the
    stratified and block SAEs take residue codes (None for a router with no residue knowledge)."""
    if config.sae_type in _RESIDUE_ARCHITECTURES:
        return model(batch, residue_codes)
    if config.sae_type in _AUXK_ARCHITECTURES:
        return model(batch, dead_latent_mask=dead_latent_mask)
    return model(batch)


def _total_loss(
    config: SAETrainingConfig, model: SAEModel, out: SAEOutput, step: int
) -> torch.Tensor:
    if config.sae_type in _RESIDUE_ARCHITECTURES:
        return out.mse_loss  # no AuxK, no sparsity term: k is enforced inside the visible latents

    if config.sae_type in _AUXK_ARCHITECTURES:
        loss = out.mse_loss
        if out.aux_loss is not None:
            # The coefficient lives on the model's own config (TopKSAEConfig/BatchTopKSAEConfig)
            # since that's what actually decided whether aux_loss was computed at all — not a
            # second copy of the same number kept on SAETrainingConfig.
            loss = loss + model.config.auxk_coefficient * out.aux_loss
        return loss

    if config.sae_type == "jumprelu":
        # Anthropic's tanh+pre-act loss (circuits update, Jan 2025), replacing the original
        # L0-pseudo-count loss (reported to need ~2B tokens to reliably converge). Feature
        # magnitude is redefined as f_i(x) * ||W_dec,i|| — decoder norm is deliberately left
        # unconstrained for this architecture (see the skipped normalize_decoder_() call in the
        # training loop below) so it can act as a trained per-latent importance/gain term.
        w_dec_norms = model.W_dec.norm(dim=-1)
        feature_mag = out.latents.abs() * w_dec_norms
        sparsity_loss = torch.tanh(config.sparsity_tanh_c * feature_mag).sum(dim=-1).mean()

        threshold = model.log_threshold.exp()
        preact_loss = (torch.relu(threshold - out.latents) * w_dec_norms).sum(dim=-1).mean()

        # Ramped linearly over the ENTIRE run (not a short warmup fraction) per the doc's guidance.
        ramped_sparsity_coef = config.sparsity_coefficient * (step / config.total_steps)
        return (
            out.mse_loss
            + ramped_sparsity_coef * sparsity_loss
            + config.preact_coefficient * preact_loss
        )

    # gated: Eq. 8 (Rajamanoharan et al., 2024a) — main MSE + lambda*L1(gate) + aux reconstruction,
    # the auxiliary term added at weight 1 directly, no separate coefficient in the paper's loss.
    return out.mse_loss + config.l1_coefficient * out.l1_loss + out.aux_loss


def _format_duration(seconds: float) -> str:
    """Mirrors `PipelineProgressManager.finish_stage`'s elapsed-time formatting, extended with
    an hours tier — a 24k-step run's ETA can run into hours, not just minutes."""
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m {seconds % 60}s"
    return f"{seconds // 3600}h {(seconds % 3600) // 60}m"


def _architecture_specific_metrics(config: SAETrainingConfig, model: SAEModel, out: SAEOutput) -> dict[str, float]:
    """Surfaces values already computed in forward()/the model's own buffers but otherwise
    never logged: Gated's l1_loss/aux_loss, TopK/BatchTopK's AuxK aux_loss, BatchTopK's
    running eval-time threshold, JumpReLU's per-latent threshold. No new computation."""
    metrics: dict[str, float] = {}
    if out.l1_loss is not None:
        metrics["l1_loss"] = out.l1_loss.item()
    if out.aux_loss is not None:
        metrics["aux_loss"] = out.aux_loss.item()
    if config.sae_type == "batchtopk":
        metrics["running_threshold"] = model.running_threshold.item()
    if config.sae_type == "jumprelu":
        threshold = model.log_threshold.exp()
        metrics["threshold_mean"] = threshold.mean().item()
        metrics["threshold_std"] = threshold.std().item()
        # Decoder norm is no longer held at 1.0 for this architecture (unit-norm constraint and
        # gradient-parallel-component removal are both skipped below) — it's a live, trained
        # per-latent importance term now, so its drift away from its ~1.0 starting point is a
        # meaningful health signal in its own right.
        w_dec_norms = model.W_dec.norm(dim=-1)
        metrics["decoder_norm_mean"] = w_dec_norms.mean().item()
        metrics["decoder_norm_std"] = w_dec_norms.std().item()
        feature_mag = out.latents.abs() * w_dec_norms
        metrics["sparsity_loss"] = torch.tanh(config.sparsity_tanh_c * feature_mag).sum(dim=-1).mean().item()
        metrics["preact_loss"] = (
            (torch.relu(threshold - out.latents) * w_dec_norms).sum(dim=-1).mean().item()
        )
    return metrics


class _StreamingEvalStats:
    """Single-pass, per-dimension running statistics for MSE / explained variance / L0, plus
    two cheap generic interpretability diagnostics that need no PTM labels: a per-latent
    firing-density histogram (dead-latent census only tells you the tail; this shows the whole
    distribution — a spike of always-on latents is as much a red flag as a dead tail) and
    reconstruction cosine similarity (a scale-invariant complement to MSE)."""

    def __init__(self, d_in: int, d_hidden: int, density_histogram_bins: int, device: torch.device):
        # float64: the variance is E[x^2] - mean^2, which loses its digits in float32 when a dimension's mean
        # dwarfs its spread (ESM-2 has a few massive-activation dimensions).
        self.sum_x = torch.zeros(d_in, device=device, dtype=torch.float64)
        self.sum_x2 = torch.zeros(d_in, device=device, dtype=torch.float64)
        self.sum_sq_err = torch.tensor(0.0, device=device, dtype=torch.float64)
        self.sum_l0 = torch.tensor(0.0, device=device)
        self.n_rows = 0
        self.fire_count = torch.zeros(d_hidden, device=device)
        self.cosine_sims: list[torch.Tensor] = []
        self.density_histogram_bins = density_histogram_bins

    def update(
        self, x: torch.Tensor, reconstruction: torch.Tensor, l0: torch.Tensor, latents: torch.Tensor
    ) -> None:
        x64, reconstruction64 = x.double(), reconstruction.double()
        self.sum_x += x64.sum(dim=0)
        self.sum_x2 += (x64**2).sum(dim=0)
        self.sum_sq_err += (x64 - reconstruction64).pow(2).sum()
        self.sum_l0 += l0 * x.shape[0]
        self.n_rows += x.shape[0]
        self.fire_count += latents.gt(0).sum(dim=0).float()
        self.cosine_sims.append(torch.nn.functional.cosine_similarity(x, reconstruction, dim=-1))

    def finalize(self) -> tuple[dict[str, float], torch.Tensor]:
        """Returns (scalar metrics, alive-latent boolean mask). The mask is handed back
        separately (not logged as a metric itself) so the caller can track its Jaccard overlap
        with the previous eval's mask — a stability signal, not a per-eval scalar."""
        n = max(1, self.n_rows)
        mean_x = self.sum_x / n
        var_x_per_dim = (self.sum_x2 / n) - mean_x**2
        ss_tot = (var_x_per_dim.clamp_min(0) * n).sum()
        # sum_sq_err is summed over rows AND feature dims, so divide by both to match the
        # per-element MSE the training loop logs (`reconstruction_loss`'s `.pow(2).mean()`).
        mse = (self.sum_sq_err / (n * self.sum_x.shape[0])).item()
        explained_variance = 1.0 - (self.sum_sq_err / ss_tot.clamp_min(1e-8)).item()

        cosine = torch.cat(self.cosine_sims)
        density = self.fire_count / n
        alive_mask = density > 0

        alive_density = density[alive_mask]
        if alive_density.numel() > 0:
            # Log-spaced buckets over (0, 1] firing-fraction — density spans orders of
            # magnitude (a latent firing on 0.01% of tokens vs. 50% of them), so linear bins
            # would flatten the whole distribution into the first bucket.
            hist = torch.histc(
                torch.log10(alive_density.clamp_min(1e-12)),
                bins=self.density_histogram_bins,
                min=-12.0,
                max=0.0,
            )
        else:
            hist = torch.zeros(self.density_histogram_bins)

        metrics = {
            "mse": mse,
            "explained_variance": explained_variance,
            "mean_l0": (self.sum_l0 / n).item(),
            # Never fired on discovery_val: an eval-time statement, unlike the training census that is logged
            # as `val/dead_latent_fraction` (a trailing token window over TRAINING batches).
            "never_fired_fraction": 1.0 - alive_mask.float().mean().item(),
            "cosine_sim_mean": cosine.mean().item(),
            "cosine_sim_p10": torch.quantile(cosine, 0.10).item(),
            "feature_density_histogram": hist.tolist(),
        }
        return metrics, alive_mask


@torch.no_grad()
def _mean_pairwise_decoder_cosine(w_dec: torch.Tensor, chunk: int = 2048) -> float:
    """Mean |cosine| over all pairs of distinct decoder vectors ("c_dec", Chanin et al. 2025, "Sparse but
    Wrong"): near-orthogonal decoders mean the latents are not mixing correlated features, and the curve over
    L0 has a valley at the right sparsity. Chunked, so a 10,240-wide dictionary never builds the full matrix."""
    w = torch.nn.functional.normalize(w_dec.detach().float(), dim=-1)
    n = w.shape[0]
    total = sum((w[start : start + chunk] @ w.T).abs().sum().item() for start in range(0, n, chunk))
    return (total - n) / max(1, n * (n - 1))  # each vector's cosine with itself is 1, n of them


@torch.no_grad()
def _evaluate(
    model: SAEModel,
    val_loader,
    config: SAETrainingConfig,
    device: torch.device,
) -> tuple[dict[str, float], torch.Tensor]:
    """Runs one deterministic pass over discovery_val. `val_loader` is built once by the
    caller and reused across every eval checkpoint — discovery_val never needs reshuffling.
    Calling model(batch) uniformly (no dead_latent_mask) is safe for every architecture: eval
    mode always skips AuxK regardless of the mask argument (see TopKSAEModel.forward)."""
    model.eval()
    stats = _StreamingEvalStats(config.d_in, config.d_hidden, config.density_histogram_bins, device)
    for batch in val_loader:
        batch, residue_codes = _unpack(batch, device)
        out = model(batch) if residue_codes is None else model(batch, residue_codes)
        stats.update(batch, out.reconstruction, out.l0, out.latents)
    model.train()
    metrics, alive_mask = stats.finalize()
    metrics["decoder_pairwise_cosine"] = _mean_pairwise_decoder_cosine(model.W_dec)
    return metrics, alive_mask


# Adam epsilon from Gao et al. 2024 (appendix A.3.1): the loss is a batch mean, so gradients are tiny, and with the
# default 1e-8 Adam stops being invariant to the loss scale.
ADAM_EPS = 6.25e-10


@torch.no_grad()
def _activation_stats(x: torch.Tensor) -> dict[str, float]:
    """Scale of the raw activations, from the sample that seeds b_dec: what the learning rate and the
    activation_scale are relative to, and whether a few massive-activation dimensions dominate the variance."""
    variance = x.var(dim=0)
    norms = x.norm(dim=-1)
    return {
        "activation/mean_sq_norm": x.pow(2).sum(dim=-1).mean().item(),
        "activation/norm_p50": norms.quantile(0.5).item(),
        "activation/norm_p99": norms.quantile(0.99).item(),
        "activation/top5_dim_variance_share": (variance.topk(5).values.sum() / variance.sum()).item(),
        "activation/max_abs_mean_over_std": (x.mean(dim=0).abs() / x.std(dim=0).clamp_min(1e-8)).max().item(),
    }


def _append_metrics(path: Path, metrics: dict, step: int) -> None:
    """One jsonl row per log event, next to the checkpoints: readable while the run is going (tail it, `pull`
    it) with no upload lag, and independent of wandb. Non-numeric entries (histograms, tables) are skipped."""
    row = {"step": step} | {k: v for k, v in metrics.items() if isinstance(v, int | float)}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def _peak_memory_gb(device: torch.device) -> dict[str, float]:
    """Peak GPU memory of this process (reserved = what the other users of a shared card feel; allocated =
    what to budget) and peak host RAM. Zeros where there is nothing to measure."""
    on_gpu = device.type == "cuda"
    return {
        "vram_reserved_peak_gb": torch.cuda.max_memory_reserved() / 2**30 if on_gpu else 0.0,
        "vram_allocated_peak_gb": torch.cuda.max_memory_allocated() / 2**30 if on_gpu else 0.0,
        "host_ram_peak_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20 if resource else 0.0,  # KiB on Linux
    }


def run_sae_training(
    config: SAETrainingConfig,
    progress_manager: PipelineProgressManager | None = None,
) -> dict:
    pm = progress_manager or PipelineProgressManager()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    autocast_dtype = torch.bfloat16 if config.dtype == "bf16" else None
    routed = config.routes_by_residue  # batches then carry each token's residue code
    # Shared-GPU etiquette: past its fraction this process raises OOM itself instead of squeezing out
    # the other users. Cooperative: it caps our allocator, it reserves nothing. torch wants an indexed
    # device here, and `torch.device("cuda")` has none.
    if device.type == "cuda" and config.gpu_memory_fraction is not None:
        torch.cuda.set_per_process_memory_fraction(config.gpu_memory_fraction, torch.cuda.current_device())

    checkpoint_dir = Path(config.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = checkpoint_dir / "metrics.jsonl"

    # Resuming reconstructs the model from a PREVIOUS run's checkpoint_dir/latest/ (weights +
    # optimizer/scheduler/step/dead-latent-census/wandb_run_id) rather than building fresh.
    # No RNG state needs restoring: ActivationPartitionDataset.set_epoch() reseeds shuffling
    # purely from (seed, epoch, worker_id), and none of the four architectures use dropout.
    resume_state: dict | None = None
    activation_stats: dict[str, float] = {}  # filled on a fresh start (a resume restored the scale already)
    if config.resume_from is not None:
        resume_latest_dir = Path(config.resume_from) / "latest"
        model = MODEL_CLASS_BY_TYPE[config.sae_type].from_pretrained(resume_latest_dir).to(device)
        resume_state = _load_resume_state(resume_latest_dir, device)
    else:
        if config.init_seed is not None:
            torch.manual_seed(config.init_seed)
        model = _build_model(config).to(device)

        # Seed b_dec from real activations (geometric median, robust to per-protein outlier
        # norms) instead of leaving it at zero — must happen before AdamW is constructed below
        # so there's no stale momentum for a parameter about to be overwritten. Drawn from a
        # throwaway loader, not the real train_loader, so this doesn't quietly shrink epoch 0.
        _, bias_init_loader = build_partition_dataloader(
            "discovery_train",
            batch_size=config.batch_size,
            cache_dir=config.cache_dir,
            remote_repo_id=config.remote_repo_id,
            remote_subpath=config.remote_subpath,
            corpus_dir=config.corpus_dir,
            remote_corpus_repo_id=config.remote_corpus_repo_id,
            remote_corpus_subpath=config.remote_corpus_subpath,
            max_cached_shards=config.max_cached_shards,
            num_workers=0,
            shuffle=True,
            seed=config.seed if config.init_seed is None else config.init_seed,  # the bias sample is part of the init
            partition_folders=config.partition_folders,
            min_coverage=config.min_partition_coverage,
            exclusions=config.train_exclusions,
            residue_codes=routed,
        )
        bias_init_sample = []
        bias_init_tokens = 0
        for batch in bias_init_loader:
            bias_init_sample.append(_unpack(batch, device))
            bias_init_tokens += bias_init_sample[-1][0].shape[0]
            if bias_init_tokens >= 50_000:
                break
        bias_init_activations = torch.cat([activations for activations, _ in bias_init_sample])
        bias_init_codes = torch.cat([codes for _, codes in bias_init_sample]) if routed else None

        # bandwidth/init_threshold (JumpReLU) and the gate/magnitude thresholds (Gated) are
        # calibrated for E[||x||^2]=1, but real ESM-2 activations are never normalized upstream
        # of this — compute and apply the one scalar that closes that gap, from the same real
        # sample used to seed b_dec below. (On resume, from_pretrained already restored this
        # from the checkpoint's saved config, so nothing to compute here.)
        model.config.activation_scale = (
            1.0 / bias_init_activations.pow(2).sum(dim=-1).mean().sqrt()
        ).item()
        activation_stats = _activation_stats(bias_init_activations)

        if routed:
            model.initialize_bias_from_data(bias_init_activations, bias_init_codes)
        else:
            model.initialize_bias_from_data(bias_init_activations)

    activation_scale = getattr(model.config, "activation_scale", None)
    if activation_stats:
        pm.print(
            "  activations: "
            + "  ".join(f"{k.split('/')[1]}={v:.4g}" for k, v in activation_stats.items())
        )
        _append_metrics(metrics_path, activation_stats, 0)

    wandb_run = None
    if config.wandb.enabled:
        import wandb

        # wandb.init() alone won't authenticate on a fresh Kaggle/Colab session — unlike
        # HF_TOKEN, nothing else surfaces a WANDB_API_KEY secret into the environment.
        if wandb_key := resolve_wandb_api_key():
            os.environ.setdefault("WANDB_API_KEY", wandb_key)

        resumed_run_id = resume_state["wandb_run_id"] if resume_state is not None else None
        wandb_run = wandb.init(
            project=config.wandb.project,
            name=config.wandb.run_name,
            group=config.wandb.group,
            config=config.model_dump(),
            tags=config.wandb.tags,
            id=resumed_run_id,
            resume="must" if resumed_run_id is not None else None,
        )
        if activation_scale is not None:
            wandb_run.config.update({"activation_scale": activation_scale})
        if activation_stats:
            wandb_run.config.update(activation_stats)

    collapse_labels = None
    if config.enable_collapse_check:
        collapse_labels = load_discovery_val_labels(
            corpus_dir=config.corpus_dir,
            remote_corpus_repo_id=config.remote_corpus_repo_id,
            remote_corpus_subpath=config.remote_corpus_subpath,
        )

    residue_dominance_sequences = None
    if config.enable_residue_dominance_check:
        residue_dominance_sequences = load_discovery_val_sequences(
            corpus_dir=config.corpus_dir,
            remote_corpus_repo_id=config.remote_corpus_repo_id,
            remote_corpus_subpath=config.remote_corpus_subpath,
        )

    # Optimizer/scheduler are built AFTER the (possibly resumed) model so their param
    # references point at the loaded weights, then their state dicts are restored on top.
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, betas=(0.9, 0.999), eps=ADAM_EPS, weight_decay=0.0
    )

    scheduler = None
    if config.sae_type == "jumprelu":
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=config.warmup_steps,
            num_training_steps=config.total_steps,
        )

    if resume_state is not None:
        optimizer.load_state_dict(resume_state["optimizer_state"])
        if scheduler is not None and resume_state["scheduler_state"] is not None:
            scheduler.load_state_dict(resume_state["scheduler_state"])

    train_dataset, train_loader = build_partition_dataloader(
        "discovery_train",
        batch_size=config.batch_size,
        cache_dir=config.cache_dir,
        remote_repo_id=config.remote_repo_id,
        remote_subpath=config.remote_subpath,
        corpus_dir=config.corpus_dir,
        remote_corpus_repo_id=config.remote_corpus_repo_id,
        remote_corpus_subpath=config.remote_corpus_subpath,
        max_cached_shards=config.max_cached_shards,
        num_workers=config.num_workers,
        shuffle_buffer_size=config.shuffle_buffer_size,
        seed=config.seed,
        partition_folders=config.partition_folders,
            min_coverage=config.min_partition_coverage,
        exclusions=config.train_exclusions,
        residue_codes=routed,
    )
    _, val_loader = build_partition_dataloader(
        "discovery_val",
        batch_size=config.batch_size,
        cache_dir=config.cache_dir,
        remote_repo_id=config.remote_repo_id,
        remote_subpath=config.remote_subpath,
        corpus_dir=config.corpus_dir,
        remote_corpus_repo_id=config.remote_corpus_repo_id,
        remote_corpus_subpath=config.remote_corpus_subpath,
        max_cached_shards=config.max_cached_shards,
        num_workers=0,
        shuffle=False,
        partition_folders=config.partition_folders,
            min_coverage=config.min_partition_coverage,
        residue_codes=routed,
    )

    # A fixed sample of discovery_train for `train_sample/*`: one shuffled pass (a fixed seed, so every run scores the
    # same tokens) keeping every `stride`-th batch, so it spans the whole partition instead of its first shards.
    train_sample_batches: list[torch.Tensor] | None = None
    if config.train_eval_tokens > 0:
        sample_dataset, sample_loader = build_partition_dataloader(
            "discovery_train",
            batch_size=config.batch_size,
            cache_dir=config.cache_dir,
            remote_repo_id=config.remote_repo_id,
            remote_subpath=config.remote_subpath,
            corpus_dir=config.corpus_dir,
            remote_corpus_repo_id=config.remote_corpus_repo_id,
            remote_corpus_subpath=config.remote_corpus_subpath,
            max_cached_shards=config.max_cached_shards,
            num_workers=0,
            seed=0,
            partition_folders=config.partition_folders,
            min_coverage=config.min_partition_coverage,
            exclusions=config.train_exclusions,
            residue_codes=routed,
        )
        wanted_batches = max(1, config.train_eval_tokens // config.batch_size)
        stride = max(1, len(sample_dataset) // config.batch_size // wanted_batches)
        train_sample_batches = [b for i, b in enumerate(sample_loader) if i % stride == 0][:wanted_batches]

    # Dead-latent census: token-windowed, owned by the training loop (not the model) so the
    # model itself stays a stateless, checkpoint-friendly transformers.PreTrainedModel.
    if resume_state is not None:
        tokens_since_fired = resume_state["tokens_since_fired"].to(device)
        step = resume_state["step"]
        epoch = resume_state["epoch"]
        best_val_mse = resume_state["best_val_mse"]
    else:
        tokens_since_fired = torch.zeros(config.d_hidden, device=device)
        step = 0
        epoch = 0
        best_val_mse = float("inf")

    pm.print(f"\n[SAE Training] sae_type={config.sae_type} device={device} dtype={config.dtype}")
    pm.print(f"  total_steps={config.total_steps} batch_size={config.batch_size}")
    if resume_state is not None:
        pm.print(f"  Resumed from {config.resume_from} at step {step} (epoch {epoch})")
    # Previous eval's alive-latent set (fired >=1x on discovery_val) — None until the first
    # eval completes. Its Jaccard overlap with the current eval's set tracks whether the
    # feature basis has stopped reorganizing (expected late) or is still shifting (expected
    # early).
    prev_alive_mask: torch.Tensor | None = None

    # History for W&B multi-series trend charts, one chart per collapse-check section with all
    # its strata/PTM-types/negative-tiers overlaid on a shared step axis — wandb.plot.line_series
    # needs the full series resent each call (unlike plain scalar logging), and this replaces a
    # separate line-chart panel per dynamic key with one comparable chart per section.
    collapse_check_steps: list[int] = []
    collapse_trend_history: dict[str, dict[str, list[float]]] = {
        "by_stratum": {},
        "by_ptm_type": {},
        "by_negative_tier": {},
    }
    _COLLAPSE_TREND_METRIC = {
        "by_stratum": "mean_concentration_ratio",
        "by_ptm_type": "mean_concentration_ratio",
        "by_negative_tier": "n_latents_shortcut_suspect",
    }

    # Rolling data-wait vs. compute time, reset every log interval — tells us whether the
    # DataLoader (num_workers=0, so no background prefetch) or the GPU forward/backward is
    # actually the per-step bottleneck, before assuming more GPUs would help.
    data_wait_s_total = 0.0
    compute_s_total = 0.0
    steps_since_timing_log = 0

    while step < config.total_steps:
        train_dataset.set_epoch(epoch)
        batch_wait_start = time.perf_counter()
        for batch in train_loader:
            data_wait_s_total += time.perf_counter() - batch_wait_start
            if step >= config.total_steps:
                break
            compute_start = time.perf_counter()
            batch, residue_codes = _unpack(batch, device)
            dead_latent_mask = tokens_since_fired > config.dead_latent_window_tokens

            with torch.autocast(
                device_type=device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None
            ):
                out = _forward(config, model, batch, dead_latent_mask, residue_codes)
                loss = _total_loss(config, model, out, step)

            optimizer.zero_grad()
            loss.backward()
            if config.grad_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm)
            # JumpReLU's tanh+pre-act loss deliberately leaves decoder norm unconstrained (it's
            # folded into the loss as a trained per-latent importance term — see _total_loss) —
            # both the unit-norm constraint and its paired gradient-projection trick would fight
            # that directly, so both are skipped for this architecture only.
            if config.sae_type != "jumprelu":
                model.remove_decoder_gradient_parallel_component_()
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            # Captured right before the unit-norm constraint is reapplied: since every prior
            # step ended at norm 1, this mean is exactly how far this step's update pushed
            # decoder directions away from unit norm — a cheap per-step stability signal.
            decoder_pre_norm_mean = model.W_dec.norm(dim=-1).mean().item()
            if config.sae_type != "jumprelu":
                model.normalize_decoder_()

            fired = out.latents.detach().gt(0).any(dim=0)
            tokens_since_fired += batch.shape[0]
            tokens_since_fired[fired] = 0.0

            if device.type == "cuda":
                torch.cuda.synchronize()
            compute_s_total += time.perf_counter() - compute_start
            steps_since_timing_log += 1

            step += 1

            if step % max(1, config.eval_interval_steps // 10) == 0:
                dead_frac = (
                    (tokens_since_fired > config.dead_latent_window_tokens).float().mean().item()
                )
                arch_metrics = _architecture_specific_metrics(config, model, out)
                data_wait_ms = 1000 * data_wait_s_total / steps_since_timing_log
                compute_ms = 1000 * compute_s_total / steps_since_timing_log
                # Same recent window as data_wait/compute above (reset every log tick) rather
                # than a whole-run average, so this reacts to real speed changes — e.g. once
                # JumpReLU's LR warmup ends — instead of smoothing over the entire run.
                step_time_s = (data_wait_s_total + compute_s_total) / steps_since_timing_log
                tokens_per_sec = config.batch_size / step_time_s
                eta_seconds = (config.total_steps - step) * step_time_s
                peaks = _peak_memory_gb(device)
                pm.render_card(
                    f"[SAE Training] {config.sae_type}",
                    [
                        f"step {step}/{config.total_steps}",
                        f"loss={loss.item():.4f}  mse={out.mse_loss.item():.4f}  l0={out.l0.item():.1f}",
                        f"dead={dead_frac:.1%}  decoder_pre_norm={decoder_pre_norm_mean:.3f}",
                        f"data_wait={data_wait_ms:.1f}ms/step  compute={compute_ms:.1f}ms/step",
                        f"{tokens_per_sec:.0f} tok/s  ETA {_format_duration(eta_seconds)}",
                        *([f"{k}={v:.4f}" for k, v in arch_metrics.items()] if arch_metrics else []),
                        pm.get_vram_telemetry(),
                        "peak: "
                        + (f"VRAM reserved {peaks['vram_reserved_peak_gb']:.2f} GB / allocated {peaks['vram_allocated_peak_gb']:.2f} GB  " if device.type == "cuda" else "")
                        + f"host RAM {peaks['host_ram_peak_gb']:.1f} GB",
                    ],
                )
                train_metrics = (
                    {
                        "train/loss": loss.item(),
                        "train/mse": out.mse_loss.item(),
                        "train/l0": out.l0.item(),
                        "train/dead_latent_fraction": dead_frac,
                        "train/decoder_pre_norm_mean": decoder_pre_norm_mean,
                        "train/data_wait_ms": data_wait_ms,
                        "train/compute_ms": compute_ms,
                        "train/tokens_per_sec": tokens_per_sec,
                        "train/eta_seconds": eta_seconds,
                    }
                    | {f"train/{k}": v for k, v in arch_metrics.items()}
                    | {f"train/{k}": v for k, v in peaks.items()}
                )
                _append_metrics(metrics_path, train_metrics, step)
                if wandb_run is not None:
                    wandb_run.log(train_metrics, step=step)
                data_wait_s_total = 0.0
                compute_s_total = 0.0
                steps_since_timing_log = 0

            batch_wait_start = time.perf_counter()

            if step % config.eval_interval_steps == 0 or step == config.total_steps:
                eval_stats, alive_mask = _evaluate(model, val_loader, config, device)
                dead_frac = (
                    (tokens_since_fired > config.dead_latent_window_tokens).float().mean().item()
                )
                # Overlap with the previous eval's alive-latent set: 1.0 once the feature basis
                # has stopped reorganizing, expected to be lower earlier in training.
                if prev_alive_mask is not None:
                    union = (alive_mask | prev_alive_mask).sum().item()
                    alive_jaccard = (
                        (alive_mask & prev_alive_mask).sum().item() / union if union > 0 else 1.0
                    )
                else:
                    alive_jaccard = None
                prev_alive_mask = alive_mask

                pm.render_card(
                    f"[SAE Training] {config.sae_type} — eval @ step {step}",
                    [
                        f"val_mse={eval_stats['mse']:.4f}  explained_variance={eval_stats['explained_variance']:.1%}",
                        f"mean_l0={eval_stats['mean_l0']:.1f}  dead_latent_fraction={dead_frac:.1%}",
                        f"never_fired_on_val={eval_stats['never_fired_fraction']:.1%}  decoder_pairwise_cosine={eval_stats['decoder_pairwise_cosine']:.4f}",
                        f"cosine_sim: mean={eval_stats['cosine_sim_mean']:.3f}  p10={eval_stats['cosine_sim_p10']:.3f}",
                        f"alive_latent_jaccard={'n/a' if alive_jaccard is None else f'{alive_jaccard:.1%}'}",
                    ],
                )
                density_counts = eval_stats.pop("feature_density_histogram")
                val_metrics = (
                    {f"val/{k}": v for k, v in eval_stats.items()}
                    | {"val/dead_latent_fraction": dead_frac}
                    | ({"val/alive_latent_jaccard": alive_jaccard} if alive_jaccard is not None else {})
                )
                if train_sample_batches is not None:
                    sample_stats, _ = _evaluate(model, train_sample_batches, config, device)
                    val_metrics |= {f"train_sample/{k}": sample_stats[k] for k in ("mse", "explained_variance", "cosine_sim_mean")}
                    pm.print(f"  train_sample: explained_variance={sample_stats['explained_variance']:.1%}  (val {eval_stats['explained_variance']:.1%})")
                _append_metrics(metrics_path, val_metrics, step)
                if wandb_run is not None:
                    # feature_density_histogram's bin counts came back as a plain list from
                    # _StreamingEvalStats (kept wandb-free); wrap it in wandb.Histogram here, at
                    # the one call site that already depends on wandb, so the W&B UI renders it
                    # as an evolving histogram panel instead of an opaque array-valued scalar.
                    # Bin edges are log10-spaced over (1e-12, 1] to match torch.histc's args above.
                    density_edges = torch.linspace(-12.0, 0.0, steps=len(density_counts) + 1).tolist()
                    wandb_run.log(
                        val_metrics
                        | {"val/feature_density_histogram": wandb.Histogram(np_histogram=(density_counts, density_edges))},
                        step=step,
                    )

                model.save_pretrained(checkpoint_dir / "latest")
                _save_resume_state(
                    checkpoint_dir / "latest",
                    step,
                    epoch,
                    optimizer,
                    scheduler,
                    tokens_since_fired,
                    best_val_mse,
                    wandb_run.id if wandb_run is not None else None,
                )
                if wandb_run is not None:
                    # Logged every eval interval (not just at the very end) so the cloud copy
                    # is always resume-ready — precisely when a Kaggle session might die.
                    _log_checkpoint_artifact(wandb_run, checkpoint_dir / "latest", config.sae_type, "latest")
                if config.save_all_checkpoints:
                    model.save_pretrained(checkpoint_dir / f"step_{step}")
                if eval_stats["mse"] < best_val_mse:
                    best_val_mse = eval_stats["mse"]
                    model.save_pretrained(checkpoint_dir / "best")
                    if wandb_run is not None:
                        _log_checkpoint_artifact(wandb_run, checkpoint_dir / "best", config.sae_type, "best")
                    pm.print(f"  New best checkpoint saved (val_mse={best_val_mse:.4f})")

            if (collapse_labels is not None or residue_dominance_sequences is not None) and (
                step % config.collapse_check_interval_steps == 0 or step == config.total_steps
            ):
                pm.print(f"\n  [interpretability check @ step {step}] (discovery_val only)")

            if collapse_labels is not None and (
                step % config.collapse_check_interval_steps == 0 or step == config.total_steps
            ):
                collapse_stats = run_ptm_concentration_check(model, collapse_labels, config, device)
                for stratum, stratum_stats in collapse_stats["by_stratum"].items():
                    pm.print(
                        f"    by_stratum/{stratum}: mean_concentration_ratio="
                        f"{stratum_stats['mean_concentration_ratio']:.2f}  "
                        f"n_latents_above_2x_baseline={stratum_stats['n_latents_above_2x_baseline']:.0f}"
                        f" / n_active_latents={stratum_stats['n_active_latents']:.0f}"
                    )
                for pair_key, pair_stats in collapse_stats["by_ptm_type"].items():
                    pm.print(
                        f"    by_ptm_type/{pair_key}: mean_concentration_ratio="
                        f"{pair_stats['mean_concentration_ratio']:.2f}  "
                        f"best_latent_ratio={pair_stats['best_latent_ratio']:.2f}  "
                        f"n_latents_near_best={pair_stats['n_latents_near_best']:.0f}"
                    )
                for stratum, negtier_stats in collapse_stats["by_negative_tier"].items():
                    pm.print(
                        f"    by_negative_tier/{stratum}: "
                        f"n_latents_shortcut_suspect={negtier_stats['n_latents_shortcut_suspect']:.0f}"
                    )
                # The wandb side below logs a table and line plots; the local file gets the flat scalars.
                _append_metrics(
                    metrics_path,
                    {
                        f"collapse_check/{section}/{key}/{metric}": value
                        for section, section_stats in collapse_stats.items()
                        for key, key_stats in section_stats.items()
                        for metric, value in key_stats.items()
                    },
                    step,
                )
                if wandb_run is not None:
                    collapse_check_steps.append(step)
                    # Tidy long-format table: sortable/filterable across every section/key/metric
                    # at once, instead of scattered across dozens of dynamically-named panels.
                    summary_table = wandb.Table(columns=["section", "key", "metric", "value"])
                    log_payload = {}
                    for section, section_stats in collapse_stats.items():
                        history = collapse_trend_history[section]
                        trend_metric = _COLLAPSE_TREND_METRIC[section]
                        for key, key_stats in section_stats.items():
                            for metric, value in key_stats.items():
                                summary_table.add_data(section, key, metric, value)
                            history.setdefault(key, []).append(key_stats[trend_metric])
                        if history:
                            log_payload[f"collapse_check/{section}_trend"] = wandb.plot.line_series(
                                xs=collapse_check_steps,
                                ys=list(history.values()),
                                keys=list(history.keys()),
                                title=f"{section} — {trend_metric}",
                                xname="step",
                            )
                    log_payload["collapse_check/summary"] = summary_table
                    wandb_run.log(log_payload, step=step)

            if residue_dominance_sequences is not None and (
                step % config.collapse_check_interval_steps == 0 or step == config.total_steps
            ):
                dominance_stats = run_residue_dominance_check(
                    model,
                    residue_dominance_sequences,
                    config,
                    device,
                    config.residue_dominance_top_k,
                    config.residue_dominance_threshold,
                )
                pm.print(
                    f"    residue_dominance: collapse_rate_alive={dominance_stats['collapse_rate_alive']:.1%}"
                    f" (chance {dominance_stats['chance_rate']:.2%}) / n_alive={dominance_stats['n_alive']:.0f}"
                    f" of {dominance_stats['n_latents']:.0f}"
                )
                dominance_metrics = {f"residue_dominance/{k}": v for k, v in dominance_stats.items()}
                _append_metrics(metrics_path, dominance_metrics, step)
                if wandb_run is not None:
                    wandb_run.log(dominance_metrics, step=step)

        epoch += 1

    if wandb_run is not None:
        wandb_run.finish()

    pm.print(f"\n[SAE Training] Finished at step {step}. Checkpoints in {checkpoint_dir}")
    return {
        "final_step": step,
        "best_val_mse": best_val_mse,
        "checkpoint_dir": str(checkpoint_dir),
    } | _peak_memory_gb(device)


def main():
    runtime.ensure_utf8_output()
    parser = argparse.ArgumentParser(
        description="Train a baseline SAE (TopK, JumpReLU, BatchTopK, or Gated)"
    )
    parser.add_argument("--config", type=str, required=True, help="Path to training YAML config")
    parser.add_argument(
        "--resume-from",
        type=str,
        default=None,
        help="Path to a previous run's checkpoint_dir root, overriding config.resume_from — "
        "keeps one YAML config reusable for both a fresh and a resumed invocation.",
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default=None,
        help="Directory that relative cache_dir/corpus_dir/checkpoint_dir/resume_from hang off "
        "(default: $PTM_SAE_DATA_ROOT, else the platform's writable area, else the repo root).",
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override a config field, repeatable (e.g. --set total_steps=2000 --set wandb.enabled=false).",
    )
    args = parser.parse_args()

    cfg = SAETrainingConfig.from_yaml(args.config)
    if args.resume_from is not None:
        cfg = cfg.model_copy(update={"resume_from": args.resume_from})
    cfg = cfg.with_overrides(args.overrides).with_data_root(args.data_root)
    run_sae_training(cfg)


if __name__ == "__main__":
    main()
