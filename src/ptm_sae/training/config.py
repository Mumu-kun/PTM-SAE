"""Configuration schema for baseline SAE training runs."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

from ptm_sae.runtime import anchor_path, resolve_data_root
from ptm_sae.training.dataset import AA_TO_INDEX, NUM_RESIDUE_CLASSES


class WandbConfig(BaseModel):
    """Optional Weights & Biases logging, disabled unless explicitly turned on."""

    enabled: bool = False
    project: str = "ptm-sae"
    run_name: str | None = None
    # Runs sharing a group are compared side by side in W&B (the sweep launcher sets it).
    group: str | None = None
    # Lets runs be filtered later (wandb.Api().runs(project, filters={"tags": ...})).
    tags: list[str] = Field(default_factory=list)


class SAETrainingConfig(BaseModel):
    """Unified configuration for a single baseline SAE training run (one architecture, one
    hyperparameter combination — e.g. TopK k=32 width=4096). One YAML file per run."""

    # Architecture
    sae_type: Literal["topk", "jumprelu", "batchtopk", "gated", "stratified_topk", "block_topk"] = "topk"
    d_in: int = 1280
    d_hidden: int = 4096
    k: int = 32  # TopK / BatchTopK only
    bandwidth: float = 2.0  # JumpReLU only (Anthropic 2025 tanh+pre-act recipe's STE bandwidth)
    init_threshold: float = 0.001  # JumpReLU only
    # JumpReLU only (Anthropic circuits update, Jan 2025: tanh+pre-act loss, replacing the
    # original L0-pseudo-count loss, which is reported to need ~2B tokens to reliably converge).
    # sparsity_coefficient has no safe default — it trades off directly against reconstruction
    # fidelity and must be swept per dataset (required if sae_type == "jumprelu").
    sparsity_coefficient: float | None = None
    sparsity_tanh_c: float = 4.0
    preact_coefficient: float = 3e-6
    l1_coefficient: float | None = None  # Gated only — required if sae_type == "gated"

    # AuxK dead-latent mitigation (TopK / BatchTopK only). None means "use that architecture's
    # own published default" (off for TopK, on at 1/32 for BatchTopK) — see TopKSAEConfig /
    # BatchTopKSAEConfig. Set explicitly here to make it an ablation parameter for either.
    auxk_coefficient: float | None = None
    k_aux: int | None = None
    threshold_ema_decay: float = 0.99  # BatchTopK only
    # Stratified TopK only: head h takes the residues spelled in head_residues[h] ("K", "ST", ...; exactly one entry is
    # "other" and takes every unlisted residue) and owns head_widths[h] latents, which must sum to d_hidden. k is the
    # number of active latents per token inside its head.
    head_residues: list[str] | None = None
    head_widths: list[int] | None = None
    # Block TopK only (see BlockTopKSAEConfig): block_widths must sum to d_hidden; shared_plus_head has one more block than
    # head_residues (block 0 is the shared one), own_plus_router has one block per head_residues entry, router_only takes no
    # head_residues. router_chosen is the number of blocks the learned router adds (own_plus_router) or picks (router_only).
    block_mode: Literal["shared_plus_head", "own_plus_router", "router_only"] | None = None
    block_widths: list[int] | None = None
    router_chosen: int | None = None

    # Optimization — no silent defaults for total_steps: corpus-size-dependent, must be set per run.
    total_steps: int
    learning_rate: float = 4e-4
    # JumpReLU only (Rajamanoharan et al., 2024). TopK trains at a constant LR (Gao et al., 2024);
    # BatchTopK/Gated default to constant too — no cited evidence yet that a schedule helps either.
    warmup_steps: int = 1000
    grad_clip_norm: float | None = None  # only needed at large scale (Gao et al., 2024)
    batch_size: int = 4096
    dtype: Literal["fp32", "bf16"] = "fp32"
    seed: int = 0  # the order of the training data (shard and row shuffling)
    # Seeds the starting weights: torch's global RNG just before the model is built, and the sample that sets b_dec and the
    # activation scale. None leaves the init to a fresh random draw per run, so the run cannot be reproduced; `seed` alone
    # never fixed it. Used to tell init-driven from data-order-driven disagreement between runs (sweeps/seed_source_split.yaml).
    init_seed: int | None = None

    # Dead-latent census (token-windowed, not step-windowed — robust to batch size changes)
    dead_latent_window_tokens: int = 500_000

    # Evaluation and checkpointing
    eval_interval_steps: int = 500
    checkpoint_dir: str = "checkpoints/run"
    save_all_checkpoints: bool = False
    # Path to a PREVIOUS run's checkpoint_dir root (its latest/ subfolder, weights + optimizer +
    # step + wandb_run_id, is what actually gets read) to resume from. Deliberately distinct from
    # this run's own checkpoint_dir: on Kaggle, a resumed run reads prior state from a read-only
    # attached input dataset while writing fresh checkpoints to a new writable working directory.
    resume_from: str | None = None

    # Lightweight interpretability diagnostics. Tier 2 (density histogram, cosine similarity,
    # alive-latent stability) is pure tensor math on the existing eval pass and always runs.
    # Tier 3 (the Residue Collapse canary) additionally joins discovery_val activations against
    # ptm_sites.jsonl and is opt-in since it's a real (if coarse) new computation, not free.
    density_histogram_bins: int = 20
    # > 0: at every eval also score a fixed sample of about this many discovery_train tokens (logged as `train_sample/*`).
    # Validation is more concentrated than training (one giant homology cluster is 18% of its tokens), so val EV cannot be
    # compared with train EV; the same code on a train sample separates overfitting from that distribution difference.
    train_eval_tokens: int = 0
    enable_collapse_check: bool = False
    # None means "5x the main eval cadence" — the PTM-label join is heavier than a plain
    # reconstruction pass, so it runs less often by default.
    collapse_check_interval_steps: int | None = None

    # Residue-Dominance Gate canary (Unified_Thesis_Plan_Modular_SAE_PTM.md Phase 2 acceptance
    # metric, mirroring Member 2's M9/M16) — needs no PTM labels, only residue identity, so it's
    # cheaper than the Tier 3 checks above. Shares their reduced cadence (collapse_check_interval_steps).
    enable_residue_dominance_check: bool = False
    residue_dominance_top_k: int = 10
    residue_dominance_threshold: float = 0.7

    # Data source (mirrors ActivationPartitionDataset / SafeTensorsReader)
    cache_dir: str = "cache/activations/esm2_650m_l24"
    remote_repo_id: str | None = "mustafa-muhaimin/ptm-sae-dataset"
    remote_subpath: str | None = "activations/esm2_t33_650M_UR50D/layer_24"
    # Extraction writes one shard set per partition: train reads <cache_dir>/discovery_train and
    # validation <cache_dir>/discovery_val. False reads the older mixed layout (one manifest at the root).
    partition_folders: bool = True
    corpus_dir: str = "data/processed"
    # The corpus tables live in their own Hub dataset, separate from the (much larger) activations.
    remote_corpus_repo_id: str | None = "mustafa-muhaimin/ptm-sae-corpus"
    remote_corpus_subpath: str = "corpus"
    # Rules from train_exclusions.parquet whose flagged proteins are left out of TRAINING only (validation is
    # never filtered, so filtered and unfiltered runs are scored on the same proteins): "partner_related"
    # (Member 2's related-to-held-out list) and "site_window" (a match near a held-out PTM site). Empty = all.
    train_exclusions: list[Literal["partner_related", "site_window"]] = Field(default_factory=list)
    # LRU eviction below the full shard count guarantees re-downloading, not less disk usage:
    # every training epoch touches the entire partition in a freshly shuffled order, so any
    # shard evicted mid-epoch will simply be re-hydrated the next time that epoch's shuffle
    # reaches it. Only set this if disk genuinely cannot hold the full partition and repeated
    # downloads are an accepted tradeoff — leave it None (unlimited local retention) otherwise.
    max_cached_shards: int | None = None
    num_workers: int = 0
    shuffle_buffer_size: int = 65536
    # A training or validation partition whose activation manifest covers less than this share of its proteins fails
    # at start instead of training silently on a fraction of it. The 8M pilot configs set 0 on purpose.
    min_partition_coverage: float = 0.99
    # Fraction of the GPU's memory this process may reserve (0 < f <= 1). A cooperative cap for shared
    # GPUs: past it the run raises OOM itself instead of squeezing out the other users. None = no cap.
    gpu_memory_fraction: float | None = None

    # Logging
    wandb: WandbConfig = Field(default_factory=WandbConfig)

    def model_post_init(self, __context) -> None:
        if self.sae_type == "jumprelu" and self.sparsity_coefficient is None:
            raise ValueError(
                "sparsity_coefficient must be set explicitly for sae_type='jumprelu' — "
                "it is the reconstruction/sparsity tradeoff knob and has no safe default."
            )
        if self.sae_type == "gated" and self.l1_coefficient is None:
            raise ValueError(
                "l1_coefficient must be set explicitly for sae_type='gated' — "
                "it is the gate's L1 penalty weight and has no safe default."
            )
        if self.sae_type == "stratified_topk":
            if self.head_residues is None or self.head_widths is None:
                raise ValueError("head_residues and head_widths are required for sae_type='stratified_topk'")
            if len(self.head_residues) != len(self.head_widths):
                raise ValueError("head_residues and head_widths must have the same length (one entry per head)")
            if sum(self.head_widths) != self.d_hidden:
                raise ValueError(f"head_widths must sum to d_hidden: {sum(self.head_widths)} != {self.d_hidden}")
            if self.enable_collapse_check or self.enable_residue_dominance_check:
                raise ValueError("the collapse canaries need no per-token residue routing and are not supported for sae_type='stratified_topk' (collapse is excluded by construction)")
            self.residue_head_table()  # validates the letters
        if self.sae_type == "block_topk":
            if self.block_mode is None or self.block_widths is None:
                raise ValueError("block_mode and block_widths are required for sae_type='block_topk'")
            if sum(self.block_widths) != self.d_hidden:
                raise ValueError(f"block_widths must sum to d_hidden: {sum(self.block_widths)} != {self.d_hidden}")
            if self.block_mode != "shared_plus_head" and self.router_chosen is None:
                raise ValueError(f"router_chosen is required for block_mode={self.block_mode!r}")
            if self.block_mode == "router_only":
                if self.head_residues is not None:
                    raise ValueError("block_mode='router_only' knows no residues: leave head_residues out")
            else:
                if self.head_residues is None:
                    raise ValueError(f"head_residues is required for block_mode={self.block_mode!r}")
                n_blocks = len(self.head_residues) + (self.block_mode == "shared_plus_head")
                if len(self.block_widths) != n_blocks:
                    raise ValueError(f"block_mode={self.block_mode!r} with {len(self.head_residues)} heads needs {n_blocks} block_widths, got {len(self.block_widths)}")
                self.residue_head_table()  # validates the letters
            if self.enable_collapse_check or self.enable_residue_dominance_check:
                raise ValueError("the collapse canaries are not supported for sae_type='block_topk' (they score a plain model's latents)")
        if not 0 <= self.min_partition_coverage <= 1:
            raise ValueError(f"min_partition_coverage must be in [0, 1], got {self.min_partition_coverage}")
        if self.gpu_memory_fraction is not None and not 0 < self.gpu_memory_fraction <= 1:
            raise ValueError(f"gpu_memory_fraction must be in (0, 1], got {self.gpu_memory_fraction}")
        if self.collapse_check_interval_steps is None:
            self.collapse_check_interval_steps = 5 * self.eval_interval_steps

    @property
    def routes_by_residue(self) -> bool:
        """Whether the architecture reads each token's amino acid, so batches must carry residue codes."""
        return self.sae_type == "stratified_topk" or (self.sae_type == "block_topk" and self.block_mode != "router_only")

    def residue_head_table(self) -> list[int]:
        """Head index of each residue code (0..NUM_RESIDUE_CLASSES-1) for the stratified SAE."""
        if self.head_residues.count("other") != 1:
            raise ValueError("head_residues needs exactly one 'other' head, which takes every residue not listed elsewhere")
        table = [-1] * NUM_RESIDUE_CLASSES
        for head, letters in enumerate(self.head_residues):
            if letters == "other":
                continue
            for letter in letters:
                if letter not in AA_TO_INDEX:
                    raise ValueError(f"{letter!r} in head_residues is not one of the 20 amino acids")
                if table[AA_TO_INDEX[letter]] != -1:
                    raise ValueError(f"{letter!r} is listed twice in head_residues")
                table[AA_TO_INDEX[letter]] = head
        other = self.head_residues.index("other")
        return [other if head == -1 else head for head in table]

    @classmethod
    def from_yaml(cls, yaml_path: str | Path) -> "SAETrainingConfig":
        """Load configuration from a YAML file."""
        with open(yaml_path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return cls(**data)

    def with_data_root(self, root: str | Path | None = None) -> "SAETrainingConfig":
        """Copy with every on-disk path anchored under `root` (default: `resolve_data_root()`),
        so one YAML with relative paths runs unchanged on a local PC, a remote GPU box with a big
        data disk, Kaggle, or Colab. Absolute paths are left as-is."""
        root = root or resolve_data_root()
        anchored = {
            field: anchor_path(getattr(self, field), root)
            for field in ("cache_dir", "checkpoint_dir", "corpus_dir")
        }
        if self.resume_from is not None:
            anchored["resume_from"] = anchor_path(self.resume_from, root)
        return self.model_copy(update=anchored)

    def with_overrides(self, overrides: list[str]) -> "SAETrainingConfig":
        """Copy with `key=value` overrides applied (values parsed as YAML scalars, nested keys
        dotted: `wandb.enabled=false`), re-validated as a whole."""
        data = self.model_dump()
        for item in overrides:
            key, sep, raw = item.partition("=")
            if not sep:
                raise ValueError(f"Override {item!r} must look like key=value.")
            *parents, leaf = key.split(".")
            target = data
            for parent in parents:
                target = target.get(parent) if isinstance(target, dict) else None
            if not isinstance(target, dict) or leaf not in target:
                raise ValueError(f"Unknown config key in override: {key!r}.")
            target[leaf] = yaml.safe_load(raw)

        # Re-derive the cadence that model_post_init defaults from eval_interval_steps.
        keys = {item.partition("=")[0] for item in overrides}
        if "eval_interval_steps" in keys and "collapse_check_interval_steps" not in keys:
            data["collapse_check_interval_steps"] = None
        return type(self).model_validate(data)
