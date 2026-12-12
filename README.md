# PTM Modular SAE Engine

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![Architecture: PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Toolchain: uv](https://img.shields.io/badge/toolchain-uv-blueviolet.svg)](https://github.com/astral-sh/uv)
[![Code Style: AGENTS.md](https://img.shields.io/badge/code%20style-AGENTS.md-success.svg)](AGENTS.md)

Modular Sparse Autoencoders (SAEs) for Post-Translational Modification (PTM) Mechanistic Interpretability in Protein Language Models (ESM-2). Part of the BUET Undergraduate Thesis (*Member 1 Workstream: Activation Engine & Pipeline Infrastructure*).

---

## Architecture Overview

```
[Raw Sources: UniProt & CPLM] 
            │
            ▼
 ┌────────────────────────────────────────────────────────┐
 │ Stage 1 & 2: Ingestion, Invariant Check & Partitioning │
 │  • Coordinate invariant: seq[pos - 1] == site.residue  │
 │  • HiGHS MILP homology-cluster partitioning around     │
 │    the partner's held-out set (rebuilt 2026-12):       │
 │    - discovery_train (12,946 proteins, 5.25M tokens)   │
 │    - discovery_val   (1,718 proteins, 0.75M tokens)    │
 │    - held_out        (3,390 proteins, partner's test)  │
 └────────────────────────────┬───────────────────────────┘
                              │
                              ▼
 ┌────────────────────────────────────────────────────────┐
 │ Stage 3: ESM-2 Activation Extraction & SafeTensors     │
 │  • Multi-GPU data-parallel extraction (DDP / DP)       │
 │  • Token-level sharding (SafeTensors, 64 MB blocks)    │
 │  • Auxiliary sequence context (mean-pooled embeddings) │
 └────────────────────────────┬───────────────────────────┘
                              │
                              ▼
 ┌────────────────────────────────────────────────────────┐
 │ Stage 4 & 5: Hugging Face Hub Sync & Readback Sanity   │
 │  • Zero-knowledge token resolution cascade             │
 │  • Exponential backoff upload with SHA-256 integrity   │
 │  • Zero-copy memory-mapped readback verification       │
 └────────────────────────────────────────────────────────┘
```

---

## Directory Structure

```
ptm-sae-engine/
├── configs/        # Extraction (dev_8m, colab_650m) and SAE training YAMLs (TopK, BatchTopK, Gated, JumpReLU)
├── data/
│   ├── sample.fasta, acquisition_manifest.json   # bundled sample; SHA-256 provenance of the raw sources
│   └── processed*/ # corpus tables (git-ignored; hydrated from the Hub)
├── docs/           # adr/, research/ (thesis-journal.md is the running decision log), train-box-usage.md
├── notebooks/      # kaggle_pipeline (extraction), train_sae and train_sae_k_probe, diagnose_activations
├── proposal/       # thesis plans and grant paperwork (not synced to the GPU box)
├── scripts/        # hand-run tools: remote_box, kaggle_run, verify_notebooks, analysis (see "Analysing results")
├── src/ptm_sae/
│   ├── config.py, runtime.py, pipeline.py   # configuration, platform/secrets helpers, lifecycle runner
│   ├── corpus/     # verify, re-split (also around an external hold-out), upload; the build is on branch archive/corpus-build
│   ├── data/       # ingestion, MILP splitter, Hub sync
│   ├── extraction/ # ESM-2 extractor, SafeTensors sharder, Hub sync, reader
│   ├── models/     # SAE architectures
│   ├── training/   # config, batch-level data loader, train loop, sweeps, collapse canaries
│   └── analysis/   # diagnostics and W&B readers
├── sweeps/         # sweep specs (see sweeps/README.md); run outputs are git-ignored
└── tests/
```

---

## Dataset Ingestion & 3-Way Homology Partition

1. **UniProtKB/Swiss-Prot Human Proteome**: Reviewed canonical sequences ($L \le 1022$ AA, 18,129 proteins, ~7.47M tokens).
2. **CPLM 4.0 Human PTMs**: 298,634 experimental/curated lysine modification events (ubiquitin, acetylation, succinylation, etc.).
3. **UniProt Curated Features**: Glycosylation, phosphorylation, methylation, and lipidation features.
4. **Sequence Invariant Enforcement**: Every site coordinate is checked against the canonical FASTA sequence (`sequence[pos - 1] == site.residue`). Isoform drift or coordinate mismatches are logged to `mismatch_audit.tsv`.
5. **Joint 3-Way Cluster Partition** (`ptm_sae.data.splitting`, method in `docs/thesis-meeting-split-strategy.md`): CD-HIT@40% clusters are assigned whole, by one MILP + local-search solve, so the partitions match on tokens, sites per PTM type, residues per stratum, cluster-size mix and labelled-protein share. Since 2026-12 the split is rebuilt around Member 2's held-out set, which stays exactly as they have it (decisions D15 to D20 in `docs/research/thesis-journal.md`):
   - `discovery_train` (12,946 proteins, 5.25M tokens): unsupervised SAE dictionary learning.
   - `discovery_val` (1,718 proteins, 0.75M tokens): hyperparameter tuning, early stopping, the collapse canaries; never filtered.
   - `held_out` (3,390 proteins): the final test set, reserved for Member 2.
   - `excluded` (74 proteins that share a homology group with the held-out set): used nowhere.
   - Optional training-time filter: `train_exclusions: [partner_related]` in the training config drops the training proteins on the partner's exclusion list (2,100 of 12,946); the list is `train_exclusions.parquet`, built by `scripts/build_train_exclusions.py`.
   - Rebuild a split without re-clustering: `uv run python -m ptm_sae.corpus.pipeline` (add `--skip-audit` where `cd-hit-2d` is unavailable; `--external-split` pins another party's held-out set).
6. **Where the data lives (Hugging Face Hub):** corpus tables in `mustafa-muhaimin/ptm-sae-corpus` under `corpus_v2/`; activations in `mustafa-muhaimin/ptm-sae-dataset` under `activations/esm2_t33_650M_UR50D/layer_24_flat_v2/`, one flat pool of all 14,738 discovery proteins with a single manifest (partitions come from the corpus table, not from shard folders). The older `corpus/` and `layer_24/` hold the superseded split.

> The code that built the corpus (steps 1-4: raw-source acquisition, label cascade, CD-HIT clustering) is archived on the git branch `archive/corpus-build`; the published corpus lives at the Hub dataset `mustafa-muhaimin/ptm-sae-corpus`. See `src/ptm_sae/corpus/README.md` for how to restore it.

---

## Quickstart

### 1. Installation

Requires Python 3.10+ and [uv](https://github.com/astral-sh/uv).

```bash
# Clone the repository
git clone https://github.com/your-org/ptm-sae-engine.git
cd ptm-sae-engine

# Sync dependencies in virtual environment
uv sync --extra dev
```

### 2. Run Test Suite

```bash
uv run pytest tests/ -v
```

### 3. Run Pipeline Locally (Sample Mode)

```bash
# Fast sanity run on bundled sample.fasta and ESM-2 8M
uv run python -m ptm_sae.pipeline --config configs/dev_8m.yaml --sample-only
```

### 4. Extract Activations for the Published Corpus

```bash
# Reads the published corpus tables, extracts activations, syncs them to your Hub repo and verifies the readback:
uv run python -m ptm_sae.pipeline \
    --config configs/colab_650m.yaml \
    --remote-repo "your-hf-username/ptm-activations"
```

---

## Running Remotely (GPU box, Kaggle, Colab)

**Which platform:** a run uses **one** platform, never both. Prefer the GPU box; use Kaggle only when the box is unavailable (Colab only if you need a GPU Kaggle cannot offer). The notebooks and CLIs behave identically on all of them, so switching is a matter of where you start the run. Runs do not hand off mid-way unless checkpoints are pushed to the Hub; otherwise restart on the other platform.

The same code and YAML configs run everywhere. Code lives in git (`main`); data and checkpoints live under a **data root** that relative config paths hang off: `$PTM_SAE_DATA_ROOT`, else `/kaggle/working` on Kaggle, else the repo root.

**Kaggle / Colab:** open [notebooks/kaggle_pipeline.ipynb](notebooks/kaggle_pipeline.ipynb) (corpus + activation extraction) or [notebooks/train_sae.ipynb](notebooks/train_sae.ipynb) (SAE training). The first cells clone the repo, install the dependencies declared in `pyproject.toml`, and discover secrets (`HF_TOKEN`, `WANDB_API_KEY`, `GH_TOKEN`) from the platform's secret store.

**The lab GPU box** is shared; drive it from this PC with `scripts/remote_box.py` (sync, guarded runs, results) and read [docs/train-box-usage.md](docs/train-box-usage.md) first.

**Persistent Linux GPU box:**

```bash
git clone https://github.com/Mumu-kun/PTM-SAE.git && cd PTM-SAE   # any folder name works
uv sync --extra notebook                      # locked env; keeps the CUDA torch build
export PTM_SAE_DATA_ROOT=/path/to/big/disk    # optional: where cache/, checkpoints/ go

# Pre-download over the (possibly slow) link before training; resumable and idempotent.
# Activations come from ptm-sae-dataset, corpus tables from ptm-sae-corpus (both set in the YAML)
uv run python -m ptm_sae.data.sync --config configs/train_topk_baseline.yaml
uv run python -m ptm_sae.data.sync --config ... --verify   # re-hash local files, repair bad ones
uv run python -m ptm_sae.data.sync --config ... --force    # re-download everything selected

# Train headless (survives a dropped connection) ...
tmux new -s sae
uv run python -m ptm_sae.training.train --config configs/train_topk_baseline.yaml --set total_steps=2000

# ... or drive it from a notebook on your PC through an SSH tunnel
uv run jupyter lab --no-browser --port 8888
ssh -C -o ServerAliveInterval=30 -L 8888:localhost:8888 user@remote   # on your PC
```

The notebooks fast-forward an existing checkout (`git pull --ff-only --autostash`) and never force-reset it; restart the kernel after a pull that changed `src/`.

### Notebooks that survive silly errors

Both notebooks are built so one failing cell cannot throw away a long run (the point on Kaggle, where an unhandled error ends the version):

- Every stage runs inside `with state.cell("name"):` ([ptm_sae.runtime](src/ptm_sae/runtime.py)). A failure is printed, recorded in `run_state.json` (data root) and the notebook continues; cells that depend on it skip with a reason.
- Long jobs (corpus build, extraction, training) run as logged subprocesses (`logs/*.log` in the data root); their exit code is checked, never raised, so a crash or out-of-memory kill cannot take the notebook or its outputs down.
- A preflight cell reports every environment problem at once (GPU, disk, internet, secrets by name, `cd-hit`) and degrades softly where safe (no `WANDB_API_KEY` -> W&B off).
- The last cell always prints which cells completed and which files can be salvaged, even after failures.
- `PTM_SAE_MODE=smoke` runs the whole notebook on tiny/mock data in minutes; `real` is the full run. `PTM_SAE_PULL=0` stops the setup cell from fast-forwarding the checkout. Verify a notebook in smoke mode on the platform you will use before a long run.
- The corpus notebook publishes to the Hub only after a verification cell passes (balance, homology audit, headline bars) and only when `PUBLISH` is on.

### Verifying notebooks after code changes

Unit tests cannot tell whether a notebook still runs on a platform (e.g. the install cell upgrading a package the kernel already imported only fails on Kaggle). After changing anything the notebooks depend on, run the smoke verification; it fingerprints `notebooks/`, `src/ptm_sae/`, `configs/` and `pyproject.toml` and re-runs only when they changed:

```bash
uv run --extra verify python scripts/verify_notebooks.py status                       # verified for the current code?
uv run --extra verify python scripts/verify_notebooks.py run --target local  --if-changed   # headless, this machine
uv run --extra verify python scripts/verify_notebooks.py run --target kaggle --if-changed   # live Kaggle kernel via kgz
```

The `kaggle` target syncs the working tree to your live Kaggle kernel, restarts it and executes the cells in order, stopping at the first uncaught error exactly as a Kaggle "Save & Run All" would, then checks `run_state.json`. The kernel URL is a credential: put it in `~/.kaggle_kernel_url` yourself (`read -s KURL`, paste at the hidden prompt, `printf '%s' "$KURL" > ~/.kaggle_kernel_url`) and never paste it anywhere else. Only after both targets pass, start a committed Kaggle run:

```bash
uv run --extra kaggle python scripts/kaggle_run.py push notebooks/kaggle_pipeline.ipynb --slug ptm-sae-corpus-build --mode real
uv run --extra kaggle python scripts/kaggle_run.py status --slug ptm-sae-corpus-build
uv run --extra kaggle python scripts/kaggle_run.py output --slug ptm-sae-corpus-build --out runs/corpus
```

A pushed notebook gets its code by cloning `main` from GitHub (push first), and its secrets (`HF_TOKEN`, `WANDB_API_KEY`, `GH_TOKEN`) must be attached to the notebook once in the Kaggle UI (Add-ons -> Secrets).

### Concurrent runs: sweeps and ablations

An SAE needs far less than a GPU, so several training runs can share one card; the limits are CPU/data loading, RAM and, on Kaggle, the weekly GPU quota. Describe a sweep in YAML ([sweeps/example.yaml](sweeps/example.yaml)) and launch it:

```bash
uv run python -m ptm_sae.training.sweep --spec sweeps/example.yaml --dry-run      # preview the commands
uv run python -m ptm_sae.training.sweep --spec sweeps/example.yaml --max-parallel 3 [--gpus 0,1]
# choose --max-parallel from a measurement, not a guess:
uv run python -m ptm_sae.training.sweep --benchmark --config configs/train_topk_baseline.yaml --levels 1,2,4
```

Each run gets its own checkpoint directory and W&B name/group/tags; a failed run is recorded and the others continue; re-launching resumes (finished runs skipped, interrupted ones continue from `latest/`); the end of the run prints a table of status, val MSE, explained variance, dead-latent fraction and throughput per run.

### Analysing results

Hand-run scripts, each documented in its own docstring: `scripts/analyze_checkpoints.py` (collapse, PTM selectivity, seed stability of trained SAEs), `scripts/linear_probe.py` (linear-probe ceiling and sequence-window baseline per PTM type), `scripts/crosstalk_residual_test.py` (is there pairwise structure left in a SAE residual), `scripts/diagnose_activations.py` (spectrum of the raw activations), `scripts/promote_checkpoint.py` (publish a chosen checkpoint). The running record of decisions and findings is [docs/research/thesis-journal.md](docs/research/thesis-journal.md).

---

## Coding Standards

This repository strictly adheres to [AGENTS.md](AGENTS.md):
- **Locality**: Cohesive procedures are kept in single linear pipelines without artificial subfunctions.
- **Flat Indentation**: Early guard clauses keep the primary execution path at indentation level 1.
- **Table-Driven Logic**: Lookups use compact, aligned tuples and mappings.
- **Verification First**: Every commit is verified against the full test suite (`uv run pytest tests/ -v`).
