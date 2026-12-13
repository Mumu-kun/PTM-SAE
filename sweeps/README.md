# Sweep specs

A spec names a base training config plus a list of runs (`uv run python -m ptm_sae.training.sweep --spec sweeps/<spec>.yaml`; see the main README, "Concurrent runs"). Run outputs go to `sweeps/<group>/` and are git-ignored; `remote_box.py sync` leaves them alone. The hypotheses of each spec are written in its header before any result.

| Spec | Question | Data it ran on | Where the result is |
|---|---|---|---|
| `example.yaml` | Template for a new spec | none | none |
| `topk_lr_probe.yaml` | Which learning rate (stage 0) | old split | `docs/research/topk-stage0-lr-probe.md` |
| `topk_k_probe.yaml` | Explained variance against k (stage 0.5) | old split | `docs/research/topk-stage0-k-probe.md` |
| `topk_canary_read.yaml` | Collapse against k, seed noise (stage 0.75) | old split | `docs/research/topk-stage0-canary-read.md` |
| `topk_width10240.yaml` | Capacity control: width 10,240 (stage 0.8) | old split (Kaggle) | journal, finding on the width-10,240 control |
| `topk_filter_pair.yaml` | What does the partner's exclusion filter cost? | rebuilt split, flat pool (box) | journal, finding on the paired filter run |
| `topk_baseline_long.yaml` | Converged TopK baselines, 24,000 steps | rebuilt split, flat pool (box) | journal, once finished |
| `seed_source_split.yaml` | Does the init or the data order make two runs disagree? (five runs, `init_seed` against `seed`) | rebuilt split, flat pool; PARKED (24,000 steps, box only) | journal O26(e), once finished |

**Data defaults changed on 2026-12-11.** The base training configs now read the rebuilt split and the flat pool (`layer_24_flat_v2`, `corpus_v2`). The four older specs ran on the old split; re-running them as they are reproduces new-data results, not the old numbers. To reproduce an old run, add:

```
--set cache_dir=cache/activations/esm2_650m_l24 --set partition_folders=true \
--set remote_subpath=activations/esm2_t33_650M_UR50D/layer_24 \
--set corpus_dir=data/processed --set remote_corpus_subpath=corpus
```

**On the GPU box:** launch with `exec --tmux NAME --ram 40` (the guarded default of 16 GB kills several runs that share the 15 GB mapped pool) and add `--set gpu_memory_fraction=0.2` so the card is shared (details: `docs/train-box-usage.md`).
