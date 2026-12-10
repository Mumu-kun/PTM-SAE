# Stage 0.75: TopK canary read (collapse versus k, noise floor, checkpoint analysis)

Written for Member 1 (architecture and training). It records why stage 0.75 was run, what it measured, what it shows and what to do next.
Design context: `docs/research/topk-sweep-design.md`; previous stages: `topk-stage0-lr-probe.md`, `topk-stage0-k-probe.md`; goals: `project-goals.md`.
Spec: `sweeps/topk_canary_read.yaml`. Notebook: `notebooks/train_sae.ipynb` (sweep mode). wandb group: `topk_canary_read`.
Post-hoc analysis: `scripts/analyze_checkpoints.py` (results in `runs/diagnosis/checkpoint_analysis.json`, on half of the validation proteins).

## 1. Premise

Stages 0 and 0.5 measured fidelity only; every run had the collapse canaries off, so nothing yet said anything about the thesis variable. Stage 0.75 repeats the k probe with the canaries on to take a first reading, and measures the seed noise so later differences can be judged.

Hypotheses, fixed before the run (alive collapse rate = `residue_dominance/collapse_rate_alive`: the share of latents with at least 7 of their 10 strongest `discovery_val` activations on one amino acid):

| | Hypothesis | Prediction | Refuted or uninformative if |
|---|---|---|---|
| H-A1 | Low k merges residue identity with context, so collapse falls as k rises | Collapse falls from k = 32 to 512 | Flat or rising |
| H-A2 | Collapse is not just a sparsity-setting artefact | Stays above the 25% target at every k | Some k is below 25% |
| H-A3 | Seed noise is smaller than the effect of k | Range over 3 seeds at k = 128 is smaller than the change across k | Noise as large as the effect |
| H-A4 | The canary measures something | Clearly above its chance rate, not pinned at 0 or 100% | At chance or saturated |

**Protocol.** TopK SAE, width 4,096, learning rate 4e-4, 3,000 steps, k in {32, 64, 128, 256, 512}, plus seeds 1 and 2 at k = 128; collapse checks at steps 1,000, 2,000 and 3,000; a fixed sample of 100k `discovery_train` tokens scored beside validation (`train_sample/*`). Run on Kaggle (2x T4), four at a time, in about 65 minutes. All seven runs finished.

## 2. Results

Final values at step 3,000 (W&B and `metrics.jsonl`). "Collapse" is the top-10 rule above; the last column is the PTM-concentration canary's count of latents that fire on `hard` negatives at least 80% as often as on modified residues.

| k | Val EV | Train-sample EV | Collapse at 50 / 70 / 90% | Shortcut-suspect latents |
|---|---|---|---|---|
| 32 | 58.3% | 62.4% | 28.9 / 14.1 / 8.5% | 518 |
| 64 | 62.0% | 65.8% | 29.6 / 14.7 / 8.0% | 415 |
| 128 (seed 0, 1, 2) | 67.2, 68.2, 67.6% | 70.6, 70.3, 70.8% | 32.9, 32.4, 32.5 / 16.7, 16.1, 15.7 / 8.7, 8.8, 8.5% | 254, 275, 302 |
| 256 | 74.1% | 76.8% | 34.0 / 16.2 / 8.3% | 190 |
| 512 | 84.8% | 86.3% | 43.2 / 20.8 / 10.5% | 167 |

Collapse at 70% by check step (1,000, 2,000, 3,000): k = 32: 15.8, 15.3, 14.1; k = 128 seed 0: 17.9, 17.1, 16.7; k = 256: 19.1, 16.5, 16.2; k = 512: 19.3, 20.9, 20.8. The chance rate is 0.005% at every k. No latent is dead (never fired: 0) at any k.

**PTM-concentration canary** (fires on modified versus unmodified residues of the same stratum; latents with at least 20 active tokens): the mean concentration ratio is about 1.0 in every stratum (K 1.02 to 1.06 up to k = 256, S/T 0.77 to 0.90, N 0.96, Y 0.94 to 1.07), and the share of latents above 2x the stratum base rate is 0 to 2% for K, S/T and Y and 6 to 11% for N. The best latent per type at k = 128: ubiquitination 2.2x, acetylation 2.8x, S/T phosphorylation 2.9x, Y phosphorylation 2.5x, N-glycosylation 8.6x.

**Post-hoc analysis** (half of the validation proteins, 372,822 tokens; `scripts/analyze_checkpoints.py`):

| | k = 32 | 64 | 128 | 256 | 512 |
|---|---|---|---|---|---|
| Latents with at least 70% of their *firing* on one amino acid | 0.61% | 0.46% | 0.37 to 0.39% | 0.12% | 0.15% |
| Same, without the largest validation cluster | 0.64% | 0.49% | 0.34 to 0.37% | 0.12% | 0.12% |
| Mean max cosine of decoder direction to an amino-acid mean direction (random directions: 0.052) | 0.065 | 0.061 | 0.054 | 0.046 | 0.052 |
| EV on all validation tokens / without the largest cluster | 58.5 / 58.0 | 62.1 / 61.8 | 67.3 to 68.5 / 66.7 to 67.3 | 74.2 / 74.2 | 84.9 / 84.9 |

Best single latent versus best single raw activation dimension (average precision, AP, over residues of the stratum; the positive rate is the chance level; exploratory, see caveats):

| Stratum / PTM | Positives | Positive rate | Best latent AP, k = 32 / 128 / 256 / 512 | Best raw dimension AP |
|---|---|---|---|---|
| K ubiquitination | 4,403 | 0.221 | 0.249 / 0.251 / 0.258 / 0.278 | 0.278 |
| K acetylation | 2,000 | 0.100 | 0.158 / 0.145 / 0.145 / 0.144 | 0.143 |
| K sumoylation | 1,325 | 0.066 | 0.128 / 0.130 / 0.141 / 0.123 | 0.102 |
| S/T phosphorylation | 11,577 | 0.233 | 0.403 / 0.426 / 0.414 / 0.419 | 0.354 |
| Y phosphorylation | 1,787 | 0.167 | 0.246 / 0.273 / 0.293 / 0.303 | 0.265 |
| N N-glycosylation | 722 | 0.056 | 0.651 / 0.666 / 0.658 / 0.465 | 0.337 |
| R methylation | 226 | 0.011 | 0.152 / 0.123 / 0.118 / 0.103 | 0.068 |

**Seed stability** (k = 128, three seeds): 3.5 to 3.6% of one run's latents have a decoder direction in another seed's run at cosine of at least 0.7, and 1.2 to 1.3% at 0.9 (random dictionaries: 0%).

Cost: the four concurrent runs took about 1,550 s each (against 954 s for the probe); k = 256 alone took 976 s. Throughput was 14,700 to 21,900 tokens/s per run with 128 to 176 ms of data wait against 95 to 122 ms of compute: the batch-level loader (about 2x faster in a local benchmark) did not raise Kaggle throughput.

## 3. What it shows

1. **H-A4 holds: the canary measures something.** 14 to 21% against a chance rate of 0.005%, not pinned at 0 or 100%.
2. **H-A1 is refuted.** Collapse does not fall with k: it is flat from k = 32 to 256 (14 to 17%, within noise) and rises at k = 512 (20.8%, +4.6).
3. **H-A2 is refuted at the documented threshold** (every k is 14 to 21%, under 25%), but the answer depends on the cutoff: at 50% it is 29 to 43%. The 25% target and the 7-of-10 rule are heuristics.
4. **H-A3 holds only partly.** The seed range at k = 128 is 1.0 point for both EV and collapse, so a difference needs to exceed 2 points to count; only the step from k = 256 to 512 does.
5. **The top-10 rule overstates collapse by about 40x.** The firing-based measure (what share of a latent's firing sits on one amino acid) puts only 0.1 to 0.6% of latents above 70%, and the decoder directions are no closer to amino-acid mean directions than random ones. Latents are overwhelmingly not residue-identity detectors; the top-10 rule reads the extreme tail, where a conserved motif can put one amino acid in all ten slots. The giant validation cluster does not change the firing-based numbers.
6. **The weakness is selectivity, not residue collapse.** Latents do not concentrate on modified residues (mean ratio about 1.0). Against the best single raw dimension, the best latent is no better for lysine ubiquitination and acetylation, modestly better for sumoylation, S/T phosphorylation, Y phosphorylation and R methylation, and about twice as good for N-glycosylation (a sequence motif). This is the first hint that a monolithic TopK dictionary adds little over raw dimensions for lysine PTMs, and it needs the permutation null and the probe ceiling to be a claim.
7. **Dictionaries are not reproducible across seeds.** About 3.5% of latents recur at cosine 0.7. Any "standard dictionary" must be a catalog of validated features plus a benchmark, not a fixed set of weights (this supports the medium-term plan in `project-goals.md`).
8. **The giant validation cluster has a small effect on EV** (mostly under 0.5 points; one seed 1.8), so the train/validation EV gap of 1.5 to 4 points (largest at small k) is mostly mild overfitting, not that cluster.
9. **The canary-based EV matches the probes.** Val EV at k = 32 (58.3%), 64 (62.0%), 256 (74.1%) and 512 (84.8%) agree with stages 0 and 0.5 within noise.

## 4. Caveats

- Collapse numbers come from `discovery_val`, where one homology cluster is 17.9% of the tokens; the top-10 rule was not recomputed without it.
- Post-hoc numbers use half of the validation proteins (this PC runs out of memory on the whole set).
- The AP comparison is exploratory: the best of 4,096 latents is compared with the best of 1,280 dimensions on the same tokens (no held-out selection), there is no permutation null, ambiguity masks are ignored, and every unlabelled residue of the stratum counts as a negative although some are modified. It can show where the picture is weak, not where it is strong.
- One seed per cell except k = 128; 3,000 steps, converged for EV but not shown converged for features; width 4,096 only; AuxK off.
- The throughput observation is from one run; the loader's cost on Kaggle was not measured on its own.

## 5. What to explore next

| Priority | Question | Why | How |
|---|---|---|---|
| 1 | Is there non-additive structure for PolySAE to capture? | Decides whether PolySAE stays on the list | Done: `scripts/crosstalk_residual_test.py` on k = 64 and 256 says NO-GO at both (see `project-goals.md`); PolySAE is dropped from the near-term plan |
| 2 | Do the controls change the picture? | Item 6 above is the first sign that selectivity is weak | Linear-probe ceiling, sequence-window baseline, random-baseline SAE (goal S2) |
| 3 | Which collapse measure is primary? | The top-10 rule and the firing-based rule disagree by 40x | Decide, then report both; recompute the top-10 rule without the giant cluster |
| 4 | Does width change the picture? | Capacity-matched control for any Arm D claim | k = 64, 256, 512 at width 10,240 |
| 5 | Why did the loader not help on Kaggle? | Stage-1 cost depends on it | Measure the loader alone on Kaggle, one process against four, and thread counts |

## 6. Decisions this stage proposes

- Report both collapse measures; treat the firing-based measure and the decoder-alignment measure as primary and the top-10 rule as a diagnostic (to be confirmed).
- Judge differences against twice the seed range (2 points for EV and collapse at k = 128).
- Stage 1 does not need more k values below 256; the interesting region is 256 to 512, where collapse changes.
