# MGI-CNN Cross-Dataset Experiments

**LUNA16 → LNDb · Frozen features · Test-time adaptation · Size-aware routing**

> [!WARNING]
> These are research experiments on finding-centered CT patches. The results are **not clinical evidence**, not full-detector FROC/FP-per-scan results, and not a validated clinical tool.

| Project | ARI5004 · Fall 2026 |
|---|---|
| Institution | Bahçeşehir University — M.Sc. Computer Engineering |
| Author | Haniye Shakibayi Senobari |
| Supervisor | Arezo Sadeghzadeh |

---

## Contents

- [Overview](#overview)
- [Data and evaluation scope](#data-and-evaluation-scope)
- [Experiment 26 — size-aware routing](#experiment-26--size-aware-routing)
- [Experiments 27–29 — validation and alternative heads](#experiments-2729--validation-and-alternative-heads)
- [Experiments 30–32 follow-up studies](#experiments-3032-follow-up-studies)
- [MC Dropout study](#mc-dropout-study)
- [Earlier experiments](#earlier-experiments)
- [Environment and reproduction](#environment-and-reproduction)
- [Repository layout](#repository-layout)
- [Key diagnostic finding](#key-diagnostic-finding)
- [Limitations](#limitations-and-interpretation)
- [References](#references)

## Overview

This project studies transfer of the Multi-Scale Gradual Integration CNN (MGI-CNN), trained on LUNA16, to pulmonary-nodule finding classification in LNDb. Experiments examine test-time adaptation, feature-distribution shift, frozen-feature probes, class weighting, alternative classification heads, size-aware routing, few-shot target adaptation, cross-stream disagreement, stream-specific robustness regularization, and MC Dropout uncertainty.

The current results suggest that a **frozen-feature decision boundary** can improve LNDb ranking over the original MGI-CNN on this small candidate-level set. The apparent Fusion improvement is supported by the paired AUC bootstrap in Experiment 27, but differences in sensitivity at high specificity remain uncertain. The size-aware router did not improve over Fusion because every target example fell back to Fusion.

## Data and evaluation scope

| | LUNA16 source | LNDb target |
|---|---:|---:|
| Scans in the cached study | 178 | 42 |
| Candidate/finding rows | 152,054 | 265 |
| Positive / negative rows | 283 / 151,771 | 184 / 81 |
| Evaluation unit | Subset candidate | Finding-centered patch |

LUNA16 results use the repository’s scan-disjoint five-fold subset; they are **not full-LUNA16 benchmark scores**. LNDb patches are centered on annotated findings, so target results are classification diagnostics—not independent candidate detection, FP/scan, or FROC/CPM results.

## Experiment 26 — size-aware routing

| Item | Details |
|---|---|
| Script | `phase_03_evaluation/experiment26_size_aware_routing.py` |
| Output | `runs/size_aware_routing_v1/` |

Five frozen LUNA checkpoints produced pooled Zoom-in/Zoom-out features and source-only fold heads. A Huber diameter head was trained on LUNA nodules; LNDb predictions were saved before target labels were loaded. The existing `runs/lndb_experiment20_frozen_probe/oof_predictions.csv` was intentionally excluded because its probes were trained using LNDb labels.

### LUNA16 source OOF results

| Representation | ROC-AUC |
|---|---:|
| Original MGI-CNN | 0.9089 |
| Zoom-in head | **0.9198** |
| Zoom-out head | 0.7358 |
| Fusion head | 0.9105 |
| Concatenated ZI+ZO head | 0.9168 |

Size-stratified AUC uses the **same 151,771 negative candidates in every bin**. Positive candidates were matched to included LUNA annotations using the evaluator’s strict 3-D `< diameter/2` rule and assigned one-to-one to findings. Of 283 positive candidate rows with geometric matches, 222 unique findings were assigned; 61 additional candidate rows were excluded from size/regression analysis because their finding was already assigned.

| Representation | `<5 mm` (n=60) | `5–<8 mm` (n=90) | `≥8 mm` (n=72) |
|---|---:|---:|---:|
| Zoom-in | 0.9016 | 0.9523 | **0.9274** |
| Zoom-out | 0.7113 | 0.7452 | 0.7905 |
| Fusion | **0.9416** | **0.9666** | 0.8914 |
| ZI+ZO | 0.9385 | 0.9664 | 0.9109 |
| Original MGI-CNN | 0.9156 | 0.9665 | 0.9061 |

The diameter regressor had **MAE 7.72 mm** and **RMSE 9.54 mm** on 222 cross-fitted matches. Its 90th-percentile absolute residual was **14.68 mm**, so all 265 LNDb examples used the Fusion fallback. Dynamic routing therefore matched Fusion exactly; **no routing improvement was observed**.

### LNDb final evaluation

Confusion matrices below use thresholds calibrated on LUNA OOF for approximately 90% source specificity.

| Method | ROC-AUC (scan-bootstrap 95% CI) | Sensitivity | Specificity | TP | FP | FN | TN |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original MGI-CNN | 0.6893 (0.6069–0.7614) | 0.7989 | 0.4444 | 147 | 45 | 37 | 36 |
| Zoom-in head | 0.7036 (0.6332–0.7690) | 0.7609 | 0.4815 | 140 | 42 | 44 | 39 |
| Fusion head | **0.7408 (0.6684–0.8048)** | **0.8315** | 0.4321 | 153 | 46 | 31 | 35 |
| Dynamic routing | 0.7408 (0.6684–0.8048) | 0.8315 | 0.4321 | 153 | 46 | 31 | 35 |

The source-calibrated thresholds transferred poorly to target specificity (about 43–48%). Sensitivity at matched LNDb ROC specificity is shown as a **final-evaluation-only** statistic; it was not used to choose thresholds or routing.

| Method | Sensitivity at 90% specificity | Sensitivity at 95% specificity |
|---|---:|---:|
| Original MGI-CNN | 0.3098 | **0.2663** |
| Zoom-in head | **0.3641** | 0.1957 |
| Fusion head | 0.3207 | 0.2391 |
| Dynamic routing | 0.3207 | 0.2391 |

**LNDb size-stratified metrics are unavailable.** The available LNDb ground-truth table has no documented `diameter_mm`; its `Volume` field has no verified unit/conversion here. No volume-to-diameter conversion or `AgrLevel` proxy was assumed.

## Experiments 27–29 — validation and alternative heads

All follow-ups reuse Experiment 26’s frozen features and five scan-disjoint source folds. Existing Experiment 26 files/results remain unchanged. LNDb labels are used only after predictions are fixed, for final evaluation; no LNDb-based selection or threshold calibration is performed.

### Experiment 27 — paired CT-cluster bootstrap

| Item | Details |
|---|---|
| Output | `runs/experiment27_paired_bootstrap/paired_bootstrap_summary.json` |
| Protocol | 5,000 paired bootstrap replicates, resampling 42 LNDb scans; identical scan draws for every method. All 5,000 replicates were valid. |

Differences are `method A − method B`; a 95% CI excluding zero is marked below.

| Comparison | Metric | Difference | Paired 95% CI | Excludes zero? |
|---|---|---:|---:|:---:|
| Original − Fusion | ROC-AUC | −0.0515 | [−0.0868, −0.0203] | **Yes** |
| Original − Zoom-in | ROC-AUC | −0.0143 | [−0.0677, 0.0341] | No |
| Fusion − Zoom-in | ROC-AUC | +0.0372 | [−0.0094, 0.0791] | No |
| Original − Fusion | Sensitivity @ 90% specificity | −0.0109 | [−0.1394, 0.0892] | No |
| Original − Zoom-in | Sensitivity @ 90% specificity | −0.0543 | [−0.1585, 0.1148] | No |
| Fusion − Zoom-in | Sensitivity @ 90% specificity | −0.0435 | [−0.1195, 0.1136] | No |
| Original − Fusion | Sensitivity @ 95% specificity | +0.0272 | [−0.0924, 0.0578] | No |
| Original − Zoom-in | Sensitivity @ 95% specificity | +0.0707 | [−0.1124, 0.1284] | No |
| Fusion − Zoom-in | Sensitivity @ 95% specificity | +0.0435 | [−0.0677, 0.1136] | No |

This is an **exploratory** paired analysis on only 42 scan clusters. The Fusion AUC advantage over the original classifier excludes zero in this bootstrap; none of the sensitivity differences do.

### Experiment 28 — Fusion-head class weights

**Output:** `runs/experiment28_fusion_class_weights/`

Eight Logistic Regression settings share the same frozen Fusion features, scan-disjoint folds, `StandardScaler`, `C=0.1`, and `liblinear`. Explicit positive:negative sample-weight ratios were normalized to mean 1. The preferred setting was chosen using LUNA OOF sensitivity at 95% specificity (AUC and AP as tie-breakers); **unweighted** was selected.

| Positive:negative weight | LUNA OOF AUC | LUNA OOF AP | LNDb AUC | LNDb AP | LNDb sensitivity @ 90% spec | @ 95% spec | @ 98% spec |
|---|---:|---:|---:|---:|---:|---:|---:|
| Unweighted | 0.9147 | 0.4455 | **0.7418** | 0.8527 | 0.3098 | 0.2065 | 0.1848 |
| Balanced | 0.9105 | 0.4461 | 0.7408 | **0.8589** | **0.3207** | **0.2391** | 0.1576 |
| 2 | 0.9139 | 0.4462 | 0.7402 | 0.8535 | 0.3152 | 0.2120 | 0.1848 |
| 5 | 0.9129 | **0.4475** | 0.7395 | 0.8533 | 0.3098 | 0.2065 | 0.1848 |
| 10 | 0.9121 | 0.4472 | 0.7388 | 0.8540 | 0.3043 | 0.2174 | 0.1793 |
| 20 | 0.9113 | 0.4469 | 0.7391 | 0.8553 | 0.3152 | 0.2228 | 0.1739 |
| 50 | 0.9106 | 0.4461 | 0.7395 | 0.8560 | 0.3098 | 0.2391 | 0.1685 |
| 100 | 0.9102 | 0.4461 | 0.7393 | 0.8571 | 0.3098 | 0.2391 | 0.1685 |

The LNDb ROC sensitivity columns are final-evaluation statistics at matched target specificity; they are not used to select weights. Full TP/FP/FN/TN tables at each **LUNA-calibrated** threshold are in `target_metrics.json`; source and target positive/negative score distributions are in `score_distributions.csv`. The small AUC range across weight settings suggests class weighting mainly changes score calibration/operating points rather than target ranking.

### Experiment 29 — alternative frozen-feature heads

**Output:** `runs/experiment29_frozen_feature_heads/`

The CNN stayed frozen. The RBF SVM used all training positives plus 5,000 scan-aware sampled negatives per fold; its Logistic Regression control used exactly the same sampled rows. The MLP used grouped inner source validation for early stopping (selected epochs: 13, 16, 11, 9, 24). Linear SVM convergence was rechecked with higher iteration limits and converged on all five folds. XGBoost 3.4.1 used CPU histogram trees and source-fold class ratios.

| Model | LUNA OOF AUC | LUNA OOF AP | LNDb AUC | LNDb AP | Sens @ 90% spec | @ 95% spec | @ 98% spec |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original MGI-CNN | 0.9089 | 0.5132 | 0.6893 | 0.8347 | 0.3098 | **0.2663** | 0.1250 |
| Logistic Regression (full) | 0.9105 | 0.4461 | 0.7408 | 0.8589 | 0.3207 | 0.2391 | 0.1576 |
| Logistic Regression (RBF subset control) | 0.9167 | 0.4331 | 0.7423 | 0.8571 | 0.3315 | 0.2283 | 0.1902 |
| Linear SVM | 0.8952 | 0.4147 | **0.7601** | **0.8632** | 0.3696 | 0.2174 | 0.1685 |
| RBF SVM | **0.9371** | 0.4243 | 0.6629 | 0.8277 | **0.3859** | 0.2283 | 0.1685 |
| Small MLP | 0.9265 | 0.3796 | 0.6878 | 0.8356 | 0.3098 | 0.2391 | **0.1957** |
| XGBoost | 0.9264 | 0.3498 | 0.6079 | 0.7990 | 0.3261 | 0.1848 | 0.1359 |

Sensitivity at matched LNDb specificity is calculated from the final-evaluation ROC and is **not** used to set operating thresholds. The confusion matrices using thresholds calibrated on LUNA OOF are in `target_metrics.json`. The source-only selection criterion chose the original MGI-CNN by LUNA sensitivity at 95% specificity; the target results are descriptive, not a tuning signal. The Linear SVM had the highest LNDb AUC among these heads, while RBF SVM had the highest sensitivity at 90% specificity; neither was uniformly best across operating points. With 42 scans, these differences remain exploratory and Experiment 29 did not calculate paired confidence intervals.

## Experiments 30–32 follow-up studies

The full methods, fold checks, per-experiment configurations, plots, and aggregate metrics are in the [experiment report](EXPERIMENTS_30_32_REPORT.md) and [consolidated results CSV](EXPERIMENTS_30_32_RESULTS.csv). These studies reuse the frozen Experiment 26–29 caches and keep the main CNN unchanged.

### Experiment 30 — few-shot target adaptation

Five label-blind outer `GroupKFold` splits were used, with 20 sampling seeds at each few-shot budget. Each selected sample was shared across the compared heads; target labels from held-out scans were used only after predictions were saved.

| Feature | Source-only AUC | Target-only LR, 1/class | 5/class | 10/class | 20/class | 40/class | Full outer-train labels |
|---|---:|---:|---:|---:|---:|---:|---:|
| Zoom-in | 0.7036 | 0.6927 | 0.7792 | 0.8066 | 0.8296 | 0.8392 | **0.8540** |
| Zoom-out | 0.6428 | 0.6549 | 0.7109 | 0.7439 | 0.7716 | 0.7979 | 0.8216 |
| Fusion | 0.7408 | 0.6675 | 0.7424 | 0.7765 | 0.8059 | 0.8276 | **0.8473** |

Seed-based 95% intervals and scan-cluster bootstrap intervals are in `runs/experiment30_fewshot/fewshot_results.csv`. No few-shot budget through 40 examples/class came within 0.01 AUC of the within-study full target-only reference. At 40/class, mean label coverage was 29.07 unique CT scans; the full outer-training folds averaged 212 labeled findings from 33.6 scans. Source initialization and source regularization did not consistently improve over target-only LR as the budget increased.

### Experiment 31 — cross-stream disagreement

Branch scores were Platt-calibrated using LUNA OOF data only. Overall Fusion error-detection AUC/AP were 0.361/0.222 for absolute probability gap, 0.447/0.258 for calibrated-logit gap, 0.510/0.295 for binary disagreement, and 0.385/0.228 for Jensen–Shannon divergence. Entropy/inverse confidence scored 0.319/0.211. Negative distance to the decision boundary performed better at 0.727/0.542 overall and 0.959/0.743 for false negatives versus true positives. The source-derived high-confidence FN cutoff selected no LNDb positives, so that subgroup’s AUC/AP are unavailable. Aggregate metrics and plots are in `runs/experiment31_disagreement/`.

### Experiment 32 — stream-specific sensitivity regularization

Perturbation magnitudes and the consistency weight were selected on LUNA source validation only: Gaussian feature noise scale 0.05 for both streams, total lambda 0.01, with adaptive weight shares 0.575 ZI / 0.425 ZO. The CNN remained frozen.

| Head | LNDb AUC | AP | Sensitivity @ 90% spec | @ 95% spec | @ 98% spec |
|---|---:|---:|---:|---:|---:|
| Fusion Logistic Regression | 0.7408 | 0.8589 | 0.3207 | 0.2391 | 0.1576 |
| Linear SVM | **0.7601** | **0.8632** | 0.3696 | 0.2174 | 0.1685 |
| MLP, no regularization | 0.7053 | 0.8373 | 0.3098 | 0.2663 | 0.1522 |
| Ordinary feature-noise augmentation | 0.6834 | 0.8328 | 0.3261 | 0.2717 | 0.1359 |
| ZI-only consistency | 0.7305 | 0.8488 | 0.3641 | 0.2500 | 0.1413 |
| ZO-only consistency | 0.6886 | 0.8355 | 0.3533 | 0.2663 | 0.1359 |
| Equal-weight consistency | 0.6967 | 0.8348 | 0.3587 | 0.2717 | 0.1196 |
| Adaptive stream-specific consistency | 0.6857 | 0.8324 | **0.3967** | 0.2500 | 0.1304 |

The adaptive method did not improve AUC over simpler baselines. Paired CT-cluster bootstrap showed lower AUC than Fusion LR (difference −0.0551, 95% CI [−0.0966, −0.0223]) and Linear SVM (−0.0744, [−0.1278, −0.0320]); comparisons with the MLP controls included zero. Its higher sensitivity at the 90% ROC point did not persist at 95% or 98% specificity. The method is treated as an experiment, **not claimed as novel**; related Jacobian, consistency, branch, cross-view, and noisy-feature methods are discussed in the separate report.

## MC Dropout study

**Implementation:** `phase_03_evaluation/run_lndb_mc_dropout_study.py` · **Outputs:** `runs/lndb_mc_dropout_abc/` · **Full report:** [MC_DROPOUT_EXPERIMENT_REPORT.md](MC_DROPOUT_EXPERIMENT_REPORT.md) · **Status:** Experiments A–C complete. No CNN retraining was performed. The study uses five frozen checkpoints, five stochastic seeds, and the same 265 finding-centered LNDb candidates across 42 scans. Dropout is active only for MC inference; BatchNorm remains in inference mode, and all inference weights are verified unchanged.

The existing E1 K=20 run is LUNA16-only. The older LNDb uncertainty-gated TTA run used K=10 per checkpoint for a separate BN pseudo-label gate; it is not a matched K=50-per-checkpoint comparison.

### A — MC sample-count sweep

| Setting | ROC-AUC | AP | Sensitivity @ matched 95.06% specificity | TP / FP / FN / TN at 0.5 |
|---|---:|---:|---:|---:|
| Deterministic source ensemble | 0.6893 | 0.8347 | 0.2663 | 47 / 4 / 137 / 77 |
| MC Dropout, K=10 | 0.6979 | 0.8365 | 0.2663 | 48 / 4 / 136 / 77 |
| MC Dropout, K=20 | 0.6978 | 0.8356 | 0.2663 | 48 / 4 / 136 / 77 |
| MC Dropout, K=50 | 0.6979 | 0.8357 | 0.2663 | 48 / 4 / 136 / 77 |

The paired CT-cluster bootstrap used 5,000 valid resamples. AUC differences versus deterministic were +0.0086 (K=10; 95% CI −0.0072 to 0.0268), +0.0085 (K=20; −0.0068 to 0.0268), and +0.0086 (K=50; −0.0064 to 0.0268); all intervals include zero. Increasing K did not materially change ranking. K=50 corrected one deterministic false negative at threshold 0.5 and introduced no new errors.

For K=50, mean probability variance was 0.0154: 0.00151 within-checkpoint Dropout variance and 0.01390 between-checkpoint variance. Mean MI was 0.04685 nats: 0.00461 within-checkpoint Dropout MI and 0.04224 between-checkpoint disagreement MI. Thus most ensemble epistemic uncertainty here comes from disagreement between source checkpoints, not stochastic Dropout within a checkpoint.

### B — post-hoc error detection

| Comparison | Signal | ROC-AUC | AP |
|---|---|---:|---:|
| Incorrect vs correct | Deterministic entropy | 0.486 | 0.496 |
|  | MC predictive entropy | 0.523 | 0.529 |
|  | MC expected entropy | **0.529** | **0.533** |
|  | Total MC mutual information | 0.489 | 0.512 |
| FN vs TP among positives | Deterministic entropy | 0.244 | 0.604 |
|  | MC expected entropy | 0.341 | 0.645 |
| High-confidence FN vs TN | Deterministic entropy | 0.456 | 0.467 |
|  | MC expected entropy | 0.478 | 0.476 |

The high-confidence FN definition is fixed as true positive label with deterministic probability `<0.01`; this selected 86 FNs versus 77 TN controls. Paired 5,000-valid CT-cluster intervals show MC expected entropy improves error-ranking AUC over deterministic entropy for all errors (+0.043, 95% CI +0.020 to +0.069), but its absolute AUC is still near chance. For FN-vs-TP, the absolute AUC remains below 0.5, so high entropy does not rank FNs as more uncertain than TPs. No reliable improvement was found for the fixed high-confidence-FN-vs-TN subgroup. Variance and MI were not strong overall error detectors.

### C — adaptation comparison

The controlled comparison evaluated 40 methods with five label-blind `LNDbID`-grouped folds, adapting on unlabeled candidates from four scan groups and scoring the disjoint fifth. It compares source-only and MC-only inference with full-pool BN/TENT and matched-budget low/high variance, low/high MI, entropy, and random selection at 25%, 50%, and 75%. These are **transductive** results; the existing prequential online-TENT experiment is separate and is not pooled with C.

| Method | ROC-AUC mean ± seed SD | AP | Paired ΔAUC vs source (95% CI) |
|---|---:|---:|---:|
| Source-only deterministic | 0.6893 ± 0.0000 | 0.8347 | Reference |
| MC Dropout only (K=10) | 0.6984 ± 0.0023 | 0.8370 | +0.0086 [−0.0067, +0.0268] |
| Full-pool BN adaptation | 0.6300 ± 0.0000 | 0.8055 | −0.0593 [−0.1014, −0.0152] |
| Full-pool affine-only TENT | 0.6889 ± 0.0000 | 0.8346 | −0.0004 [−0.0017, +0.0004] |
| BN, low variance, 25% | 0.6815 ± 0.0036 | 0.8343 | −0.0074 [−0.0220, +0.0094] |
| BN, low MI, 25% | 0.6850 ± 0.0014 | 0.8362 | −0.0040 [−0.0209, +0.0147] |
| BN, high variance, 25% | 0.6514 ± 0.0011 | 0.8196 | −0.0374 [−0.0658, −0.0102] |
| BN, high entropy, 25% | 0.6527 ± 0.0019 | 0.8201 | −0.0368 [−0.0652, −0.0095] |
| BN, random, 25% | 0.6534 ± 0.0068 | 0.8207 | −0.0378 [−0.0555, −0.0204] |

Every interval uses 5,000 valid paired CT-cluster resamples. Full-pool BN and the higher-uncertainty/random BN arms reduced ranking; low-uncertainty BN at 25% was closest but not significantly better than source-only. TENT remained near the source-only AUC across selectors/budgets, with no consistent improvement. Full per-method results are in `runs/lndb_mc_dropout_abc/C/summary_metrics.csv`; label-free predictions and state audits are in the same directory.

All LNDb findings remain exploratory, finding-centered candidate classification—not independent detection, FROC, FP/scan, or clinical performance. Per-candidate predictions and scan identifiers are saved locally; this README reports aggregate results only.

## Earlier experiments

### Online test-time adaptation

| Method | LNDb ROC-AUC |
|---|---:|
| Source-only ensemble | 0.6894 |
| Online TENT (BN statistics updated) | 0.6733 |
| Online TENT (BN statistics frozen) | 0.6898 |
| Confidence-filtered TTA | 0.6895 |
| Consistency-based TTA | 0.6893 |
| Fusion feature alignment | 0.6877 |
| Stream-specific feature alignment | 0.6877 |
| Static source prototypes | 0.2274 |
| Online prototypes | 0.2159 |

These methods did not show a convincing improvement over the source-only classifier. The source-only operating-point result at threshold 0.5 was 47/184 true positives (25.54% sensitivity) and 95.06% specificity; this is a different operating point from the source-calibrated thresholds above.

### Earlier LNDb-supervised feature probe (diagnostic only)

`phase_03_evaluation/experiment20_frozen_feature_probe.py` trains linear probes using LNDb labels with CT-grouped cross-validation. Its OOF results are a **supervised diagnostic**, not label-free adaptation and not input to Experiments 26–29.

| Representation | ROC-AUC |
|---|---:|
| Original source classifier (fold 0) | 0.6798 |
| Zoom-in GAP | 0.8540 |
| Zoom-out GAP | 0.7781 |
| Fusion GAP | 0.8354 |
| Concatenated ZI+ZO GAP | 0.8365 |

## Environment and reproduction

- Python 3.12.11 · TensorFlow 2.21.0 · scikit-learn 1.9.1 · XGBoost 3.4.1
- GPU inference/training verified on an NVIDIA GeForce RTX 4050 Laptop GPU.
- `activate_tf_gpu.sh` activates `.venv_tf312` and configures the packaged CUDA libraries.
- XGBoost is declared in `requirements.txt`. Experiments 27–32 reuse frozen CNN features; Experiments 30 and 32 train only lightweight classification heads, and no CNN is retrained.
- Detailed results: `EXPERIMENTS_30_32_REPORT.md`; consolidated aggregate metrics: `EXPERIMENTS_30_32_RESULTS.csv`.

Run from the repository root:
```bash
source activate_tf_gpu.sh
python -m phase_03_evaluation.experiment27_paired_bootstrap --bootstrap-replicates 5000
python -m phase_03_evaluation.experiment28_fusion_class_weights --resume
python -m phase_03_evaluation.experiment29_frozen_feature_heads \
  --resume --refresh-linear-svm
python -m phase_03_evaluation.run_lndb_mc_dropout_study --stage all --resume
```

Each experiment writes to its own `runs/experimentXX_.../` directory and protects non-empty outputs. `--resume` reuses completed fold artifacts. The current `.venv_tf312` does not include pytest; run tests with a Python environment that has pytest and the project dependencies:
```bash
python -m pytest -q
```

The latest full test run completed with **38 passed, 2 skipped**. The skips are TensorFlow-specific tests in the host pytest environment; selective Dropout/BN behavior and BN/TENT state updates were separately smoke-tested with the GPU-enabled TensorFlow environment. A `RequestsDependencyWarning` appeared in the host test environment but did not affect test results.

## Repository layout
```text
phase_01_preprocessing/   CT patch preprocessing
phase_02_source_model/    MGI-CNN training, folds, and source predictions
phase_03_evaluation/      Evaluation and experiment scripts
runs/                     Checkpoints, frozen features, experiment outputs
data/                     Prepared data and annotation tables
tests/                    Synthetic and regression tests
```

Selected scripts:

| Script | Purpose |
|---|---|
| `phase_02_source_model/model_tf2.py` | TensorFlow MGI-CNN and named feature streams |
| `phase_02_source_model/predict_mgi_tf2_subset_cv.py` | Corrected scan-fold OOF source predictions |
| `phase_03_evaluation/experiment20_frozen_feature_probe.py` | Earlier LNDb-supervised frozen-feature probe |
| `phase_03_evaluation/experiment26_size_aware_routing.py` | Source-trained size-aware routing |
| `phase_03_evaluation/experiment27_paired_bootstrap.py` | Paired LNDb scan-cluster confidence intervals |
| `phase_03_evaluation/experiment28_fusion_class_weights.py` | LUNA-only class-weight sweep |
| `phase_03_evaluation/experiment29_frozen_feature_heads.py` | Alternative frozen-feature classifier heads |
| `phase_03_evaluation/experiment30_fewshot.py` | CT-grouped few-shot target adaptation |
| `phase_03_evaluation/experiment31_cross_stream_disagreement.py` | Source-calibrated branch disagreement diagnostics |
| `phase_03_evaluation/experiment32_stream_regularization.py` | Stream-specific feature-consistency ablations |
| `phase_03_evaluation/run_lndb_tta_tf.py` | Cross-scan LNDb TTA evaluation |
| `phase_03_evaluation/run_lndb_mc_dropout_study.py` | MC Dropout uncertainty and matched TTA study |

## Key diagnostic finding

At threshold 0.5, 86 of 137 false negatives (62.8%) received nodule probabilities below 0.01. This motivates caution with confidence-based adaptation. Earlier physical-size analyses of LNDb are provisional because annotation volume units were not verified.

## Limitations and interpretation

- Source results cover 178 selected LUNA16 scans, not the full LUNA16 benchmark.
- LNDb results use 42 scans and annotation-centered findings; they are not independent candidate detection or full-volume FROC results.
- There are only 81 LNDb negative findings; scan-clustered intervals are wide and comparisons are exploratory.
- Source-calibrated thresholds produced substantially lower specificity on LNDb, indicating a domain/operating-point shift.
- Diameter regression was weak and its calibrated interval forced all target findings to Fusion; dynamic routing did not improve over Fusion.
- Experiments 26–29 and 32 kept LNDb labels out of training, tuning, calibration, and threshold selection. Experiment 30 uses labeled findings only from each outer-training scan split for its stated few-shot arms; held-out scan labels are reserved for final evaluation. Experiment 31 uses target labels only for post hoc diagnostics.
- Experiment 20's LNDb-supervised probes remain a separate historical diagnostic and were not reused for these follow-up studies.
- LNDb size strata remain unavailable without a verified diameter source.
- This project is for research and education, not clinical use.

## References

- Kim et al. (2019). [Multi-scale gradual integration CNN for false positive reduction in pulmonary nodule detection](https://doi.org/10.1016/j.neunet.2019.03.003). *Neural Networks*.
- Setio et al. (2017). [The LUNA16 challenge](https://pubmed.ncbi.nlm.nih.gov/28732268/). *Medical Image Analysis*.
- Pedrosa et al. (2019). [LNDb: A lung nodule database on computed tomography](https://arxiv.org/abs/1911.08434).
- Wang et al. (2021). [Tent: Fully Test-Time Adaptation by Entropy Minimization](https://arxiv.org/abs/2006.10726). *ICLR*.
- Iwasawa and Matsuo (2021). [Test-Time Classifier Adjustment Module for Model-Agnostic Domain Generalization](https://proceedings.neurips.cc/paper/2021/hash/1415fe9fea0fa1e45dddcff5682239a0-Abstract.html). *NeurIPS*.
