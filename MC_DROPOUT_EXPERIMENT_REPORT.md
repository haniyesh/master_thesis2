# MC Dropout A–C: LNDb Results

## Executive summary

| Experiment | Main result |
|---|---|
| **A — K sweep and uncertainty decomposition** | K=10/20/50 produced nearly identical LNDb ranking. MC mean AUC was about 0.698 versus 0.689 for the deterministic ensemble; all paired CT-cluster AUC intervals included zero. Around 90% of the ensemble variance and MI came from between-checkpoint disagreement, not within-checkpoint Dropout. |
| **B — error detection** | MC predictive/expected entropy modestly improved error ranking over deterministic entropy (expected-entropy AUC 0.529 vs 0.486), but absolute performance remained near chance. It did not reliably identify high-confidence false negatives versus true negatives; variance and MI were not strong overall error detectors. |
| **C — transductive adaptation** | Full BN adaptation reduced AUC; affine-only TENT remained close to source-only. No uncertainty-selected BN/TENT arm improved AUC over source-only. Higher-uncertainty and random BN selection generally reduced ranking, especially at larger budgets. |

The study uses the existing five LUNA16 checkpoints and the in-repository LNDb cache. The CNN was not retrained. LNDb results are exploratory candidate-level classification on **265 radiologist-finding-centered patches from 42 scans**—not independent detector performance, FROC/CPM, FP/scan, or clinical evidence.

## Existing work audited and reused as context

- E1 already ran frozen-weight K=20 MC Dropout on a LUNA16 subset; this was not an LNDb K sweep.
- The earlier LNDb uncertainty-gated TTA run used K=10 per checkpoint across five checkpoints to gate a pseudo-label BN buffer. That is a separate adaptation protocol—not K=50 per checkpoint and not the matched selection study in C.
- Existing transductive BN/TENT and prequential online-TENT results are kept distinct from the new C matrix. The older online protocol predicts a CT before adapting on it; it is not pooled with C.
- Experiment 31’s prior error diagnostics use cross-stream/confidence signals, not MC Dropout variance.

## Protocol and safeguards

- The pretrained model contains two trained classifier Dropout layers (`head_dropout1`, `head_dropout2`) and BatchNorm layers. MC inference activates only those existing Dropout layers, freezes weights, and keeps BatchNorm in inference mode. No Dropout layers were inserted.
- A ran five source checkpoints, five fixed seeds, and K=10, 20, and 50 passes **per checkpoint**. K=10 and K=20 use prefixes of the same K=50 seeded sequence. The deterministic reference is the saved five-checkpoint `p_original` ensemble.
- Target predictions and selection manifests were written without labels. `class_label` was joined only after predictions/adaptation were saved, for final evaluation. C uses five label-blind `GroupKFold` folds by `LNDbID`; each fold adapts on unlabeled candidates from four scan groups and evaluates on the disjoint fifth.
- C includes 40 methods: source-only and MC-only references; full-pool BN and affine-only TENT; plus BN/TENT with low/high total variance, low/high total MI, high predictive entropy, or random selection at 25%, 50%, and 75% budgets. Random and score-based selections use the same count for a given fold, seed, and budget. The selection file is label-free.
- BN adaptation updates running statistics only, with Dropout off. TENT updates BN gamma/beta only, with Dropout off and BN moving statistics frozen. We reset each checkpoint to its source weights for every fold/method/selector/budget/seed arm.
- The study uses paired CT-cluster bootstrap intervals with 5,000 valid two-class resamples. The same sampled scans are paired across methods. No LNDb labels were used for selection, adaptation, or tuning.

## Experiment A — MC sample-count sweep

The deterministic baseline at threshold 0.5 was AUC **0.6893**, AP **0.8347**, and TP/FP/FN/TN **47/4/137/77**. Its sensitivity and specificity at that threshold were 0.2554 and 0.9506.

| Setting | ROC-AUC | AP | Sensitivity at matched 95.06% specificity | TP / FP / FN / TN at 0.5 |
|---|---:|---:|---:|---:|
| Deterministic source ensemble | 0.6893 | 0.8347 | 0.2663 | 47 / 4 / 137 / 77 |
| MC Dropout, K=10 | 0.6979 | 0.8365 | 0.2663 | 48 / 4 / 136 / 77 |
| MC Dropout, K=20 | 0.6978 | 0.8356 | 0.2663 | 48 / 4 / 136 / 77 |
| MC Dropout, K=50 | 0.6979 | 0.8357 | 0.2663 | 48 / 4 / 136 / 77 |

AUC seed mean ± SD was 0.6984 ± 0.0023 at K=10, 0.6977 ± 0.0017 at K=20, and 0.6972 ± 0.0009 at K=50. K=50 reduced seed-to-seed variability but did not improve the aggregate ranking. The K=50 thresholded MC mean corrected one baseline FN and introduced no new errors.

### Paired AUC differences versus deterministic source-only

| MC setting | AUC difference | Paired 95% CT-cluster CI | AP difference | Paired 95% CT-cluster CI |
|---|---:|---:|---:|---:|
| K=10 | +0.0086 | [−0.0072, +0.0268] | +0.0018 | [−0.0021, +0.0076] |
| K=20 | +0.0085 | [−0.0068, +0.0268] | +0.0009 | [−0.0050, +0.0071] |
| K=50 | +0.0086 | [−0.0064, +0.0268] | +0.0009 | [−0.0049, +0.0071] |

All intervals include zero; the apparent AUC gain is not resolved by this exploratory scan-cluster bootstrap.

### Uncertainty decomposition at K=50

| Quantity | Mean per candidate |
|---|---:|
| Within-checkpoint Dropout variance | 0.00151 |
| Between-checkpoint variance | 0.01390 |
| Total variance | 0.01541 |
| Predictive entropy | 0.16014 nats |
| Expected entropy | 0.11329 nats |
| Within-checkpoint Dropout MI | 0.00461 nats |
| Between-checkpoint disagreement MI | 0.04224 nats |
| Total MI | 0.04685 nats |

The variance and MI identities reconciled numerically. Roughly 90% of both total variance and total MI was between-checkpoint disagreement. Thus, for this five-model ensemble, most epistemic variation came from differences among the source checkpoints rather than stochastic Dropout within one checkpoint.

## Experiment B — post-hoc error detection

Errors are defined from the deterministic ensemble at probability threshold 0.5. High-confidence FNs are fixed as true positives with deterministic probability `<0.01`; this yields 86 high-confidence FNs and 77 TN controls. These definitions were not tuned on LNDb labels.

| Comparison | Risk signal | ROC-AUC | AP |
|---|---|---:|---:|
| Incorrect vs correct | Deterministic entropy | 0.486 | 0.496 |
|  | MC predictive entropy | 0.523 | 0.529 |
|  | MC expected entropy | **0.529** | **0.533** |
|  | Total variance | 0.494 | 0.511 |
|  | Total MI | 0.489 | 0.512 |
| FN vs TP among positives | Deterministic entropy | 0.244 | 0.604 |
|  | MC expected entropy | 0.341 | 0.645 |
| High-confidence FN vs TN | Deterministic entropy | 0.456 | 0.467 |
|  | MC expected entropy | 0.478 | 0.476 |

Paired CT-cluster bootstrap differences are relative to deterministic entropy:

- **Incorrect vs correct:** MC expected entropy improved AUC by +0.0433 (95% CI [+0.0201, +0.0693]) and AP by +0.0368 ([+0.0131, +0.0593]). MC predictive entropy also improved AUC by +0.0373 ([+0.0166, +0.0610]). Despite these differences, absolute error-detection AUC remained weak and near chance.
- **FN vs TP:** MC expected entropy improved AUC by +0.0969 ([+0.0566, +0.1310]) and AP by +0.0411 ([+0.0163, +0.0604]), but its absolute AUC was only 0.341—below 0.5. High entropy was more characteristic of TPs than FNs, so it is not a useful high-risk ranking for missed positives in this cohort.
- **High-confidence FN vs TN:** MC expected-entropy AUC was 0.478; its difference from deterministic entropy was +0.0217 (95% CI [−0.0109, +0.0623]), which includes zero. MC variance and MI likewise did not reliably separate this subgroup.

**Interpretation:** MC predictive/expected entropy adds a modest error-ranking signal beyond deterministic entropy for all errors, but the absolute performance is weak. Epistemic variance and MI do not show a reliable overall advantage, and the fixed high-confidence-FN subgroup is not detected. The five-checkpoint disagreement component is much larger than within-checkpoint Dropout, but that larger component does not automatically make it a useful error score.

## Experiment C — matched transductive adaptation

C evaluated 40 methods with five folds, five seeds, and five source checkpoints. The 42 scans were split by `LNDbID`; each fold used 211–213 candidates from four-fifths of scans for unlabeled adaptation and held out 52–54 candidates from the remaining scans. Predictions were saved before labels were loaded. The adaptation-state audit covered 4,750 checkpoint × fold × method × seed runs: BN arms changed only the expected BN running statistics; affine-only TENT changed only BN gamma/beta and kept running statistics frozen.

| Method / setting | ROC-AUC mean ± seed SD | AP mean ± seed SD | AUC difference vs source (paired 95% CI) |
|---|---:|---:|---:|
| Source-only deterministic | 0.6893 ± 0.0000 | 0.8347 ± 0.0000 | Reference |
| MC Dropout only (K=10) | 0.6984 ± 0.0023 | 0.8370 ± 0.0014 | +0.0086 [−0.0067, +0.0268] |
| Full-pool BN adaptation | 0.6300 ± 0.0000 | 0.8055 ± 0.0000 | −0.0593 [−0.1014, −0.0152] |
| Full-pool affine-only TENT | 0.6889 ± 0.0000 | 0.8346 ± 0.0000 | −0.0004 [−0.0017, +0.0004] |
| BN, low variance, 25% | 0.6815 ± 0.0036 | 0.8343 ± 0.0013 | −0.0074 [−0.0220, +0.0094] |
| BN, low MI, 25% | 0.6850 ± 0.0014 | 0.8362 ± 0.0008 | −0.0040 [−0.0209, +0.0147] |
| BN, high variance, 25% | 0.6514 ± 0.0011 | 0.8196 ± 0.0005 | −0.0374 [−0.0658, −0.0102] |
| BN, high MI, 25% | 0.6505 ± 0.0008 | 0.8192 ± 0.0003 | −0.0386 [−0.0675, −0.0110] |
| BN, high entropy, 25% | 0.6527 ± 0.0019 | 0.8201 ± 0.0008 | −0.0368 [−0.0652, −0.0095] |
| BN, random, 25% | 0.6534 ± 0.0068 | 0.8207 ± 0.0020 | −0.0378 [−0.0555, −0.0204] |

All C AUC intervals use 5,000 valid paired CT-cluster resamples. MC-only’s difference from source-only includes zero. Full-pool BN is lower than source-only, with a CI excluding zero; full affine-only TENT is statistically unresolved and essentially unchanged. Low-uncertainty BN at 25% was closest among selected BN arms but did not improve significantly. High-uncertainty and random BN selection generally reduced ranking; all BN selection arms at 50% and 75% had lower AUC intervals excluding zero. Selected-row TENT stayed near the source-only result across budgets and did not show a consistent benefit.

This is a **transductive** result. The existing `run_lndb_online_tent.py` is prequential (predict current CT, then adapt, then process the next CT); its results are not combined with this grouped held-out matrix. No new online MC-guided arm was run.

## Artifacts and verification

- `runs/lndb_mc_dropout_abc/A/`: K=10/20/50 pass predictions, identifier-linked label-free candidate scores, seed metrics, uncertainty decomposition, 5,000-valid paired bootstrap, and plots.
- `runs/lndb_mc_dropout_abc/B/`: aggregate TP/TN/FP/FN and high-confidence-FN summaries, error-detection metrics and paired bootstraps, and representative three-view patches. No target candidate rows are included in this report.
- `runs/lndb_mc_dropout_abc/C/`: label-free predictions for 40 methods × 5 seeds, fold assignments, selected-row manifest, adaptation-state log, aggregate metrics, paired bootstrap, and plot.
- Five source checkpoints were loaded without retraining. A synthetic inference smoke test confirmed stochastic Dropout with unchanged weights/BN statistics. Synthetic BN/TENT smoke checks confirmed BN-only and affine-only state updates.
- Full test suite: **38 passed, 2 skipped**. The two skips are TensorFlow-specific tests under the host pytest environment; equivalent model behavior was smoke-tested in the GPU-enabled TensorFlow environment. `git diff --check` passed.

The existing main README was updated with aggregate results. The poster and final academic report were not modified.
