# Experiments 30–32: Few-Shot Adaptation, Disagreement, and Stream Regularization

> **Scope:** exploratory candidate-level classification on the repeatedly examined 42-scan LNDb cohort. This is not an untouched confirmation set, clinical performance, independent candidate detection, or FROC/FP-per-scan evaluation. Existing Experiment 20 and Experiments 26–29 outputs, the main README, poster, and final academic report were not modified.

## Executive summary

| Experiment | Main finding |
|---|---|
| **30 — Few-shot adaptation** | With 40 labeled examples per class, target-only Zoom-in LR reached AUC 0.8392, still 0.0148 below the within-study full-supervision reference of 0.8540. No few-shot budget up to 40/class came within 0.01 AUC of its feature-specific full-data reference. Source initialization and source-centered regularization did not help consistently as the label budget grew. |
| **31 — Cross-stream disagreement** | Probability/logit gaps, binary disagreement, and Jensen–Shannon divergence were poor overall error detectors. Distance to the Fusion decision boundary performed better (overall error-detection AUC 0.727; FN-vs-TP AUC 0.959). The source-defined high-confidence FN cutoff selected no LNDb candidates, so that subgroup comparison was unavailable. |
| **32 — Stream-specific regularization** | The adaptive regularizer did not improve ranking over simpler classifiers: LNDb AUC was 0.6857 versus 0.7053 for the no-regularization MLP, 0.7408 for Fusion LR, and 0.7601 for Linear SVM. Paired scan-bootstrap intervals show it was lower than Fusion LR and Linear SVM; its difference from MLP controls was inconclusive. No novelty claim is made. |

LNDb labels were used only in the permitted few-shot training scans for Experiment 30 and for final/diagnostic evaluation. No held-out LNDb labels were used for fitting, hyperparameter selection, calibration, threshold selection, or model selection. Experiments 31 and 32 used LNDb labels only for final diagnostics.

---

## Experiment 30 — Few-shot classifier adaptation

**Output:** `runs/experiment30_fewshot/`  
**Protocol:** five label-blind outer `GroupKFold` splits by `LNDbID`; 20 few-shot sampling seeds per budget; the same sampled candidates were used by every method and representation. Frozen source-head scalers were reused across adaptation arms. The CNN was not retrained.

The four target-trained/adapted arms were target-only Logistic Regression, source-initialized updates, source-centered regularization (`lambda=0.1`), and a random-initialization update control. The custom update arms used the same Adam schedule (100 steps, learning rate 0.01); target-only LR used `C=0.1`. The full-data reference used all labels from outer-training scans only.

### Target-only LR mean AUC by few-shot budget

Values in parentheses are the 2.5th–97.5th percentiles across random sampling seeds. The complete table for all methods and metrics is in `runs/experiment30_fewshot/fewshot_results.csv`.

| Feature | Source-only | 1/class | 5/class | 10/class | 20/class | 40/class | Full outer-train labels |
|---|---:|---:|---:|---:|---:|---:|---:|
| Zoom-in | 0.7036 | 0.6927 (0.4780–0.8153) | 0.7792 (0.6789–0.8371) | 0.8066 (0.7573–0.8433) | 0.8296 (0.8005–0.8619) | 0.8392 (0.8243–0.8601) | **0.8540** |
| Zoom-out | 0.6428 | 0.6549 (0.4340–0.7926) | 0.7109 (0.5702–0.7931) | 0.7439 (0.6869–0.7871) | 0.7716 (0.7413–0.7986) | 0.7979 (0.7754–0.8284) | 0.8216 |
| Fusion | 0.7408 | 0.6675 (0.4592–0.7874) | 0.7424 (0.6060–0.8115) | 0.7765 (0.7165–0.8205) | 0.8059 (0.7784–0.8451) | 0.8276 (0.8071–0.8545) | **0.8473** |

Mean unique labeled CT counts were 1.99, 8.42, 15.03, 22.44, and 29.07 for 1, 5, 10, 20, and 40 examples per class. Full outer-training folds averaged 212 labeled findings from 33.6 scans.

At 40 examples/class, AUCs were:

| Feature | Target-only LR | Source-initialized update | Source-regularized | Random-init update |
|---|---:|---:|---:|---:|
| Zoom-in | **0.8392** | 0.7971 | 0.7901 | 0.8283 |
| Zoom-out | **0.7979** | 0.7493 | 0.7346 | 0.7867 |
| Fusion | **0.8276** | 0.7977 | 0.7841 | 0.8154 |

Source initialization and source anchoring helped some 1-shot runs, but not consistently as the budget increased. **No few-shot budget up to 40/class reached within 0.01 AUC of the within-study full target-only reference for any feature/method.** The Experiment 20 Zoom-in probe AUC of 0.85403 is contextual only because that probe used a different LNDb-supervised protocol.

The results CSV contains seed-averaged AUC/AP/sensitivity, seed variability, scan-cluster bootstrap intervals on mean scores, labeled-example/CT counts, and source-calibrated confusion summaries. The two few-shot learning curves are `fewshot_learning_curve_auc.png` and `fewshot_learning_curve_scans.png`.

## Experiment 31 — Cross-stream disagreement

**Output:** `runs/experiment31_disagreement/`  
**Calibration:** separate Platt calibrators and binary branch thresholds fitted on LUNA OOF only. The high-confidence FN cutoff was the 5th percentile of calibrated source-positive Fusion scores (`9.04×10⁻⁵`).

| Error-detection target | Signal | ROC-AUC | AP |
|---|---|---:|---:|
| Fusion incorrect vs correct | Absolute probability gap | 0.361 | 0.222 |
|  | Absolute calibrated-logit gap | 0.447 | 0.258 |
|  | Binary branch disagreement | 0.510 | 0.295 |
|  | Jensen–Shannon divergence | 0.385 | 0.228 |
|  | Fusion entropy / inverse maximum confidence | 0.319 | 0.211 |
|  | Negative distance to decision boundary | **0.727** | **0.542** |
| FN vs TP among true positives | Absolute probability gap | 0.196 | 0.106 |
|  | Absolute calibrated-logit gap | 0.423 | 0.145 |
|  | Binary branch disagreement | 0.358 | 0.148 |
|  | Jensen–Shannon divergence | 0.266 | 0.113 |
|  | Fusion entropy / inverse maximum confidence | 0.000 | 0.092 |
|  | Negative distance to decision boundary | **0.959** | **0.743** |

Cross-stream disagreement did not reliably detect overall Fusion errors. Boundary proximity was more informative for overall errors and especially FN-vs-TP, but these are exploratory diagnostics on only 184 positive findings. No LNDb positives fell below the predeclared source-only high-confidence cutoff, so high-confidence-FN-vs-TN ROC-AUC/AP are unavailable (not zero). Aggregate metrics and plots are in `disagreement_diagnostics.csv`, `error_detection_metrics.json`, `disagreement_by_fusion_error.png`, `error_detection_auc_auprc.png`, and `high_confidence_fn_vs_tn.png`.

## Experiment 32 — Stream-specific sensitivity regularization

**Output:** `runs/experiment32_stream_regularization/`  
**Model:** frozen CNN features; MLP head `512 → 64/ReLU → Dropout(0.2) → 32/ReLU → sigmoid`. The outer-fold CNN remained frozen.

Source-only tuning selected feature noise scale `0.05` for both streams: validation AUC changes were under 0.00011 and prediction-flip rates under 0.02%. The selected total consistency weight was `lambda_total=0.01`. Source validation instability assigned 0.5754 of the weight to ZI and 0.4246 to ZO. Fold 0 was used for tuning and excluded from the primary source OOF metrics, which use folds 1–4 (121,089 candidates, 143 scans).

| Model | LUNA OOF AUC | LUNA OOF AP | LNDb AUC | LNDb AP | Sens @ 90% spec | @ 95% spec | @ 98% spec |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original MGI-CNN | 0.9128 | 0.4894 | 0.6893 | 0.8347 | 0.3098 | **0.2663** | 0.1250 |
| Fusion Logistic Regression | 0.9096 | 0.4188 | 0.7408 | 0.8589 | 0.3207 | 0.2391 | 0.1576 |
| Concatenated ZI+ZO LR | 0.9145 | 0.4303 | 0.7418 | 0.8547 | 0.3370 | 0.2554 | 0.1467 |
| Linear SVM | 0.8956 | 0.3895 | **0.7601** | **0.8632** | 0.3696 | 0.2174 | 0.1685 |
| MLP, no regularization | **0.9451** | 0.4035 | 0.7053 | 0.8373 | 0.3098 | **0.2663** | 0.1522 |
| Ordinary feature-noise augmentation | 0.9443 | 0.3607 | 0.6834 | 0.8328 | 0.3261 | 0.2717 | 0.1359 |
| ZI-only consistency | 0.9397 | 0.3761 | 0.7305 | 0.8488 | 0.3641 | 0.2500 | 0.1413 |
| ZO-only consistency | 0.9288 | 0.3086 | 0.6886 | 0.8355 | 0.3533 | **0.2663** | 0.1359 |
| Equal-weight consistency | 0.9435 | 0.3712 | 0.6967 | 0.8348 | 0.3587 | **0.2717** | 0.1196 |
| Adaptive stream-specific consistency | 0.9420 | 0.3931 | 0.6857 | 0.8324 | **0.3967** | 0.2500 | 0.1304 |

LNDb ROC sensitivity columns are final-evaluation-only statistics. At the LUNA-calibrated 90%-specificity operating point, adaptive regularization had sensitivity 0.8478 but specificity only 0.2716 (TP=156, FP=59, FN=28, TN=22); threshold transfer was poor. Full 90/95/98 source-calibrated confusion matrices are in `target_metrics.json`.

Paired 1,000-replicate scan-cluster bootstrap AUC differences were:

| Contrast | Difference | 95% CI | Excludes zero? |
|---|---:|---:|:---:|
| Adaptive − Fusion LR | −0.0551 | [−0.0966, −0.0223] | Yes |
| Adaptive − Linear SVM | −0.0744 | [−0.1278, −0.0320] | Yes |
| Adaptive − no-regularization MLP | −0.0197 | [−0.0398, 0.0019] | No |
| Adaptive − ordinary noise augmentation | +0.0023 | [−0.0176, 0.0224] | No |
| Equal-weight − adaptive | +0.0110 | [−0.0114, 0.0324] | No |

The proposed regularizer did not outperform the stronger frozen-feature heads. Its difference from the no-reg/noise/equal-consistency MLP controls was not statistically resolved by these exploratory scan-cluster intervals. It showed a higher sensitivity at the 90% target ROC point, but not at 95% or 98%; this did not translate into better AUC. The result is **not presented as novel**.

## Prior-art relationship for Experiment 32

The implementation combines known ideas rather than establishing a new method:

- [Jacobian regularization for DNN robustness (ECCV 2018)](https://openaccess.thecvf.com/content_ECCV_2018/papers/Daniel_Jakubovitz_Improving_DNN_Robustness_ECCV_2018_paper.pdf) and [Robust Learning with Jacobian Regularization](https://arxiv.org/abs/1908.02729) penalize local sensitivity to perturbations.
- [Virtual Adversarial Training](https://arxiv.org/abs/1704.03976) and [Consistency Regularization for Certified Robustness](https://papers.nips.cc/paper/2020/hash/77330e1330ae2b086e5bfcae50d9ffae-Abstract.html) enforce prediction consistency under perturbations.
- [BranchOut](https://openaccess.thecvf.com/content_cvpr_2017/html/Han_BranchOut_Regularization_for_CVPR_2017_paper.html) and [Two Heads are Better than One](https://arxiv.org/abs/2208.08083) address branch/multi-branch robustness with different objectives.
- [Every View Counts: Cross-View Consistency in 3D](https://proceedings.neurips.cc/paper_files/paper/2020/file/f2fc990265c712c49d51a18a32b39f0c-Paper.pdf) studies cross-view consistency in 3D detection; [Noisy Feature Mixup](https://arxiv.org/abs/2110.02180) uses feature-space noise and interpolation.

These methods differ in task, perturbation source, and objective. E32 tests an adaptive per-stream weighting for frozen MGI-CNN features but does not establish novelty or clinical utility.

## Artifacts and validation

- `runs/experiment30_fewshot/`: configs, fold assignments, few-shot predictions/metrics, sampling audit, and learning curves.
- `runs/experiment31_disagreement/`: source calibration, aggregate diagnostics, and disagreement plots. No row-level target records are included in the report.
- `runs/experiment32_stream_regularization/`: source-only tuning, fold caches/heads, aggregate metrics, paired intervals, and regularization plots.
- `EXPERIMENTS_30_32_RESULTS.csv`: consolidated aggregate metrics across all three experiments.

XGBoost 3.4.1 was used; the dependency is declared in `requirements.txt`. The latest full suite completed with **31 passed**. The host Python emitted a non-fatal `RequestsDependencyWarning`. The main README, poster, and final academic report were not modified.
