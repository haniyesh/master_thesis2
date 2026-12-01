# MGI-CNN Subset Experiment Report (E0–E7)

## Scope and Caveats
- **Subset diagnostic only**: 178-scan, 152,054-candidate LUNA16 subset, 5-fold scan-disjoint CV. CPM is computed with LUNA16 coordinate-matching/cap/bootstrap rules on this subset; **not comparable to official 888-scan LUNA16 CPM**.
- **Not a paper reproduction**: `paper_settings=True` selects paper-text settings (ReLU, Glorot/Xavier, SGD as implemented in training path), but current TF model has **21,440,515 trainable / 21,451,781 total params** vs paper-reported **9,472,000**. Paper text and authors’ public TF1 repo also differ (LeakyReLU/truncated normal/Adam/BN/Dropout details). Do not claim exact reproduction.
- **Active path**: TF/Keras model `phase_02_source_model/model_tf2.py`; old torch port folders remain in repo root but are not used by active E0–E7 path.

## Results

| Exp | Method | Weights updated | CPM (subset) | 95% CI | Delta vs E0 | Delta vs E2 | Artifact |
|---|---:|:---:|---:|---:|---:|---:|---|
| E0 | Baseline OOF | No | 0.67347 | [0.60794, 0.72759] | - | - | `runs/mgi_tf2_scan20_paper_cv/E0_baseline/luna16_subset_froc_summary.json` |
| E1 | Frozen MC Dropout, 20 passes | No | 0.67028 | [0.60606, 0.72746] | -0.00319 | - | `runs/mgi_tf2_scan20_paper_cv/E1_mc_dropout/summary.json` |
| E2 | Frozen MC Dropout + 4 rotations × 5 passes (20 total) | No | 0.70791 | [0.64754, 0.76279] | +0.03444* | - | `runs/mgi_tf2_scan20_paper_cv/E2_rotation_tta/evaluation/luna16_subset_froc_summary.json` |
| E3 | E2 scores + deterministic 4-rotation disagreement signal | No | 0.70791 | [0.64754, 0.76279] | same as E2 | 0 | `runs/mgi_tf2_scan20_paper_cv/E3_augmentation_disagreement/summary.json` |
| E4 | Fixed class-aware filter on E3 signals | No | N/A (filter) | N/A | N/A | N/A | `runs/mgi_tf2_scan20_paper_cv/E4_class_aware_filter/summary.json` |
| E5 | Per-fold confidence-prioritized balanced memory | No | N/A (memory) | N/A | N/A | N/A | `runs/mgi_tf2_scan20_paper_cv/E5_confidence_memory/summary.json` |
| E6 | Adapt only `logit_dense` on E5 memory (deterministic eval) | Yes, final dense only | 0.67283 | [0.60794, 0.72759] | -0.00064 | -0.03508 | `runs/mgi_tf2_scan20_paper_cv/E6_classifier_adaptation/summary.json` |
| E6+MC/TTA | Same adapted ckpts, evaluated with E2 inference protocol | Inference frozen | 0.70727 | [0.64754, 0.76307] | +0.03380 | -0.00064 | `runs/mgi_tf2_scan20_paper_cv/E6_classifier_adaptation/mc_tta_evaluation/evaluation/luna16_subset_froc_summary.json` |
| E7 | E6 + rotation consistency (90° MSE, w=1), final dense only; MC/TTA eval | Yes, final dense only | 0.70727 | [0.64691, 0.76279] | +0.03380* | ~0 | `runs/mgi_tf2_scan20_paper_cv/E7_consistency_regularization/mc_tta_evaluation/evaluation/luna16_subset_froc_summary.json` |

\* Paired scan-bootstrap deltas: **E2−E0** mean 0.03807, 95% CI [0.01357, 0.06342]; **E2−E1** [0.01516, 0.06614]. **E6+MC/TTA−E2** mean 0.00011, 95% CI [-0.00060, 0.00138]. **E7−E2** mean 0.0000013, 95% CI [-0.00144, 0.00180]; **E7−E0** [0.01357, 0.06330].

## Key Details

- **E1**: Dropout active, all weights frozen, BN in inference mode; no labels used during inference.
- **E2**: Same 20-prediction budget as E1 (4 in-plane rotations × 5 MC passes); gain over E0/E1 is supported by paired bootstrap on this subset.
- **E3**: Adds `variance across four deterministic rotation probabilities`; mean 0.000418, median 3.45e-9, max 0.2375. Scored probability unchanged from E2.
- **E4**: Fixed gates `p>=0.9`, `p<=0.1`, `mc_tta_var<=0.05`, `aug_disagreement_var<=0.05`. Accepted 151,159/152,054 (99.41%): 152 pseudo-positive, 151,007 pseudo-negative. Post-hoc candidate-label audit (not lesion-level, not used for gating): pseudo-positive precision 73.68%, pseudo-negative accuracy 99.95%.
- **E5**: Per-fold memory cap 100 (20 pos / 80 neg), update batch 16 (4 pos / 12 neg), 35 total batches, 560 selected rows; highest-confidence retention; no weight updates.
- **E6**: Adam lr=1e-5, BCE on E5 pseudo-labels, **only `logit_dense` trainable**; backbone/BN verified unchanged per fold; baseline checkpoints not modified; target labels not used during adaptation. Deterministic eval dropped vs E2, but **fair E2-protocol MC/TTA eval is essentially identical to E2**.
- **E7**: Starts from E6 adapted ckpts; adds rotation-consistency MSE (original vs 90°) with weight 1.0; only `logit_dense` trainable; backbone/BN unchanged. MC/TTA eval is effectively identical to E2/E6+MC/TTA.

## Interpretation
- **Robust inference helps**: E2 gives the clearest subset gain over E0/E1; rotation+MC averaging matters more than MC Dropout alone in this setup.
- **Uncertainty/disagreement are useful diagnostics**: E3/E4 produced usable signals and a conservative filter; E4 pseudo-negatives are very clean, pseudo-positives are noisier.
- **Self-training did not improve CPM**: E6/E7, under strict final-layer-only adaptation and frozen BN/backbone, did not beat E2 when evaluated fairly. Deterministic E6 looked worse, highlighting evaluation-protocol sensitivity.
- **Protocol caution**: E4–E7 are transductive/fold-level self-training on held-out fold inputs (no target labels used in adaptation, but target inputs seen). Report this explicitly.

## Main Artifacts
- Model/train: `phase_02_source_model/model_tf2.py`, `phase_02_source_model/train_mgi_tf2_paper_subset.py`
- Eval: `phase_03_evaluation/evaluate_luna16_froc_subset.py`
- E1/E2/E3: `phase_03_evaluation/run_e1_mc_dropout_tf.py`, `phase_03_evaluation/run_e3_augmentation_disagreement_tf.py`
- E4-E7: `phase_03_evaluation/run_e4_class_aware_filter.py`, `run_e5_confidence_memory.py`, `run_e6_classifier_adaptation_tf.py`, `run_e7_consistency_adaptation_tf.py`
- Summaries: `runs/mgi_tf2_scan20_paper_cv/*/summary.json`, `runs/mgi_tf2_scan20_paper_cv/*/evaluation/*.json`
