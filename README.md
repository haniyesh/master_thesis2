# MGI-CNN LUNA16 subset experiments

This workspace contains a TensorFlow MGI-CNN baseline and frozen-weight test-time experiments on a scan-level 20% LUNA16 subset. Results are exploratory subset results; they are not full LUNA16 benchmark scores.

## Active Phase 2 path

- Model: `phase_02_source_model/model_tf2.py`
- Baseline training: `phase_02_source_model/train_mgi_tf2_paper_subset.py`
- Five scan-disjoint folds: `data/mgi_scan_subset_20pct_cv/fold0.csv` through `fold4.csv`
- Five trained checkpoints: `runs/mgi_tf2_scan20_paper_cv/fold0/manifest_subset/final.weights.h5` through `fold4/...`
- Coordinate-based CPM evaluator: `phase_03_evaluation/evaluate_luna16_froc_subset.py`

Each fold checkpoint predicts only its held-out scans. The baseline subset CPM is 0.67347. Its evaluation summary is in `runs/mgi_tf2_scan20_paper_cv/E0_baseline/`.

## Test-time experiments

E1 uses 20 stochastic Dropout passes per candidate. All model weights stay frozen and Batch Normalization remains in inference mode. Predictions and epistemic variance are in `runs/mgi_tf2_scan20_paper_cv/E1_mc_dropout/`; the subset CPM from mean probabilities is 0.67028.

E2 adds four in-plane rotations (0°, 90°, 180°, 270°) to the same three input views, with five Dropout passes per rotation. It uses the same 20 predictions per candidate as E1. The subset CPM is 0.70791; paired scan-bootstrap 95% intervals for CPM differences are [0.01357, 0.06342] versus E0 and [0.01516, 0.06614] versus E1. These intervals apply only to the selected subset.

Run E1 with the project's TensorFlow GPU environment:

```bash
source activate_tf_gpu.sh
python -m phase_03_evaluation.run_e1_mc_dropout_tf --passes 20 --batch-size 128
```

## Reproduction scope

The selected subset contains 178 scans. The published paper reports its results on the full LUNA16 V2 candidate set. The paper reports 9,472,000 trainable parameters, while the current Keras model has 21,440,515 trainable parameters; that architectural count discrepancy is unresolved. The paper text and authors' public TensorFlow 1 repository also differ on optimizer, initializer, and activation settings. Treat these experiments as an internally consistent evaluation of the current checkpoints, not as an exact reproduction of the published model or score.

The paper's reported CPM is the mean sensitivity at 0.125, 0.25, 0.5, 1, 2, 4, and 8 false positives per scan. The subset evaluator follows coordinate matching and bootstrap steps but only evaluates selected scans.
