# Current TensorFlow MGI-CNN subset baseline

## Active model and training

The active model is `phase_02_source_model/model_tf2.py`; the paper-text training path is `phase_02_source_model/train_mgi_tf2_paper_subset.py`. It uses `paper_settings=True`, which selects ReLU and Glorot/Xavier uniform initialization. The recorded training settings are SGD with momentum 0.9, initial learning rate 0.003 with 0.975 epoch decay, batch size 128, 40 epochs, and 81 positive augmentations per positive candidate.

The experiment uses 178 selected scans, partitioned scan-wise into five folds. Each of the five checkpoints predicts only its held-out fold. Checkpoints are stored under `runs/mgi_tf2_scan20_paper_cv/foldN/manifest_subset/final.weights.h5`.

## Current results

- Baseline CPM on the selected subset: 0.67347 (1,000 scan-bootstrap samples; 95% percentile interval [0.60794, 0.72759]).
- E1 frozen-weight MC Dropout CPM using 20 passes: 0.67028 (95% interval [0.60606, 0.72746]).
- E1 compared with E0: -0.00319 CPM on this subset.
- E2 four-rotation TTA plus MC Dropout (five passes per rotation): 0.70791 (95% interval [0.64754, 0.76279]).
- Paired 1,000-resample scan-bootstrap interval for E2−E0: [0.01357, 0.06342]; for E2−E1: [0.01516, 0.06614].

These are subset diagnostics, not official full-LUNA16 scores. E1 keeps every model weight frozen, activates only Dropout for stochastic inference, and leaves Batch Normalization in inference mode. The target-fold labels are used only after inference for evaluation.

## Paper fidelity caveat

The paper reports 9,472,000 trainable parameters. The current TensorFlow graph has 21,440,515 trainable parameters (21,451,781 total). The reason for this gap has not been resolved. The paper's methods text reports ReLU, Xavier, and SGD, while the authors' public TensorFlow 1 implementation uses LeakyReLU, truncated-normal initialization, and Adam; the repository does use Batch Normalization and Dropout. Consequently, document this work as experiments on the current MGI-CNN implementation and subset, not an exact reproduction of the published architecture or full-dataset results.

## Key files

- `phase_02_source_model/model_tf2.py` — active Keras model.
- `phase_02_source_model/train_mgi_tf2_paper_subset.py` — active subset trainer.
- `phase_02_source_model/predict_mgi_tf2_subset_cv.py` — row-aligned out-of-fold rescoring.
- `phase_06_evaluation/evaluate_luna16_froc_subset.py` — coordinate-based subset CPM and bootstrap interval.
- `phase_06_evaluation/run_e1_mc_dropout_tf.py` — frozen-weight E1 inference.
- `runs/mgi_tf2_scan20_paper_cv/E2_rotation_tta/` — E2 predictions, CPM, and paired bootstrap differences.
- `runs/mgi_tf2_scan20_paper_cv/E0_baseline/` — E0 result.
- `runs/mgi_tf2_scan20_paper_cv/E1_mc_dropout/` — E1 predictions and result.
