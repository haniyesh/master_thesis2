import numpy as np
import pytest

from phase_03_evaluation.mc_dropout_study_utils import (
    choose_budget_rows,
    decompose_uncertainty,
    evaluate_scores,
    group_fold_assignments,
    paired_cluster_bootstrap,
)


def test_variance_and_mutual_information_decompositions_reconcile():
    probabilities = np.array([
        [[0.1, 0.3], [0.2, 0.4], [0.3, 0.5]],
        [[0.2, 0.6], [0.3, 0.7], [0.4, 0.8]],
        [[0.3, 0.4], [0.4, 0.5], [0.5, 0.6]],
    ])
    result = decompose_uncertainty(probabilities)
    flattened = probabilities.reshape(-1, probabilities.shape[-1])
    np.testing.assert_allclose(
        result["total_variance"], flattened.var(axis=0, ddof=0), atol=1e-12
    )
    np.testing.assert_allclose(
        result["total_variance"],
        result["within_model_variance"] + result["between_model_variance"],
        atol=1e-12,
    )
    np.testing.assert_allclose(
        result["total_mi"], result["within_model_mi"] + result["between_model_mi"],
        atol=1e-10,
    )
    assert np.all(result["total_mi"] >= 0)


def test_decomposition_rejects_invalid_probability_tensor():
    with pytest.raises(ValueError):
        decompose_uncertainty(np.ones((1, 2, 3)))
    with pytest.raises(ValueError):
        decompose_uncertainty(np.full((2, 2, 1), 1.2))


def test_budget_selection_has_exact_count_stable_ties_and_seeded_randomness():
    rows = np.array([9, 3, 6, 1])
    scores = np.array([0.5, 0.5, 0.1, 0.9])
    low = choose_budget_rows(rows, scores, 0.5, "low", 10)
    high = choose_budget_rows(rows, scores, 0.5, "high", 10)
    assert len(low) == len(high) == 2
    np.testing.assert_array_equal(low, np.array([3, 6]))
    np.testing.assert_array_equal(high, np.array([1, 3]))
    random_a = choose_budget_rows(rows, None, 0.75, "random", 77)
    random_b = choose_budget_rows(rows, None, 0.75, "random", 77)
    assert len(random_a) == 3
    np.testing.assert_array_equal(random_a, random_b)
    with pytest.raises(ValueError):
        choose_budget_rows(rows, np.zeros(3), 0.5, "low", 10)


def test_group_fold_assignments_keep_each_scan_in_one_fold():
    groups = np.repeat(np.array([f"scan-{i}" for i in range(12)]), 3)
    folds = group_fold_assignments(groups, n_splits=5)
    assert folds.shape == groups.shape
    assert set(np.unique(folds)) == set(range(5))
    for group in np.unique(groups):
        assert len(np.unique(folds[groups == group])) == 1


def test_metrics_report_confusion_and_matched_specificity():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.2, 0.7, 0.6, 0.9])
    result = evaluate_scores(y, p, matched_specificity=0.5)
    assert (result["tp"], result["tn"], result["fp"], result["fn"]) == (2, 1, 1, 0)
    assert result["roc_auc"] == pytest.approx(0.75)
    assert result["sensitivity_at_matched_specificity"] == 1.0


def test_cluster_bootstrap_reaches_requested_valid_replicates():
    # Each of the 12 clusters has one positive and one negative, guaranteeing
    # both classes in every cluster resample while preserving paired rows.
    groups = np.repeat(np.array([f"scan-{i}" for i in range(12)]), 2)
    y = np.tile(np.array([0, 1]), 12)
    baseline = np.linspace(0.05, 0.95, len(y))
    improved = np.where(y == 1, 0.8, 0.2)
    result = paired_cluster_bootstrap(
        y, groups, {"source": baseline, "mc": improved}, "source",
        valid_replicates=100, seed=9,
    )
    assert result["valid_replicates"] == 100
    assert result["attempts"] == 100
    assert result["comparisons"]["mc"]["roc_auc"]["valid_replicates"] == 100


def test_cluster_bootstrap_skips_single_class_resamples():
    groups = np.array(["positive-a", "positive-b", "negative-a", "negative-b"])
    y = np.array([1, 1, 0, 0])
    score = np.array([0.8, 0.7, 0.3, 0.2])
    result = paired_cluster_bootstrap(
        y, groups, {"source": score, "candidate": score[::-1]}, "source",
        valid_replicates=50, seed=22,
    )
    assert result["valid_replicates"] == 50
    assert result["attempts"] >= 50


def test_frozen_batchnorm_and_always_on_dropout_smoke():
    tf = pytest.importorskip("tensorflow")
    from phase_03_evaluation.run_lndb_mc_dropout_study import always_on_dropout_class

    AlwaysOnDropout = always_on_dropout_class(tf)
    inputs = tf.keras.Input((64,))
    bn = tf.keras.layers.BatchNormalization(name="bn")
    dropout = AlwaysOnDropout(0.5, name="mc_dropout")
    model = tf.keras.Model(inputs, dropout(bn(inputs)))
    model.trainable = False
    for layer in model.layers:
        layer.trainable = False

    values = tf.ones((32, 64), dtype=tf.float32)
    moving_mean = bn.moving_mean.numpy().copy()
    moving_variance = bn.moving_variance.numpy().copy()
    outputs = np.stack([model(values, training=False).numpy() for _ in range(4)])
    assert np.std(outputs) > 0.01
    np.testing.assert_array_equal(bn.moving_mean.numpy(), moving_mean)
    np.testing.assert_array_equal(bn.moving_variance.numpy(), moving_variance)


def test_bn_and_tent_adaptation_change_only_their_declared_state():
    tf = pytest.importorskip("tensorflow")
    from phase_03_evaluation.run_lndb_mc_dropout_study import adapt_bn, adapt_tent

    views = [tf.keras.Input((20, 20, 6), name=f"view_{i}") for i in range(3)]
    pooled = [tf.keras.layers.GlobalAveragePooling2D()(view) for view in views]
    fused = tf.keras.layers.Concatenate()(pooled)
    normalized = tf.keras.layers.BatchNormalization(name="adapt_bn")(fused)
    hidden = tf.keras.layers.Dense(12, activation="relu")(normalized)
    logits = tf.keras.layers.Dense(1)(hidden)
    model = tf.keras.Model(views, logits)
    synthetic = np.random.default_rng(29).normal(size=(4, 3, 6, 20, 20)).astype(np.float32)
    original = model.get_weights()

    bn_audit = adapt_bn(tf, model, synthetic, np.arange(4), batch_size=4)
    assert bn_audit["changed_bn_running_statistics"] > 0
    assert bn_audit["unexpected_changed_variables"] == 0

    model.set_weights(original)
    tent_audit = adapt_tent(
        tf, model, synthetic, np.arange(4), batch_size=4,
        learning_rate=1e-3, epochs=1,
    )
    assert tent_audit["changed_bn_affine_variables"] > 0
    assert tent_audit["bn_running_statistics_frozen"]
