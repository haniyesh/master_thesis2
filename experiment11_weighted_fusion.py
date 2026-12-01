import sys
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import roc_auc_score, confusion_matrix

sys.path.insert(0, "phase_02_source_model")
from model_tf2 import build_mgi_cnn

ROOT = "data/LNDb/mgi_candidate_level_43"
CHECKPOINT_ROOT = "runs/mgi_tf2_scan20_paper_cv"

x = np.load(f"{ROOT}/inputs.npy")
meta = pd.read_csv(f"{ROOT}/metadata.csv")
y = meta["class_label"].to_numpy().astype(int)

views = [
    np.ascontiguousarray(x[:, i].transpose(0, 2, 3, 1))
    for i in range(3)
]

alphas = [0.0, 0.25, 0.5, 0.75, 1.0]
ensemble = {a: [] for a in alphas}

for fold in range(5):
    print(f"Processing fold {fold}...", flush=True)

    model = build_mgi_cnn(paper_settings=True)

    model.load_weights(
        f"{CHECKPOINT_ROOT}/fold{fold}/"
        "manifest_subset/final.weights.h5"
    )

    fusion = model.get_layer("elementwise_stream_fusion")

    extractor = tf.keras.Model(
        inputs=model.inputs,
        outputs=fusion.input
    )

    classifier = tf.keras.Model(
        inputs=fusion.output,
        outputs=model.output
    )

    zi, zo = extractor.predict(
        views, batch_size=16, verbose=0
    )

    for alpha in alphas:
        features = 2 * (
            alpha * zi + (1 - alpha) * zo
        )

        logits = classifier.predict(
            features, batch_size=16, verbose=0
        )

        probabilities = tf.sigmoid(logits).numpy().ravel()
        ensemble[alpha].append(probabilities)

    del model, extractor, classifier
    tf.keras.backend.clear_session()


from sklearn.metrics import roc_curve

prediction_df = meta[["row_index", "LNDbID", "class_label"]].copy()

print("\n===== SENSITIVITY AT SPECIFICITY >= 95% =====")

for alpha in alphas:
    p = np.mean(ensemble[alpha], axis=0)
    prediction_df[f"alpha_{alpha:.2f}"] = p

    fpr, tpr, thresholds = roc_curve(y, p)
    valid = np.where(fpr <= 0.05 + 1e-12)[0]
    best = valid[np.argmax(tpr[valid])]

    print(
        f"alpha={alpha:.2f} | "
        f"Sensitivity={tpr[best]:.4f} | "
        f"Specificity={1-fpr[best]:.4f} | "
        f"Threshold={thresholds[best]:.4f}"
    )

prediction_df.to_csv("experiment12_predictions.csv", index=False)
print("Saved: experiment12_predictions.csv")

print("\n========== EXPERIMENT 11 RESULTS ==========")

results = []

for alpha in alphas:
    p = np.mean(ensemble[alpha], axis=0)

    tn, fp, fn, tp = confusion_matrix(
        y, p >= 0.5, labels=[0, 1]
    ).ravel()

    auc = roc_auc_score(y, p)
    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)

    results.append({
        "alpha": alpha,
        "auc": auc,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn
    })

    print(
        f"alpha={alpha:.2f} | "
        f"AUC={auc:.4f} | "
        f"Sensitivity={sensitivity:.4f} | "
        f"Specificity={specificity:.4f} | "
        f"TP={tp} FP={fp}"
    )

pd.DataFrame(results).to_csv(
    "experiment11_results.csv", index=False
)

print("\nSaved: experiment11_results.csv")
