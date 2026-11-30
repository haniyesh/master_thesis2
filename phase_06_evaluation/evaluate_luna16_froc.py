"""Python 3 implementation of the LUNA16 candidate FROC/CPM evaluation.

The matching, excluded-finding handling, 100-mark cap, scan-level bootstrap,
and seven CPM operating points follow the public LUNA16 evaluation script.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_curve

POINTS = np.asarray([0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0])
OFFICIAL_GRID = np.linspace(0.125, 8.0, num=10001)


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def read_scan_ids(path):
    # Official seriesuids.csv is a one-column file with no header row.
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    return [row[0] for row in rows if row]


def candidate_rows_by_scan(path, scan_ids, max_marks=100):
    rows_by_scan = defaultdict(list)
    for idx, r in enumerate(read_csv(path)):
        uid = r["seriesuid"]
        if uid not in scan_ids:
            raise ValueError(f"Prediction contains unknown scan UID: {uid}")
        p = float(r["probability"])
        if not math.isfinite(p):
            raise ValueError(f"Non-finite probability at prediction row {idx + 2}")
        rows_by_scan[uid].append({
            "coordX": float(r["coordX"]), "coordY": float(r["coordY"]),
            "coordZ": float(r["coordZ"]), "probability": p, "id": idx,
        })
    if set(rows_by_scan) != scan_ids:
        missing = len(scan_ids - set(rows_by_scan))
        raise ValueError(f"Predictions must include candidates for all {len(scan_ids)} scans; {missing} scans are missing")
    if max_marks > 0:
        for uid, candidates in rows_by_scan.items():
            if len(candidates) > max_marks:
                # Match the reference evaluator's threshold and stable row order.
                threshold = sorted((c["probability"] for c in candidates), reverse=True)[max_marks]
                kept = []
                for c in candidates:
                    if len(kept) >= max_marks:
                        break
                    if c["probability"] > threshold:
                        kept.append(c)
                rows_by_scan[uid] = kept
    return rows_by_scan


def build_froc_vectors(predictions, included, excluded, scan_ids):
    gt, scores, scan_for_item, ignore = [], [], [], []
    total_nodules = 0
    tp = fp = fn = ignored_marks = duplicate_marks = 0
    min_score = -1.0e9
    for uid in scan_ids:
        candidates = predictions.get(uid, [])
        remaining = {c["id"]: c for c in candidates}
        for annotation, state in [(a, "included") for a in included.get(uid, [])] + [(a, "excluded") for a in excluded.get(uid, [])]:
            x, y, z = (float(annotation[k]) for k in ("coordX", "coordY", "coordZ"))
            diameter = float(annotation.get("diameter_mm", -1))
            if diameter < 0:
                diameter = 10.0
            radius2 = (diameter / 2.0) ** 2
            matches = [c for c in candidates if (x-c["coordX"])**2 + (y-c["coordY"])**2 + (z-c["coordZ"])**2 < radius2]
            if state == "excluded":
                for c in matches:
                    if c["id"] in remaining:
                        del remaining[c["id"]]
                        ignored_marks += 1
                continue

            total_nodules += 1
            if matches:
                for c in matches:
                    remaining.pop(c["id"], None)
                if len(matches) > 1:
                    duplicate_marks += len(matches) - 1
                gt.append(1.0); scores.append(max(c["probability"] for c in matches))
                scan_for_item.append(uid); ignore.append(False); tp += 1
            else:
                # A missed reference nodule is retained in the denominator but
                # excluded from the ROC vectors, as in the LUNA16 evaluator.
                gt.append(1.0); scores.append(min_score); scan_for_item.append(uid); ignore.append(True); fn += 1
        for c in remaining.values():
            gt.append(0.0); scores.append(c["probability"]); scan_for_item.append(uid); ignore.append(False); fp += 1

    return (np.asarray(gt), np.asarray(scores), np.asarray(scan_for_item), np.asarray(ignore, dtype=bool),
            {"true_positives": tp, "false_positives": fp, "false_negatives": fn,
             "ignored_candidates_on_excluded_findings": ignored_marks,
             "duplicate_candidates_ignored": duplicate_marks, "reference_nodules": total_nodules})


def compute_froc(gt, scores, ignored, n_scans, total_nodules):
    keep = ~ignored
    g, s = gt[keep], scores[keep]
    detected = float(g.sum())
    if total_nodules <= 0 or not len(g):
        raise ValueError("No included nodules/candidates available for FROC")
    fpr, tpr, thresholds = roc_curve(g, s)
    negatives = len(g) - detected
    fps = fpr * negatives / n_scans
    sensitivity = tpr * detected / total_nodules
    return fps, sensitivity, thresholds


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--annotations", required=True)
    p.add_argument("--excluded", required=True)
    p.add_argument("--seriesuids", required=True)
    p.add_argument("--predictions", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--bootstrap-samples", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    annotations = read_csv(a.annotations)
    excluded = read_csv(a.excluded)
    scan_ids = read_scan_ids(a.seriesuids)
    scan_set = set(scan_ids)
    if len(scan_set) != 888 or len(scan_ids) != len(scan_set):
        raise ValueError(f"Official LUNA16 evaluation expects 888 unique scans; found {len(scan_set)}")
    included_by_scan, excluded_by_scan = defaultdict(list), defaultdict(list)
    for r in annotations:
        included_by_scan[r["seriesuid"]].append(r)
    for r in excluded:
        excluded_by_scan[r["seriesuid"]].append(r)
    predictions = candidate_rows_by_scan(a.predictions, scan_set)
    gt, scores, scan_for_item, ignored, counts = build_froc_vectors(
        predictions, included_by_scan, excluded_by_scan, scan_ids)
    fps, sens, _ = compute_froc(gt, scores, ignored, len(scan_ids), counts["reference_nodules"])
    sens_grid = np.interp(OFFICIAL_GRID, fps, sens)
    values = np.asarray([sens_grid[np.argmin(np.abs(OFFICIAL_GRID - x))] for x in POINTS])
    cpm = float(values.mean())

    rng = np.random.RandomState(a.seed)
    per_scan = {uid: np.flatnonzero(scan_for_item == uid) for uid in scan_ids}
    bootstrap_cpms = []
    for _ in range(a.bootstrap_samples):
        sampled = rng.choice(scan_ids, size=len(scan_ids), replace=True)
        idx = np.concatenate([per_scan[uid] for uid in sampled])
        nodules_in_sample = int(gt[idx].sum())
        bfps, bsens, _ = compute_froc(gt[idx], scores[idx], ignored[idx], len(scan_ids), nodules_in_sample)
        bootstrap_grid = np.interp(OFFICIAL_GRID, bfps, bsens)
        bootstrap_points = np.asarray([bootstrap_grid[np.argmin(np.abs(OFFICIAL_GRID - x))] for x in POINTS])
        bootstrap_cpms.append(float(bootstrap_points.mean()))
    if bootstrap_cpms:
        ordered = np.sort(bootstrap_cpms)
        ci = [float(ordered[math.floor(0.025 * len(ordered))]),
              float(ordered[math.floor(0.975 * len(ordered))])]
    else:
        ci = None

    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    result = {**counts, "num_scans": len(scan_ids), "num_candidates_after_100_mark_cap": int(len(predictions) and sum(map(len, predictions.values()))),
              "cpm": cpm, "sensitivities": {str(x): float(y) for x, y in zip(POINTS, values)},
              "bootstrap_samples": a.bootstrap_samples, "bootstrap_seed": a.seed, "cpm_95pct_percentile_ci": ci}
    (out / "luna16_froc_summary.json").write_text(json.dumps(result, indent=2))
    with (out / "luna16_froc_points.csv").open("w", newline="") as f:
        w = csv.writer(f); w.writerow(["fp_per_scan", "sensitivity"]); w.writerows(zip(POINTS, values))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
