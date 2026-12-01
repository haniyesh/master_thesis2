#!/usr/bin/env python3
"""Visualize LNDb CT scans or processed MGI candidate patches.

Examples:
  # Raw CT scan (3 views around center slice)
  ./.venv_tf312/bin/python phase_03_evaluation/view_lndb.py --scan LNDb-0001

  # Raw CT scan at specific axial slice, save image
  ./.venv_tf312/bin/python phase_03_evaluation/view_lndb.py --scan LNDb-0001 --z 120 --out /tmp/lndb.png

  # Processed 32x32x32 candidate patch
  ./.venv_tf312/bin/python phase_03_evaluation/view_lndb.py --candidate-id 0 --out /tmp/patch.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DEFAULT_IMAGE_ROOT = Path.home() / "LNDb" / "images"
DEFAULT_INPUTS = Path.home() / "LNDb" / "processed_mgi" / "inputs.npy"
DEFAULT_META = Path.home() / "LNDb" / "processed_mgi" / "metadata.csv"


def find_scan(scan_id: str, image_root: Path) -> Path:
    matches = sorted(image_root.rglob(f"{scan_id}.mhd"))
    if not matches:
        raise FileNotFoundError(f"Scan not found: {scan_id}.mhd under {image_root}")
    return matches[0]


def show_raw_scan(args: argparse.Namespace) -> None:
    try:
        import SimpleITK as sitk
    except Exception as exc:
        raise SystemExit(
            "SimpleITK required for raw CT viewing. Run with an env that has it, e.g. ./.venv_tf312/bin/python"
        ) from exc

    scan_path = Path(args.mhd) if args.mhd else find_scan(args.scan, Path(args.image_root))
    image = sitk.ReadImage(str(scan_path))
    vol = sitk.GetArrayFromImage(image).astype(np.float32)  # z, y, x
    spacing = image.GetSpacing()  # x, y, z

    z = args.z if args.z is not None else vol.shape[0] // 2
    y = args.y if args.y is not None else vol.shape[1] // 2
    x = args.x if args.x is not None else vol.shape[2] // 2
    for name, idx, dim in [("z", z, vol.shape[0]), ("y", y, vol.shape[1]), ("x", x, vol.shape[2])]:
        if not 0 <= idx < dim:
            raise ValueError(f"{name}={idx} out of range [0, {dim - 1}]")

    vmin, vmax = np.percentile(vol, [1, 99])
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    views = [
        ("Axial", vol[z, :, :], f"z={z}"),
        ("Coronal", vol[:, y, :], f"y={y}"),
        ("Sagittal", vol[:, :, x], f"x={x}"),
    ]
    for ax, (title, sl, idx_label) in zip(axes, views):
        ax.imshow(sl, cmap="gray", vmin=vmin, vmax=vmax)
        ax.set_title(f"{title} ({idx_label})")
        ax.axis("off")

    fig.suptitle(f"{scan_path.stem} | shape={vol.shape} zyx | spacing={spacing} xyz mm", fontsize=11)
    fig.tight_layout()
    save_or_show(fig, args.out)


def show_candidate_patch(args: argparse.Namespace) -> None:
    inputs = np.load(Path(args.inputs), mmap_mode="r")
    meta = pd.read_csv(Path(args.metadata))
    idx = args.candidate_id
    if idx < 0 or idx >= len(inputs):
        raise ValueError(f"candidate-id {idx} out of range [0, {len(inputs) - 1}]")

    patch = np.asarray(inputs[idx], dtype=np.float32)
    row = meta.iloc[idx] if idx < len(meta) else {}
    z = args.z if args.z is not None else patch.shape[0] // 2
    y = args.y if args.y is not None else patch.shape[1] // 2
    x = args.x if args.x is not None else patch.shape[2] // 2

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    views = [
        ("Axial", patch[z, :, :], f"z={z}"),
        ("Coronal", patch[:, y, :], f"y={y}"),
        ("Sagittal", patch[:, :, x], f"x={x}"),
    ]
    for ax, (title, sl, idx_label) in zip(axes, views):
        ax.imshow(sl, cmap="gray", vmin=0.0, vmax=1.0)
        ax.set_title(f"{title} ({idx_label})")
        ax.axis("off")

    seriesuid = row.get("seriesuid", "unknown")
    coord = ""
    if all(k in row for k in ["coordX", "coordY", "coordZ"]):
        coord = f" | xyz=({row['coordX']:.2f},{row['coordY']:.2f},{row['coordZ']:.2f}) mm"
    fig.suptitle(f"candidate={idx} | {seriesuid}{coord}", fontsize=11)
    fig.tight_layout()
    save_or_show(fig, args.out)


def save_or_show(fig: plt.Figure, out: str | None) -> None:
    if out:
        out_path = Path(out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {out_path}")
    else:
        plt.show()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="View LNDb CT scans or processed candidate patches.")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--scan", help="LNDb scan ID, e.g. LNDb-0001")
    src.add_argument("--mhd", help="Path to .mhd scan file")
    src.add_argument("--candidate-id", type=int, help="Index into processed_mgi/inputs.npy")

    parser.add_argument("--image-root", default=str(DEFAULT_IMAGE_ROOT), help="Root directory containing LNDb .mhd files")
    parser.add_argument("--inputs", default=str(DEFAULT_INPUTS), help="Path to processed inputs.npy")
    parser.add_argument("--metadata", default=str(DEFAULT_META), help="Path to processed metadata.csv")
    parser.add_argument("--x", type=int, default=None, help="Slice index for sagittal plane")
    parser.add_argument("--y", type=int, default=None, help="Slice index for coronal plane")
    parser.add_argument("--z", type=int, default=None, help="Slice index for axial plane")
    parser.add_argument("--out", help="Save figure to file instead of opening a window")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.candidate_id is not None:
        show_candidate_patch(args)
    else:
        show_raw_scan(args)


if __name__ == "__main__":
    main()
