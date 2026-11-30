from pathlib import Path
import numpy as np
import pandas as pd
import SimpleITK as sitk

ROOT = Path.home() / "master_thesis2"

# Exact source scans selected for the LUNA16 experiments
SOURCE_META = ROOT / "data/mgi_inputs_v2_safe/metadata.csv"
SOURCE_MANIFEST = ROOT / "data/mgi_scan_subset_20pct_manifest.csv"

# LNDb target scans used in this experiment
TARGET_CANDIDATES = Path.home() / "LNDb/metadata/target_candidates_unlabeled.csv"

LUNA_DIR = ROOT / "data"
LNDB_DIR = Path.home() / "LNDb/images/data0"

def get_scan_info(path, domain):
    reader = sitk.ImageFileReader()
    reader.SetFileName(str(path))
    reader.ReadImageInformation()

    spacing = reader.GetSpacing()  # XYZ
    size = reader.GetSize()        # XYZ

    sx, sy, sz = spacing

    return {
        "domain": domain,
        "seriesuid": path.stem,
        "spacing_x": sx,
        "spacing_y": sy,
        "spacing_z": sz,
        "size_x": size[0],
        "size_y": size[1],
        "size_z": size[2],
        # Same raw crop dimensions used by the preprocessing pipeline.
        "crop_x_mm": 42 * sx,
        "crop_y_mm": 42 * sy,
        "crop_z_mm": 28 * sz,
    }

def summarize(df, domain):
    print(f"\n========== {domain} ==========")
    print("Scans:", len(df))

    columns = [
        "spacing_x", "spacing_y", "spacing_z",
        "crop_x_mm", "crop_y_mm", "crop_z_mm"
    ]

    for col in columns:
        s = df[col]
        print(f"\n{col}:")
        print(
            f"min={s.min():.4f}, "
            f"Q1={s.quantile(.25):.4f}, "
            f"median={s.median():.4f}, "
            f"Q3={s.quantile(.75):.4f}, "
            f"max={s.max():.4f}, "
            f"mean={s.mean():.4f}"
        )

# ---------- LUNA16: exact selected source scans ----------

for p in [SOURCE_META, SOURCE_MANIFEST]:
    if not p.is_file():
        raise FileNotFoundError(p)

meta = pd.read_csv(SOURCE_META, usecols=["seriesuid"])
manifest = pd.read_csv(SOURCE_MANIFEST)

if "row" not in manifest.columns:
    raise ValueError("Source manifest has no 'row' column.")

rows = manifest["row"].astype(int).to_numpy()

if rows.min() < 0 or rows.max() >= len(meta):
    raise ValueError("Manifest row indices are outside source metadata.")

source_uids = sorted(
    meta.iloc[rows]["seriesuid"].astype(str).unique()
)

luna_files = {p.stem: p for p in LUNA_DIR.rglob("*.mhd")}

missing_luna = sorted(set(source_uids) - set(luna_files))
if missing_luna:
    raise FileNotFoundError(
        f"{len(missing_luna)} selected LUNA scans lack MHD files. "
        f"Examples: {missing_luna[:5]}"
    )

# ---------- LNDb: scans represented in target candidates ----------

target = pd.read_csv(TARGET_CANDIDATES)
target_uids = sorted(target["seriesuid"].astype(str).unique())

lndb_files = {p.stem: p for p in LNDB_DIR.rglob("*.mhd")}

missing_lndb = sorted(set(target_uids) - set(lndb_files))
if missing_lndb:
    raise FileNotFoundError(
        f"{len(missing_lndb)} target scans lack MHD files: {missing_lndb[:5]}"
    )

print("LUNA16 selected unique scans:", len(source_uids))
print("LNDb candidate-associated scans:", len(target_uids))

luna_df = pd.DataFrame([
    get_scan_info(luna_files[uid], "LUNA16")
    for uid in source_uids
])

lndb_df = pd.DataFrame([
    get_scan_info(lndb_files[uid], "LNDb")
    for uid in target_uids
])

summarize(luna_df, "LUNA16 SOURCE")
summarize(lndb_df, "LNDb TARGET")

print("\n========== MEDIAN PHYSICAL CROP COMPARISON ==========")

for col in ["crop_x_mm", "crop_y_mm", "crop_z_mm"]:
    a = luna_df[col].median()
    b = lndb_df[col].median()
    print(
        f"{col}: LUNA16={a:.3f} mm | LNDb={b:.3f} mm | "
        f"target/source={b/a:.3f}"
    )

out = ROOT / "phase_06_evaluation/luna_lndb_spacing_comparison.csv"
out.parent.mkdir(parents=True, exist_ok=True)

pd.concat([luna_df, lndb_df], ignore_index=True).to_csv(out, index=False)

print("\nSaved scan-level metadata:", out)
