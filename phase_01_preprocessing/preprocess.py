from pathlib import Path
import numpy as np
import SimpleITK as sitk


def read_mhd(path):
    image = sitk.ReadImage(str(path))
    # SimpleITK array order is z,y,x; physical coordinates use x,y,z.
    return sitk.GetArrayFromImage(image).astype(np.float32), image


def normalize_hu(volume, low=-1000.0, high=400.0):
    volume = np.clip(volume, low, high)
    return ((volume - low) / (high - low)).astype(np.float32)


def world_to_voxel(image, xyz_mm):
    """Return array indices (z,y,x) from physical coordinates (x,y,z) in mm."""
    idx_xyz = image.TransformPhysicalPointToIndex(tuple(float(v) for v in xyz_mm))
    return tuple(reversed(idx_xyz))


def crop_patch(volume_zyx, center_zyx, size=32):
    """Centered crop, zero-padding when a candidate lies near a scan edge."""
    starts = [int(c) - size // 2 for c in center_zyx]
    out = np.zeros((size, size, size), dtype=np.float32)
    src_slices, dst_slices = [], []
    for start, dim in zip(starts, volume_zyx.shape):
        lo, hi = max(start, 0), min(start + size, dim)
        src_slices.append(slice(lo, hi))
        dst_slices.append(slice(lo - start, hi - start))
    out[tuple(dst_slices)] = volume_zyx[tuple(src_slices)]
    return out
def extract_candidate_from_normalized(normalized_volume_zyx, image, xyz_mm, size=32):
    """از حجم نرمال‌شده، مختصات کاندید را تبدیل و patch استخراج می‌کند."""
    center = world_to_voxel(image, xyz_mm)
    return crop_patch(normalized_volume_zyx, center, size)


def extract_candidate(
    volume_zyx,
    image,
    xyz_mm,
    size=32,
    hu_min=-1000.0,
    hu_max=400.0,
):
    """نرمال‌سازی حجم و استخراج patch برای یک کاندید."""
    volume = normalize_hu(volume_zyx, low=hu_min, high=hu_max)
    return extract_candidate_from_normalized(volume, image, xyz_mm, size)