"""Phase 1 preprocessing API exposed through the documented ``tta`` package."""

from phase_01_preprocessing.preprocess import (
    crop_patch,
    extract_candidate,
    normalize_hu,
    read_mhd,
    world_to_voxel,
)

__all__ = [
    "read_mhd",
    "normalize_hu",
    "world_to_voxel",
    "crop_patch",
    "extract_candidate",
]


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
