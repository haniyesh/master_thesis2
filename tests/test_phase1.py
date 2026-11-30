"""Self-contained synthetic tests for Phase 1; no medical data required."""
import tempfile
from pathlib import Path

import numpy as np
import pytest

sitk = pytest.importorskip("SimpleITK", reason="Install requirements.txt to test MHD I/O")
from tta.preprocess import read_mhd, normalize_hu, world_to_voxel, crop_patch, extract_candidate


def test_hu_window_and_normalization():
    source = np.array([-1200, -1000, -300, 400, 900], dtype=np.float32)
    actual = normalize_hu(source)
    expected = np.array([0.0, 0.0, 700 / 1400, 1.0, 1.0], dtype=np.float32)
    np.testing.assert_allclose(actual, expected, atol=1e-6)
    assert actual.dtype == np.float32


def test_crop_center_and_shape():
    volume = np.arange(40 * 40 * 40, dtype=np.float32).reshape(40, 40, 40)
    patch = crop_patch(volume, (20, 20, 20), size=32)
    assert patch.shape == (32, 32, 32)
    np.testing.assert_array_equal(patch, volume[4:36, 4:36, 4:36])


def test_crop_pads_at_volume_boundary():
    volume = np.ones((10, 10, 10), dtype=np.float32)
    patch = crop_patch(volume, (0, 0, 0), size=4)
    assert patch.shape == (4, 4, 4)
    assert np.count_nonzero(patch) == 8
    assert patch[0, 0, 0] == 0
    assert patch[2, 2, 2] == 1


def test_world_to_voxel_and_mhd_round_trip():
    # Asymmetric dimensions and spacing make axis/order errors easier to catch.
    array_zyx = np.zeros((12, 14, 16), dtype=np.float32)
    image = sitk.GetImageFromArray(array_zyx)
    image.SetOrigin((10.0, 20.0, 30.0))
    image.SetSpacing((2.0, 3.0, 4.0))
    idx_xyz = (5, 6, 7)
    world = image.TransformIndexToPhysicalPoint(idx_xyz)
    assert world_to_voxel(image, world) == (7, 6, 5)  # array order z,y,x

    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "synthetic.mhd"
        sitk.WriteImage(image, str(path))
        read_array, read_image = read_mhd(path)
        assert read_array.shape == (12, 14, 16)
        assert world_to_voxel(read_image, world) == (7, 6, 5)


def test_extract_candidate_returns_normalized_patch():
    arr = np.full((20, 22, 24), -300.0, dtype=np.float32)
    img = sitk.GetImageFromArray(arr)
    world = img.TransformIndexToPhysicalPoint((12, 11, 10))
    patch = extract_candidate(arr, img, world, size=8)
    assert patch.shape == (8, 8, 8)
    assert patch.dtype == np.float32
    np.testing.assert_allclose(patch, 0.5, atol=1e-6)
