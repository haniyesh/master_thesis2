import numpy as np

from phase_02_source_model.prepare_mgi_inputs import crop_pad, make_three_views, norm_hu
from phase_06_evaluation.evaluate_luna16_froc import (
    build_froc_vectors, compute_froc, read_scan_ids,
)


def test_mgi_preprocessing_shapes_and_padding():
    vol = np.arange(6 * 8 * 10, dtype=np.float32).reshape(6, 8, 10)
    patch = crop_pad(vol, (0, 0, 0))
    assert patch.shape == (28, 42, 42)
    assert np.all(patch[:14] == 0)
    assert norm_hu(np.array([-1200, -1000, 400, 600])).tolist() == [0.0, 0.0, 1.0, 1.0]
    views = make_three_views(np.zeros((28, 42, 42), dtype=np.float32))
    assert views.shape == (3, 6, 20, 20)
    assert views.dtype == np.float32


def test_official_scan_list_has_no_header(tmp_path):
    p = tmp_path / 'seriesuids.csv'
    p.write_text('scan-a\nscan-b\n')
    assert read_scan_ids(p) == ['scan-a', 'scan-b']


def test_official_froc_matching_ignores_excluded_and_counts_misses():
    scans = ['scan-a', 'scan-b']
    predictions = {
        'scan-a': [
            {'id': 0, 'coordX': 0., 'coordY': 0., 'coordZ': 0., 'probability': .9},
            {'id': 1, 'coordX': 10., 'coordY': 0., 'coordZ': 0., 'probability': .8},
            {'id': 2, 'coordX': 20., 'coordY': 0., 'coordZ': 0., 'probability': .7},
        ],
        'scan-b': [
            {'id': 3, 'coordX': 100., 'coordY': 0., 'coordZ': 0., 'probability': .6},
        ],
    }
    included = {
        'scan-a': [{'coordX': '0', 'coordY': '0', 'coordZ': '0', 'diameter_mm': '4'}],
        'scan-b': [{'coordX': '0', 'coordY': '0', 'coordZ': '0', 'diameter_mm': '4'}],
    }
    excluded = {'scan-a': [{'coordX': '10', 'coordY': '0', 'coordZ': '0', 'diameter_mm': '-1'}]}
    gt, scores, scan_for_item, ignore, counts = build_froc_vectors(
        predictions, included, excluded, scans)
    assert counts == {
        'true_positives': 1, 'false_positives': 2, 'false_negatives': 1,
        'ignored_candidates_on_excluded_findings': 1,
        'duplicate_candidates_ignored': 0, 'reference_nodules': 2,
    }
    assert ignore.tolist().count(True) == 1
    fps, sens, _ = compute_froc(gt, scores, ignore, n_scans=2, total_nodules=2)
    assert np.all(np.diff(fps) >= 0)
    assert np.all(np.diff(sens) >= 0)
