"""EIDC scoring: the counts behind F1, and the self-calibration."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from challenge.eidc_scoring import compute_metrics_for_positions


def _map():
    rng = np.random.default_rng(0)
    return rng.normal(size=(80, 80))


def test_detection_and_false_positive():
    m = _map()
    m[20, 60] = 12.0   # injected, at (x, y) = (60, 20)
    m[60, 20] = 12.0   # not injected
    r = compute_metrics_for_positions(m, [(60, 20)], 4.0)
    assert (r["n_det"], r["n_fp"]) == (1, 1)
    assert abs(r["f1"] - 2 / 3) < 1e-9


def test_two_peaks_on_one_companion_count_once():
    m = _map()
    m[20, 60] = 12.0
    m[20, 64] = 11.0
    r = compute_metrics_for_positions(m, [(60, 20), (20, 60)], 5.0)
    assert (r["n_det"], r["n_fp"]) == (1, 0)
    assert r["tpr"].max() <= 1.0


def test_no_injection_counts_false_positives_only():
    m = _map()
    m[60, 20] = 12.0
    r = compute_metrics_for_positions(m, [], 4.0)
    assert (r["n_det"], r["n_fp"], r["f1"]) == (0, 1, 0.0)
