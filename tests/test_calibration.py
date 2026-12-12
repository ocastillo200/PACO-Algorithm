"""Null calibration: realizations, coherence, effective number, and the
normalization to unit width.

Run: python -m pytest tests/
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.calibration import (annulus_edges, annulus_widths, calibrate_null,
                             coherent_fraction, effective_number, exclusion_mask,
                             normalize, null_angles, null_offsets,
                             null_offsets_nonzero, self_calibrate)
from src.fast_paco import FastPACO
from test_parallel_identity import FWHM, _data


def test_null_angles_and_offsets():
    pa = np.arange(10.0)
    assert np.array_equal(null_angles(pa, 0), -pa)
    assert null_angles(pa, 3)[0] == -3.0 and null_angles(pa, 3)[-1] == -2.0
    assert null_offsets(100, 4) == [0, 25, 50, 75]
    assert null_offsets(5, 50) == [0, 1, 2, 3, 4]
    assert null_offsets_nonzero(100, 3) == [25, 50, 75]
    assert null_offsets_nonzero(5, 50) == [1, 2, 3, 4]


def test_coherent_fraction():
    pa = np.linspace(0.0, 60.0, 100)
    # A constant shift keeps every frame on one (rotated) trajectory.
    assert coherent_fraction(pa, pa - 20.0, 30.0, 3.0) == 1.0
    # Opposite rotation: only the frames near the crossing stay coherent.
    assert coherent_fraction(pa, -pa, 30.0, 3.0) < 0.2


def test_normalize_gives_unit_width():
    rng = np.random.default_rng(1)
    snr = 0.3 * rng.standard_normal((80, 80))
    edges = annulus_edges(snr.shape, FWHM)
    z = normalize(snr, edges, annulus_widths(snr, edges))
    assert np.allclose(annulus_widths(z, edges), 1.0)


def test_exclusion_mask_drops_source_annulus():
    keep = exclusion_mask((64, 64), [(32 + 20, 32)], fwhm=3.0)
    assert not keep[32, 32 + 20] and not keep[32 + 20, 32]
    assert keep[32, 32 + 5] and keep[32, 32 + 30]


def test_effective_number():
    rng = np.random.default_rng(2)
    keep = np.ones((30, 30), bool)
    same = np.repeat(rng.standard_normal((1, 30, 30)), 4, axis=0)
    indep = rng.standard_normal((4, 30, 30))
    assert abs(effective_number(same, keep) - 1.0) < 1e-6
    assert effective_number(indep, keep) > 3.5


def test_calibrate_null_runs_and_normalizes():
    cube, pa, psf = _data()
    cal = calibrate_null(cube, pa, psf, FWHM, 1.0, n_maps=3, cpu=1, keep_maps=True)
    assert cal.offsets == [4, 8, 12] and cal.maps.shape == (3,) + cube.shape[1:]
    assert np.all(np.isfinite(cal.widths)) and np.all(cal.widths > 0)
    z = cal.normalize(cal.maps[0])
    assert np.isfinite(z).any()


def test_interpolation_order_reaches_the_map_and_the_calibration():
    cube, pa, psf = _data()
    linear = FastPACO(cube, pa, psf, fwhm=FWHM, pixscale=1.0, verbose=False).run(cpu=1)
    cubic = FastPACO(cube, pa, psf, fwhm=FWHM, pixscale=1.0, verbose=False,
                     interpolation_order=3).run(cpu=1)
    assert not np.array_equal(linear, cubic, equal_nan=True)
    assert FastPACO(cube, pa, psf, fwhm=FWHM, pixscale=1.0).interpolation_order == 1
    default = calibrate_null(cube, pa, psf, FWHM, 1.0, n_maps=2, cpu=1)
    order3 = calibrate_null(cube, pa, psf, FWHM, 1.0, n_maps=2, cpu=1, interpolation_order=3)
    assert not np.array_equal(default.widths, order3.widths, equal_nan=True)


def test_self_calibration_gives_unit_width_and_ignores_a_source():
    rng = np.random.default_rng(0)
    snr = 3.0 * rng.normal(size=(120, 120))
    cal = self_calibrate(snr, FWHM)
    assert cal.method == "self" and np.all(np.abs(cal.widths - 3.0) < 0.6)
    z = cal.normalize(snr)
    assert abs(np.nanstd(z) - 1) < 0.1
    bright = snr.copy()
    bright[30, 60] = 500.0
    assert np.allclose(self_calibrate(bright, FWHM).widths, cal.widths, atol=0.1)

