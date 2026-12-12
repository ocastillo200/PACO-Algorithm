"""The run's total memory: workers and fixed arrays are paid for before the
cache and the batches are sized (review round 1, R16)."""
import warnings

import numpy as np
import pytest

from src.full_paco import PACO

GiB = 1024**3


def _obj(**kw):
    rng = np.random.default_rng(0)
    cube = rng.normal(size=(20, 41, 41))
    psf = np.exp(-((np.arange(11) - 5)[:, None] ** 2 + (np.arange(11) - 5)[None, :] ** 2) / 4.0)
    return PACO(cube, np.linspace(0, 40, 20), psf, fwhm=3.0, **kw)


def test_fit_keeps_workers_when_budget_is_ample():
    p = _obj()
    p._worker_uss = 50 * 1024**2
    n, left = p._fit_workers(8, 4 * GiB, fixed_bytes=0, min_bytes=1024**2, work_bytes=0)
    assert n == 8
    assert left == 4 * GiB - 8 * int(50 * 1024**2 * 1.75)


def test_fit_reduces_workers_to_stay_within_budget():
    p = _obj()
    p._worker_uss = 100 * 1024**2          # 175 MiB planned per worker
    with pytest.warns(RuntimeWarning, match="instead of 32"):
        n, left = p._fit_workers(32, 1 * GiB, fixed_bytes=0, min_bytes=100 * 1024**2,
                                 work_bytes=0)
    assert 1 < n < 32
    assert left >= 100 * 1024**2
    assert n * 175 * 1024**2 + left <= 1 * GiB


def test_fit_raises_before_running_when_nothing_fits():
    p = _obj()
    p._worker_uss = 100 * 1024**2
    with pytest.raises(MemoryError, match="needs at least"):
        p._fit_workers(4, 10 * 1024**2, fixed_bytes=20 * 1024**2, min_bytes=1024**2,
                       work_bytes=0)


def test_memory_limit_bounds_the_budget():
    p = _obj(memory_limit=64.0)            # far above what the test uses
    q = _obj(memory_limit=0.01)            # below the interpreter itself
    assert p._memory_budget_bytes() > q._memory_budget_bytes() == 0


def test_probe_measures_a_worker():
    p = _obj()
    b = p._worker_bytes(0)
    assert b >= int(16 * 1024**2 * 1.75)


def test_small_limit_still_gives_identical_map():
    ref = _obj().run(cpu=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        out = _obj(memory_limit=0.6).run(cpu=2)
    np.testing.assert_array_equal(ref, out)


def test_invalid_memory_limit():
    with pytest.raises(ValueError):
        _obj(memory_limit=0)
