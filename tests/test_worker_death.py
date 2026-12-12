"""A worker killed during a parallel map must raise, not hang.

Run: python -m pytest tests/
"""
import multiprocessing
import os
import signal
import sys
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.paco_base import pool_map


def _work(i):
    if i == 3:
        os.kill(os.getpid(), signal.SIGKILL)  # as the OOM killer would
    time.sleep(0.05)
    return i


def test_pool_map_returns_results():
    with multiprocessing.get_context("fork").Pool(2) as pool:
        assert pool_map(pool, abs, [-1, -2, 3]) == [1, 2, 3]


def test_dead_worker_raises():
    pool = multiprocessing.get_context("fork").Pool(2)
    t0 = time.time()
    with pytest.raises(RuntimeError, match="worker process died"):
        pool_map(pool, _work, list(range(8)))
    assert time.time() - t0 < 30
