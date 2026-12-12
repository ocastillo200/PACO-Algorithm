#!/usr/bin/env python3
"""
Where ring traversal spends its time: Full PACO on a synthetic cube, native
order against ring traversal with several scheduling settings.

For each run: wall time; the parent's own time (outside pool.map, i.e. serial);
the wall time of the prefill and sweep maps; the CPU time of the workers; and
their idle share,

    idle = 1 - worker CPU / (nproc * wall time)

which includes what the barrier at the end of each map costs. No memory
sampler runs here, so comparing with bench_full_cube_comparison.py --memory-backend
pss shows what the sampler itself costs. `--chunks c` splits a
map in c chunks per worker (pool.map's default is 4). `--bin-widths` sets the
ring width in px. All runs must give the same map; the script checks it.

    python3 benchmarks/ring_profile.py --shape 200,120,120 --nproc 32 \\
        --chunks 4 16 64 --bin-widths 2 4 8 --repeats 3 --csv out.csv
"""
import argparse
import csv
import math
import os
import resource
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_full_cube_comparison as bench
from _common import make_synthetic_dataset, make_test_positions
from src import full_paco as fp

ORIGINAL_MAP = fp.pool_map
PHASES = {"_prefill_worker": "prefill", "_process_pixel_worker": "sweep"}


def timed_map(chunks, wall):
    def pool_map(pool, fn, tasks, chunks_per_worker=None):
        n = len(pool._pool)
        size = max(1, math.ceil(len(tasks) / (chunks * n)))
        pids = sorted(p.pid for p in pool._pool)
        t0 = time.perf_counter()
        result = pool.map_async(fn, tasks, chunksize=size)
        while not result.ready():
            result.wait(1.0)
            if not result.ready() and sorted(p.pid for p in pool._pool) != pids:
                pool.terminate()
                raise RuntimeError("a worker process died")
        wall[PHASES.get(fn.__name__, "other")] += time.perf_counter() - t0
        return result.get()
    return pool_map


def children_cpu():
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return r.ru_utime + r.ru_stime


def one(name, cls, kwargs, cube, pa, psf, phi0s, nproc, fwhm, chunks=None):
    wall = {"prefill": 0.0, "sweep": 0.0, "other": 0.0}
    if chunks is not None:
        fp.pool_map = timed_map(chunks, wall)
    obj = cls(cube, pa, psf, fwhm=fwhm, verbose=False, **kwargs)
    cpu0 = children_cpu()
    t0 = time.perf_counter()
    a, b = obj.PACOCalc(phi0s, cpu=nproc, use_gpu=False)
    t = time.perf_counter() - t0
    fp.pool_map = ORIGINAL_MAP
    busy = children_cpu() - cpu0
    inside = wall["prefill"] + wall["sweep"]
    row = {"design": name, "nproc": nproc, "time_s": round(t, 2), "worker_cpu_s": round(busy, 1),
           "hit_rate": round(obj.last_cache_stats["hit_rate"], 4)}
    row["idle"] = round(1 - busy / (nproc * t), 3)
    if chunks is not None:
        row.update(prefill_s=round(wall["prefill"], 2), sweep_s=round(wall["sweep"], 2),
                   parent_s=round(t - inside, 2))
    return row, (a, b)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shape", default="200,120,120")
    ap.add_argument("--nproc", type=int, nargs="+", default=[8])
    ap.add_argument("--chunks", type=int, nargs="+", default=[4, 16, 64])
    ap.add_argument("--bin-widths", type=float, nargs="+", default=[2, 4, 8])
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--fwhm", type=float, default=3.72)
    ap.add_argument("--csv")
    args = ap.parse_args()
    T, H, W = map(int, args.shape.split(","))
    cube, pa, psf = make_synthetic_dataset(T, H, W, fwhm=args.fwhm)[:3]
    phi0s = make_test_positions(H, W, H * W, sampling="full")
    rows = []
    for nproc in args.nproc:
        configs = [("native", bench.PACO_SharedMemNoRing, {}, None)]
        configs += [(f"ring w=2 c={c}", fp.PACO, {"radius_bin_width": 2.0}, c) for c in args.chunks]
        configs += [(f"ring w={w:g} c=4", fp.PACO, {"radius_bin_width": w}, 4)
                    for w in args.bin_widths if w != 2]
        reference = None
        for repeat in range(args.repeats):
            for name, cls, kw, c in configs:
                row, (a, b) = one(name, cls, kw, cube, pa, psf, phi0s, nproc, args.fwhm, c)
                if reference is None:
                    reference = (a, b)
                same = (np.array_equal(a, reference[0], equal_nan=True)
                        and np.array_equal(b, reference[1], equal_nan=True))
                row.update(repeat=repeat, identical=same)
                rows.append(row)
                print(row, flush=True)
    if args.csv:
        keys = sorted({k for r in rows for k in r})
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
