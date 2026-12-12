#!/usr/bin/env python3
"""
Review round 1, S19: the peak memory of a run as the kernel counts it
against a limit (cgroup v2 memory.peak), next to the proportional set size
(PSS) that the paper reports. Run it in a scope of its own, so that the
cgroup holds this run only, e.g. for the HR 8799 frame of Table 8:

    systemd-run --user --scope --quiet python3 benchmarks/s19_cgroup_peak.py \\
        --dataset hr8799 --method full --cpu 32 --size 1024 \\
        --cube data/HR8799/center_im.fits --angles data/HR8799/rotnth.fits \\
        --psf data/HR8799/median_unsat.fits

Prints one line, S19_RESULT {json}, and appends it to
challenge/outputs/review_r1/s19_cgroup_peak.csv.
"""
import argparse
import csv
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))

import numpy as np

import round3_experiments as r3
from src.fast_paco import FastPACO
from src.full_paco import PACO
from src.paco_base import cgroup_memory_peak

OUT = os.path.join(ROOT, "challenge", "outputs", "review_r1", "s19_cgroup_peak.csv")
GiB = 1024**3


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="hr8799", choices=r3.DATASETS)
    ap.add_argument("--method", choices=["full", "fast"], default="full")
    ap.add_argument("--cpu", type=int, default=32)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--cube"), ap.add_argument("--angles"), ap.add_argument("--psf")
    ap.add_argument("--channel", type=int, default=0)
    args = ap.parse_args()
    cube, pa, psf, fwhm, pxs, _ = r3.load(args.dataset, args)
    before = cgroup_memory_peak()
    cls = PACO if args.method == "full" else FastPACO
    obj = cls(cube, pa, psf, fwhm=fwhm, pixscale=pxs, verbose=False)
    t0 = time.perf_counter()
    out = obj.run(cpu=args.cpu)
    elapsed = time.perf_counter() - t0
    snr = np.asarray(out[0] if isinstance(out, tuple) else out)
    peak = cgroup_memory_peak()
    row = {"dataset": args.dataset, "method": args.method, "cpu": args.cpu,
           "shape": "x".join(map(str, cube.shape)), "time_s": round(elapsed, 1),
           "workers": getattr(obj, "last_workers", None),
           "cgroup_peak_gb": None if peak is None else round(peak / GiB, 3),
           "cgroup_peak_before_run_gb": None if before is None else round(before / GiB, 3),
           "finite_pixels": int(np.isfinite(snr).sum())}
    print("S19_RESULT " + json.dumps(row), flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    new = not os.path.exists(OUT)
    with open(OUT, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


if __name__ == "__main__":
    main()
