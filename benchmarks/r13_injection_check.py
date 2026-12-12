#!/usr/bin/env python3
"""
Review round 1, R13: why do injections into HR 8799 reach only about 0.26
of their nominal S/N, against about 0.79 on sph3?

The injection experiments (round3_experiments.inject/ablation) inject
amplitude x normalize_psf(psf) (VIP's "airy" normalization: unit flux in an
aperture of one FWHM diameter), with the amplitude set from the noise map of
a Full PACO run, 1/sqrt(a), which is in units of the PSF that Full PACO uses
as its template: the PSF as loaded. The two coincide when the PSF is already
normalized (the EIDC PSFs), but HR 8799's PSF is loaded with a unit peak
(e10_full_frame.load). The S/N reached is then the nominal one times
c = <normalized, loaded> / <loaded, loaded>, times what the estimator itself
retains (self-subtraction of the companion by the background statistics).

This script separates the two, for HR 8799 and, as a reference, sph3:
  1. c for the PSF of each dataset;
  2. injections with the PSF that Full PACO uses as its template (c = 1 by
     construction), at the same targets, positions and seed as round 3:
     the retention left is the estimator's own;
  3. the flux estimate b/a at each injection against the injected amplitude.

    python3 benchmarks/r13_injection_check.py --datasets hr8799 sph3 --cpu 32 \\
        --cube data/HR8799/center_im.fits --angles data/HR8799/rotnth.fits \\
        --psf data/HR8799/median_unsat.fits --size 400

Output: challenge/outputs/review_r1/r13_<dataset>.csv and a summary.
"""
import argparse
import csv
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))

import numpy as np

import round3_experiments as r3
from review_experiments import inject, peak_near

OUT = os.path.join(ROOT, "challenge", "outputs", "review_r1")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=["hr8799", "sph3"], choices=r3.DATASETS)
    ap.add_argument("--cpu", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cubes", type=int, default=4)
    ap.add_argument("--per-cube", type=int, default=8)
    ap.add_argument("--targets", type=float, nargs="+", default=[4, 5, 6, 7, 8, 9])
    ap.add_argument("--cube"), ap.add_argument("--angles"), ap.add_argument("--psf")
    ap.add_argument("--channel", type=int, default=0)
    ap.add_argument("--size", type=int, default=400)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    for name in args.datasets:
        rng = np.random.default_rng(args.seed)
        cube, pa, psf, fwhm, pxs, sources = r3.load(name, args)
        norm = r3.injection_psf(psf)
        c = float(norm.ravel() @ psf.ravel() / (psf.ravel() @ psf.ravel()))
        base, obj = r3.run("full", cube, pa, psf, fwhm, pxs, args.cpu)
        sigma = np.asarray(obj.std)
        if sources is None:
            sources = r3.hr8799_sources(base, fwhm, pxs)
        edges = r3.annulus_edges(cube.shape[1:], fwhm)
        rows = []
        for k, (pos, tgt) in enumerate(r3.injection_sets(sigma, sources, fwhm, edges, args, rng)):
            amps = [t * sigma[int(round(a)), int(round(b))] for t, (a, b) in zip(tgt, pos)]
            for which, stamp in (("normalized", norm), ("template", psf)):
                snr, o = r3.run("full", inject(cube, pa, stamp, pos, amps), pa, psf, fwhm,
                                pxs, args.cpu)
                flux = np.asarray(o.flux)
                for (row, col), t, amp in zip(pos, tgt, amps):
                    rows.append({"dataset": name, "cube": k, "psf": which,
                                 "row": round(row, 2), "col": round(col, 2), "target": t,
                                 "raw_snr": round(peak_near(snr, col, row), 3),
                                 "retention": round(peak_near(snr, col, row) / t, 3),
                                 "flux_ratio": round(float(flux[int(round(row)), int(round(col))]
                                                           / amp), 3)})
            print(f"  {name}: cube {k + 1}/{args.cubes}", flush=True)
        path = os.path.join(OUT, f"r13_{name}.csv")
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"\n=== {name}: c = {c:.3f} (normalized / loaded PSF)")
        for which in ("normalized", "template"):
            sel = [x for x in rows if x["psf"] == which]
            print(f"  injected with the {which} PSF: retention median "
                  f"{np.median([x['retention'] for x in sel]):.3f}, flux b/a over injected "
                  f"median {np.median([x['flux_ratio'] for x in sel]):.3f} (n={len(sel)})")


if __name__ == "__main__":
    main()
