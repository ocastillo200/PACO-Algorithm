#!/usr/bin/env python3
"""
Review round 1, R19: are the NIRC2 extremes (null width 0.21, S/N retention
about 0.07) a property of the data or of the patch? NIRC2's FWHM of 8.3 px
gives patches of K = 195 pixels for T = 29-50 frames, so T < K and the
covariance has fewer frames than dimensions. Here the patch radius is
reduced (PACO's patch_radius_dec) until K < T, everything else unchanged.

For each NIRC2 dataset and each patch: K, T/K, the null width (median over
annuli and realizations) and the true-angle width outside the companions,
the tail of the calibrated null beyond 3, 4 and 5 (each realization divided
by the widths of the others), detections and false positives at a
calibrated threshold of 5, and detections at matched false positives
(challenge/matched_fp.tp_at_fp).

    python3 benchmarks/r19_nirc2_patch.py --cpu 32

Output: challenge/outputs/review_r1/r19_nirc2_patch.csv
"""
import argparse
import csv
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))
sys.path.insert(0, os.path.join(ROOT, "challenge"))

import numpy as np
from scipy import stats

import round3_experiments as r3
from challenge.eidc_scoring import compute_metrics_for_positions
from challenge.matched_fp import tp_at_fp
from src.calibration import (annulus_widths, calibrate_null, exclusion_mask, normalize,
                             null_offsets_nonzero, radius_map, robust_std)
from src.fast_paco import FastPACO
from src.full_paco import PACO

OUT = os.path.join(ROOT, "challenge", "outputs", "review_r1")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=["nirc2_1", "nirc2_2", "nirc2_3"])
    ap.add_argument("--decrements", type=int, nargs="+", default=[0, 4, 8, 10],
                    help="patch_radius_dec values (0 = the default patch)")
    ap.add_argument("--method", choices=["fast", "full"], default="fast")
    ap.add_argument("--maps", type=int, default=16)
    ap.add_argument("--cpu", type=int, default=8)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    cls = FastPACO if args.method == "fast" else PACO
    rows = []
    for name in args.datasets:
        cube, pa, psf, fwhm, pxs, sources = r3.load(name, argparse.Namespace())
        T = len(pa)
        for dec in args.decrements:
            obj = cls(cube, pa, psf, fwhm=fwhm, pixscale=pxs, patch_radius_dec=dec, verbose=False)
            K = obj.patch_area_pixels
            out = obj.run(cpu=args.cpu)
            snr = np.asarray(out[0] if isinstance(out, tuple) else out)
            cal = calibrate_null(cube, pa, psf, fwhm, pxs, method=args.method, cpu=args.cpu,
                                 offsets=null_offsets_nonzero(T, args.maps), keep_maps=True,
                                 patch_radius_dec=dec)
            edges = cal.edges
            r = radius_map(snr.shape)
            ana = (r >= edges[0]) & (r < edges[-1])
            keep = exclusion_mask(snr.shape, sources, fwhm) & ana
            exc = np.zeros(3)
            npx = 0
            for i, mp in enumerate(cal.maps):
                others = np.delete(cal.map_widths, i, axis=0)
                z = normalize(mp, edges, np.nanmedian(others, axis=0))[ana]
                z = z[np.isfinite(z)]
                npx += z.size
                exc += [np.sum(np.abs(z) > k) for k in (3, 4, 5)]
            z = cal.normalize(snr)
            m = compute_metrics_for_positions(z, sources, fwhm)
            tp = tp_at_fp(z, sources, fwhm)
            row = {"dataset": name, "method": args.method, "patch_radius_dec": dec, "K": K,
                   "T": T, "T_over_K": round(T / K, 2),
                   "null_width": round(float(np.nanmedian(cal.map_widths)), 3),
                   "true_width_kept": round(robust_std(snr[keep]), 3),
                   "null_width_kept": round(float(np.nanmedian(
                       [robust_std(mp[keep]) for mp in cal.maps])), 3),
                   "n_det": m["n_det"], "n_fp": m["n_fp"], "injected": len(sources)}
            for j, k in enumerate((3, 4, 5)):
                row[f"tail_ratio_gt{k}"] = round(exc[j] / npx / (2 * stats.norm.sf(k)), 2)
            row.update({f"tp_fp{k}": v for k, v in tp.items()})
            rows.append(row)
            print(f"{name} dec={dec} K={K} T/K={T / K:.2f}: null width {row['null_width']}, "
                  f"true/null kept {row['true_width_kept']}/{row['null_width_kept']}, "
                  f"tails x{row['tail_ratio_gt3']}/x{row['tail_ratio_gt4']}/"
                  f"x{row['tail_ratio_gt5']}, det {row['n_det']}/{len(sources)} "
                  f"FP {row['n_fp']}, at k FP {tp}", flush=True)
            with open(os.path.join(OUT, "r19_nirc2_patch.csv"), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)


if __name__ == "__main__":
    main()
