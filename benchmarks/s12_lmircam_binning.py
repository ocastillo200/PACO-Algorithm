#!/usr/bin/env python3
"""
Review round 1, S12: why does the calibration fail on LMIRCam? On its three
sequences (T = 3219-4838 frames, T/K = 60-98) the true-angle map is up to
1.6 times wider than the null realizations. One hypothesis is the large
number of short, strongly correlated frames: rolling the opposite angles by
m frames then pairs frames whose speckles differ little. Here the frames
are averaged in consecutive groups of b (angles averaged likewise), which
lowers T and decorrelates consecutive frames, everything else unchanged.

For each LMIRCam dataset and each b: T, T/K, the null width, the true-angle
width outside the companions and its ratio to the null width (per annulus
and over the field), the tail of the calibrated null beyond 3, 4 and 5
(each realization divided by the widths of the others), detections and
false positives at a calibrated threshold of 5, and detections at matched
false positives.

    python3 benchmarks/s12_lmircam_binning.py --cpu 32

Output: challenge/outputs/review_r1/s12_lmircam_binning.csv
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

OUT = os.path.join(ROOT, "challenge", "outputs", "review_r1")


def bin_frames(cube, pa, b):
    """Average consecutive groups of b frames and their (unwrapped) angles."""
    if b == 1:
        return cube, pa
    n = len(pa) // b
    c = cube[:n * b].reshape(n, b, *cube.shape[1:]).mean(axis=1)
    a = np.rad2deg(np.unwrap(np.deg2rad(pa[:n * b]))).reshape(n, b).mean(axis=1)
    return c, a


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=["lmircam_1", "lmircam_2", "lmircam_3"])
    ap.add_argument("--bins", type=int, nargs="+", default=[1, 4, 16, 64])
    ap.add_argument("--maps", type=int, default=16)
    ap.add_argument("--cpu", type=int, default=8)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for name in args.datasets:
        cube0, pa0, psf, fwhm, pxs, sources = r3.load(name, argparse.Namespace())
        for b in args.bins:
            cube, pa = bin_frames(cube0, pa0, b)
            T = len(pa)
            obj = FastPACO(cube, pa, psf, fwhm=fwhm, pixscale=pxs, verbose=False)
            K = obj.patch_area_pixels
            snr = np.asarray(obj.run(cpu=args.cpu))
            cal = calibrate_null(cube, pa, psf, fwhm, pxs, method="fast", cpu=args.cpu,
                                 offsets=null_offsets_nonzero(T, args.maps), keep_maps=True)
            edges = cal.edges
            r = radius_map(snr.shape)
            ana = (r >= edges[0]) & (r < edges[-1])
            keep = exclusion_mask(snr.shape, sources, fwhm) & ana
            true_ann = annulus_widths(snr, edges, keep)
            null_ann = np.nanmedian([annulus_widths(mp, edges, keep) for mp in cal.maps], axis=0)
            ratio = true_ann / null_ann
            exc, npx = np.zeros(3), 0
            for i, mp in enumerate(cal.maps):
                z = normalize(mp, edges, np.nanmedian(np.delete(cal.map_widths, i, axis=0),
                                                      axis=0))[ana]
                z = z[np.isfinite(z)]
                npx += z.size
                exc += [np.sum(np.abs(z) > k) for k in (3, 4, 5)]
            zc = cal.normalize(snr)
            m = compute_metrics_for_positions(zc, sources, fwhm)
            tp = tp_at_fp(zc, sources, fwhm)
            row = {"dataset": name, "bin": b, "T": T, "K": K, "T_over_K": round(T / K, 1),
                   "null_width": round(float(np.nanmedian(cal.map_widths)), 3),
                   "true_width_kept": round(robust_std(snr[keep]), 3),
                   "null_width_kept": round(float(np.nanmedian(
                       [robust_std(mp[keep]) for mp in cal.maps])), 3),
                   "ratio_annulus_min": round(float(np.nanmin(ratio)), 2),
                   "ratio_annulus_max": round(float(np.nanmax(ratio)), 2),
                   "n_det": m["n_det"], "n_fp": m["n_fp"], "injected": len(sources)}
            row["true_over_null_kept"] = round(row["true_width_kept"] / row["null_width_kept"], 3)
            for j, k in enumerate((3, 4, 5)):
                row[f"tail_ratio_gt{k}"] = round(exc[j] / npx / (2 * stats.norm.sf(k)), 2)
            row.update({f"tp_fp{k}": v for k, v in tp.items()})
            rows.append(row)
            print(f"{name} b={b} T={T} T/K={T / K:.1f}: null {row['null_width']}, "
                  f"true/null {row['true_over_null_kept']} (annuli "
                  f"{row['ratio_annulus_min']}-{row['ratio_annulus_max']}), tails "
                  f"x{row['tail_ratio_gt3']}/x{row['tail_ratio_gt4']}/x{row['tail_ratio_gt5']}, "
                  f"det {row['n_det']}/{len(sources)} FP {row['n_fp']}, at k FP {tp}",
                  flush=True)
            with open(os.path.join(OUT, "s12_lmircam_binning.csv"), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)


if __name__ == "__main__":
    main()
