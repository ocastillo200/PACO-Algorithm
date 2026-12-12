#!/usr/bin/env python3
"""
Review v32, item 5: offsets m near 0 or T give nearly the opposite angles
alone (m = 0), which can refocus real structure. This recomputes, from the
null realizations saved by `round3_experiments.py null --save-maps`
(null_maps_<method>.npz), the
calibration and its checks using only the offsets outside a band of
`--margin` x T around 0 and T, and compares them with all offsets.

For each dataset and method: offsets kept, spread of the per-annulus widths,
true/null ratio (field-wide and range over annuli), tail of the calibrated
null beyond 3, 4, 5 (each realization divided by the widths of the others),
groups of two or more pixels above 5, and, for the EIDC datasets, detections
and false positives of the calibrated true-angle map at 5 and at matched
false positives.

    python3 benchmarks/recompute_null_band.py --src challenge/outputs/round3
"""
import argparse
import csv
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))
sys.path.insert(0, os.path.join(ROOT, "challenge"))

import numpy as np
from scipy import ndimage, stats

import round3_experiments as r3
from challenge.eidc_scoring import compute_metrics_for_positions
from challenge.matched_fp import tp_at_fp
from src.calibration import annulus_widths, exclusion_mask, normalize, radius_map, robust_std

GAUSS = {k: 2 * stats.norm.sf(k) for k in (3, 4, 5)}


def in_band(offsets, T, margin):
    lo = max(1, math.ceil(margin * T))
    return np.array([lo <= m <= T - lo for m in offsets])


def summary(maps, offsets, edges, snr, sources, fwhm):
    shape = snr.shape
    r = radius_map(shape)
    ana = (r >= edges[0]) & (r < edges[-1])
    keep = exclusion_mask(shape, sources, fwhm) & ana
    every = exclusion_mask(shape, None, fwhm)
    mw = np.array([annulus_widths(mp, edges, every) for mp in maps])
    widths = np.nanmedian(mw, axis=0)
    lo16, hi84 = np.nanpercentile(mw, [16, 84], axis=0)
    spread = np.nanmedian((hi84 - lo16) / 2 / widths)
    true_ann = annulus_widths(snr, edges, keep)
    null_ann = np.nanmedian([annulus_widths(mp, edges, keep) for mp in maps], axis=0)
    ratio = true_ann / null_ann
    exc, npx, groups = np.zeros(3), 0, 0
    for i, mp in enumerate(maps):
        z = normalize(mp, edges, np.nanmedian(np.delete(mw, i, axis=0), axis=0))
        lab, _ = ndimage.label(np.nan_to_num(np.where(ana, z, 0)) > 5)
        groups += int((np.bincount(lab.ravel())[1:] >= 2).sum())
        v = z[ana & np.isfinite(z)]
        npx += v.size
        exc += [np.sum(np.abs(v) > k) for k in (3, 4, 5)]
    tw = robust_std(snr[keep])
    nw = float(np.nanmedian([robust_std(mp[keep]) for mp in maps]))
    out = {"n": len(maps), "m_min": int(min(offsets)), "m_max": int(max(offsets)),
           "spread_pct": round(100 * float(spread), 1),
           "true_over_null_field": round(tw / nw, 3),
           "ratio_ann_min": round(float(np.nanmin(ratio)), 2),
           "ratio_ann_max": round(float(np.nanmax(ratio)), 2),
           "groups_gt5": groups}
    for j, k in enumerate((3, 4, 5)):
        out[f"tail_gt{k}"] = round(exc[j] / npx / GAUSS[k], 2)
    return out, widths


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=os.path.join(ROOT, "challenge", "outputs", "round3"),
                    help="folder with null_summary.csv and <dataset>/null_maps_<method>.npz")
    ap.add_argument("--margin", type=float, default=0.1)
    args = ap.parse_args()
    meta = {(x["dataset"], x["method"]): x for x in
            csv.DictReader(open(os.path.join(args.src, "null_summary.csv")))}
    rows = []
    for (name, method), x in meta.items():
        npz = os.path.join(args.src, name, f"null_maps_{method}.npz")
        if not os.path.exists(npz):
            continue
        d = np.load(npz)
        maps, offs, edges = d["maps"].astype(float), d["offsets"], d["edges"]
        snr = np.load(os.path.join(args.src, name, f"snr_true_{method}.npy"))
        cal = json.load(open(os.path.join(args.src, name, f"calibration_{method}.json")))
        sources = [tuple(p) for p in cal.get("sources", [])]
        fwhm, T = float(x["fwhm_px"]), int(x["T"])
        sel = in_band(offs, T, args.margin)
        for tag, m in (("all", np.ones(len(offs), bool)), ("band", sel)):
            s, widths = summary(maps[m], offs[m], edges, snr, sources, fwhm)
            row = {"dataset": name, "method": method, "offsets": tag, "T": T, **s}
            if name in r3.TRUTH:
                truth = r3.TRUTH[name]["xy"]
                z = normalize(snr, edges, widths)
                met = compute_metrics_for_positions(z, truth, fwhm)
                row.update({"n_det": met["n_det"], "n_fp": met["n_fp"],
                            **{f"tp_fp{k}": v for k, v in tp_at_fp(z, truth, fwhm).items()}})
            rows.append(row)
            print(row, flush=True)
    path = os.path.join(args.src, f"null_band_{args.margin:g}.csv")
    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k)
                  if k in rows[0] else 99)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
