#!/usr/bin/env python3
"""
Checks on the saved outputs of round3_experiments.py: no PACO run, seconds.

    null    True/null per annulus outside the companions (Sect. 5.1, from
            null_summary.csv), and the true-angle maps of the
            injection-free sequences calibrated by their realizations.
    limit   Held-out test of the detection limit of Sect. 5.5. The S/N
            retention eta (raw S/N over nominal S/N, as detection_limit.py)
            is measured without each injected cube in turn and predicts the
            calibrated S/N of that cube's companions, eta * target / w(r).
            A probit with unit scatter gives the predicted value at which
            half are detected, which is 5 if the formula holds; 95% bootstrap
            over the cubes. Also eta on each side of the median separation.

    hr8799  The S/N of the four planets of HR 8799 and the other groups of at
            least 2 px above 5, on maps self-calibrated with the tool
            (Table of Sect. 6.6, from the maps of e10_full_frame.py).

    python3 benchmarks/saved_checks.py null limit hr8799

The nirc2_3 injections are the brighter set, challenge/outputs/round3_bright.
"""
import argparse
import csv
import json
import os

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "challenge", "outputs")
ROUND3 = os.path.join(ROOT, "round3")
INJECT = {"sph3": os.path.join(ROUND3, "sph3", "inject.csv"),
          "nirc2_3": os.path.join(ROOT, "round3_bright", "nirc2_3", "inject.csv")}
INJECTION_FREE = ("sph2", "nirc2_3")
MIN_TARGET = 6  # as detection_limit.py
NEAR = 0.10


def calibration(name, method):
    with open(os.path.join(ROUND3, name, f"calibration_{method}.json")) as f:
        c = json.load(f)
    return np.array(c["edges"], float), np.array(c["widths"], float)


def width_at(radius, edges, widths):
    return widths[np.clip(np.searchsorted(edges, radius, side="right") - 1, 0, len(widths) - 1)]


def robust_std(v):
    return 1.4826 * np.median(np.abs(v - np.median(v)))


def null_check():
    with open(os.path.join(ROUND3, "null_summary.csv")) as f:
        rows = [x for x in csv.DictReader(f) if x["method"] == "fast"]
    pooled = []
    print("dataset      field  annuli median (range)      n   kept px")
    for x in rows:
        null = np.array(x["annulus_widths_null_kept"].split(), float)
        true = np.array(x["annulus_widths_true_kept"].split(), float)
        ok = np.isfinite(null) & np.isfinite(true)
        q = (true / null)[ok]
        print(f"{x['dataset']:12s} {float(x['width_true_kept']) / float(x['width_null_kept']):.2f}   "
              f"{np.median(q):.2f} ({q.min():.2f}-{q.max():.2f})   {ok.sum()}/{len(ok)}   "
              f"{float(x['kept_pixel_fraction']):.2f}")
        if x["dataset"].startswith(("sph", "nirc2")):
            pooled.extend(q)
    q = np.array(pooled)
    print(f"SPHERE + NIRC2: {np.sum(np.abs(q - 1) < NEAR)} of {len(q)} annuli within "
          f"{NEAR:.0%}, range {q.min():.2f}-{q.max():.2f}")

    print("\ntrue-angle maps calibrated by the realizations, injection-free sequences:")
    for name in INJECTION_FREE:
        for m in ("fast", "full"):
            z = np.load(os.path.join(ROUND3, name, f"snr_true_{m}.npy"))
            edges, widths = calibration(name, m)
            yy, xx = np.mgrid[:z.shape[0], :z.shape[1]]
            r = np.hypot(yy - z.shape[0] // 2, xx - z.shape[1] // 2)
            i = np.searchsorted(edges, r, side="right") - 1
            ok = (i >= 0) & (i < len(widths)) & np.isfinite(z)
            c = z[ok] / widths[i[ok]]
            print(f"  {name} {m}: width {robust_std(c):.3f}, max {c.max():.2f}, "
                  f"pixels above 5: {int(np.sum(c > 5))} of {c.size}")


def half_point(pred, det):
    def nll(b):
        return -np.sum(det * norm.logcdf(pred - b[0]) + (1 - det) * norm.logcdf(b[0] - pred))
    return minimize(nll, [5.0], method="Nelder-Mead").x[0]


def limit_check(seed, boots):
    for name, path in INJECT.items():
        with open(path) as f:
            rows = list(csv.DictReader(f))
        r = np.array([float(x["radius_px"]) for x in rows])
        target = np.array([float(x["target"]) for x in rows])
        cube = np.array([x["cube"] for x in rows])
        use = target >= MIN_TARGET
        for m in ("full", "fast"):
            rng = np.random.default_rng(seed)
            eta = np.array([float(x[f"{m}_raw"]) for x in rows]) / target
            det = np.array([int(x[f"{m}_det"]) for x in rows])
            w = width_at(r, *calibration(name, m))
            pred = np.zeros(len(rows))
            for c in np.unique(cube):
                pred[cube == c] = (np.median(eta[(cube != c) & use]) * target[cube == c]
                                   / w[cube == c])
            b = half_point(pred, det)
            cubes = np.unique(cube)
            boot = []
            for _ in range(boots):
                k = np.concatenate([np.flatnonzero(cube == c) for c in rng.choice(cubes, len(cubes))])
                boot.append(half_point(pred[k], det[k]))
            lo, hi = np.percentile(boot, [2.5, 97.5])
            split = np.median(r[use])
            inner, outer = use & (r <= split), use & (r > split)
            print(f"{name} {m}: {len(rows)} injections, {len(cubes)} cubes; 50% at predicted "
                  f"{b:.2f} [{lo:.2f}, {hi:.2f}]; detected {det.sum()}, expected "
                  f"{norm.cdf(pred - 5).sum():.1f}; eta {np.median(eta[use]):.3f}, "
                  f"r <= {split:.0f} px {np.median(eta[inner]):.3f} (n={inner.sum()}), "
                  f"beyond {np.median(eta[outer]):.3f} (n={outer.sum()})")


def hr8799_check(fwhm=4.99, edge=460):
    import sys
    from scipy import ndimage
    sys.path.insert(0, os.path.join(ROOT, "..", ".."))
    from src.calibration import radius_map, self_calibrate
    d = os.path.join(ROOT, "e10_full_frame", "HR8799")
    with open(os.path.join(d, "planets.csv")) as f:
        planets = [(float(x["x"]), float(x["y"]), x["planet"]) for x in csv.DictReader(f)]
    for m in ("full", "fast", "vip"):
        z = np.load(os.path.join(d, f"{m}_snr.npy"))
        q = self_calibrate(z, fwhm).normalize(z)
        yy, xx = np.mgrid[:z.shape[0], :z.shape[1]]
        vals = [float(np.nanmax(np.where(np.hypot(xx - x, yy - y) <= 6.5, q, np.nan)))
                for x, y, _ in planets]
        lab, n = ndimage.label(np.nan_to_num(q) >= 5)
        r = radius_map(z.shape)
        other = []
        for k in range(1, n + 1):
            c = np.argwhere(lab == k)
            cy, cx = c.mean(0)
            if len(c) >= 2 and min(np.hypot(cx - x, cy - y) for x, y, _ in planets) > 2 * fwhm:
                other.append(r[lab == k].min())
        print(f"{m}: " + ", ".join(f"{p[2]} {v:.1f}" for p, v in zip(planets, vals))
              + f"; other groups {len(other)}, within {edge} px {sum(o <= edge for o in other)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checks", nargs="+", choices=["null", "limit", "hr8799"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--boots", type=int, default=2000)
    args = ap.parse_args()
    if "null" in args.checks:
        null_check()
    if "limit" in args.checks:
        limit_check(args.seed, args.boots)
    if "hr8799" in args.checks:
        hr8799_check()


if __name__ == "__main__":
    main()
