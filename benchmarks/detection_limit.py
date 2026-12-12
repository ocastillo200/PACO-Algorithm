#!/usr/bin/env python3
"""
5-sigma detection limit on one EIDC sequence: the amplitude at which a
companion reaches a calibrated S/N of 5,

    alpha_5(r) = 5 w(r) sigma(r) / eta

with w(r) the null width of the annulus (round3 `null`), sigma(r) the
azimuthal median of Full PACO's sigma_alpha map, and eta the S/N retention
measured by the injections of round3 `inject` (median of raw S/N over
nominal S/N, 95% bootstrap over the injected cubes; nominal S/N is defined
with Full PACO's sigma_alpha for both methods). The limit is the flux of the
injected PSF model in cube counts. It is not a contrast: the EIDC PSFs are
normalized and the public files carry no scale to the stellar flux.

    python3 benchmarks/detection_limit.py --dataset sph3 --cpu 8
"""
import argparse
import csv
import json
import os

import numpy as np

import round3_experiments as r3
from src.calibration import radius_map

MIN_TARGET = 6  # fainter injections are biased up by the local peak search


def retention(rows, method, rng):
    use = [x for x in rows if float(x["target"]) >= MIN_TARGET]
    by = {}
    for x in use:
        by.setdefault(x["cube"], []).append(float(x[f"{method}_raw"]) / float(x["target"]))
    cubes = sorted(by)
    boot = [np.median(np.concatenate([by[c] for c in rng.choice(cubes, len(cubes))]))
            for _ in range(4000)]
    return float(np.median(np.concatenate(list(by.values())))), *np.percentile(boot, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="sph3")
    ap.add_argument("--cpu", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    ns = argparse.Namespace(cube=None, angles=None, psf=None, channel=0, size=None)
    cube, pa, psf, fwhm, pxs, _ = r3.load(args.dataset, ns)
    d = r3.out_dir(args.dataset)
    with open(os.path.join(d, "inject.csv")) as f:
        rows = list(csv.DictReader(f))
    sep = np.array([float(x["radius_px"]) for x in rows])

    sigma = np.asarray(r3.run("full", cube, pa, psf, fwhm, pxs, args.cpu)[1].std)
    r = radius_map(sigma.shape)
    rng = np.random.default_rng(args.seed)

    out = []
    for m in ("full", "fast"):
        with open(os.path.join(d, f"calibration_{m}.json")) as f:
            c = json.load(f)
        edges, widths = np.array(c["edges"], float), np.array(c["widths"], float)
        eta, lo, hi = retention(rows, m, rng)
        print(f"{m}: S/N retention {eta:.3f} [{lo:.3f}, {hi:.3f}]; "
              f"nominal S/N for calibrated 5: {5 * np.median(widths) / eta:.1f}")
        for ring in np.arange(np.ceil(sep.min()), np.floor(sep.max()) + 1):
            i = np.searchsorted(edges, ring, side="right") - 1
            if not 0 <= i < len(widths):
                continue
            s = float(np.nanmedian(sigma[np.abs(r - ring) < 1]))
            a = 5 * widths[i] * s
            out.append({"method": m, "radius_px": int(ring), "radius_arcsec": round(ring * pxs, 4),
                        "limit_counts": a / eta, "limit_lo": a / hi, "limit_hi": a / lo,
                        "eta": round(eta, 3)})
    r3.write_csv(os.path.join(d, "detection_limit.csv"), out)
    full = {x["radius_px"]: x["limit_counts"] for x in out if x["method"] == "full"}
    ratio = [x["limit_counts"] / full[x["radius_px"]] for x in out
             if x["method"] == "fast" and x["radius_px"] in full]
    print(f"Fast/Full limit: median {np.median(ratio):.3f}, range {min(ratio):.3f}-{max(ratio):.3f}; "
          f"separations {out[0]['radius_px']}-{out[-1]['radius_px']} px")


if __name__ == "__main__":
    main()
