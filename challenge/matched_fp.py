#!/usr/bin/env python3
"""
Detections at matched numbers of false positives on the nine EIDC ADI
datasets (review round 1, R8).

A per-annulus calibration rescales the map differently at each separation,
so it can change which local maxima rank above which; a global rescaling
cannot. Comparing maps at a fixed threshold mixes that ranking effect with
the placement of the threshold. Here every map is compared at its own
threshold that admits at most k false positives (k = 0, 1, 2, 5): for each
k, the number of injected companions detected. Same detection rule as
eidc_scoring (local maxima, one FWHM, outside 2 FWHM from the star).

Maps: challenge/outputs/eidc_all/<dataset>/snr_{full,fast3,vip}.npy and
round3's snr_true_fast.npy, each raw, calibrated by its null realizations,
and self-calibrated, as in run_all_eidc.score. Output:
challenge/outputs/eidc_all/matched_fp.csv and a per-instrument summary.

    python3 challenge/matched_fp.py
"""
import csv
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))
sys.path.insert(0, os.path.join(ROOT, "challenge"))

import numpy as np

import round3_experiments as r3
from challenge.eidc_scoring import DATASETS, build_peak_map, circular_mask
from challenge.run_all_eidc import ROUND3, OUT, load_calibration, load_map
from src.calibration import normalize, self_calibrate

BUDGETS = (0, 1, 2, 5)
INSTRUMENT = {"sph": "SPHERE", "nir": "NIRC2", "lmi": "LMIRCam"}


def tp_at_fp(snr, sources, fwhm, budgets=BUDGETS):
    """Companions detected at the lowest threshold admitting <= k false
    positives, for each k. Each local maximum is either near a companion
    (within one FWHM) or a false positive; sweeping the threshold down
    through the sorted maxima gives the (TP, FP) path exactly."""
    ny, nx = snr.shape
    peak = build_peak_map(snr, fwhm)
    mask = circular_mask(ny, nx, 2 * fwhm, min(ny, nx) / 2 - 1)
    ys, xs = np.where((peak > -100.0) & mask)
    vals = peak[ys, xs]
    order = np.argsort(-vals)
    ys, xs = ys[order], xs[order]
    p = np.asarray(sources, float).reshape(-1, 2)
    near = (np.hypot(xs[:, None] - p[:, 0], ys[:, None] - p[:, 1]) <= fwhm
            if len(p) else np.zeros((len(xs), 0), bool))
    out = {}
    for k in budgets:
        found, fp = set(), 0
        for i in range(len(xs)):
            hit = np.flatnonzero(near[i])
            if hit.size:
                found.update(hit.tolist())
            else:
                fp += 1
                if fp > k:
                    break
        out[k] = len(found)
    return out


def main():
    fwhms = {x["dataset"]: float(x["fwhm_px"]) for x in
             csv.DictReader(open(os.path.join(ROUND3, "null_summary.csv")))}
    rows = []
    for name in DATASETS:
        sources = r3.TRUTH[name]["xy"]
        fwhm = fwhms[name]
        for method in ("full", "fast", "fast3", "vip"):
            snr = load_map(name, method)
            if snr is None:
                continue
            versions = {"raw": snr, "self": self_calibrate(snr, fwhm).normalize(snr)}
            cal = load_calibration(name, method) if method != "vip" else None
            if cal is not None:
                versions["null"] = normalize(snr, *cal)
            for version, m in versions.items():
                r = tp_at_fp(m, sources, fwhm)
                rows.append(dict(dataset=name, method=method, map=version,
                                 injected=len(sources),
                                 **{f"tp_fp{k}": r[k] for k in BUDGETS}))
    path = os.path.join(OUT, "matched_fp.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path}\n")
    print("Companions detected at <= k false positives per map, summed per instrument")
    print(f"{'instrument':9s} {'method':6s} {'map':5s} n_inj " + " ".join(f"k={k:<3d}" for k in BUDGETS))
    for inst in ("sph", "nir", "lmi"):
        for method in ("full", "fast", "fast3", "vip"):
            for version in ("raw", "null", "self"):
                sel = [x for x in rows if x["dataset"].startswith(inst)
                       and x["method"] == method and x["map"] == version]
                if not sel:
                    continue
                n = sum(x["injected"] for x in sel)
                tp = [sum(x[f"tp_fp{k}"] for x in sel) for k in BUDGETS]
                print(f"{INSTRUMENT[inst]:9s} {method:6s} {version:5s} {n:5d} "
                      + " ".join(f"{t:<5d}" for t in tp))


if __name__ == "__main__":
    main()
