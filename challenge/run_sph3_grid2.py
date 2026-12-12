#!/usr/bin/env python3
"""
Full PACO on sph3 with candidates on a grid twice as fine as the pixel grid
(oversampling 2), for the "2x grid" row of the sph3 metrics table: S/N map,
scores with the scorer of challenge/eidc_scoring.py, and a figure of the map
and the TPR/FDR curves, against the pixel grid.

Positions on the grid of oversampling s are s times the pixel positions, and
so is the FWHM in map pixels.

    python3 challenge/run_sph3_grid2.py --cpu 8
"""
import argparse
import json
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np

from challenge.eidc_scoring import THRESHOLD, build_peak_map, compute_metrics_for_positions
from challenge.sph3_data import compute_fwhm, load_sph3
from src.full_paco import PACO

SNR_DIR = os.path.join(ROOT, "challenge", "outputs", "snr_maps")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cpu", type=int, default=os.cpu_count())
    ap.add_argument("--oversampling", type=int, default=2)
    ap.add_argument("--fig", default=os.path.join(ROOT, "figure_previews", "sph3_grid2.pdf"))
    args = ap.parse_args()
    s = args.oversampling
    cube, pa, psf, pxscale = load_sph3()
    fwhm = compute_fwhm(psf)
    path = os.path.join(SNR_DIR, f"sphere_irdis_3_full_s{s}_snr.npy")
    if os.path.exists(path):
        snr_s = np.load(path)
    else:
        t0 = time.time()
        snr_s = np.asarray(PACO(cube, pa, psf, fwhm=fwhm, pixscale=pxscale).run(
            cpu=args.cpu, oversampling=s))
        print(f"oversampling {s}: {time.time() - t0:.0f} s", flush=True)
        np.save(path, snr_s)
    snr_1 = np.load(os.path.join(SNR_DIR, "sphere_irdis_3_full_snr.npy"))
    with open(os.path.join(ROOT, "challenge", "eidc_truth.json")) as f:
        truth = np.array(json.load(f)["sph3"]["xy"], float)

    rows = {}
    for label, snr, k in (("pixel grid", snr_1, 1), (f"{s}x grid", snr_s, s)):
        r = compute_metrics_for_positions(snr, truth * k, fwhm * k)
        peaks = [float(np.nanmax(snr[max(0, int(y * k) - 2 * k):int(y * k) + 2 * k + 1,
                                     max(0, int(x * k) - 2 * k):int(x * k) + 2 * k + 1]))
                 for x, y in truth]
        pk = build_peak_map(snr, fwhm * k)
        ny, nx = snr.shape
        yy, xx = np.mgrid[:ny, :nx]
        away = np.ones(snr.shape, bool)
        for x, y in truth:
            away &= np.hypot(xx - x * k, yy - y * k) > fwhm * k
        r["elsewhere"] = float(np.max(np.where(away & (pk > -100), pk, -np.inf)))
        r["peaks"] = peaks
        rows[label] = (snr, k, r)
        print(f"{label}: F1 {r['f1']:.3f}, AUC(TPR) {r['auc_tpr']:.3f}, AUC(FDR) {r['auc_fdr']:.3f}, "
              f"detected {r['n_det']}/5, FP {r['n_fp']}, highest elsewhere {r['elsewhere']:.2f}, "
              f"peaks {[round(p, 2) for p in peaks]}")
    plot(rows, truth, fwhm, s, args.fig)


def plot(rows, truth, fwhm, s, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "legend.fontsize": 7})
    snr, k, r = rows[f"{s}x grid"]
    fig, (a, b) = plt.subplots(2, 1, figsize=(3.5, 6.4), gridspec_kw={"height_ratios": [1.1, 1]})
    n = snr.shape[0]
    ext = np.array([-0.5, n - 0.5, -0.5, n - 0.5]) / k
    im = a.imshow(snr, origin="lower", cmap="inferno", vmin=-3, vmax=10, extent=ext)
    for x, y in truth:
        a.add_patch(plt.Circle((x, y), 1.5 * fwhm, fill=False, color="cyan", lw=0.9))
    a.set_title(f"(a) Full PACO, grid {s}x finer than the pixels", fontsize=8)
    a.set_xlabel("x [px]")
    a.set_ylabel("y [px]")
    fig.colorbar(im, ax=a, fraction=0.046, pad=0.03).set_label("S/N")
    for label, (_, _, rr) in rows.items():
        ls = "-" if label != "pixel grid" else "--"
        b.plot(rr["thr"], rr["tpr"], color="#2a78b5", ls=ls,
               label=f"TPR, {label} (AUC {rr['auc_tpr']:.2f})")
        b.plot(rr["thr"], rr["fdr"], color="#d1495b", ls=ls,
               label=f"FDR, {label} (AUC {rr['auc_fdr']:.2f})")
    b.axvline(THRESHOLD, color="0.5", lw=0.8)
    b.set_xlabel("S/N threshold")
    b.set_ylabel("Rate")
    b.set_title("(b) True-positive and false-detection rates", fontsize=8)
    b.set_ylim(-0.03, 1.03)
    b.legend(frameon=False, loc="lower left")
    b.grid(True, alpha=0.25)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    print("Wrote", out)


if __name__ == "__main__":
    main()
