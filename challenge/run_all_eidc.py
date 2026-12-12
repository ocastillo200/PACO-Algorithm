#!/usr/bin/env python3
"""
Detection on the nine ADI datasets of the EIDC, against the PACO and pyPACO
rows of Table 4 of Cantalloube et al. (2020) and VIP's current FastPACO.

    run    S/N maps and null calibrations, in challenge/outputs/eidc_all/<dataset>/.
           Finished items are skipped, so an interrupted batch can be restarted.
             full   Full PACO
             fast3  Fast PACO, cubic interpolation, with its calibration
             vip    VIP's FastPACO; skipped when twice its statistics
                    (as measured on sph3 and HR 8799) exceed --vip-memory GiB
             null   the null calibration of Full PACO (--maps realizations);
                    round3's is reused where it exists
           Bilinear Fast PACO comes from round3: its code has not changed.
    score  Scores every map at a threshold of 5, raw, calibrated by its null
           realizations, and self-calibrated, blind ("self") and with the
           injected companions masked ("masked"): eidc_all/scores.csv.

    python3 challenge/run_all_eidc.py run --methods full fast3 null --cpu 32
    python3 challenge/run_all_eidc.py run --methods vip --cpu 32
    python3 challenge/run_all_eidc.py score
"""
import argparse
import csv
import json
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))

import numpy as np

import round3_experiments as r3
from challenge.eidc_scoring import DATASETS, PUBLISHED, compute_metrics_for_positions
from src.calibration import calibrate_null, normalize, self_calibrate
from src.fast_paco import FastPACO

OUT = os.path.join(ROOT, "challenge", "outputs", "eidc_all")
ROUND3 = os.path.join(ROOT, "challenge", "outputs", "round3")
NS = argparse.Namespace(cube=None, angles=None, psf=None, channel=0, size=None)


def log_time(d, item, seconds):
    with open(os.path.join(d, "timing.csv"), "a", newline="") as f:
        csv.writer(f).writerow([item, round(seconds, 1)])


def save_calibration(path, cal):
    with open(path, "w") as f:
        json.dump(cal.to_dict(), f)


def run_dataset(name, methods, cpu, maps, vip_limit):
    d = os.path.join(OUT, name)
    os.makedirs(d, exist_ok=True)
    cube, pa, psf, fwhm, pxs, _ = r3.load(name, NS)
    offsets = r3.null_offsets_nonzero(len(pa), maps)

    def have(*files):
        return all(os.path.exists(os.path.join(d, f)) for f in files)

    if "full" in methods and not have("snr_full.npy"):
        t0 = time.perf_counter()
        snr = np.asarray(r3.run("full", cube, pa, psf, fwhm, pxs, cpu)[0])
        log_time(d, "full", time.perf_counter() - t0)
        np.save(os.path.join(d, "snr_full.npy"), snr)
        print(f"{name}: full {time.perf_counter() - t0:.0f} s", flush=True)

    if "fast3" in methods and not have("snr_fast3.npy", "calibration_fast3.json"):
        t0 = time.perf_counter()
        obj = FastPACO(cube, pa, psf, fwhm=fwhm, pixscale=pxs, verbose=False,
                       interpolation_order=3)
        np.save(os.path.join(d, "snr_fast3.npy"), np.asarray(obj.run(cpu=cpu)))
        cal = calibrate_null(cube, pa, psf, fwhm, pxs, method="fast", offsets=offsets,
                             cpu=cpu, interpolation_order=3)
        save_calibration(os.path.join(d, "calibration_fast3.json"), cal)
        log_time(d, "fast3", time.perf_counter() - t0)
        print(f"{name}: fast3 {time.perf_counter() - t0:.0f} s", flush=True)

    existing = os.path.join(ROUND3, name, "calibration_full.json")
    if "null" in methods and not (have("calibration_full.json") or os.path.exists(existing)):
        t0 = time.perf_counter()
        cal = calibrate_null(cube, pa, psf, fwhm, pxs, method="full", offsets=offsets, cpu=cpu)
        save_calibration(os.path.join(d, "calibration_full.json"), cal)
        log_time(d, "null_full", time.perf_counter() - t0)
        print(f"{name}: full null {time.perf_counter() - t0:.0f} s", flush=True)

    if "vip" in methods and not have("snr_vip.npy"):
        from e10_full_frame import run_vip, vip_peak_estimate_bytes
        need = vip_peak_estimate_bytes(*cube.shape, r3.patch_area(fwhm)) / 2 ** 30
        if need > vip_limit:
            print(f"{name}: vip skipped, needs about {need:.0f} GiB", flush=True)
            log_time(d, f"vip skipped, about {need:.0f} GiB", 0)
            return
        t0 = time.perf_counter()
        np.save(os.path.join(d, "snr_vip.npy"), run_vip(cube, pa, psf, fwhm, cpu))
        log_time(d, "vip", time.perf_counter() - t0)
        print(f"{name}: vip {time.perf_counter() - t0:.0f} s", flush=True)


def load_map(name, method):
    if method == "fast":
        path = os.path.join(ROUND3, name, "snr_true_fast.npy")
    else:
        path = os.path.join(OUT, name, f"snr_{method}.npy")
    return np.load(path) if os.path.exists(path) else None


def load_calibration(name, method):
    for path in (os.path.join(OUT, name, f"calibration_{method}.json"),
                 os.path.join(ROUND3, name, f"calibration_{method}.json")):
        if os.path.exists(path):
            with open(path) as f:
                c = json.load(f)
            return np.array(c["edges"], float), np.array(c["widths"], float)
    return None


def score():
    rows = []
    for name in DATASETS:
        fwhm = float(next(x["fwhm_px"] for x in csv.DictReader(
            open(os.path.join(ROUND3, "null_summary.csv"))) if x["dataset"] == name))
        sources = r3.TRUTH[name]["xy"]
        for method in ("full", "fast", "fast3", "vip"):
            snr = load_map(name, method)
            if snr is None:
                continue
            versions = {"raw": snr, "self": self_calibrate(snr, fwhm).normalize(snr),
                        "masked": self_calibrate(snr, fwhm, sources).normalize(snr)}
            cal = load_calibration(name, method) if method != "vip" else None
            if cal is not None:
                versions["null"] = normalize(snr, *cal)
            for version, m in versions.items():
                r = compute_metrics_for_positions(m, sources, fwhm)
                rows.append({"dataset": name, "method": method, "map": version,
                             "injected": len(sources), "n_det": r["n_det"], "n_fp": r["n_fp"],
                             "f1": round(r["f1"], 3), "auc_tpr": round(r["auc_tpr"], 3),
                             "auc_fdr": round(r["auc_fdr"], 3)})
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "scores.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{'dataset':10s} {'method':6s} {'map':5s} det    FP   F1  AUC-TPR AUC-FDR")
    for name in DATASETS:
        for who in ("PACO", "pyPACO"):
            p = PUBLISHED[who][name]
            print(f"{name:10s} {who:12s}            "
                  + (f"{p[0]:.2f}   {p[1]:.2f}    {p[2]:.2f}" if p else "undefined"))
        for x in rows:
            if x["dataset"] == name:
                print(f"{name:10s} {x['method']:6s} {x['map']:6s} {x['n_det']}/{x['injected']} "
                      f"{x['n_fp']:4d}  {x['f1']:.2f}   {x['auc_tpr']:.2f}    {x['auc_fdr']:.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=DATASETS)
    p.add_argument("--methods", nargs="+", default=["full", "fast3", "null"],
                   choices=["full", "fast3", "null", "vip"])
    p.add_argument("--cpu", type=int, default=os.cpu_count() // 2)
    p.add_argument("--maps", type=int, default=8)
    p.add_argument("--vip-memory", type=float, default=180.0,
                   help="largest estimated VIP memory to attempt [GiB]")
    sub.add_parser("score")
    args = ap.parse_args()
    if args.cmd == "score":
        score()
        return
    for name in args.datasets:
        run_dataset(name, args.methods, args.cpu, args.maps, args.vip_memory)


if __name__ == "__main__":
    main()
