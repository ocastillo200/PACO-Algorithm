#!/usr/bin/env python3
"""
Three checks on sph3 quoted in the paper, each one short enough for a laptop:

    budget  a rolled null at memory_fraction 0.8 and 0.01: time, hit rate,
            identical map
    cubic   Fast PACO at interpolation order 1 and 3: time, null widths, S/N
            at the five companions against Full PACO
    vip     cProfile of VIP's FastPACO on an 80 x 80 crop, 1 and 8 processes

    python3 benchmarks/local_checks.py budget cubic vip

`cubic` also runs on the HR 8799 frame, against the Full PACO map and the
calibration of round3 `null`:

    python3 benchmarks/local_checks.py cubic --dataset hr8799 --cpu 32 --size 1024 \\
        --cube data/HR8799/center_im.fits --angles data/HR8799/rotnth.fits \\
        --psf data/HR8799/median_unsat.fits
"""
import argparse
import cProfile
import io
import json
import os
import pstats
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import round3_experiments as r3
from src.calibration import annulus_edges, annulus_widths, normalize, null_angles
from src.fast_paco import FastPACO
from src.full_paco import PACO


def budget(cube, pa, psf, fwhm, pxs, cpu):
    n, maps = null_angles(pa, len(pa) // 2), {}
    for f in (0.8, 0.01):
        o = PACO(cube, n, psf, fwhm=fwhm, pixscale=pxs, verbose=False, memory_fraction=f)
        t = time.perf_counter()
        maps[f] = np.asarray(o.run(cpu=cpu))
        print(f"budget f={f}: {time.perf_counter() - t:.1f} s, {o.last_cache_stats}", flush=True)
    print("identical:", np.array_equal(maps[0.8], maps[0.01], equal_nan=True))


def fast_map(cube, angles, psf, fwhm, pxs, cpu, order):
    o = FastPACO(cube, angles, psf, fwhm=fwhm, pixscale=pxs, verbose=False)
    H, W = cube.shape[1:]
    a, b = o.PACOCalc(np.array([[i, j] for i in range(H) for j in range(W)]), cpu=cpu,
                      interpolation_order=order)
    return (np.asarray(b) / np.sqrt(np.asarray(a))).reshape(H, W)


def cubic(name, cube, pa, psf, fwhm, pxs, cpu, src):
    d = r3.out_dir(name)
    full = np.load(os.path.join(d, "snr_true_full.npy"))
    with open(os.path.join(d, "calibration_full.json")) as f:
        c = json.load(f)
    zf = normalize(full, np.array(c["edges"]), np.array(c["widths"]))
    if src is None:
        src = r3.hr8799_sources(full, fwhm, pxs)
    edges = annulus_edges(cube.shape[1:], fwhm)
    offsets = r3.null_offsets_nonzero(len(pa), 8)
    for order in (1, 3):
        t = time.perf_counter()
        s = fast_map(cube, pa, psf, fwhm, pxs, cpu, order)
        dt = time.perf_counter() - t
        w = np.nanmedian([annulus_widths(fast_map(cube, null_angles(pa, m), psf, fwhm, pxs, cpu, order),
                                         edges) for m in offsets], axis=0)
        z = normalize(s, edges, w)
        raw = [r3.peak_near(s, x, y) / r3.peak_near(full, x, y) for x, y in src]
        cal = [r3.peak_near(z, x, y) / r3.peak_near(zf, x, y) for x, y in src]
        print(f"order {order}: {dt:.1f} s, widths {np.round(w, 3).tolist()}\n"
              f"  raw/Full {np.round(raw, 3).tolist()} mean {np.mean(raw):.3f}\n"
              f"  cal/Full {np.round(cal, 3).tolist()} mean {np.mean(cal):.3f}", flush=True)


def vip(cube, pa, psf, fwhm):
    from vip_hci.invprob.paco import FastPACO as VipFast
    from e10_full_frame import vip_pixscale
    crop = cube[:, 40:120, 40:120]
    for cpu in (1, 8):
        o = VipFast(crop, pa, psf, fwhm=fwhm, pixscale=vip_pixscale(fwhm), verbose=False)
        pr = cProfile.Profile()
        t = time.perf_counter()
        pr.enable()
        o.run(cpu=cpu)
        pr.disable()
        print(f"VIP crop 80, cpu {cpu}: {time.perf_counter() - t:.1f} s", flush=True)
        out = io.StringIO()
        pstats.Stats(pr, stream=out).sort_stats("cumulative").print_stats(16)
        print(out.getvalue(), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checks", nargs="+", choices=["budget", "cubic", "vip"])
    ap.add_argument("--cpu", type=int, default=8)
    ap.add_argument("--dataset", default="sph3", help="cubic only: sph3 or hr8799")
    ap.add_argument("--cube")
    ap.add_argument("--angles")
    ap.add_argument("--psf")
    ap.add_argument("--channel", type=int, default=0)
    ap.add_argument("--size", type=int, default=None)
    args = ap.parse_args()
    cube, pa, psf, fwhm, pxs, src = r3.load(args.dataset, args)
    if "budget" in args.checks:
        budget(cube, pa, psf, fwhm, pxs, args.cpu)
    if "cubic" in args.checks:
        cubic(args.dataset, cube, pa, psf, fwhm, pxs, args.cpu, src)
    if "vip" in args.checks:
        vip(cube, pa, psf, fwhm)


if __name__ == "__main__":
    main()
