#!/usr/bin/env python3
"""
Run PACO on an ADI cube and write the S/N maps as FITS: raw, self-calibrated,
and calibrated by null realizations (opposite, rolled angles; Sect. 3.5 of
the paper).

    python3 benchmarks/run_cube.py --cube data/as209/cube_centered.fits \\
        --angles data/as209/parang.fits --psf data/as209/cube_psf_centered.fits \\
        --method full --maps 8 --cpu 8 --out data/as209

A 3-D PSF is collapsed by its median. The angles are used as given (VIP's
convention, as for the EIDC datasets), or negated with --negate-angles, which
real datasets whose angles follow the opposite convention need (as for the
HR 8799 frame of the paper). Writes, in --out:
    paco_<method>_snr_raw.fits
    paco_<method>_snr_selfcal.fits
    paco_<method>_snr_calibrated.fits   (unless --maps 0)
and paco_<method>_calibration.json with the annulus edges and widths.
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
from astropy.io import fits

from challenge.sph3_data import compute_fwhm
from src.calibration import calibrate_null, null_offsets_nonzero, self_calibrate
from src.fast_paco import FastPACO
from src.full_paco import PACO


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cube", required=True)
    ap.add_argument("--angles", required=True)
    ap.add_argument("--psf", required=True)
    ap.add_argument("--method", choices=["full", "fast"], default="full")
    ap.add_argument("--maps", type=int, default=8, help="null realizations (0: none)")
    ap.add_argument("--cpu", type=int, default=os.cpu_count())
    ap.add_argument("--fwhm", type=float, help="FWHM in px (default: fitted on the PSF)")
    ap.add_argument("--pixscale", type=float, default=0.009942,
                    help="arcsec/px (default: NIRC2 narrow camera)")
    ap.add_argument("--negate-angles", action="store_true",
                    help="use -angles (opposite rotation convention)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cube = np.nan_to_num(fits.getdata(args.cube).astype(np.float64))
    pa = fits.getdata(args.angles).astype(np.float64).ravel()
    if args.negate_angles:
        pa = -pa
    psf = fits.getdata(args.psf).astype(np.float64)
    if psf.ndim == 3:
        psf = np.nanmedian(psf, axis=0)
    fwhm = args.fwhm or compute_fwhm(psf)
    cls = PACO if args.method == "full" else FastPACO
    T, H, W = cube.shape
    print(f"cube {cube.shape}, rotation {np.ptp(pa):.1f} deg, PSF {psf.shape}, "
          f"FWHM {fwhm:.2f} px, method {args.method}, cpu {args.cpu}", flush=True)

    t0 = time.perf_counter()
    obj = cls(cube, pa, psf, fwhm=fwhm, pixscale=args.pixscale, verbose=False)
    out = obj.run(cpu=args.cpu)
    snr = np.asarray(out[0] if isinstance(out, tuple) else out)
    t_raw = time.perf_counter() - t0
    print(f"raw map: {t_raw:.0f} s, K={obj.patch_area_pixels}", flush=True)

    os.makedirs(args.out, exist_ok=True)

    def write(name, data, note):
        hdr = fits.Header()
        hdr["ORIGIN"] = "YEMS PACO" if args.method == "full" else "YEMS Fast"
        hdr["METHOD"] = (args.method, "Full or Fast PACO")
        hdr["FWHM"] = (round(float(fwhm), 3), "PSF FWHM [px]")
        hdr["PATCHK"] = (obj.patch_area_pixels, "pixels per patch")
        hdr["NFRAMES"] = (T, "frames")
        hdr["CALIB"] = (note, "S/N map calibration")
        hdr["ANGSIGN"] = (-1 if args.negate_angles else 1, "angles used: ANGSIGN x file")
        path = os.path.join(args.out, f"paco_{args.method}_snr_{name}.fits")
        fits.writeto(path, data.astype(np.float32), hdr, overwrite=True)
        print(f"wrote {path}", flush=True)

    write("raw", snr, "none")
    sc = self_calibrate(snr, fwhm)
    write("selfcal", sc.normalize(snr), "divided by its own robust width per annulus")
    info = {"fwhm_px": float(fwhm), "K": int(obj.patch_area_pixels), "T": T,
            "time_raw_s": round(t_raw, 1),
            "selfcal": {"edges": [float(e) for e in sc.edges],
                        "widths": [float(w) for w in sc.widths]}}

    if args.maps > 0:
        t0 = time.perf_counter()
        cal = calibrate_null(cube, pa, psf, fwhm, args.pixscale, method=args.method,
                             cpu=args.cpu, offsets=null_offsets_nonzero(T, args.maps))
        t_cal = time.perf_counter() - t0
        write("calibrated", cal.normalize(snr),
              f"divided by null widths per annulus ({len(cal.offsets)} realizations)")
        info["calibrated"] = {"offsets": [int(m) for m in cal.offsets],
                              "edges": [float(e) for e in cal.edges],
                              "widths": [float(w) for w in cal.widths],
                              "time_s": round(t_cal, 1)}
        print(f"calibration: {t_cal:.0f} s; widths per annulus "
              f"{np.round(cal.widths, 3).tolist()}", flush=True)
    print(f"self-calibration widths {np.round(sc.widths, 3).tolist()}", flush=True)
    with open(os.path.join(args.out, f"paco_{args.method}_calibration.json"), "w") as f:
        json.dump(info, f, indent=1)


if __name__ == "__main__":
    main()
