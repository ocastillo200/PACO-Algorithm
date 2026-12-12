#!/usr/bin/env python3
"""
Experiments requested by the third simulated review. Every null
distribution is built by src.calibration: PACO run with the opposite
parallactic angles, rolled by m frames (nonzero offsets spread over the
sequence; see null_offsets_nonzero).
Results go to challenge/outputs/round3/<dataset>/.

  null       For each dataset and method: the S/N map with the true angles,
             n null maps, and
               - the null width per annulus and globally;
               - the same width with the true angles, on the pixels outside
                 the annuli of the injected (or known) companions
                 (+-2 FWHM): the reference the constructed null is checked
                 against; sph2 and nirc2_3 have no injection, so there the
                 whole true-angle map is a null;
               - tail fractions at 3, 4, 5 sigma and groups of >= 2 pixels
                 above 5, each map calibrated by the median widths of the
                 OTHER maps (the false-alarm rate a user calibrating this
                 way would get);
               - the effective number of independent maps, the largest
                 fraction of frames a real source stays coherent along
                 (inner and outer edge) for an injected companion and for a
                 real source of the sky, and the maximum of the offset-0
                 map (pure opposite angles: a real source of the sky that
                 the EIDC smeared is refocused there).
             Writes calibration_<method>.json and snr_true_<method>.npy.
  subsample  Null width against T/K within one sequence: frames taken with
             a stride, so the rotation range, the instrument and K stay the
             same while T falls (default lmircam_2 and sph3).
  inject     Injection-recovery, Fast vs Full PACO, each calibrated by its
             own null (default nirc2_3: T < K, no injected companion of its
             own): detection rate per target S/N, paired calibrated S/N
             ratio with a bootstrap over cubes, discordant detections.
  ablation   VIP's numerical choices switched on in Full PACO: halved
             covariance, full-matrix shrinkage sum, truncated trajectory
             positions, and all three; null width and calibrated S/N of the
             real companions and of injected ones, same cubes for all.

Datasets: sph1-3, nirc2_1-3, lmircam_1-3 (EIDC sub-challenge 1, in
challenge/subchallenge_1/), hr8799 (--cube/--angles/--psf, centered crop
--size). Injected-companion positions: challenge/eidc_truth.json.

Usage
-----
    python3 benchmarks/round3_experiments.py null --datasets sph1 sph2 sph3 \\
        nirc2_1 nirc2_2 nirc2_3 lmircam_1 lmircam_2 lmircam_3 --maps 32 --cpu 32
    python3 benchmarks/round3_experiments.py null --datasets sph2 sph3 nirc2_3 \\
        --methods full --maps 16 --cpu 32
    python3 benchmarks/round3_experiments.py subsample --datasets lmircam_2 sph3 \\
        --targets 64 32 16 8 4 2 1 0.5 --maps 16 --cpu 32
    python3 benchmarks/round3_experiments.py inject --datasets nirc2_3 --cubes 8 \\
        --per-cube 6 --maps 16 --cpu 32
    python3 benchmarks/round3_experiments.py ablation --datasets sph3 --maps 16 \\
        --cubes 6 --per-cube 6 --cpu 32
    python3 benchmarks/round3_experiments.py ablation --datasets hr8799 \\
        --cube data/HR8799/center_im.fits --angles data/HR8799/rotnth.fits \\
        --psf data/HR8799/median_unsat.fits --size 400 --maps 10 --cubes 4 \\
        --per-cube 8 --cpu 32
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
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))

import numpy as np
from astropy.io import fits
from scipy import ndimage, stats

import src.full_paco as full_mod
from challenge.sph3_data import compute_fwhm
from src.calibration import (annulus_edges, annulus_widths, calibrate_null,
                             coherent_fraction, exclusion_mask, normalize, null_angles,
                             null_offsets, null_offsets_nonzero, radius_map,
                             robust_std)
from src.fast_paco import FastPACO
from src.full_paco import PACO
from review_experiments import inject, peak_near, wilson, write_csv
from round2_experiments import hr8799_sources, patch_area, poisson_ci, set_variant

OUT = os.environ.get("ROUND3_OUT", os.path.join(ROOT, "challenge", "outputs", "round3"))
EIDC = os.path.join(ROOT, "challenge", "subchallenge_1")
STEM = {"sph": "sphere_irdis", "nirc2": "nirc2", "lmircam": "lmircam"}
PXSCALE = {"sph": 0.012255, "nirc2": 0.0200, "lmircam": 0.0107}
TRUTH = json.load(open(os.path.join(ROOT, "challenge", "eidc_truth.json")))
GAUSS_TAIL = {k: float(2 * stats.norm.sf(k)) for k in (3, 4, 5)}
DATASETS = ["sph1", "sph2", "sph3", "nirc2_1", "nirc2_2", "nirc2_3",
            "lmircam_1", "lmircam_2", "lmircam_3", "hr8799"]


# ---------------------------------------------------------------------------
# Data and runs
# ---------------------------------------------------------------------------

def load(name, args):
    """cube, angles, psf, fwhm, pixscale, known sources [(x, y)] (None for
    HR 8799: located on the true-angle map)."""
    if name == "hr8799":
        from e10_full_frame import crop, load as e10_load
        ns = argparse.Namespace(cube=args.cube, angles=args.angles, psf=args.psf,
                                channel=args.channel, psf_size=41, frames=None, fwhm=None)
        cube, pa, psf, fwhm = e10_load(ns)
        cube, pa = crop(cube, args.size), -pa  # rotnth.fits convention
        return cube, pa, psf, fwhm, 0.01225, None
    inst, idx = name.rsplit("_", 1) if "_" in name else (name[:-1], name[-1])
    stem = STEM[inst]

    def fp(kind):
        return os.path.join(EIDC, f"{stem}_{kind}_{idx}.fits")

    cube = fits.getdata(fp("cube")).astype(np.float64)
    pa = fits.getdata(fp("pa")).astype(np.float64).ravel()
    psf = fits.getdata(fp("psf")).astype(np.float64)
    if psf.ndim == 3:
        psf = np.nanmedian(psf, axis=0)
    pxs = float(np.asarray(fits.getdata(fp("pxscale"))).flat[0])
    if not np.isfinite(pxs) or pxs <= 0 or pxs > 1:
        pxs = PXSCALE[inst]
    return np.nan_to_num(cube), pa, psf, compute_fwhm(psf), pxs, \
        [tuple(p) for p in TRUTH[name]["xy"]]


def rotation(pa):
    return float(np.ptp(np.rad2deg(np.unwrap(np.deg2rad(pa)))))


def run(method, cube, pa, psf, fwhm, pxs, cpu):
    cls = PACO if method == "full" else FastPACO
    obj = cls(cube, pa, psf, fwhm=fwhm, pixscale=pxs, verbose=False)
    out = obj.run(cpu=cpu)
    return np.asarray(out[0] if isinstance(out, tuple) else out), obj


def groups_above(z, thr):
    lab, _ = ndimage.label(np.nan_to_num(z, nan=0.0) > thr)
    return int((np.bincount(lab.ravel())[1:] >= 2).sum())


def out_dir(name):
    d = os.path.join(OUT, name)
    os.makedirs(d, exist_ok=True)
    return d




def true_and_null(name, method, cube, pa, psf, fwhm, pxs, sources, n, cpu):
    """True-angle map, the null calibration (maps kept), the sources
    (located on the true-angle map for HR 8799) and the offset-0 map."""
    t0 = time.perf_counter()
    snr, obj = run(method, cube, pa, psf, fwhm, pxs, cpu)
    t_true = time.perf_counter() - t0
    if sources is None:
        sources = hr8799_sources(snr, fwhm, pxs)
    cal = calibrate_null(cube, pa, psf, fwhm, pxs, method=method, cpu=cpu, keep_maps=True,
                         offsets=null_offsets_nonzero(len(pa), n))
    flip = run(method, cube, null_angles(pa, 0), psf, fwhm, pxs, cpu)[0]
    return snr, obj, cal, sources, t_true, flip


def null_summary(name, method, snr, cal, sources, fwhm, cube, pa, flip):
    """Per-map rows and one summary row (see module docstring)."""
    T, H, W = cube.shape
    K = patch_area(fwhm)
    edges = cal.edges
    r = radius_map((H, W))
    ana = (r >= edges[0]) & (r < edges[-1])
    keep = exclusion_mask((H, W), sources, fwhm) & ana
    n_res_map = float(ana.sum() / (np.pi * (fwhm / 2) ** 2))
    rows = []
    # per-annulus tail of the calibrated null, pooled over the realizations
    # (review round 1, R9): pixels and exceedances of |z| > k per annulus
    tail_k = (3, 4, 5, 6)
    ann_pix = np.zeros(len(edges) - 1)
    ann_exc = np.zeros((len(edges) - 1, len(tail_k)))
    for i, (m, snr_i) in enumerate(zip(cal.offsets, cal.maps)):
        others = np.delete(cal.map_widths, i, axis=0) if len(cal.maps) > 1 else cal.map_widths
        z = normalize(snr_i, edges, np.nanmedian(others, axis=0))
        for a in range(len(edges) - 1):
            za = z[(r >= edges[a]) & (r < edges[a + 1]) & np.isfinite(z)]
            ann_pix[a] += za.size
            ann_exc[a] += [np.sum(np.abs(za) > k) for k in tail_k]
        v = z[ana & np.isfinite(z)]
        row = {"dataset": name, "method": method, "offset": m,
               "width_all": robust_std(snr_i[ana]), "width_kept": robust_std(snr_i[keep]),
               "coherent_inner": round(cal.coherence[i][0], 3),
               "coherent_outer": round(cal.coherence[i][1], 3),
               # a source of the sky, which turns opposite to the EIDC angles
               "coherent_sky_inner": round(coherent_fraction(-pa, null_angles(pa, m), edges[0], fwhm), 3),
               "coherent_sky_outer": round(coherent_fraction(-pa, null_angles(pa, m), edges[-1], fwhm), 3),
               "max_z": float(np.nanmax(z[ana])), "groups_gt5": groups_above(np.where(ana, z, np.nan), 5),
               "n_res": round(n_res_map, 1)}
        for k in (3, 4, 5):
            row[f"frac_gt{k}"] = float(np.mean(np.abs(v) > k))
        row["widths"] = " ".join(f"{w:.3f}" for w in cal.map_widths[i])
        rows.append(row)
    true_kept = annulus_widths(snr, edges, keep)
    null_kept = np.nanmedian([annulus_widths(mp, edges, keep) for mp in cal.maps], axis=0)
    k5 = sum(x["groups_gt5"] for x in rows)
    nres = n_res_map * len(rows)
    nres_eff = n_res_map * cal.effective_maps
    lo, hi = poisson_ci(k5)
    s = {"dataset": name, "method": method, "n_maps": len(rows),
         "effective_maps": round(cal.effective_maps, 1), "T": T, "K": K,
         "T_over_K": round(T / K, 2), "rotation_deg": round(rotation(pa), 1),
         "fwhm_px": round(fwhm, 2), "n_sources_excluded": len(sources),
         "width_null": round(float(np.nanmedian([x["width_all"] for x in rows])), 4),
         "width_null_p16_p84": "{:.3f}-{:.3f}".format(*np.nanpercentile([x["width_all"] for x in rows], [16, 84])),
         "width_null_kept": round(float(np.nanmedian([x["width_kept"] for x in rows])), 4),
         "width_true_kept": round(robust_std(snr[keep]), 4),
         "kept_pixel_fraction": round(float(keep.sum() / ana.sum()), 3),
         "annulus_widths_null": " ".join(f"{w:.3f}" for w in cal.widths),
         "annulus_widths_null_kept": " ".join(f"{w:.3f}" for w in null_kept),
         "annulus_widths_true_kept": " ".join(f"{w:.3f}" for w in true_kept),
         "coherent_inner": float(np.median([x["coherent_inner"] for x in rows])),
         "coherent_outer": float(np.median([x["coherent_outer"] for x in rows])),
         "coherent_sky_inner": float(np.median([x["coherent_sky_inner"] for x in rows])),
         "coherent_sky_outer": float(np.median([x["coherent_sky_outer"] for x in rows])),
         "offset0_max_z": float(np.nanmax(normalize(flip, edges, cal.widths)[ana]))}
    s["true_over_null_kept"] = round(s["width_true_kept"] / s["width_null_kept"], 3)
    for k in (3, 4, 5):
        s[f"frac_gt{k}"] = float(np.mean([x[f"frac_gt{k}"] for x in rows]))
        s[f"gauss_gt{k}"] = GAUSS_TAIL[k]
        s[f"tail_ratio_gt{k}"] = round(s[f"frac_gt{k}"] / GAUSS_TAIL[k], 2)
    s.update({"groups_gt5": k5, "res_elements": round(nres), "res_elements_effective": round(nres_eff),
              "rate_per_res": k5 / nres,
              "rate_ci95_hi_effective": poisson_ci(k5)[1] / nres_eff,
              "rate_ci95_lo": lo / nres, "rate_ci95_hi": hi / nres})
    tails = []
    for a in range(len(edges) - 1):
        t = {"dataset": name, "method": method, "annulus": a,
             "r_in_px": round(float(edges[a]), 1), "r_out_px": round(float(edges[a + 1]), 1),
             "pixels": int(ann_pix[a]), "n_maps": len(cal.maps)}
        for j, k in enumerate(tail_k):
            frac = ann_exc[a, j] / ann_pix[a] if ann_pix[a] else np.nan
            gauss = float(2 * stats.norm.sf(k))
            t[f"n_gt{k}"] = int(ann_exc[a, j])
            t[f"frac_gt{k}"] = frac
            t[f"ratio_gt{k}"] = round(frac / gauss, 2) if np.isfinite(frac) else np.nan
        tails.append(t)
    return rows, s, tails


def merge_summary(path, new, keys=("dataset", "method")):
    """Replace only the rows of `new` in an existing summary CSV."""
    import csv
    old = []
    if os.path.exists(path):
        with open(path) as f:
            old = list(csv.DictReader(f))
    done = {tuple(str(x[k]) for k in keys) for x in new}
    rows = [x for x in old if tuple(x[k] for k in keys) not in done] + new
    write_csv(path, rows)


# ---------------------------------------------------------------------------
# null
# ---------------------------------------------------------------------------

def cmd_null(args):
    summary = []
    for name in args.datasets:
        cube, pa, psf, fwhm, pxs, sources = load(name, args)
        T, H, W = cube.shape
        d = out_dir(name)
        print(f"\n=== {name}: T={T}, {H}x{W}, FWHM={fwhm:.2f} px, K={patch_area(fwhm)}, "
              f"T/K={T / patch_area(fwhm):.2f}, rotation {rotation(pa):.1f} deg", flush=True)
        for method in args.methods:
            t0 = time.perf_counter()
            snr, _, cal, sources, t_true, flip = true_and_null(
                name, method, cube, pa, psf, fwhm, pxs, sources, args.maps, args.cpu)
            rows, s, tails = null_summary(name, method, snr, cal, sources, fwhm, cube, pa, flip)
            write_csv(os.path.join(d, f"null_tails_{method}.csv"), tails)
            if args.save_maps:
                np.savez_compressed(os.path.join(d, f"null_maps_{method}.npz"),
                                    maps=np.asarray(cal.maps, np.float32),
                                    offsets=np.asarray(cal.offsets), edges=np.asarray(cal.edges))
            np.save(os.path.join(d, f"snr_offset0_{method}.npy"), flip)
            s["time_true_s"] = round(t_true, 1)
            s["time_total_s"] = round(time.perf_counter() - t0, 1)
            np.save(os.path.join(d, f"snr_true_{method}.npy"), snr)
            with open(os.path.join(d, f"calibration_{method}.json"), "w") as f:
                json.dump(dict(cal.to_dict(), sources=[list(map(float, p)) for p in sources]), f, indent=1)
            write_csv(os.path.join(d, f"null_maps_{method}.csv"), rows)
            summary.append(s)
            print(f"  {method}: null {s['width_null']:.3f} [{s['width_null_p16_p84']}], "
                  f"outside companions null {s['width_null_kept']:.3f} vs true {s['width_true_kept']:.3f} "
                  f"(x{s['true_over_null_kept']}); N_eff {s['effective_maps']}/{s['n_maps']}; "
                  f"tails 3/4/5: x{s['tail_ratio_gt3']}/x{s['tail_ratio_gt4']}/x{s['tail_ratio_gt5']}; "
                  f">5 groups {s['groups_gt5']}; offset-0 max {s['offset0_max_z']:.2f}; "
                  f"coherent {s['coherent_inner']:.2f}/{s['coherent_outer']:.2f} "
                  f"({s['time_total_s']} s)", flush=True)
    merge_summary(os.path.join(OUT, "null_summary.csv"), summary)


# ---------------------------------------------------------------------------
# subsample
# ---------------------------------------------------------------------------

def cmd_subsample(args):
    rows = []
    for name in args.datasets:
        cube, pa, psf, fwhm, pxs, sources = load(name, args)
        T, K = cube.shape[0], patch_area(fwhm)
        strides = sorted({max(1, int(round(T / (t * K)))) for t in args.targets})
        print(f"\n=== subsample {name}: T={T}, K={K}, T/K={T / K:.2f}, strides {strides}", flush=True)
        for method in args.methods:
            for stride in strides:
                c, a = cube[::stride], pa[::stride]
                if len(a) < 3:
                    continue
                snr, _, cal, src, _, flip = true_and_null(name, method, c, a, psf, fwhm, pxs,
                                                          sources, args.maps, args.cpu)
                _, s, _ = null_summary(name, method, snr, cal, src, fwhm, c, a, flip)
                s["stride"] = stride
                rows.append(s)
                print(f"  {method} stride {stride:3d}: T={len(a):5d} T/K={s['T_over_K']:6.2f} "
                      f"rot {s['rotation_deg']:.1f}: null {s['width_null']:.3f}, "
                      f"kept null {s['width_null_kept']:.3f} vs true {s['width_true_kept']:.3f}",
                      flush=True)
                write_csv(os.path.join(OUT, "subsample.csv"), rows)


# ---------------------------------------------------------------------------
# injections (shared by inject and ablation)
# ---------------------------------------------------------------------------

def injection_sets(sigma, sources, fwhm, edges, args, rng):
    """[(positions [(row, col)], target S/N)] per cube: sub-pixel positions
    between 3 FWHM and the last annulus, 4 FWHM from each other and from
    known sources."""
    H, W = sigma.shape
    r = radius_map((H, W))
    ok = np.isfinite(sigma) & (r >= max(3 * fwhm, edges[0])) & (r <= edges[-1] - 2 * fwhm)
    yy, xx = np.mgrid[:H, :W]
    for x, y in sources:
        ok &= np.hypot(xx - x, yy - y) > 4 * fwhm
    cand = np.argwhere(ok)
    sets = []
    for k in range(args.cubes):
        rng.shuffle(cand)
        pos = []
        for row, col in cand:
            if all(np.hypot(row - a, col - b) > 4 * fwhm for a, b in pos):
                pos.append((float(row + rng.uniform(-0.5, 0.5)),
                            float(col + rng.uniform(-0.5, 0.5))))
            if len(pos) == args.per_cube:
                break
        tgt = [args.targets[(k * args.per_cube + j) % len(args.targets)] for j in range(len(pos))]
        sets.append((pos, tgt))
    return sets


def injection_psf(psf):
    """The PSF as FastPACO normalizes it (the template PACO fits)."""
    from vip_hci.fm import normalize_psf
    return normalize_psf(psf, verbose=False, force_odd=False, model="airy")


def calibrated_peak(snr, cal, x, y):
    z = cal.normalize(snr)
    return peak_near(snr, x, y), peak_near(z, x, y)


def count_false_positives(z, known_xy, fwhm, threshold):
    """Local maxima of z above threshold (eidc_scoring's detection rule),
    outside 2 FWHM from the star, farther than one FWHM from every (x, y)
    in known_xy."""
    from challenge.eidc_scoring import build_peak_map, circular_mask
    ny, nx = z.shape
    peak = build_peak_map(z, fwhm)
    mask = circular_mask(ny, nx, 2 * fwhm, min(ny, nx) / 2 - 1)
    ys, xs = np.where((peak >= threshold) & mask)
    if not len(known_xy):
        return int(len(ys))
    p = np.asarray(known_xy, float)
    near = np.hypot(xs[:, None] - p[:, 0], ys[:, None] - p[:, 1]) <= fwhm
    return int((~near.any(axis=1)).sum())


def paired(rows, a, b, rng):
    """Mean ratio a/b of calibrated S/N, 95% bootstrap over cubes, and the
    discordant detections with the exact McNemar p-value."""
    ok = [x for x in rows if x[f"{b}_cal"] > 0 and np.isfinite(x[f"{a}_cal"])]
    cubes = sorted({x["cube"] for x in ok})
    by = {c: np.array([x[f"{a}_cal"] / x[f"{b}_cal"] for x in ok if x["cube"] == c]) for c in cubes}
    allr = np.concatenate(list(by.values()))
    boot = [np.mean(np.concatenate([by[c] for c in rng.choice(cubes, len(cubes))]))
            for _ in range(4000)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    only_a = sum(x[f"{a}_det"] and not x[f"{b}_det"] for x in rows)
    only_b = sum(x[f"{b}_det"] and not x[f"{a}_det"] for x in rows)
    n = only_a + only_b
    p = float(min(1.0, 2 * stats.binom.cdf(min(only_a, only_b), n, 0.5))) if n else 1.0
    return float(allr.mean()), lo, hi, only_a, only_b, p


# ---------------------------------------------------------------------------
# inject
# ---------------------------------------------------------------------------

def cmd_inject(args):
    rng = np.random.default_rng(args.seed)
    for name in args.datasets:
        cube, pa, psf, fwhm, pxs, sources = load(name, args)
        d = out_dir(name)
        print(f"\n=== inject {name}: T={cube.shape[0]}, K={patch_area(fwhm)}", flush=True)
        base, obj = run("full", cube, pa, psf, fwhm, pxs, args.cpu)
        sigma, psf_inj = np.asarray(obj.std), injection_psf(psf)
        if sources is None:
            sources = hr8799_sources(base, fwhm, pxs)
        offs = null_offsets_nonzero(len(pa), args.maps)
        cals = {m: calibrate_null(cube, pa, psf, fwhm, pxs, method=m, offsets=offs, cpu=args.cpu)
                for m in args.methods}
        for m, c in cals.items():
            print(f"  null {m}: widths {np.round(c.widths, 3).tolist()}", flush=True)
        edges = annulus_edges(cube.shape[1:], fwhm)
        rows, fp_rows = [], []
        for k, (pos, tgt) in enumerate(injection_sets(sigma, sources, fwhm, edges, args, rng)):
            amps = [t * sigma[int(round(a)), int(round(b))] for t, (a, b) in zip(tgt, pos)]
            cube_k = inject(cube, pa, psf_inj, pos, amps)
            maps = {m: run(m, cube_k, pa, psf, fwhm, pxs, args.cpu)[0] for m in args.methods}
            # false positives of each calibrated map (review round 1, R11):
            # local maxima above the threshold, outside 2 FWHM from the star,
            # farther than one FWHM from every injected and known source
            fp = {"cube": k}
            known = [(col, row) for row, col in pos] + [tuple(p) for p in sources]
            for m, snr in maps.items():
                fp[f"{m}_fp"] = count_false_positives(cals[m].normalize(snr), known, fwhm,
                                                      args.threshold)
            fp_rows.append(fp)
            write_csv(os.path.join(d, "inject_fp.csv"), fp_rows)
            for (row, col), t in zip(pos, tgt):
                rec = {"cube": k, "row": round(row, 2), "col": round(col, 2),
                       "radius_px": round(float(np.hypot(row - cube.shape[1] // 2,
                                                         col - cube.shape[2] // 2)), 1),
                       "target": t}
                for m, snr in maps.items():
                    raw, cal = calibrated_peak(snr, cals[m], col, row)
                    rec.update({f"{m}_raw": round(raw, 3), f"{m}_cal": round(cal, 3),
                                f"{m}_det": int(cal >= args.threshold)})
                rows.append(rec)
            write_csv(os.path.join(d, "inject.csv"), rows)
            print(f"  cube {k + 1}/{args.cubes}", flush=True)
        print(f"\n=== {name}: detection at calibrated {args.threshold:g} (1-sigma Wilson) ===")
        for t in sorted({x["target"] for x in rows}):
            sel = [x for x in rows if x["target"] == t]
            print(f"  target {t:g}: " + "   ".join(
                f"{m} {sum(x[f'{m}_det'] for x in sel)}/{len(sel)} "
                "[{:.2f},{:.2f}]".format(*wilson(sum(x[f'{m}_det'] for x in sel), len(sel)))
                for m in args.methods))
        print("  false positives at calibrated {:g}, summed over {} cubes: ".format(
            args.threshold, len(fp_rows)) + "   ".join(
            f"{m} {sum(x[f'{m}_fp'] for x in fp_rows)}" for m in args.methods))
        if {"fast", "full"} <= set(args.methods):
            mean, lo, hi, oa, ob, p = paired(rows, "fast", "full", rng)
            print(f"  calibrated S/N Fast/Full {mean:.3f} [95% cube bootstrap {lo:.3f}, {hi:.3f}], "
                  f"n={len(rows)}; Fast only {oa}, Full only {ob} (McNemar p={p:.2f})")


# ---------------------------------------------------------------------------
# ablation
# ---------------------------------------------------------------------------

ABLATION = {"published": ("published", np.round), "halfcov": ("halfcov", np.round),
            "fullsum": ("fullsum", np.round), "trunc": ("published", np.floor),
            "vip": ("vip", np.floor)}


def set_ablation(v):
    stats_variant, rounding = ABLATION[v]
    set_variant(stats_variant)
    full_mod.TRAJECTORY_ROUNDING = rounding


def cmd_ablation(args):
    rng = np.random.default_rng(args.seed)
    summary = []
    for name in args.datasets:
        cube, pa, psf, fwhm, pxs, sources = load(name, args)
        d = out_dir(name)
        print(f"\n=== ablation {name}: T={cube.shape[0]}, K={patch_area(fwhm)}", flush=True)
        base, obj = run("full", cube, pa, psf, fwhm, pxs, args.cpu)
        # "template": the PSF that Full PACO fits, so that the injected
        # amplitude t * sigma is in its units (c = 1). "normalized" is the
        # round-3 choice, which made the HR 8799 companions about ten times
        # fainter than intended because its PSF is loaded with a unit peak.
        sigma = np.asarray(obj.std)
        psf_inj = psf if args.inject_psf == "template" else injection_psf(psf)
        if sources is None:
            sources = hr8799_sources(base, fwhm, pxs)
        edges = annulus_edges(cube.shape[1:], fwhm)
        sets = injection_sets(sigma, sources, fwhm, edges, args, rng)
        cubes = [inject(cube, pa, psf_inj, pos, [t * sigma[int(round(a)), int(round(b))]
                                                for t, (a, b) in zip(tgt, pos)])
                 for pos, tgt in sets]
        null_rows, src_rows, inj_rows = [], [], [{} for p, _ in sets for _ in p]
        try:
            for v in args.variants:
                set_ablation(v)
                cal = calibrate_null(cube, pa, psf, fwhm, pxs, method="full", cpu=args.cpu,
                                     offsets=null_offsets_nonzero(len(pa), args.maps),
                                     keep_maps=True)
                snr = run("full", cube, pa, psf, fwhm, pxs, args.cpu)[0]
                r = radius_map(snr.shape)
                ana = (r >= edges[0]) & (r < edges[-1])
                null_rows.append({"variant": v, "width": float(np.nanmedian(
                    [robust_std(mp[ana]) for mp in cal.maps])),
                    "annulus_widths": " ".join(f"{w:.3f}" for w in cal.widths)})
                for j, (x, y) in enumerate(sources):
                    raw, c = calibrated_peak(snr, cal, x, y)
                    src_rows.append({"variant": v, "source": j, "x": x, "y": y,
                                     "raw": round(raw, 3), "cal": round(c, 3)})
                i = 0
                for k, ((pos, tgt), cube_k) in enumerate(zip(sets, cubes)):
                    snr_k = run("full", cube_k, pa, psf, fwhm, pxs, args.cpu)[0]
                    for (row, col), t in zip(pos, tgt):
                        raw, c = calibrated_peak(snr_k, cal, col, row)
                        inj_rows[i].update({"cube": k, "row": round(row, 2), "col": round(col, 2),
                                            "target": t, f"{v}_raw": round(raw, 3),
                                            f"{v}_cal": round(c, 3), f"{v}_det": int(c >= args.threshold)})
                        i += 1
                print(f"  {v:9s}: null widths {np.round(cal.widths, 3).tolist()}; sources "
                      + " ".join(f"{x['cal']:.1f}" for x in src_rows if x["variant"] == v), flush=True)
                write_csv(os.path.join(d, "ablation_null" + args.tag + ".csv"), null_rows)
                if src_rows:
                    write_csv(os.path.join(d, "ablation_sources" + args.tag + ".csv"), src_rows)
                if inj_rows:
                    write_csv(os.path.join(d, "ablation_inject" + args.tag + ".csv"), inj_rows)
        finally:
            set_ablation("published")
        T = cube.shape[0]
        print(f"\n=== {name}: relative to the published estimator (matched calibration);"
              f" T={T}, 2/(T+1)={2 / (T + 1):.4f} ===")
        w0 = np.array([float(x) for x in null_rows[0]["annulus_widths"].split()])
        for v in args.variants:
            w = np.array([float(x) for x in next(r for r in null_rows if r["variant"] == v)
                          ["annulus_widths"].split()])
            s0 = [x["cal"] for x in src_rows if x["variant"] == "published"]
            s1 = [x["cal"] for x in src_rows if x["variant"] == v]
            line = (f"  {v:9s}: null width x{np.nanmedian(w / w0):.2f}; real sources "
                    + " ".join(f"{b / a:.2f}" for a, b in zip(s0, s1)))
            if inj_rows and v != "published":
                mean, lo, hi, oa, ob, p = paired(inj_rows, v, "published", rng)
                line += f"; injected x{mean:.3f} [{lo:.3f}, {hi:.3f}], lost {ob}, gained {oa}"
                pub = [x["published_cal"] for x in inj_rows]
                summary.append({"dataset": name, "T": T, "weight_shift": round(2 / (T + 1), 4),
                                "K": patch_area(fwhm), "inject_psf": args.inject_psf,
                                "variant": v, "n_inj": len(inj_rows),
                                "median_published_cal": round(float(np.median(pub)), 2),
                                "ratio_mean": round(mean, 4), "ratio_lo95": round(float(lo), 4),
                                "ratio_hi95": round(float(hi), 4), "lost": ob, "gained": oa,
                                "mcnemar_p": round(p, 4),
                                "real_ratios": " ".join(f"{b / a:.3f}" for a, b in zip(s0, s1))})
                write_csv(os.path.join(OUT, f"ablation_summary{args.tag}.csv"), summary)
            print(line)


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, methods=("fast",)):
        p.add_argument("--datasets", nargs="+", required=True, choices=DATASETS)
        p.add_argument("--cpu", type=int, default=8)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--maps", type=int, default=16, help="null maps per calibration")
        p.add_argument("--methods", nargs="+", default=list(methods), choices=["fast", "full"])
        p.add_argument("--cube"), p.add_argument("--angles"), p.add_argument("--psf")
        p.add_argument("--channel", type=int, default=0)
        p.add_argument("--size", type=int, default=400, help="hr8799: centered crop (px)")

    def injection(p):
        p.add_argument("--cubes", type=int, default=6)
        p.add_argument("--per-cube", type=int, default=6)
        p.add_argument("--targets", type=float, nargs="+", default=[4, 5, 6, 7, 8, 9])
        p.add_argument("--threshold", type=float, default=5.0)

    p = sub.add_parser("null"); common(p)
    p.add_argument("--save-maps", action="store_true",
                   help="also save the null realizations (null_maps_<method>.npz)")
    p = sub.add_parser("subsample"); common(p)
    p.add_argument("--targets", type=float, nargs="+", default=[64, 32, 16, 8, 4, 2, 1, 0.5],
                   help="T/K values aimed at (strides rounded)")
    p = sub.add_parser("inject"); common(p, ("fast", "full")); injection(p)
    p = sub.add_parser("ablation"); common(p); injection(p)
    p.add_argument("--variants", nargs="+", default=list(ABLATION), choices=list(ABLATION))
    p.add_argument("--inject-psf", choices=["normalized", "template"], default="normalized",
                   help="PSF of the injections: 'template' = the PSF that Full PACO fits")
    p.add_argument("--tag", default="", help="suffix of the output CSV names")

    args = ap.parse_args()
    {"null": cmd_null, "subsample": cmd_subsample, "inject": cmd_inject,
     "ablation": cmd_ablation}[args.cmd](args)


if __name__ == "__main__":
    main()
