"""
Calibration of a PACO S/N map by its null distribution.

Without a source, the S/N map of PACO is approximately N(0, 1), but its
width depends on the data (Sect. 5.1 of the paper): the nominal threshold
of 5 does not carry the same false-alarm rate on every dataset. The
calibration measures the width on companion-free realizations of the same
sequence and divides the S/N map by it, annulus by annulus.

A realization is built by running PACO with the opposite parallactic
angles, rolled by m frames: frame t is derotated by -theta[(t + m) mod T].
A source of the sky then turns the other way and does not add up along any
trajectory, while the temporal statistics of the starlight residuals are
unchanged (the procedure used to inject the EIDC companions; Cantalloube et
al. 2020). Offsets m spread over the sequence give distinct realizations.

Example
-------
    from paco import FastPACO
    from paco.calibration import calibrate_null

    snr = FastPACO(cube, angles, psf, fwhm=fwhm, pixscale=pxs).run(cpu=8)
    cal = calibrate_null(cube, angles, psf, fwhm=fwhm, pixscale=pxs, cpu=8)
    z = cal.normalize(snr)          # calibrated S/N; threshold at 5

Command line
------------
    python -m paco.calibration cube.fits angles.fits psf.fits --fwhm 4.2 \\
        --pixscale 0.01225 --maps 8 --cpu 8 --snr snr.fits --out cal.json
"""
import argparse
import json
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .fast_paco import FastPACO
from .full_paco import PACO


# ---------------------------------------------------------------------------
# Null realizations
# ---------------------------------------------------------------------------

def null_angles(angles: np.ndarray, offset: int = 0) -> np.ndarray:
    """Opposite angles rolled by `offset` frames: -theta[(t + offset) mod T]."""
    return -np.roll(np.asarray(angles, dtype=float), -int(offset))


def null_offsets(num_frames: int, n: int) -> List[int]:
    """n offsets spread evenly over the sequence, starting at 0."""
    n = max(1, min(int(n), num_frames))
    return sorted({int(round(k * num_frames / n)) % num_frames for k in range(n)})


def null_offsets_nonzero(num_frames: int, n: int) -> List[int]:
    """n nonzero offsets spread evenly over the sequence (at most T-1).

    Offset 0 (the pure opposite angles) is left out: it can bring real
    structure back into focus (e.g. the EIDC companions, injected with the
    opposite angles), so it is not a null realization."""
    return null_offsets(num_frames, int(n) + 1)[1:]


def coherent_fraction(angles: np.ndarray, model_angles: np.ndarray,
                      r_px: float, fwhm: float) -> float:
    """Largest fraction of frames along which a source at radius r_px stays
    within one FWHM of a single (shifted) trajectory when the map is
    computed with `model_angles` instead of the true `angles`: the share of
    a real source that still adds up somewhere in a null realization."""
    d = np.deg2rad(np.asarray(angles, float) - np.asarray(model_angles, float))
    d = np.sort(np.mod(d, 2 * np.pi))
    if r_px <= 0:
        return 1.0
    half = fwhm / r_px  # window of +-1 FWHM of arc around the common shift
    ext = np.concatenate([d, d + 2 * np.pi])
    hi = np.searchsorted(ext, d + 2 * half, side="right")
    return float(np.max(hi - np.arange(d.size)) / d.size)


# ---------------------------------------------------------------------------
# Annuli and widths
# ---------------------------------------------------------------------------

def radius_map(shape: Tuple[int, int]) -> np.ndarray:
    H, W = shape
    yy, xx = np.mgrid[:H, :W]
    return np.hypot(yy - H // 2, xx - W // 2)


def annulus_edges(shape: Tuple[int, int], fwhm: float) -> np.ndarray:
    """Annuli of width max(2 FWHM, 8 px) from 2 FWHM to the field edge."""
    width = max(2 * fwhm, 8.0)
    return np.arange(2 * fwhm, min(shape) / 2 - 1, width)


def robust_std(v: np.ndarray) -> float:
    """1.4826 times the median absolute deviation."""
    v = v[np.isfinite(v)]
    return float(1.4826 * np.median(np.abs(v - np.median(v)))) if v.size > 10 else np.nan


def exclusion_mask(shape: Tuple[int, int], sources: Optional[Sequence[Tuple[float, float]]],
                   fwhm: float, margin: float = 2.0) -> np.ndarray:
    """True where a pixel is usable: outside the annulus of +-margin FWHM
    around the radius of each known source (x, y). A source contaminates
    its whole annulus, since every trajectory at that radius crosses it."""
    keep = np.ones(shape, bool)
    if sources:
        r = radius_map(shape)
        H, W = shape
        for x, y in sources:
            keep &= np.abs(r - np.hypot(y - H // 2, x - W // 2)) > margin * fwhm
    return keep


def annulus_widths(snr: np.ndarray, edges: np.ndarray,
                   keep: Optional[np.ndarray] = None) -> np.ndarray:
    """Robust width of `snr` in each annulus (NaN where too few pixels)."""
    r = radius_map(snr.shape)
    keep = np.ones(snr.shape, bool) if keep is None else keep
    return np.array([robust_std(snr[(r >= a) & (r < b) & keep])
                     for a, b in zip(edges[:-1], edges[1:])])


def normalize(snr: np.ndarray, edges: np.ndarray, widths: np.ndarray) -> np.ndarray:
    """Divide `snr` by the width of its annulus; NaN outside the annuli.
    An annulus without a width takes that of the nearest one that has one."""
    widths = np.asarray(widths, float)
    good = np.flatnonzero(np.isfinite(widths) & (widths > 0))
    if good.size == 0:
        raise ValueError("no annulus has a valid null width")
    r = radius_map(snr.shape)
    z = np.full(snr.shape, np.nan)
    for i, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        w = widths[good[np.argmin(np.abs(good - i))]]
        sel = (r >= a) & (r < b)
        z[sel] = snr[sel] / w
    return z


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

@dataclass
class NullCalibration:
    """Per-annulus null width measured on companion-free realizations."""
    edges: np.ndarray
    widths: np.ndarray                 # median over the maps, per annulus
    map_widths: np.ndarray             # (n_maps, n_annuli)
    offsets: List[int]
    coherence: List[Tuple[float, float]]  # (inner, outer edge) per map
    effective_maps: float
    method: str
    maps: Optional[np.ndarray] = field(default=None, repr=False)

    def normalize(self, snr: np.ndarray) -> np.ndarray:
        """Calibrated S/N map (unit null width in every annulus)."""
        return normalize(snr, self.edges, self.widths)

    def to_dict(self) -> dict:
        return {"method": self.method, "edges": self.edges.tolist(),
                "widths": self.widths.tolist(), "map_widths": self.map_widths.tolist(),
                "offsets": self.offsets, "coherence": self.coherence,
                "effective_maps": self.effective_maps}


def effective_number(maps: np.ndarray, keep: np.ndarray) -> float:
    """n / (1 + (n - 1) rho), rho the mean correlation between the maps
    over the analysed pixels: how many independent maps the set is worth."""
    n = len(maps)
    if n < 2:
        return float(n)
    v = np.array([m[keep] for m in maps])
    ok = np.all(np.isfinite(v), axis=0)
    c = np.corrcoef(v[:, ok])
    rho = (c.sum() - n) / (n * (n - 1))
    return float(n / (1 + (n - 1) * max(rho, 0.0)))


def calibrate_null(cube: np.ndarray, angles: np.ndarray, psf: np.ndarray,
                   fwhm: float, pixscale: float, method: str = "fast",
                   n_maps: int = 8, offsets: Optional[Sequence[int]] = None,
                   known_sources: Optional[Sequence[Tuple[float, float]]] = None,
                   cpu: int = 1, keep_maps: bool = False,
                   **paco_kwargs) -> NullCalibration:
    """
    Measure the null width of PACO's S/N map on `cube`.

    Parameters
    ----------
    cube, angles, psf, fwhm, pixscale
        As for FastPACO / PACO.
    method : {"fast", "full"}
        The PACO variant whose map will be calibrated (their nulls differ).
    n_maps : int
        Number of realizations (nonzero offsets spread over the sequence).
    offsets : sequence of int, optional
        Explicit roll offsets, overriding n_maps (0 is allowed but is not a
        null realization; see null_offsets_nonzero).
    known_sources : sequence of (x, y), optional
        Positions of known sources; their annuli (+-2 FWHM) are left out of
        the width estimate.
    cpu : int
        Worker processes for each PACO run.
    keep_maps : bool
        Keep the null S/N maps in the result.
    **paco_kwargs
        Passed to the PACO constructor (e.g. memory_fraction, or
        interpolation_order for Fast PACO, which must match the map's).
    """
    cls = {"fast": FastPACO, "full": PACO}[method]
    T = len(angles)
    offs = list(offsets) if offsets is not None else null_offsets_nonzero(T, n_maps)
    shape = cube.shape[-2:]
    edges = annulus_edges(shape, fwhm)
    keep = exclusion_mask(shape, known_sources, fwhm)
    paco_kwargs.setdefault("verbose", False)
    maps, widths, coh = [], [], []
    for m in offs:
        model = null_angles(angles, m)
        obj = cls(cube, model, psf, fwhm=fwhm, pixscale=pixscale, **paco_kwargs)
        out = obj.run(cpu=cpu)
        snr = np.asarray(out[0] if isinstance(out, tuple) else out)
        maps.append(snr)
        widths.append(annulus_widths(snr, edges, keep))
        coh.append((coherent_fraction(angles, model, edges[0], fwhm),
                    coherent_fraction(angles, model, edges[-1], fwhm)))
    maps = np.array(maps)
    r = radius_map(shape)
    analysed = keep & (r >= edges[0]) & (r < edges[-1])
    return NullCalibration(edges=edges, widths=np.nanmedian(widths, axis=0),
                           map_widths=np.array(widths), offsets=offs, coherence=coh,
                           effective_maps=effective_number(maps, analysed),
                           method=method, maps=maps if keep_maps else None)


def self_calibrate(snr: np.ndarray, fwhm: float,
                   known_sources: Optional[Sequence[Tuple[float, float]]] = None,
                   margin: float = 3.0) -> NullCalibration:
    """
    Calibration from the width of the map itself, per annulus: no further PACO
    run. This is the radial normalization of ANDROMEDA (Cantalloube et al. 2015,
    Sect. 2.5), without its smoothing of the profile. The robust width is little affected by point sources, so
    `known_sources` (x, y; masked within `margin` FWHM) are optional. It rests
    on the same assumption as a threshold on the map, that the annulus is
    mostly noise, and it cannot be checked against anything: compare with
    `calibrate_null` where the runs are affordable.

        z = self_calibrate(snr, fwhm).normalize(snr)
    """
    edges = annulus_edges(snr.shape, fwhm)
    keep = np.ones(snr.shape, bool)
    if known_sources:
        yy, xx = np.mgrid[:snr.shape[0], :snr.shape[1]]
        for x, y in known_sources:
            keep &= np.hypot(xx - x, yy - y) > margin * fwhm
    widths = annulus_widths(snr, edges, keep)
    return NullCalibration(edges=edges, widths=widths, map_widths=widths[None],
                           offsets=[], coherence=[], effective_maps=1.0, method="self")


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def main(argv=None):
    from astropy.io import fits
    p = argparse.ArgumentParser(description="Null calibration of a PACO S/N map.")
    p.add_argument("cube"), p.add_argument("angles"), p.add_argument("psf")
    p.add_argument("--fwhm", type=float, required=True)
    p.add_argument("--pixscale", type=float, required=True)
    p.add_argument("--method", choices=("fast", "full"), default="fast")
    p.add_argument("--maps", type=int, default=8)
    p.add_argument("--interpolation-order", type=int, default=1,
                   help="Fast PACO only: 1 (bilinear) or 3 (cubic), as for the map")
    p.add_argument("--cpu", type=int, default=1)
    p.add_argument("--snr", help="S/N map (FITS) to calibrate")
    p.add_argument("--self", dest="from_map", action="store_true",
                   help="use the width of the --snr map itself; no PACO run")
    p.add_argument("--snr-out", help="where to write the calibrated map (FITS)")
    p.add_argument("--out", help="calibration as JSON")
    a = p.parse_args(argv)
    cube = np.nan_to_num(fits.getdata(a.cube).astype(float))
    angles = fits.getdata(a.angles).astype(float).ravel()
    psf = fits.getdata(a.psf).astype(float)
    extra = {"interpolation_order": a.interpolation_order} if a.method == "fast" else {}
    if a.from_map:
        if not a.snr:
            p.error("--self needs --snr")
        cal = self_calibrate(fits.getdata(a.snr).astype(float), a.fwhm)
    else:
        cal = calibrate_null(cube, angles, psf, a.fwhm, a.pixscale, method=a.method,
                             n_maps=a.maps, cpu=a.cpu, **extra)
    print("annulus edges [px]:", np.round(cal.edges, 1).tolist())
    print("null widths:       ", np.round(cal.widths, 3).tolist())
    print(f"effective number of maps: {cal.effective_maps:.1f} of {len(cal.offsets)}")
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(cal.to_dict(), fh, indent=1)
    if a.snr:
        z = cal.normalize(fits.getdata(a.snr).astype(float))
        fits.writeto(a.snr_out or a.snr.replace(".fits", "_calibrated.fits"), z, overwrite=True)


if __name__ == "__main__":
    main()
