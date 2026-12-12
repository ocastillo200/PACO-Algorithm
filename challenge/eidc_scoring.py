"""
Scoring of S/N maps against the injected companions of the EIDC ADI datasets,
and the published scores of Table 4 of Cantalloube et al. (2020).

Detections are local maxima of the map, outside 2 FWHM from the star, at 80
thresholds between 0 and 10. The sequences
without injections (sph2, nirc2_3) have no TPR: the challenge leaves their
scores undefined, and only the false positives count.
"""
import numpy as np

THRESHOLD = 5.0
DATASETS = ("sph1", "sph2", "sph3", "nirc2_1", "nirc2_2", "nirc2_3",
            "lmircam_1", "lmircam_2", "lmircam_3")

# Table 4 of Cantalloube et al. (2020): (F1, AUC TPR, AUC FDR), or None where
# the paper gives 'u' (no injection).
PUBLISHED = {
    "PACO": dict(zip(DATASETS, ((1.00, 1.00, 0.39), None, (1.00, 0.93, 0.32),
                                (0.60, 0.44, 0.43), (0.40, 0.34, 0.48), None,
                                (0.67, 0.29, 0.30), (0.57, 0.58, 0.51), (0.06, 0.51, 0.90)))),
    "pyPACO": dict(zip(DATASETS, ((0.08, 1.00, 0.70), None, (0.83, 0.94, 0.50),
                                  (0.00, 0.23, 0.40), (0.00, 0.10, 0.69), None,
                                  (0.07, 0.78, 0.91), (0.09, 1.00, 0.75), (0.12, 1.00, 0.68)))),
}


def circular_mask(ny, nx, r_inner, r_outer):
    y, x = np.ogrid[:ny, :nx]
    r = np.sqrt((y - ny // 2) ** 2 + (x - nx // 2) ** 2)
    return (r >= r_inner) & (r <= r_outer)


def build_peak_map(snr, fwhm, floor=-100.0):
    """The map reduced to its local maxima within a FWHM-wide neighborhood;
    everything else at `floor`. compute_binary_map forms connected components
    above a threshold, which merge into blobs on a raw correlated map close
    to threshold 0 and lose the companions inside them."""
    from scipy.ndimage import maximum_filter
    size = max(1, int(round(fwhm)))
    clean = np.nan_to_num(snr, nan=floor)
    return np.where(clean == maximum_filter(clean, size=size), clean, floor)


def auc(y, x):
    """Normalized area under a curve."""
    if len(x) < 2:
        return 0.0
    return float(np.trapezoid(y, x) / (x[-1] - x[0]))


def _counts(peak_map, positions_xy, thr, fwhm, mask):
    """Detections and false positives at `thr`, as defined by the EIDC: a
    companion is detected if a peak lies within one FWHM of it, and a peak
    near no companion is a false positive. compute_binary_map counts blobs
    instead, so two peaks near one companion would count as two detections."""
    ys, xs = np.where((peak_map >= thr) & (peak_map > -100.0) & mask)
    if len(positions_xy) == 0:
        return 0, len(ys)
    p = np.asarray(positions_xy, float)
    near = np.hypot(xs[:, None] - p[:, 0], ys[:, None] - p[:, 1]) <= fwhm
    return int(near.any(axis=0).sum()), int((~near.any(axis=1)).sum())


def compute_metrics_for_positions(snr, positions_xy, fwhm, threshold=THRESHOLD):
    """F1, AUCs, and TPR/FDR/FPR curves for known (x, y) positions."""
    ny, nx = snr.shape
    peak_map = build_peak_map(snr, fwhm)
    thr_grid = np.linspace(0, 2 * threshold, 80)
    n_inj = len(positions_xy)
    mask = circular_mask(ny, nx, 2 * fwhm, min(ny, nx) / 2 - 1)
    n_res = max(1, int(mask.sum() / (np.pi * (fwhm / 2) ** 2)))
    pairs = [_counts(peak_map, positions_xy, t, fwhm, mask) for t in thr_grid]
    tpr = np.array([d / n_inj if n_inj else 0.0 for d, _ in pairs])
    fdr = np.array([f / (f + d) if f + d else 0.0 for d, f in pairs])
    fpr = np.array([f / (f + n_res) if f + n_res else 0.0 for _, f in pairs])
    nd, nfp = _counts(peak_map, positions_xy, threshold, fwhm, mask)
    prec = nd / (nd + nfp) if nd + nfp else 0.0
    rec = nd / n_inj if n_inj else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"thr": thr_grid, "tpr": tpr, "fdr": fdr, "fpr": fpr, "f1": f1,
            "auc_tpr": auc(tpr, thr_grid), "auc_fdr": auc(fdr, thr_grid),
            "auc_fpr": auc(fpr, thr_grid), "n_det": nd, "n_fp": nfp}
