"""Per-window features. Every feature is a fixed function of one window (no test statistics),
which is what the rules allow for test inputs.

Groups (names prefixed so ablations can drop a group):
  lvl_*   absolute band levels (median/min/max/p20/std)                    -> recorder-dependent
  rel_*   within-window relative levels: max-median, median-min, range     -> rise above the floor
  tmp_*   broadband minute profile: peakiness, slope, curvature, passage-template fit
  coh_*   cross-band coherence of minute deviations (a passage lifts many bands together)
  spc_*   spectral shape: slopes over low/mid/high bands, centroid, excess-spectrum slope
  flr_*   background-floor residual shares (the simple baseline, several floor percentiles)
  qc_*    missingness
"""
from __future__ import annotations

import warnings

import numpy as np

from .common import LOGF, N_BAND, N_MIN, db2lin

warnings.filterwarnings("ignore", category=RuntimeWarning)

# Lorentzian passage templates over (centre, width) in minutes
_TC = np.linspace(-2, N_MIN + 1, 18)
_TW = np.array([0.7, 1.5, 3.0, 6.0])
_M = np.arange(N_MIN) + 0.5
_TEMPL = np.stack([10 * np.log10(1 + 1 / (1 + ((_M - c) / w) ** 2) * 30)
                   for c in _TC for w in _TW])  # (n_t, 15)
_TEMPL = (_TEMPL - _TEMPL.mean(1, keepdims=True)) / (_TEMPL.std(1, keepdims=True) + 1e-9)
_TPARAM = np.array([(c, w) for c in _TC for w in _TW])

LOW = slice(0, 9)     # 31.6 .. 200 Hz
MID = slice(9, 18)    # 251 .. 1585 Hz
HIGH = slice(18, 25)  # 2 .. 7.9 kHz


def _slope(y, x):
    """Least-squares slope of y over x along the last axis, NaN aware."""
    m = np.isfinite(y)
    xx = np.where(m, x, np.nan)
    xm = np.nanmean(xx, -1, keepdims=True)
    ym = np.nanmean(y, -1, keepdims=True)
    num = np.nansum((xx - xm) * (y - ym), -1)
    den = np.nansum((xx - xm) ** 2, -1)
    return num / np.where(den > 0, den, np.nan)


def floor_share(L, q):
    """Baseline: share of window energy above a per-band floor (q-th percentile over minutes)."""
    E = db2lin(L)
    fl = db2lin(np.nanpercentile(L, q, axis=1))[:, None, :]
    ex = np.where(np.isfinite(E), np.clip(E - fl, 0, None), np.nan)
    return np.nansum(ex, (1, 2)) / np.nansum(E, (1, 2))


def featurize(L):
    """L: (n, 15, 25) dB with NaN for missing cells. Returns (X, names)."""
    L = np.asarray(L, dtype=np.float64)
    n = L.shape[0]
    E = db2lin(L)
    feats, names = [], []

    def add(name, v):
        feats.append(np.asarray(v, dtype=np.float64).reshape(n, -1))
        if feats[-1].shape[1] == 1:
            names.append(name)
        else:
            names.extend(f"{name}_{i:02d}" for i in range(feats[-1].shape[1]))

    med = np.nanmedian(L, 1)
    mn = np.nanmin(L, 1)
    mx = np.nanmax(L, 1)
    p20 = np.nanpercentile(L, 20, 1)
    sd = np.nanstd(L, 1)
    add("lvl_med", med)
    add("lvl_min", mn)
    add("lvl_std", sd)
    add("rel_maxmed", mx - med)
    add("rel_medmin", med - mn)
    add("rel_range", mx - mn)
    add("rel_maxp20", mx - p20)

    # broadband minute profile
    P = 10 * np.log10(np.nansum(E, 2))
    P[np.all(~np.isfinite(L), 2)] = np.nan
    Pm = np.nanmedian(P, 1, keepdims=True)
    add("tmp_bb_max_med", np.nanmax(P, 1) - Pm[:, 0])
    add("tmp_bb_med_min", Pm[:, 0] - np.nanmin(P, 1))
    add("tmp_bb_std", np.nanstd(P, 1))
    add("tmp_bb_argmax", np.nanargmax(np.where(np.isfinite(P), P, -np.inf), 1) / N_MIN)
    add("tmp_bb_slope", _slope(P, _M))
    d1 = np.diff(P, axis=1)
    add("tmp_bb_absdiff", np.nanmean(np.abs(d1), 1))
    add("tmp_bb_lag1", np.nanmean((P[:, 1:] - Pm) * (P[:, :-1] - Pm), 1) / (np.nanvar(P, 1) + 1e-9))
    edges = np.nanmean(np.concatenate([P[:, :3], P[:, -3:]], 1), 1)
    add("tmp_centre_vs_edge", np.nanmean(P[:, 6:9], 1) - edges)
    # passage template correlation
    Pz = (P - np.nanmean(P, 1, keepdims=True)) / (np.nanstd(P, 1, keepdims=True) + 1e-6)
    Pz = np.nan_to_num(Pz)
    corr = Pz @ _TEMPL.T / N_MIN
    best = np.argmax(corr, 1)
    add("tmp_templ_corr", corr[np.arange(n), best])
    add("tmp_templ_centre", _TPARAM[best, 0])
    add("tmp_templ_width", _TPARAM[best, 1])
    # same for low/mid/high sub-bands
    for nm, sl in (("low", LOW), ("mid", MID), ("high", HIGH)):
        Ps = 10 * np.log10(np.nansum(E[:, :, sl], 2))
        Ps[np.all(~np.isfinite(L[:, :, sl]), 2)] = np.nan
        add(f"tmp_{nm}_max_med", np.nanmax(Ps, 1) - np.nanmedian(Ps, 1))
        add(f"tmp_{nm}_std", np.nanstd(Ps, 1))
        add(f"tmp_{nm}_argmax", np.nanargmax(np.where(np.isfinite(Ps), Ps, -np.inf), 1) / N_MIN)

    # cross-band coherence
    D = L - med[:, None, :]
    Dz = np.nan_to_num(D)
    sv = np.linalg.svd(Dz, compute_uv=False)
    tot = (sv ** 2).sum(1) + 1e-9
    add("coh_sv1_frac", sv[:, 0] ** 2 / tot)
    add("coh_sv2_frac", sv[:, 1] ** 2 / tot)
    bb = np.nan_to_num(P - Pm)
    bbz = bb / (np.linalg.norm(bb, axis=1, keepdims=True) + 1e-9)
    Dn = Dz / (np.linalg.norm(Dz, axis=1, keepdims=True) + 1e-9)
    cb = np.einsum("nm,nmb->nb", bbz, Dn)  # per-band correlation with broadband profile
    add("coh_band_corr", cb)
    add("coh_band_corr_mean", cb.mean(1))

    # spectral shape
    mean_spec = 10 * np.log10(np.nanmean(E, 1))
    add("spc_slope_all", _slope(mean_spec, LOGF))
    add("spc_slope_low", _slope(mean_spec[:, LOW], LOGF[LOW]))
    add("spc_slope_mid", _slope(mean_spec[:, MID], LOGF[MID]))
    add("spc_slope_high", _slope(mean_spec[:, HIGH], LOGF[HIGH]))
    w = np.nan_to_num(np.nanmean(E, 1))
    add("spc_centroid", (w * LOGF).sum(1) / (w.sum(1) + 1e-30))
    exc = mx - p20
    add("spc_excess_slope", _slope(exc, LOGF))
    add("spc_excess_low_high", np.nanmean(exc[:, LOW], 1) - np.nanmean(exc[:, HIGH], 1))
    # level at the loudest minute minus the quietest minute, as a spectrum shape
    imax = np.nanargmax(np.where(np.isfinite(P), P, -np.inf), 1)
    imin = np.nanargmin(np.where(np.isfinite(P), P, np.inf), 1)
    add("spc_loud_minus_quiet", L[np.arange(n), imax] - L[np.arange(n), imin])

    # floor-residual baselines
    for q in (0, 10, 25, 50):
        add(f"flr_share_p{q}", floor_share(L, q))
    # broadband floor version
    Eb = np.nansum(E, 2)
    for q in (0, 20):
        fl = np.nanpercentile(Eb, q, 1, keepdims=True)
        add(f"flr_bb_share_p{q}", np.nansum(np.clip(Eb - fl, 0, None), 1) / np.nansum(Eb, 1))

    add("qc_missing_frac", np.mean(~np.isfinite(L), (1, 2)))
    add("qc_bands_present", np.sum(np.any(np.isfinite(L), 1), 1))

    X = np.concatenate(feats, 1).astype(np.float32)
    X[~np.isfinite(X)] = np.nan
    return X, names
