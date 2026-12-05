"""Load the released South African band-level tables and cut them into 15-minute background windows.

The exact column names are taken from the data dictionary at run time; this loader is deliberately
tolerant: it finds the site column, the timestamp column `t`, the duration column `dur` and every
`TOL_<freq>` column, then maps each TOL column to the nearest of the 25 deci-decade test bands.
"""
from __future__ import annotations

import glob
import os
import re

import numpy as np
import pandas as pd

from .common import N_BAND, N_MIN, nearest_band

TOL_RE = re.compile(r"^TOL_([0-9._]+)$", re.IGNORECASE)


def _band_map(columns):
    out = {}
    for c in columns:
        m = TOL_RE.match(str(c))
        if not m:
            continue
        b = nearest_band(float(m.group(1).replace("_", ".")))
        if b is not None and b not in out:
            out[b] = c
    return out


def _site_col(df):
    for c in ("site", "site_id", "station", "station_id", "site_code"):
        if c in df.columns:
            return c
    for c in df.columns:
        if "site" in c.lower() or "station" in c.lower():
            return c
    return None


def load_site_table(path):
    df = pd.read_parquet(path)
    bmap = _band_map(df.columns)
    sc = _site_col(df)
    site = str(df[sc].iloc[0]) if sc else os.path.splitext(os.path.basename(path))[0]
    tcol = "t" if "t" in df.columns else next(c for c in df.columns if "time" in c.lower())
    t = pd.to_datetime(df[tcol], utc=True, errors="coerce")
    L = np.full((len(df), N_BAND), np.nan, dtype=np.float32)
    for b, c in bmap.items():
        L[:, b] = pd.to_numeric(df[c], errors="coerce").to_numpy(np.float32)
    dur = pd.to_numeric(df["dur"], errors="coerce").to_numpy() if "dur" in df.columns else np.full(len(df), 60.0)
    order = np.argsort(t.values)
    return site, t.values[order], L[order], dur[order], bmap


def cut_windows(t, L, dur, stride=15, min_dur=30.0, max_missing_frac=0.5, cadence_s=60):
    """Place rows on a one-minute grid and cut 15-slot windows.

    Minutes with no row (or a short duration) stay NaN, so windows keep the gaps the real data has
    (Test.csv also has whole missing minutes). Windows with more than `max_missing_frac` missing
    cells are dropped. Returns (W, start_minute_epoch)."""
    ts = t.astype("datetime64[s]").astype(np.int64)
    good = (dur >= min_dur) & (ts > 0)
    ts, L = ts[good], L[good]
    if len(ts) == 0:
        return np.zeros((0, N_MIN, N_BAND), np.float32), np.zeros(0, np.int64)
    slot = (ts - ts.min() + cadence_s // 2) // cadence_s
    n_slots = int(slot.max()) + 1
    grid = np.full((n_slots, N_BAND), np.nan, np.float32)
    grid[slot] = L  # duplicates: last row wins
    n_win = n_slots // stride if stride == N_MIN else (n_slots - N_MIN) // stride + 1
    idx = np.arange(n_win) * stride
    W = np.stack([grid[i:i + N_MIN] for i in idx]) if n_win > 0 else np.zeros((0, N_MIN, N_BAND), np.float32)
    keep = np.mean(~np.isfinite(W), (1, 2)) <= max_missing_frac
    return W[keep], (ts.min() + idx[keep] * cadence_s)


def load_backgrounds(acoustics_dir, stride=15, max_per_site=None, seed=0):
    """Load every site parquet and return a dict with windows, site labels and start times."""
    rng = np.random.default_rng(seed)
    paths = sorted(glob.glob(os.path.join(acoustics_dir, "**", "*.parquet"), recursive=True))
    if not paths:
        raise FileNotFoundError(f"no parquet files under {acoustics_dir}")
    Ws, sites, t0s, coverage = [], [], [], {}
    for p in paths:
        site, t, L, dur, bmap = load_site_table(p)
        W, t0 = cut_windows(t, L, dur, stride=stride)
        if max_per_site and len(W) > max_per_site:
            idx = np.sort(rng.choice(len(W), max_per_site, replace=False))
            W, t0 = W[idx], t0[idx]
        coverage[site] = {"rows": int(len(t)), "windows": int(len(W)), "bands": len(bmap)}
        Ws.append(W)
        sites += [site] * len(W)
        t0s.append(t0)
    return {
        "W": np.concatenate(Ws),
        "site": np.asarray(sites),
        "t0": np.concatenate(t0s),
        "coverage": coverage,
    }
