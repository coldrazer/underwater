"""Shared constants and helpers."""
import re
import numpy as np

N_MIN = 15
N_BAND = 25
# Deci-decade third-octave centres: 10^(1.5 + k/10), 31.6 Hz .. 7.94 kHz
CENTRES = 10.0 ** (1.5 + np.arange(N_BAND) / 10.0)
LOGF = np.log10(CENTRES)
SEED = 20261205


def centre_label(f):
    """Format a centre frequency the way the Test.csv headers do (31.6, 100, 1000, 7943 ...)."""
    s = f"{f:.3g}" if f < 1000 else f"{f:.4g}"
    return s


def test_columns(header):
    """Map Test.csv columns m01_TOL_31.6 -> (minute_idx, band_idx). Returns ordered list of column names
    arranged as [minute][band] using the nearest deci-decade centre."""
    grid = [[None] * N_BAND for _ in range(N_MIN)]
    pat = re.compile(r"^m(\d+)_TOL_([0-9._]+)$")
    for c in header:
        m = pat.match(c)
        if not m:
            continue
        mi = int(m.group(1)) - 1
        f = float(m.group(2).replace("_", "."))
        bi = nearest_band(f)
        if bi is None or not (0 <= mi < N_MIN):
            continue
        grid[mi][bi] = c
    return grid


def nearest_band(f, tol_decades=0.03):
    if not np.isfinite(f) or f <= 0:
        return None
    d = np.abs(LOGF - np.log10(f))
    i = int(np.argmin(d))
    return i if d[i] <= tol_decades else None


def db2lin(x):
    return np.power(10.0, np.asarray(x, dtype=np.float64) / 10.0)


def lin2db(x):
    with np.errstate(divide="ignore"):
        return 10.0 * np.log10(np.asarray(x, dtype=np.float64))
