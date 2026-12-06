"""Build labelled training mixtures: real background window + scaled synthetic passage reference.

The label follows the challenge definition exactly:
    share = sum(added energy) / sum(mixture energy), over the window's observed cells, linear units.
Because we choose the share first and scale the reference to hit it, every label is exact.
"""
from __future__ import annotations

import numpy as np

from .common import db2lin, lin2db
from .vessel import passage_shape


def sample_share(rng, n, p_zero=0.25):
    """Target prior. This is an assumption: the test distribution is not published."""
    s = rng.uniform(0.01, 0.97, size=n)
    s[rng.random(n) < p_zero] = 0.0
    return s


def make_mixes(W_bg, n_mix, seed=0, p_zero=0.25, family=None, bg_index=None, bank=None, p_real=0.0):
    """W_bg: (n_bg, 15, 25) dB backgrounds. Returns (X_db, share, bg_idx).

    bank: optional realref.RealPassageBank; each addition comes from it with probability p_real,
    otherwise from the parametric generator.
    """
    rng = np.random.default_rng(seed)
    if bg_index is None:
        bg_index = rng.integers(0, len(W_bg), size=n_mix)
    shares = sample_share(rng, n_mix, p_zero)
    out = np.empty((n_mix, *W_bg.shape[1:]), dtype=np.float32)
    for i in range(n_mix):
        bg = W_bg[bg_index[i]].astype(np.float64)
        obs = np.isfinite(bg)
        bl = db2lin(np.where(obs, bg, -np.inf))
        s = shares[i]
        if s <= 0:
            out[i] = bg
            continue
        e_bg = bl[obs].sum()
        use_real = bank is not None and rng.random() < p_real
        for _ in range(20):
            v = bank.sample(rng) if use_real else passage_shape(rng, family=family)
            e_v = v[obs].sum()
            if e_v > 0:
                break
        scale = s / (1.0 - s) * e_bg / e_v
        mix = bl + scale * v
        out[i] = np.where(obs, lin2db(mix), np.nan)
    return out, shares, bg_index


def true_share(bg_db, add_lin):
    """Utility for tests: share of added energy in the mixture over observed cells."""
    obs = np.isfinite(bg_db)
    b = db2lin(np.where(obs, bg_db, -np.inf))
    return add_lin[obs].sum() / (b[obs].sum() + add_lin[obs].sum())


def eventfulness(W_db):
    """Loudest minute over median minute, broadband linear energy, in dB, per window.

    High values usually mean a ship or other loud event already in the station's own recording,
    which the challenge target does not count.
    """
    L = np.nansum(db2lin(np.nan_to_num(np.asarray(W_db, np.float64), nan=-300.0)), axis=2)
    L = np.where(np.isfinite(np.asarray(W_db)).any(axis=2), L, np.nan)
    return 10 * np.log10(np.nanmax(L, axis=1) / np.nanmedian(L, axis=1))
