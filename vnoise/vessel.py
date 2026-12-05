"""Parametric vessel-passage generator in the 15-minute x 25-band representation.

A passage reference is built from three pieces, all in linear energy:
  1. a source spectrum per band for one of three vessel families
     (large ship: Wales-Heitmeyer-style low-frequency dominated; small craft: high-frequency
     log-normal bump typical of outboards; medium: a blend), with random tilt, tonal bumps and jitter;
  2. propagation along a straight track past the hydrophone: spreading loss k*log10(r) with
     k in [15, 20], Thorp absorption, and a shallow-water low-frequency cut-off;
  3. a low "reference ambient" floor, because the challenge's passage references are real
     recordings that carry some of their own background.
Each minute's value is the mean of 10 sub-minute samples, so short closest approaches are smeared
exactly the way one-minute summaries smear them.

Only the *shape* matters: mix.py rescales the whole reference so that the added share of total
window energy hits a sampled target exactly.
"""
from __future__ import annotations

import numpy as np

from .common import CENTRES, N_BAND, N_MIN

F_KHZ = CENTRES / 1000.0
BW = CENTRES * (10 ** 0.05 - 10 ** -0.05)  # deci-decade band width in Hz
SUB = 10  # sub-minute samples


def thorp_db_per_km(f_khz):
    f2 = f_khz ** 2
    return 0.11 * f2 / (1 + f2) + 44 * f2 / (4100 + f2) + 2.75e-4 * f2 + 0.003


def source_band_db(rng, family):
    f = CENTRES
    if family == "large":
        # Wales & Heitmeyer (2002) mean ship spectral density, per Hz, then integrated over the band
        sl = 230.0 - 35.94 * np.log10(f) + 9.17 * np.log10(1 + (f / 340.0) ** 2)
        sl = sl + 10 * np.log10(BW)
        # blade-rate / machinery bumps below ~300 Hz
        for _ in range(rng.integers(0, 4)):
            fc = 10 ** rng.uniform(1.5, 2.5)
            sl += rng.uniform(2, 8) * np.exp(-0.5 * ((np.log10(f) - np.log10(fc)) / 0.06) ** 2)
    elif family == "small":
        f0 = 10 ** rng.uniform(np.log10(250), np.log10(4000))
        sig = rng.uniform(0.25, 0.7)
        peak = 160.0
        sl = peak - 20 * ((np.log10(f) - np.log10(f0)) / sig) ** 2 / 2.0
        sl = np.maximum(sl, peak - 45) + 10 * np.log10(BW / BW.mean())
    else:  # medium: blend of the two shapes in linear energy
        a = 10 ** (source_band_db(rng, "large") / 10)
        b = 10 ** (source_band_db(rng, "small") / 10)
        w = rng.uniform(0.2, 0.8)
        sl = 10 * np.log10(w * a / a.max() + (1 - w) * b / b.max()) + 160
    tilt = rng.normal(0, 4.0)  # dB per decade
    sl = sl + tilt * (np.log10(f) - 2.6) + rng.normal(0, 1.5, size=N_BAND)
    return sl


def passage_shape(rng, family=None, depth=0):
    """Return a (15, 25) linear-energy array with an arbitrary overall scale."""
    if family is None:
        # weights follow the VTUAD v1.3.2 class mix (tugs 188, cargo/tanker 102, passenger 71,
        # other/fishing/dredger 82, pleasure/sailing/rescue/pilot 44 recordings)
        family = rng.choice(["large", "medium", "small"], p=[0.35, 0.45, 0.20])
    sl = source_band_db(rng, family)

    # track geometry
    if family == "small":
        v = 10 ** rng.uniform(np.log10(2), np.log10(15))  # m/s
        d = 10 ** rng.uniform(np.log10(150), np.log10(4000))  # m (VTUAD: AIS within 4 km, 141 m depth)
    else:
        v = 10 ** rng.uniform(np.log10(2), np.log10(10))
        d = 10 ** rng.uniform(np.log10(150), np.log10(4000))
    if rng.random() < 0.1:  # loitering / very slow vessel: near-flat window
        v = rng.uniform(0.05, 0.5)
    t_cpa = rng.uniform(-8, N_MIN + 8)  # minutes; may fall outside the window
    tt = (np.arange(N_MIN * SUB) + 0.5) / SUB
    r = np.sqrt(d ** 2 + (v * 60.0 * (tt - t_cpa)) ** 2)  # m

    k = rng.uniform(15, 20)
    fc = 10 ** rng.uniform(np.log10(10), np.log10(80))  # waveguide cut-off (141 m water column)
    cut_slope = rng.uniform(10, 30)  # dB per decade below fc
    lf_loss = np.where(CENTRES < fc, cut_slope * np.log10(fc / CENTRES), 0.0)
    tl = (k * np.log10(r)[:, None]
          + thorp_db_per_km(F_KHZ)[None, :] * (r[:, None] / 1000.0)
          + lf_loss[None, :])
    rl = sl[None, :] - tl
    # Lloyd-mirror-ish slow fading and per-sample scintillation
    rl = rl + rng.normal(0, 1.0, size=rl.shape)
    lin = 10 ** (rl / 10.0)
    lin = lin.reshape(N_MIN, SUB, N_BAND).mean(axis=1)

    # reference ambient carried by the recording: flat-ish in time, Knudsen-like slope
    amb_rel = rng.uniform(3, 35)  # dB below the window's peak broadband minute (busy strait: often close)
    amb_spec = -17 * (np.log10(CENTRES) - 2.6) + rng.normal(0, 2, N_BAND)
    amb = 10 ** (amb_spec / 10.0)
    amb = amb / amb.sum() * lin.sum(axis=1).max() * 10 ** (-amb_rel / 10)
    lin = lin + amb[None, :] * np.exp(rng.normal(0, 0.15, size=(N_MIN, 1)))

    # references are cut from ~2-37 min archive clips: sometimes they only cover part of the window
    if rng.random() < 0.3:
        span = rng.integers(3, N_MIN)
        start = rng.integers(0, N_MIN - span + 1)
        gate = np.zeros((N_MIN, 1))
        gate[start:start + span] = 1.0
        lin = lin * gate

    # occasionally a second passage in the same window
    if depth == 0 and rng.random() < 0.08:
        other = passage_shape(rng, depth=1)
        lin = lin + other / other.sum() * lin.sum() * rng.uniform(0.1, 1.0)
    return lin
