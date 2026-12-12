"""Overview figures of the South African acoustics for the README.

    python docs/make_readme_figures.py --acoustics data/sa_acoustics/acoustics

Writes docs/images/data_days.png, data_spectra.png and data_coverage.png. Every panel is a summary
(one day of one-minute band levels, per-station percentiles, minutes per month), not the raw tables.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from vnoise.background import load_site_table  # noqa: E402
from vnoise.common import CENTRES  # noqa: E402

OUT = os.path.join(ROOT, "docs", "images")
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.titlesize": 10,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 160})
NAMES = {"Saldhana Bay": "Saldanha Bay", "Cape_Recife": "Cape Recife", "Riy_Banks": "Riy Banks",
         "St_Francis": "St Francis"}


def short(site):
    name = site.split(" ", 1)[1] if site[0].isdigit() else site
    return NAMES.get(name, name.replace("_", " "))


def broadband(L):
    with np.errstate(invalid="ignore"):
        return 10 * np.log10(np.nansum(10 ** (L / 10), axis=1))


def busiest_day(t, L):
    """A well-covered, typical-level day with the most passage-like events (broadband p95 over median).

    Days with a level far from the station median (gain changes, instrument noise) are skipped."""
    day = t.astype("datetime64[D]")
    bb = broadband(L)
    ref = np.nanmedian(bb)
    days, counts = np.unique(day, return_counts=True)
    best, score = None, -np.inf
    for d in days[counts >= min(1300, 0.8 * counts.max())]:
        x = bb[day == d]
        med = np.nanmedian(x)
        if abs(med - ref) > 4 or np.nanmax(x) - med > 40:
            continue
        s = np.nanpercentile(x, 97) - med
        if s > score:
            best, score = d, s
    return best


def day_grid(t, L, d):
    m = t.astype("datetime64[D]") == d
    minute = ((t[m] - d.astype("datetime64[m]")).astype("timedelta64[m]").astype(int))
    G = np.full((1440, L.shape[1]), np.nan, np.float32)
    G[np.clip(minute, 0, 1439)] = L[m]
    return G


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acoustics", required=True)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    sites = []
    for p in sorted(glob.glob(os.path.join(args.acoustics, "*.parquet"))):
        site, t, L, dur, _ = load_site_table(p)
        ok = dur >= 30
        num = int(site.split(" ", 1)[0]) if site[0].isdigit() else 99
        sites.append((num, short(site), t[ok], L[ok]))
        print(short(site), len(t))
    sites = [s[1:] for s in sorted(sites, key=lambda s: s[0])]  # station-number order

    # 1. one eventful day per station
    pick = ["Richards Bay", "Durban", "Bird Island", "St Croix Island", "Fish Hoek", "Saldanha Bay"]
    pick = [s for s in sites if s[0] in pick]
    fig, axes = plt.subplots(2, 3, figsize=(12, 5.6), sharey=True, constrained_layout=True)
    for ax, (name, t, L) in zip(axes.flat, pick):
        d = busiest_day(t, L)
        G = day_grid(t, L, d)
        lo, hi = np.nanpercentile(G, [2, 99.5])
        im = ax.imshow(G.T, aspect="auto", origin="lower", cmap="magma", vmin=lo, vmax=hi,
                       extent=[0, 24, -0.5, len(CENTRES) - 0.5], interpolation="nearest")
        ax.set_title(f"{name}, {str(d)}")
        ax.set_xticks([0, 6, 12, 18, 24])
        ax.set_xlabel("Hour of day (export clock)")
        fig.colorbar(im, ax=ax, pad=0.01, fraction=0.05).set_label("dB")
    yt = [0, 5, 10, 15, 20, 24]
    for ax in axes[:, 0]:
        ax.set_yticks(yt)
        ax.set_yticklabels([f"{CENTRES[i]:.0f}" for i in yt])
        ax.set_ylabel("Band centre (Hz)")
    fig.suptitle("One-minute band levels over one busy, typical day at six stations "
                 "(colour scale per panel, uncalibrated)", fontsize=11)
    fig.savefig(os.path.join(OUT, "data_days.png"))
    plt.close(fig)

    # 2. median spectrum per station with the 10th to 90th percentile range
    fig, ax = plt.subplots(figsize=(8, 4.2), constrained_layout=True)
    cmap = plt.get_cmap("tab10")
    for i, (name, t, L) in enumerate(sites):
        q = np.nanpercentile(L, [10, 50, 90], axis=0)
        ax.plot(CENTRES, q[1], color=cmap(i), lw=1.8, label=name)
        ax.fill_between(CENTRES, q[0], q[2], color=cmap(i), alpha=0.08, lw=0)
    ax.set_xscale("log")
    ax.set_xlabel("Band centre (Hz)")
    ax.set_ylabel("Band level (dB, as exported)")
    ax.set_title("Median one-minute spectrum per station (shaded: 10th to 90th percentile)")
    ax.legend(ncol=2, fontsize=8, frameon=False)
    fig.savefig(os.path.join(OUT, "data_spectra.png"))
    plt.close(fig)

    # 3. coverage: recorded minutes per month
    fig, ax = plt.subplots(figsize=(10, 3.8), constrained_layout=True)
    for i, (name, t, L) in enumerate(sites):
        mon = t.astype("datetime64[M]")
        u, c = np.unique(mon, return_counts=True)
        frac = c / (30.4 * 1440)
        ax.scatter(u.astype("datetime64[D]"), np.full(len(u), i), s=40 * np.clip(frac, 0.05, 1),
                   color=cmap(i), marker="s")
    ax.set_yticks(range(len(sites)))
    ax.set_yticklabels([s[0] for s in sites])
    ax.invert_yaxis()
    ax.set_title("Recorded minutes per month (marker size: share of the month covered)")
    fig.savefig(os.path.join(OUT, "data_coverage.png"))
    plt.close(fig)


if __name__ == "__main__":
    main()
