"""Figures and tables for the write-up, from writeup/out/cv_v2.npz and the saved metrics files.

    python writeup/figures.py --acoustics data/sa_acoustics/acoustics
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from vnoise.background import load_backgrounds  # noqa: E402
from vnoise.common import CENTRES, SEED  # noqa: E402
from vnoise.mix import make_mixes  # noqa: E402

OUT = os.path.join(ROOT, "writeup", "out")
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "DejaVu Serif"],
                     "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 220})
C_MODEL, C_FLOOR, C_CONST = "#1f5f99", "#c46a1b", "#8a8a8a"


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def clusters(d):
    """Repeated observations: every mix belongs to its background window's station-day."""
    day = d["bg_t0"][d["bgi"]] // 86400
    site = d["bg_site"][d["bgi"]]
    key = np.char.add(np.char.add(site, "|"), day.astype(str))
    return np.unique(key, return_inverse=True)[1], site


def boot_ci(d, preds, n=1000, seed=SEED, mask=None):
    """95% station-day block bootstrap (resampling station-days within each station)."""
    cl, site = clusters(d)
    m = np.ones(len(cl), bool) if mask is None else mask
    rng = np.random.default_rng(seed)
    cl_m, site_m = cl[m], site[m]
    by_site = {s: np.unique(cl_m[site_m == s]) for s in np.unique(site_m)}
    # squared-error sums per cluster for each predictor
    uc, inv = np.unique(cl_m, return_inverse=True)
    cnt = np.bincount(inv)
    pos = {c: i for i, c in enumerate(uc)}
    se = {k: np.bincount(inv, (p[m] - d["y"][m]) ** 2) for k, p in preds.items()}
    draws = {k: [] for k in preds}
    for _ in range(n):
        pick = np.concatenate([rng.choice(v, len(v)) for v in by_site.values()])
        ii = np.array([pos[c] for c in pick])
        for k in preds:
            draws[k].append(np.sqrt(se[k][ii].sum() / cnt[ii].sum()))
    return {k: (rmse(p[m], d["y"][m]), *np.percentile(draws[k], [2.5, 97.5])) for k, p in preds.items()}, len(uc)


def short(s):
    return s.split(" ", 1)[1].replace("_", " ").replace("Saldhana", "Saldanha")


def fig_example(d, bg):
    """One held-out mix: background, the added passage and the mixture."""
    y, oof, floor = d["y"], d["oof"], d["floor"]
    cand = np.where((y > 0.35) & (y < 0.55) & (np.abs(oof - y) < 0.06) & (floor < y - 0.1))[0]
    W = bg["W"]
    Xdb, ys, _ = make_mixes(W, len(y), seed=SEED, bg_index=d["bgi"], p_zero=0.25)
    i = None
    for j in cand:  # first candidate whose passage rises and falls inside the window over several minutes
        bb, mm = W[d["bgi"][j]], Xdb[j]
        prof = np.nansum(np.clip(10 ** (mm / 10) - 10 ** (bb / 10), 0, None), axis=1)
        k = int(np.argmax(prof))
        if prof.min() > 0 and 5 <= k <= 9 and prof.max() > 8 * max(prof[0], prof[-1]):
            i = int(j)
            break
    assert i is not None and abs(ys[i] - y[i]) < 1e-9
    b = W[d["bgi"][i]]
    mix = Xdb[i]
    add = 10 * np.log10(np.clip(10 ** (mix / 10) - 10 ** (b / 10), 1e-30, None))
    vmin, vmax = np.nanpercentile(np.concatenate([b.ravel(), mix.ravel()]), [2, 99.5])
    fig, ax = plt.subplots(1, 3, figsize=(6.0, 1.95), sharey=True, constrained_layout=True)
    for a, M, t in zip(ax, [b, add, mix], ["Station background", "Added passage (energy)", "Mixture (model input)"]):
        im = a.imshow(M.T, origin="lower", aspect="auto", cmap="magma", vmin=vmin, vmax=vmax,
                      extent=[0, 15, -0.5, 24.5], interpolation="nearest")
        a.set_title(t)
        a.set_xlabel("Minute in window")
    tick = [0, 6, 12, 18, 24]
    ax[0].set_yticks(tick, [f"{CENTRES[k]:.0f}" for k in tick])
    ax[0].set_ylabel("Band centre (Hz)")
    fig.colorbar(im, ax=ax, shrink=0.9, label="Band level (dB, as exported)")
    fig.suptitle(f"{short(bg['site'][d['bgi'][i]])}, held out: true share {y[i]:.2f}, model {oof[i]:.2f}, "
                 f"floor baseline {floor[i]:.2f}", fontsize=8.5)
    fig.savefig(os.path.join(OUT, "fig1_example.png"))
    plt.close(fig)


def fig_heldout(d, per_site):
    y, oof, floor = d["y"], d["oof"], d["floor"]
    fig, ax = plt.subplots(1, 2, figsize=(6.0, 2.35), constrained_layout=True,
                           gridspec_kw={"width_ratios": [1, 1.45]})
    bins = np.linspace(0, 1, 11)
    k = np.digitize(y, bins[1:-1])
    zero = y == 0
    for p, c, lab in [(oof, C_MODEL, "LightGBM"), (floor, C_FLOOR, "Floor baseline")]:
        mu = [p[(k == j) & ~zero].mean() for j in range(10)]
        lo = [np.percentile(p[(k == j) & ~zero], 10) for j in range(10)]
        hi = [np.percentile(p[(k == j) & ~zero], 90) for j in range(10)]
        xc = (bins[:-1] + bins[1:]) / 2
        ax[0].fill_between(xc, lo, hi, color=c, alpha=0.18, lw=0)
        ax[0].plot(xc, mu, "o-", color=c, ms=3, lw=1.2, label=lab)
        ax[0].plot([0], [p[zero].mean()], "s", color=c, ms=4)
    ax[0].plot([0, 1], [0, 1], ":", color="k", lw=0.8)
    ax[0].set(xlabel="True added share", ylabel="Predicted share", xlim=(0, 1), ylim=(0, 1),
              title="Calibration (mean, 10-90% band)")
    ax[0].legend(frameon=False, loc="upper left")
    names = list(per_site)
    x = np.arange(len(names))
    for j, (key, c, lab) in enumerate([("const", C_CONST, "Constant mean"), ("floor", C_FLOOR, "Floor baseline"),
                                       ("oof", C_MODEL, "LightGBM")]):
        v = np.array([per_site[s][key] for s in names])
        ax[1].bar(x + (j - 1) * 0.27, v[:, 0], 0.27, color=c, label=lab,
                  yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], error_kw={"lw": 0.7, "capsize": 1.5})
    ax[1].set_xticks(x, [short(s) for s in names], rotation=35, ha="right")
    ax[1].set(ylabel="RMSE (lower is better)", title="Held-out RMSE by station (95% CI)")
    ax[1].legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.0), fontsize=7.5)
    ax[1].set_ylim(0, 0.52)
    fig.savefig(os.path.join(OUT, "fig2_heldout.png"))
    plt.close(fig)


def fig_events(d):
    """Unaltered held-out windows (true share 0): response by eventfulness decile."""
    ev, bp, bf, site = d["bg_ev"], d["bg_pred"], d["bg_floor"], d["bg_site"]
    ok = np.isfinite(ev) & np.isfinite(bp)
    # deciles within each station, so a quiet station's loud windows count as its loud windows
    dec = np.full(len(ev), -1)
    for s in np.unique(site):
        m = ok & (site == s)
        q = np.quantile(ev[m], np.linspace(0, 1, 11)[1:-1])
        dec[m] = np.digitize(ev[m], q)
    fig, ax = plt.subplots(1, 2, figsize=(6.0, 2.2), constrained_layout=True)
    xs = np.arange(10) + 1
    for p, c, lab in [(bp, C_MODEL, "LightGBM"), (bf, C_FLOOR, "Floor baseline")]:
        mu = [p[dec == j].mean() for j in range(10)]
        ax[0].plot(xs, mu, "o-", color=c, ms=3, lw=1.2, label=lab)
    ax[0].set(xlabel="Eventfulness decile within station (1 calm, 10 most eventful)",
              ylabel="Mean predicted share", title="Nothing added: response vs. own events", ylim=(0, None))
    ax[0].legend(frameon=False)
    loud = dec == 9
    calm = dec <= 4
    names = sorted(np.unique(site[ok]), key=lambda s: int(s.split()[0]))
    x = np.arange(len(names))
    for j, (msk, c, lab) in enumerate([(calm, "#9cc3e4", "Calm half"), (loud, C_MODEL, "Most eventful 10%")]):
        v = [bp[msk & (site == s)].mean() for s in names]
        ax[1].bar(x + (j - 0.5) * 0.38, v, 0.38, color=c, label=lab)
    ax[1].set_xticks(x, [short(s) for s in names], rotation=35, ha="right")
    ax[1].set(ylabel="Mean predicted share", title="LightGBM on unaltered windows, by station")
    ax[1].legend(frameon=False, loc="upper left")
    ax[1].set_ylim(0, 0.26)
    fig.savefig(os.path.join(OUT, "fig3_events.png"))
    plt.close(fig)
    out = {"n_windows": int(ok.sum()), "ev_decile_mean_model": [float(bp[dec == j].mean()) for j in range(10)],
           "ev_decile_mean_floor": [float(bf[dec == j].mean()) for j in range(10)],
           "frac_model_over_0.2": float((bp[ok] > 0.2).mean()),
           "by_site": {s: {"calm": float(bp[calm & (site == s)].mean()), "loud": float(bp[loud & (site == s)].mean()),
                           "n": int((ok & (site == s)).sum())} for s in names}}
    return out


def fig_map(d):
    import csv
    st = list(csv.DictReader(open(os.path.join(ROOT, "data/sa_acoustics/stations.csv"), encoding="utf-8")))
    land = json.load(open(os.path.join(ROOT, "writeup/sa_land.json")))
    site, lev, bp = d["bg_site"], d["bg_level"], d["bg_pred"]
    fig, ax = plt.subplots(1, 2, figsize=(6.2, 2.75), constrained_layout=True)
    rel = {s: np.nanmedian(lev[site == s]) for s in np.unique(site)}
    ref = np.median(list(rel.values()))
    flag = {s: float(np.mean(bp[site == s] > 0.2)) for s in np.unique(site)}
    flag_ci = {}
    for s in flag:  # station-day bootstrap of the flagged fraction
        m = site == s
        day = d["bg_t0"][m] // 86400
        ud, inv = np.unique(day, return_inverse=True)
        f, n = np.bincount(inv, bp[m] > 0.2), np.bincount(inv)
        rng = np.random.default_rng(SEED)
        bs = [f[k].sum() / n[k].sum() for k in (rng.integers(0, len(ud), len(ud)) for _ in range(500))]
        flag_ci[s] = tuple(np.percentile(bs, [2.5, 97.5]))
    panels = [("Total sound: median broadband level\n(dB relative to the median station; uncalibrated)",
               {s: rel[s] - ref for s in rel}, "coolwarm", (-18, 18)),
              ("Inferred vessel-like energy: share of windows\nwhere the model predicts > 0.2 (proxy)",
               flag, "viridis", (0, 0.6))]
    def draw(a, val, cmap, vmin, vmax, ms, label):
        for r in land["rings"]:
            a.add_patch(Polygon(r, closed=True, fc="#ececec", ec="#9a9a9a", lw=0.5))
        sc = None
        for row in st:
            s = row["site"]
            lat, lon = float(row["latitude_candidate"]), float(row["longitude_candidate"])
            if s in val:
                sc = a.scatter(lon, lat, c=[val[s]], cmap=cmap, vmin=vmin, vmax=vmax, s=ms, ec="k", lw=0.5, zorder=3)
            else:
                a.scatter(lon, lat, s=ms, fc="white", ec="k", lw=0.7, zorder=3)
            if s.startswith("13"):
                a.plot(float(row["longitude_alternative"]), float(row["latitude_alternative"]), "x", color="k",
                       ms=3.5, zorder=3)
            if s.split()[0] in label:
                a.annotate(s.split()[0], (lon, lat), xytext=label[s.split()[0]],
                           textcoords="offset points", fontsize=6.5, zorder=4)
        return sc

    main_off = {"13": (-6, 5), "10": (-11, -2), "9": (4, -7), "7": (-8, -9), "2": (5, -3), "1": (5, -3)}
    for a, (title, val, cmap, (vmin, vmax)) in zip(ax, panels):
        sc = draw(a, val, cmap, vmin, vmax, 30, main_off)
        a.set(xlim=(16.6, 33.4), ylim=(-36.5, -28.0), aspect=1.18, xlabel="Longitude (deg E)",
              ylabel="Latitude (deg)")
        a.set_title(title, fontsize=8)
        ins = a.inset_axes([27.0, -36.4, 6.0, 3.4], transform=a.transData)
        draw(ins, val, cmap, vmin, vmax, 26, {"3": (-3, -9), "4": (4, 2), "5": (-4, 5), "6": (4, -6)})
        ins.set(xlim=(25.45, 26.55), ylim=(-34.22, -33.70), xticks=[], yticks=[], aspect=1.1)
        for sp in ins.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(0.6)
        a.indicate_inset_zoom(ins, edgecolor="0.4", lw=0.6)
        fig.colorbar(sc, ax=a, orientation="horizontal", shrink=0.7, pad=0.02, aspect=30)
    fig.savefig(os.path.join(OUT, "fig4_map.png"))
    plt.close(fig)
    return {"rel_level_db": {s: float(rel[s] - ref) for s in rel}, "flag_frac": flag,
            "flag_ci": {s: [float(v) for v in flag_ci[s]] for s in flag_ci}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acoustics", default=os.path.join(ROOT, "data/sa_acoustics/acoustics"))
    args = ap.parse_args()
    d = dict(np.load(os.path.join(OUT, "cv_v2.npz")))
    bg = load_backgrounds(args.acoustics, stride=15, max_per_site=4000, seed=SEED)
    assert len(bg["W"]) == len(d["bg_site"])
    preds = {"oof": d["oof"], "oof_es": d["oof_es"], "floor": d["floor"], "const": d["const"]}
    overall, n_cl = boot_ci(d, preds)
    site_of_mix = d["bg_site"][d["bgi"]]
    names = sorted(np.unique(site_of_mix), key=lambda s: int(s.split()[0]))
    site_preds = {k: preds[k] for k in ("oof", "floor", "const")}
    per_site = {s: boot_ci(d, site_preds, n=400, mask=site_of_mix == s)[0] for s in names}
    fig_example(d, bg)
    fig_heldout(d, per_site)
    ev = fig_events(d)
    mp = fig_map(d)
    from sklearn.metrics import roc_auc_score
    stats = {"overall": overall, "n_station_days": int(n_cl), "n_mixes": int(len(d["y"])),
             "per_site": per_site, "n_mix_per_site": {s: int((site_of_mix == s).sum()) for s in names},
             "auc_presence_model": float(roc_auc_score(d["y"] > 0, d["oof"])),
             "auc_presence_floor": float(roc_auc_score(d["y"] > 0, d["floor"])),
             "auc_presence_classifier": float(roc_auc_score(d["y"] > 0, d["cls"])),
             "n_bg": int(len(d["bg_site"])),
             "windows_per_site": {s: int((d["bg_site"] == s).sum()) for s in names},
             "cv_summary": json.load(open(os.path.join(OUT, "cv_summary.json"))),
             "zero_share_mean_pred_model": float(d["oof"][d["y"] == 0].mean()),
             "events": ev, "map": mp}
    json.dump(stats, open(os.path.join(OUT, "stats.json"), "w"), indent=1, default=float)
    print(json.dumps({k: stats[k] for k in ("overall", "n_station_days", "auc_presence_model",
                                            "auc_presence_floor")}, indent=1, default=float))


if __name__ == "__main__":
    main()
