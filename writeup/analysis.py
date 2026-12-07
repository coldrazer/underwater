"""Evidence for the write-up: reruns the submitted (v2) configuration's leave-stations-out CV and
keeps every prediction, so the paper's tables and figures come from one reproducible run.

Run from the repository root:
    python writeup/analysis.py --acoustics data/sa_acoustics/acoustics --out writeup/out

Writes writeup/out/cv_v2.npz with, per synthetic mix: true share, model, floor and constant
predictions, background index; and per real background window (nothing added): site, start,
eventfulness, and the held-out model and floor predictions.
No test windows are read.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import lightgbm as lgb
import numpy as np
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from train import PARAMS, fit_share, rmse  # noqa: E402
from vnoise.background import load_backgrounds  # noqa: E402
from vnoise.common import SEED  # noqa: E402
from vnoise.features import featurize  # noqa: E402
from vnoise.mix import eventfulness, make_mixes  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acoustics", required=True)
    ap.add_argument("--out", default="writeup/out")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t_start = time.time()

    bg = load_backgrounds(args.acoustics, stride=15, max_per_site=4000, seed=SEED)
    W = bg["W"]
    idx = np.repeat(np.arange(len(W)), 3)  # v2: three mixes per background window
    Xdb, y, bgi = make_mixes(W, len(idx), seed=SEED, bg_index=idx, p_zero=0.25)
    X, names = featurize(Xdb)
    Xb, _ = featurize(W)  # the real windows themselves, nothing added
    keep = np.array([not n.startswith("lvl_") for n in names])
    X, Xb, names = X[:, keep], Xb[:, keep], np.asarray(names)[keep]
    groups = bg["site"][bgi]
    fi = names.tolist().index("flr_share_p10")

    oof, floor, const = np.zeros(len(y)), np.zeros(len(y)), np.zeros(len(y))
    fold_of = np.zeros(len(y), int)
    bpred, bfloor = np.full(len(W), np.nan), np.full(len(W), np.nan)
    for k, (tr, va) in enumerate(GroupKFold(n_splits=4).split(X, y, groups)):  # v2 used --folds 4
        m = fit_share(X[tr], y[tr], X[va], y[va])
        oof[va] = np.clip(m.predict(X[va], num_iteration=m.best_iteration), 0, 1)
        a, b = np.polyfit(np.nan_to_num(X[tr, fi]), y[tr], 1)
        floor[va] = np.clip(a * np.nan_to_num(X[va, fi]) + b, 0, 1)
        const[va] = y[tr].mean()
        fold_of[va] = k
        vsites = np.unique(groups[va])
        wb = np.isin(bg["site"], vsites)
        bpred[wb] = np.clip(m.predict(Xb[wb], num_iteration=m.best_iteration), 0, 1)
        bfloor[wb] = np.clip(a * np.nan_to_num(Xb[wb, fi]) + b, 0, 1)
        print(k, list(vsites), "rmse", round(rmse(oof[va], y[va]), 4), "iters", m.best_iteration,
              "clean-window mean", round(float(bpred[wb].mean()), 4), flush=True)

    np.savez_compressed(
        os.path.join(args.out, "cv_v2.npz"),
        y=y, oof=oof, floor=floor, const=const, fold=fold_of, bgi=bgi,
        bg_site=bg["site"].astype(str), bg_t0=np.asarray(bg["t0"], np.int64),
        bg_ev=eventfulness(W), bg_pred=bpred, bg_floor=bfloor,
        bg_level=10 * np.log10(np.nanmean(10 ** (W / 10), axis=(1, 2))),
    )
    print("overall rmse", rmse(oof, y), "secs", round(time.time() - t_start))


if __name__ == "__main__":
    main()
