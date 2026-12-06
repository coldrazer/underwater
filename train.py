"""Train and validate the share model on synthetic mixes over real background windows.

Validation is leave-sites-out (GroupKFold on site), so every fold scores on stations the model
never saw. Reports, on the same held-out mixes:
  - constant baseline (training mean share)
  - background-floor residual baseline, raw and with a linear fit on the training folds
  - LightGBM on all features
  - ablations: each feature group dropped; vessel-family shift (train large+medium, test small)
Writes metrics.json, the final model (trained on all sites) and the feature list.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import time

import lightgbm as lgb
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from vnoise.background import load_backgrounds
from vnoise.common import SEED
from vnoise.features import featurize
from vnoise.mix import make_mixes, eventfulness
from vnoise.realref import RealPassageBank

BANK = None  # set from --ext; real SanctSound passage references
P_REAL = 0.0
LOUD_PZERO = None  # zero-share rate for the loudest 20% of backgrounds (v4); others get 0.2

PARAMS = dict(
    objective="cross_entropy", learning_rate=0.05, num_leaves=31, min_data_in_leaf=60,
    feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
    verbose=-1, seed=SEED, deterministic=True, num_threads=0,
)
CLS_PARAMS = dict(PARAMS, objective="binary")
N_ROUNDS = 6000


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def fit_share(X, y, Xv=None, yv=None, rounds=N_ROUNDS):
    dtr = lgb.Dataset(X, y, free_raw_data=False)
    if Xv is None:
        return lgb.train(PARAMS, dtr, rounds)
    dv = lgb.Dataset(Xv, yv, reference=dtr)
    return lgb.train(PARAMS, dtr, rounds, valid_sets=[dv],
                     callbacks=[lgb.early_stopping(100, verbose=False)])


def build(bg, n_per_bg, seed, family=None):
    W = bg["W"]
    idx = np.repeat(np.arange(len(W)), n_per_bg)
    use_bank = BANK if family is None else None  # family-shift ablation stays synthetic
    pz = 0.25
    if LOUD_PZERO is not None:
        # loud windows usually hold the station's own ships, which the target does not count:
        # show the model more of them with nothing added
        ev = eventfulness(W)
        pz = np.where(ev[idx] >= np.quantile(ev, 0.8), LOUD_PZERO, 0.2)
    Xdb, y, bgi = make_mixes(W, len(idx), seed=seed, family=family, bg_index=idx,
                             bank=use_bank, p_real=P_REAL, p_zero=pz)
    X, names = featurize(Xdb)
    return X, y, bg["site"][bgi], names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acoustics", required=True, help="folder holding the per-site parquet files")
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--max-per-site", type=int, default=4000, help="background windows per site")
    ap.add_argument("--mix-per-bg", type=int, default=3, help="synthetic mixes per background window")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--no-ablations", action="store_true")
    ap.add_argument("--drop-groups", default="lvl",
                    help="comma-separated feature groups to leave out; absolute levels (lvl) hurt held-out stations")
    ap.add_argument("--learning-rate", type=float, default=0.05)
    ap.add_argument("--ext", default="", help="folder of SanctSound minute-band npz files (real passage references)")
    ap.add_argument("--p-real", type=float, default=0.0, help="share of additions drawn from real references")
    ap.add_argument("--loud-pzero", type=float, default=None,
                    help="zero-share rate on the loudest 20%% of backgrounds (v4 uses 0.7)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t_start = time.time()
    global BANK, P_REAL, LOUD_PZERO
    LOUD_PZERO = args.loud_pzero
    if args.ext and args.p_real > 0:
        BANK, P_REAL = RealPassageBank(args.ext), args.p_real
        print('real references:', len(BANK), 'passages from', len(BANK.sites()), 'sites')

    bg = load_backgrounds(args.acoustics, stride=15, max_per_site=args.max_per_site, seed=SEED)
    print("background windows:", len(bg["W"]), bg["coverage"])
    X, y, groups, names = build(bg, args.mix_per_bg, SEED)
    PARAMS["learning_rate"] = CLS_PARAMS["learning_rate"] = args.learning_rate
    drop = [g for g in args.drop_groups.split(",") if g]
    keep = np.array([not any(n.startswith(g + "_") for g in drop) for n in names])
    X, names = X[:, keep], np.asarray(names)[keep]
    print("training mixes:", X.shape, "dropped groups:", drop)

    gkf = GroupKFold(n_splits=min(args.folds, len(np.unique(groups))))
    oof = np.zeros(len(y))
    oof_cls = np.zeros(len(y))
    oof_floor_cal = np.zeros(len(y))
    oof_const = np.zeros(len(y))
    best_iters, per_fold = [], []
    fi = names.tolist().index("flr_share_p10")
    for k, (tr, va) in enumerate(gkf.split(X, y, groups)):
        m = fit_share(X[tr], y[tr], X[va], y[va])
        best_iters.append(m.best_iteration)
        oof[va] = np.clip(m.predict(X[va], num_iteration=m.best_iteration), 0, 1)
        c = lgb.train(CLS_PARAMS, lgb.Dataset(X[tr], (y[tr] > 0).astype(int)), m.best_iteration)
        oof_cls[va] = c.predict(X[va])
        a, b = np.polyfit(np.nan_to_num(X[tr, fi]), y[tr], 1)
        oof_floor_cal[va] = np.clip(a * np.nan_to_num(X[va, fi]) + b, 0, 1)
        oof_const[va] = y[tr].mean()
        per_fold.append({"fold": k, "val_sites": sorted(map(str, np.unique(groups[va]))),
                         "rmse_lgbm": rmse(oof[va], y[va]),
                         "rmse_floor_cal": rmse(oof_floor_cal[va], y[va]),
                         "best_iter": int(m.best_iteration)})
        print(per_fold[-1])

    pos = y > 0
    metrics = {
        "n_background_windows": int(len(bg["W"])),
        "n_mixes": int(len(y)),
        "sites": bg["coverage"],
        "rmse": {
            "constant_mean": rmse(oof_const, y),
            "floor_p10_raw": rmse(np.clip(X[:, fi], 0, 1), y),
            "floor_p10_linear": rmse(oof_floor_cal, y),
            "lgbm": rmse(oof, y),
        },
        "score_1_minus_rmse_lgbm": 1 - rmse(oof, y),
        "auc_presence": {
            "lgbm_share": float(roc_auc_score(pos, oof)),
            "lgbm_classifier": float(roc_auc_score(pos, oof_cls)),
            "floor_p10": float(roc_auc_score(pos, np.nan_to_num(X[:, fi]))),
        },
        "rmse_by_true_share": {
            f"{lo:.1f}-{hi:.1f}": rmse(oof[(y >= lo) & (y < hi)], y[(y >= lo) & (y < hi)])
            for lo, hi in ((0, 1e-9), (1e-9, 0.2), (0.2, 0.5), (0.5, 0.8), (0.8, 1.01))
            if ((y >= lo) & (y < hi)).any()
        },
        "folds": per_fold,
    }

    if not args.no_ablations:
        abl = {}
        groups_ = sorted({n.split("_")[0] for n in names})
        tr, va = next(iter(gkf.split(X, y, groups)))
        base = rmse(np.clip(fit_share(X[tr], y[tr], X[va], y[va]).predict(X[va]), 0, 1), y[va])
        abl["fold0_all_features"] = base
        for g in groups_:
            keep = np.array([not n.startswith(g + "_") for n in names])
            mdl = fit_share(X[tr][:, keep], y[tr], X[va][:, keep], y[va])
            abl[f"fold0_drop_{g}"] = rmse(np.clip(mdl.predict(X[va][:, keep]), 0, 1), y[va])
        # vessel-family shift: train on large+medium passages, test on small craft (same held-out sites)
        bg_tr = {"W": bg["W"][np.isin(bg["site"], np.unique(groups[tr]))],
                 "site": bg["site"][np.isin(bg["site"], np.unique(groups[tr]))]}
        bg_va = {"W": bg["W"][np.isin(bg["site"], np.unique(groups[va]))],
                 "site": bg["site"][np.isin(bg["site"], np.unique(groups[va]))]}
        Xa, ya, _, _ = build(bg_tr, 1, SEED + 1, family="large")
        Xb, yb, _, _ = build(bg_tr, 1, SEED + 2, family="medium")
        Xs, ys, _, _ = build(bg_va, 1, SEED + 3, family="small")
        Xl, yl, _, _ = build(bg_va, 1, SEED + 4, family="large")
        mdl = fit_share(np.vstack([Xa, Xb]), np.concatenate([ya, yb]), rounds=int(np.mean(best_iters)))
        abl["family_shift_train_large_medium_test_small"] = rmse(np.clip(mdl.predict(Xs), 0, 1), ys)
        abl["family_shift_same_family_test_large"] = rmse(np.clip(mdl.predict(Xl), 0, 1), yl)
        metrics["ablations_rmse"] = abl
        print(abl)

    # final models on every site
    n_final = int(np.mean(best_iters) * 1.1)
    final = fit_share(X, y, rounds=n_final)
    final_cls = lgb.train(CLS_PARAMS, lgb.Dataset(X, (y > 0).astype(int)), n_final)
    final.save_model(os.path.join(args.out, "share_model.txt"))
    final_cls.save_model(os.path.join(args.out, "score_model.txt"))
    json.dump(names.tolist(), open(os.path.join(args.out, "features.json"), "w"))
    imp = final.feature_importance("gain")
    top = np.argsort(-imp)[:25]
    metrics["top_features_gain"] = {str(names[i]): float(imp[i]) for i in top}
    metrics["run"] = {
        "final_rounds": n_final,
        "train_time_s": round(time.time() - t_start, 1),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        "model_size_kb": round((os.path.getsize(os.path.join(args.out, "share_model.txt"))
                                + os.path.getsize(os.path.join(args.out, "score_model.txt"))) / 1024, 1),
        "hardware": f"{platform.processor() or platform.machine()}, {os.cpu_count()} CPU threads",
        "lightgbm": lgb.__version__, "numpy": np.__version__, "seed": SEED,
        "p_real": P_REAL, "loud_pzero": LOUD_PZERO, "n_real_passages": len(BANK) if BANK else 0,
    }
    json.dump(metrics, open(os.path.join(args.out, "metrics.json"), "w"), indent=2)
    print(json.dumps(metrics["rmse"], indent=2), metrics["auc_presence"], metrics["run"])


if __name__ == "__main__":
    main()
