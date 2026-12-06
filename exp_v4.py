"""v4 experiment: cut false alarms on the stations' own ships without losing accuracy.

Leave-stations-out (4 folds). For each config, on held-out stations:
  syn_rmse   share RMSE on simulated-passage mixes (25% zero shares)
  fa_clean   mean prediction on held-out windows with nothing added (true share 0)
  fa_loud    same, on the loudest 10% of those windows (likely the station's own passing ships)
  real_rmse  share RMSE on mixes with SanctSound passages (secondary; it misled for v3)
Early stopping on a slice of the training stations only.
"""
import argparse, json, time
import lightgbm as lgb
import numpy as np
from sklearn.model_selection import GroupKFold

from vnoise.background import load_backgrounds
from vnoise.common import SEED
from vnoise.features import featurize
from vnoise.mix import make_mixes, eventfulness
from vnoise.realref import RealPassageBank
from train import PARAMS, rmse

ap = argparse.ArgumentParser()
ap.add_argument("--acoustics", required=True)
ap.add_argument("--ext", default="data/ext_sanctsound")
ap.add_argument("--max-per-site", type=int, default=2000)
ap.add_argument("--mix-per-bg", type=int, default=2)
ap.add_argument("--out", default="artifacts/exp_v4.json")
a = ap.parse_args()
PARAMS["learning_rate"] = 0.08

CONFIGS = {
    "A_v2": dict(loud_pzero=None, p_real=0.0),
    "B_loud_zero": dict(loud_pzero=0.5, p_real=0.0),
    "C_loud_zero_more": dict(loud_pzero=0.7, p_real=0.0),
    "D_loud_zero_real15": dict(loud_pzero=0.5, p_real=0.15),
}

bg = load_backgrounds(a.acoustics, stride=15, max_per_site=a.max_per_site, seed=SEED)
bank = RealPassageBank(a.ext)
W, sites = bg["W"], bg["site"]
ev = eventfulness(W)
print("windows", len(W), flush=True)


def feats(Wb, evb, seed, loud_pzero=None, p_real=0.0, p_zero=0.25, real_only=False):
    idx = np.repeat(np.arange(len(Wb)), a.mix_per_bg)
    pz = np.full(len(idx), p_zero)
    if loud_pzero is not None:
        loud = evb[idx] >= np.quantile(evb, 0.8)
        pz = np.where(loud, loud_pzero, 0.2)
    Xdb, y, _ = make_mixes(Wb, len(idx), seed=seed, bg_index=idx, p_zero=pz,
                           bank=bank, p_real=1.0 if real_only else p_real)
    X, names = featurize(Xdb)
    keep = np.array([not n.startswith("lvl_") for n in names])
    return X[:, keep], y


def clean(Wb):
    X, names = featurize(Wb)
    return X[:, np.array([not n.startswith("lvl_") for n in names])]


rng = np.random.default_rng(SEED)
uniq = np.unique(sites)
res = {"folds": []}
for k, (tr_s, va_s) in enumerate(GroupKFold(4).split(uniq, groups=uniq)):
    t0 = time.time()
    va = np.isin(sites, uniq[va_s]); tr = ~va
    es = tr & (rng.random(len(sites)) < 0.15); fit = tr & ~es
    Xs, ys = feats(W[va], ev[va], SEED + 300 + k)
    Xr, yr = feats(W[va], ev[va], SEED + 400 + k, real_only=True)
    Xc = clean(W[va]); loud = ev[va] >= np.quantile(ev[va], 0.9)
    row = {"fold": k, "val": sorted(map(str, uniq[va_s]))}
    for name, cfg in CONFIGS.items():
        Xt, yt = feats(W[fit], ev[fit], SEED + 10 * k + 1, **cfg)
        Xe, ye = feats(W[es], ev[es], SEED + 10 * k + 2, **cfg)
        m = lgb.train(PARAMS, lgb.Dataset(Xt, yt), 6000, valid_sets=[lgb.Dataset(Xe, ye)],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        pc = np.clip(m.predict(Xc), 0, 1)
        row[name] = {"syn_rmse": rmse(np.clip(m.predict(Xs), 0, 1), ys),
                     "real_rmse": rmse(np.clip(m.predict(Xr), 0, 1), yr),
                     "fa_clean": float(pc.mean()), "fa_loud": float(pc[loud].mean()),
                     "iters": m.best_iteration}
    row["secs"] = round(time.time() - t0)
    print(json.dumps(row), flush=True)
    res["folds"].append(row)
for name in CONFIGS:
    res[name] = {m: float(np.mean([f[name][m] for f in res["folds"]]))
                 for m in ("syn_rmse", "real_rmse", "fa_clean", "fa_loud")}
    print(name, {m: round(v, 3) for m, v in res[name].items()})
json.dump(res, open(a.out, "w"), indent=1)
