"""Does training on real SanctSound passage references close the gap on real additions?

Folds hold out both South African stations (backgrounds) and SanctSound sites (references).
Early stopping uses a slice of the training stations only, so validation stays untouched.
Configs: synthetic-only (v2), mixed real+synthetic, real-only. Each is scored on held-out
mixes built with (a) real held-out references and (b) synthetic references.
"""
import argparse, json, time
import lightgbm as lgb
import numpy as np
from sklearn.model_selection import GroupKFold

from vnoise.background import load_backgrounds
from vnoise.common import SEED
from vnoise.features import featurize
from vnoise.mix import make_mixes
from vnoise.realref import RealPassageBank
from train import PARAMS, rmse

ap = argparse.ArgumentParser()
ap.add_argument("--acoustics", required=True)
ap.add_argument("--ext", default="data/ext_sanctsound")
ap.add_argument("--max-per-site", type=int, default=2000)
ap.add_argument("--mix-per-bg", type=int, default=2)
ap.add_argument("--folds", type=int, default=4)
ap.add_argument("--configs", default="0,0.7,1.0")
ap.add_argument("--out", default="artifacts/exp_real.json")
a = ap.parse_args()
PARAMS["learning_rate"] = 0.08

bg = load_backgrounds(a.acoustics, stride=15, max_per_site=a.max_per_site, seed=SEED)
full = RealPassageBank(a.ext)
rsites = full.sites()
print("SA windows", len(bg["W"]), "SanctSound passages", len(full), "sites", rsites, flush=True)
rng = np.random.default_rng(SEED)
rperm = list(rng.permutation(rsites))

def feats(W, seed, bank=None, p_real=0.0):
    idx = np.repeat(np.arange(len(W)), a.mix_per_bg)
    Xdb, y, _ = make_mixes(W, len(idx), seed=seed, bg_index=idx, bank=bank, p_real=p_real)
    X, names = featurize(Xdb)
    keep = np.array([not n.startswith("lvl_") for n in names])
    return X[:, keep], y

res = {"folds": []}
sites = bg["site"]; uniq = np.unique(sites)
gkf = GroupKFold(n_splits=a.folds)
for k, (tr_s, va_s) in enumerate(gkf.split(uniq, groups=uniq)):
    t0 = time.time()
    va_r = [s for i, s in enumerate(rperm) if i % a.folds == k]
    tr_r = [s for s in rsites if s not in va_r]
    bank_tr, bank_va = RealPassageBank(a.ext, sites=tr_r), RealPassageBank(a.ext, sites=va_r)
    tr_mask = np.isin(sites, uniq[tr_s]); va_mask = ~tr_mask
    # early-stopping slice: 15% of training windows, chosen at random
    es = tr_mask & (rng.random(len(sites)) < 0.15); fit = tr_mask & ~es
    Xv_real, yv_real = feats(bg["W"][va_mask], SEED + 100 + k, bank_va, 1.0)
    Xv_syn, yv_syn = feats(bg["W"][va_mask], SEED + 200 + k)
    row = {"fold": k, "val_sa": sorted(map(str, uniq[va_s])), "val_ref_sites": va_r}
    for pr in [float(x) for x in a.configs.split(",")]:
        Xt, yt = feats(bg["W"][fit], SEED + 10 * k + 1, bank_tr, pr)
        Xe, ye = feats(bg["W"][es], SEED + 10 * k + 2, bank_tr, pr)
        m = lgb.train(PARAMS, lgb.Dataset(Xt, yt), 6000, valid_sets=[lgb.Dataset(Xe, ye)],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        row[f"p_real={pr}"] = {
            "val_real_refs": rmse(np.clip(m.predict(Xv_real), 0, 1), yv_real),
            "val_synthetic_refs": rmse(np.clip(m.predict(Xv_syn), 0, 1), yv_syn),
            "iters": m.best_iteration}
    row["secs"] = round(time.time() - t0)
    print(row, flush=True)
    res["folds"].append(row)
for pr in a.configs.split(","):
    key = f"p_real={float(pr)}"
    res[key] = {m: float(np.mean([f[key][m] for f in res["folds"]])) for m in ("val_real_refs", "val_synthetic_refs")}
print(json.dumps({k: v for k, v in res.items() if k != "folds"}, indent=1))
json.dump(res, open(a.out, "w"), indent=1)
