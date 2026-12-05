"""Inference on Test.csv. Each window is featurized on its own (fixed per-window transform);
nothing is fitted or calibrated on test inputs."""
from __future__ import annotations

import argparse
import json
import os
import resource
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from vnoise.common import N_BAND, N_MIN, test_columns
from vnoise.features import featurize


def load_test(path):
    df = pd.read_csv(path)
    grid = test_columns(df.columns)
    missing = [(m, b) for m in range(N_MIN) for b in range(N_BAND) if grid[m][b] is None]
    if missing:
        raise ValueError(f"could not map {len(missing)} minute/band cells from Test.csv headers")
    cols = [grid[m][b] for m in range(N_MIN) for b in range(N_BAND)]
    L = df[cols].apply(pd.to_numeric, errors="coerce").to_numpy(np.float64).reshape(len(df), N_MIN, N_BAND)
    return df["ID"].astype(str).to_numpy(), L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True)
    ap.add_argument("--sample", required=True)
    ap.add_argument("--models", default="artifacts")
    ap.add_argument("--out", default="submission.csv")
    args = ap.parse_args()
    t0 = time.time()
    ids, L = load_test(args.test)
    X, names = featurize(L)
    want = json.load(open(os.path.join(args.models, "features.json")))
    idx = {n: i for i, n in enumerate(names)}
    assert all(n in idx for n in want), "feature list changed since training"
    X = X[:, [idx[n] for n in want]]
    share = np.clip(lgb.Booster(model_file=os.path.join(args.models, "share_model.txt")).predict(X), 0, 1)
    score = np.clip(lgb.Booster(model_file=os.path.join(args.models, "score_model.txt")).predict(X), 0, 1)
    pred = pd.DataFrame({"ID": ids, "share_added_vessel": share, "score_added_vessel": score})
    sample = pd.read_csv(args.sample)
    sub = sample[["ID"]].astype(str).merge(pred, on="ID", how="left")
    assert sub[["share_added_vessel", "score_added_vessel"]].notna().all().all(), "IDs missing from predictions"
    sub.to_csv(args.out, index=False)
    print(f"wrote {args.out}: {len(sub)} rows, mean share {share.mean():.4f}, "
          f"{time.time() - t0:.1f}s, peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB")


if __name__ == "__main__":
    main()
