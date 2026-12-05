"""Stand-in data with the documented layout, ONLY for smoke-testing the pipeline before the real
Zindi files are available. Nothing produced here is used for a real submission."""
import argparse
import os

import numpy as np
import pandas as pd

from vnoise.common import CENTRES, N_BAND, N_MIN, centre_label, db2lin, lin2db
from vnoise.mix import make_mixes


def fake_site(rng, site, n_rows):
    t = pd.date_range("2025-01-01", periods=n_rows, freq="60s", tz="UTC")
    base = 95 - 12 * (np.log10(CENTRES) - 1.5) + rng.normal(0, 4)
    hours = np.arange(n_rows) / 60.0
    slow = np.cumsum(rng.normal(0, 0.15, n_rows))
    slow = slow - pd.Series(slow).rolling(600, min_periods=1).mean().values
    L = base[None] + 3 * np.sin(2 * np.pi * hours / 24)[:, None] + slow[:, None] + rng.normal(0, 1.5, (n_rows, N_BAND))
    # natural events: whale-ish tonal bumps and wind bursts
    for _ in range(n_rows // 400):
        i = rng.integers(0, n_rows - 30)
        b = rng.integers(0, N_BAND)
        L[i:i + rng.integers(2, 20), max(0, b - 1):b + 2] += rng.uniform(5, 15)
    cols = {f"TOL_{centre_label(f)}": L[:, k].astype(np.float32) for k, f in enumerate(CENTRES)}
    if rng.random() < 0.3:  # recorder without the top bands
        for f in CENTRES[-3:]:
            cols[f"TOL_{centre_label(f)}"][:] = np.nan
    gaps = rng.random(n_rows) < 0.01
    df = pd.DataFrame({"site": site, "recorder": f"{site}_r1", "t": t, "dur": np.where(gaps, 20.0, 60.0), **cols})
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/vnoise_fake")
    args = ap.parse_args()
    rng = np.random.default_rng(1)
    acou = os.path.join(args.out, "acoustics")
    os.makedirs(acou, exist_ok=True)
    for s in range(10):
        fake_site(rng, f"SITE{s:02d}", 20000).to_parquet(os.path.join(acou, f"SITE{s:02d}.parquet"))
    # fake test: mixes on a held-back fake site
    bg = fake_site(rng, "HELD", 30000)
    L = bg[[c for c in bg.columns if c.startswith("TOL_")]].to_numpy(np.float32)
    W = L[: (len(L) // N_MIN) * N_MIN].reshape(-1, N_MIN, N_BAND)
    X, s, _ = make_mixes(W, 1500, seed=7)
    cols = [f"m{m + 1:02d}_TOL_{centre_label(f)}" for m in range(N_MIN) for f in CENTRES]
    test = pd.DataFrame(X.reshape(len(X), -1), columns=cols)
    test.insert(0, "ID", [f"ID_{i:05d}" for i in range(len(X))])
    test.to_csv(os.path.join(args.out, "Test.csv"), index=False)
    pd.DataFrame({"ID": test.ID, "share_added_vessel": 0.0, "score_added_vessel": 0.0}).to_csv(
        os.path.join(args.out, "sample_submission.csv"), index=False)
    pd.DataFrame({"ID": test.ID, "share": s}).to_csv(os.path.join(args.out, "fake_test_truth.csv"), index=False)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
