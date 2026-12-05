# Underwater Vessel Noise Challenge: synthetic mixes + LightGBM

MVP for the Zindi "Underwater Vessel Noise Challenge by the French Embassy in South Africa".
Closes 13 Dec 2026, 11:30 UTC.

## Idea
The released South African data has no vessel labels, so we make our own: take real 15-minute
background windows from the training sites, add a synthetic vessel-passage reference scaled so that
it makes up a chosen share of the window's energy, and train LightGBM to recover that share from
features of the 15 x 25 dB grid. The share is computed exactly as the challenge defines it
(added energy / total mixture energy, linear units, observed cells only).

## Layout
- `vnoise/background.py`: loads per-site parquet files, maps `TOL_<f>` columns to the 25 test
  bands, cuts consecutive one-minute rows into 15-minute windows.
- `vnoise/vessel.py`: parametric passage generator (source spectrum by vessel family, straight-track
  propagation with spreading, Thorp absorption and a shallow-water cut-off, reference ambient,
  one-minute averaging).
- `vnoise/mix.py`: builds labelled mixes; label error < 1e-7.
- `vnoise/features.py`: 263 per-window features in groups (`lvl`, `rel`, `tmp`, `coh`, `spc`, `flr`, `qc`).
  `flr_share_p*` is the background-floor residual baseline.
- `train.py`: leave-sites-out CV, baselines, ablations, final models, `metrics.json`.
- `predict.py`: per-window inference on `Test.csv` into the sample-submission order.
- `make_fake_data.py`: stand-in data for smoke tests only.

## Data
Put the Zindi files in `data/` (git-ignored): `Test.csv`, `sample_submission.csv`, and
`South_African_Real_Acoustics.zip` unzipped to `data/SA/`. The challenge data is for this
competition only, so it is never committed.

## Run
```
pip install -r requirements.txt
python train.py --acoustics data/SA/acoustics --out artifacts
python predict.py --test data/Test.csv --sample data/sample_submission.csv --models artifacts --out submission.csv
```

## Rules compliance
- Test windows are only featurized one at a time and scored; nothing is fitted or calibrated on them.
- No external data in this version; open-source tools only; seed fixed (`vnoise.common.SEED`).
- `metrics.json` records hardware, training time, peak memory and model size.

## Biggest assumptions (say these in the write-up)
1. Passage references are parametric, not recorded. The test uses recorded passages, so spectral
   shape and time profile may differ. The family-shift ablation estimates how much this hurts.
2. Target prior: 25% of mixes have no addition, the rest are uniform on 0.01..0.97. The real test
   distribution is not published.
