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
  `flr_share_p*` is the background-floor residual baseline. `train.py` drops the absolute-level
  group `lvl` by default (188 features kept): it helped in-site but hurt on held-out stations.
- `train.py`: leave-sites-out CV, baselines, ablations, final models, `metrics.json`.
- `predict.py`: per-window inference on `Test.csv` into the sample-submission order.
- `make_fake_data.py`: stand-in data for smoke tests only.

## Data
Put the Zindi files in `data/` (git-ignored): `Test.csv`, `sample_submission.csv`, and
`South_African_Real_Acoustics.zip` unzipped to `data/SA/`. The challenge data is for this
competition only, so it is never committed.

## Results (v4: simulated passages, fewer false alarms; current best candidate)
Public scores so far: v2 0.729, v3 0.711. v3 lost because real recorded ships look like the
stations' own passing ships, which the target does not count, so it started flagging them. On
quiet Durban and St Francis windows with nothing added, the loudest 10% got a predicted share of
0.40 from a half-real model against 0.20 from the simulated one. `exp_real.py` had not caught this:
it measured how well added ships were sized, never false alarms on quiet windows.

`exp_v4.py` adds that check (held-out stations, 4 folds): mean prediction on windows with nothing
added (`fa_clean`) and on the loudest 10% of them (`fa_loud`), next to share RMSE on simulated mixes.
v4 keeps the simulated passages and gives the loudest 20% of background windows (by loudest minute
over median minute) a 70% chance of having nothing added, against 20% elsewhere:

| Setup | RMSE (simulated) | fa_clean | fa_loud |
|---|---|---|---|
| v2 | 0.168 | 0.077 | 0.074 |
| Loud windows 50% empty | 0.170 | 0.079 | 0.053 |
| **Loud windows 70% empty (v4)** | 0.169 | **0.069** | **0.040** |
| 50% empty + 15% real passages | 0.175 | 0.088 | 0.073 |

Even 15% real passages brings the false alarms back, so v4 uses none.
`train.py --loud-pzero 0.7` trains it (3158 rounds, 514 s, peak RSS 2.1 GB, 22 MB of models).
The test predictions stay close to v2 (correlation 0.93, mean share 0.271).

## Results (v3: half real ship passages, scored 0.711 public, worse than v2, 8 of 10 stations)
The first Zindi upload (v2) scored 0.729 public, an RMSE of about 0.271, against 0.165 on held-out
stations. The test additions are real recorded passages, so v3 adds real ones from a public archive:
464 ship passages from 21 NOAA SanctSound sites (`tools/`, `vnoise/realref.py`).

`exp_real.py` holds out South African stations and SanctSound sites together (4 folds; early
stopping on a slice of the training stations only) and scores held-out mixes made with unseen
real passages and with simulated ones:

| Training additions | RMSE, real passages | RMSE, simulated passages |
|---|---|---|
| Simulated only (v2) | 0.226 | 0.168 |
| Half real (v3) | **0.178** | 0.191 |
| 80% real | 0.176 | 0.213 |
| Real only | 0.176 | 0.325 |

The simulated-only model loses about 0.06 on real passages, which reproduces most of the
public-score gap. v3 uses half real, half simulated, since the test passages come from a third
archive (VTUAD, Strait of Georgia) and neither source matches it exactly.

`train.py --ext data/ext_sanctsound --p-real 0.5` trains the final v3 model (4604 rounds, 482 s,
peak RSS 2.1 GB, 32 MB of models). Its own leave-stations-out RMSE (0.176) reuses passages across
folds, so the `exp_real.py` numbers above are the honest ones.

To rebuild the real references: `python tools/fetch_sanctsound.py data/ext_sanctsound 4 <deployments>`
(reads the public bucket `gs://noaa-passive-bioacoustic/sanctsound`, about 30 s per 3 h file).

## Results (v2, 8 of 10 stations, 4-fold leave-stations-out)
Held-out RMSE of `share_added_vessel` (lower is better; score = 1 - RMSE):

| Model | RMSE |
|---|---|
| Constant mean | 0.322 |
| Background-floor residual (p10, linear) | 0.323 |
| LightGBM (this repo) | **0.165** |

Per held-out group: Saldanha 0.136, Riy Banks + Fish Hoek 0.152, Sea Point + Cape Recife +
St Francis 0.206, Durban + Bird Island 0.159. AUC for `score_added_vessel`: classifier 0.986.

Ablations (fold 0, all features 0.136): dropping spectral-shape features 0.169, temporal-template
0.164, relative-level 0.143, coherence 0.141. Vessel-family shift (train large + medium, test small
craft) 0.180 vs 0.170 same-family. Training 829 s on 4 CPU threads, peak RSS 2.1 GB, models 34 MB.

Richards Bay and St Croix Island are not in this run yet.

## Write-up
`writeup/` builds the 4-6 page PDF for Zindi from the training data alone (no test windows):
```
python writeup/analysis.py --acoustics data/SA/acoustics   # reruns the v2 held-out check, keeps predictions (~6 min)
python writeup/figures.py --acoustics data/SA/acoustics    # figures + writeup/out/stats.json
python writeup/fill.py && python writeup/build_pdf.py      # paper.tmpl.md -> paper.md -> writeup.pdf
```
The rerun reproduces the submitted model's held-out RMSE (0.16502). Map land outline: Natural Earth (public domain).

## Run
```
pip install -r requirements.txt
python train.py --acoustics data/SA/acoustics --out artifacts
python predict.py --test data/Test.csv --sample data/sample_submission.csv --models artifacts --out submission.csv
```

## Rules compliance
- Test windows are only featurized one at a time and scored; nothing is fitted or calibrated on them.
- External data (v3): NOAA SanctSound recordings and ship detections, public US-government data
  from the NOAA/NCEI passive acoustic archive, declared here; only derived minute band power is used.
- Open-source tools only; seed fixed (`vnoise.common.SEED`).
- `metrics.json` records hardware, training time, peak memory and model size.

## Biggest assumptions (say these in the write-up)
1. v2 passage references were parametric; v3 adds real SanctSound passages, but these come from
   other recorders and seas than the test's VTUAD clips. The test uses recorded passages, so spectral
   shape and time profile may differ. The family-shift ablation estimates how much this hurts.
2. Target prior: 25% of mixes have no addition, the rest are uniform on 0.01..0.97. The real test
   distribution is not published.
