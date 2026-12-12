<p align="center">
  <img src="docs/images/banner.jpg" alt="Underwater Vessel Noise banner" width="100%">
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue.svg"></a>
  <img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-3776AB.svg?logo=python&logoColor=white">
  <img alt="LightGBM" src="https://img.shields.io/badge/model-LightGBM-2ea44f.svg">
  <img alt="Held-out RMSE 0.153" src="https://img.shields.io/badge/held--out%20RMSE-0.153-informative.svg">
  <img alt="Zindi public 0.729" src="https://img.shields.io/badge/Zindi%20public-0.729-orange.svg">
</p>

# Underwater Vessel Noise

Estimating how much of the underwater sound at a South African monitoring station comes from a
passing vessel, from one-minute band-energy summaries alone and with no labels.

Built for the Zindi **Underwater Vessel Noise Challenge by the French Embassy in South Africa**
(entries close 13 Dec 2026). The full method and results are in the
[6-page write-up](docs/writeup.pdf).

---

## The problem

Each test window is 15 minutes of one-minute levels in 25 one-third-octave bands (31.6 Hz to
7.94 kHz). For each window we predict:

| Target | Meaning | Metric |
|---|---|---|
| `share_added_vessel` | share of the window's acoustic energy added by a vessel | 1 − RMSE (ranked) |
| `score_added_vessel` | how likely a vessel was added at all | AUC (reported, not ranked) |

The released South African recordings carry **no vessel labels**, and no synthetic training set is
given. Test data may only be used for inference.

## Approach

**Make the labels ourselves.** Real 15-minute background windows from the ten stations are mixed
with a simulated vessel passage, scaled so that it makes up a chosen share of the window's energy.
Because we built the mix, the true share is known exactly (added energy ÷ mixture energy, in linear
units, over observed cells).

1. **Backgrounds** (`vnoise/background.py`): per-station parquet files are mapped onto the 25 test
   bands and cut into consecutive 15-minute windows.
2. **Passages** (`vnoise/vessel.py`): a parametric generator with source spectra by vessel family,
   a straight track with spherical spreading, Thorp absorption and a shallow-water cut-off,
   averaged to one-minute resolution.
3. **Mixes** (`vnoise/mix.py`): 78,237 labelled mixes from 26,079 windows over 1,474 station-days
   (label error below 1e-7).
4. **Features** (`vnoise/features.py`): 188 per-window features describing level relative to the
   station's own floor, temporal shape, cross-band coherence and spectral slope. Absolute levels are
   dropped because they helped within a station but hurt on unseen ones.
5. **Models** (`train.py`): LightGBM with a cross-entropy objective for the share, and a binary
   LightGBM for the presence score.

<p align="center">
  <img src="docs/images/fig1_example.png" alt="Example synthetic mix" width="85%"><br>
  <sub>A background window, the simulated passage, and the mixture the model sees.</sub>
</p>

## Results

Validation leaves whole stations out (GroupKFold, 4 folds). A nested inner split picks the number
of boosting rounds, so no score below has seen its own test stations. Confidence intervals come
from a station-day block bootstrap.

| Model (held-out stations) | Share RMSE ↓ | 95% CI |
|---|---|---|
| **Synthetic mixes + LightGBM (10 stations)** | **0.153** | 0.151 to 0.155 |
| Background-floor baseline | 0.323 | |
| Constant prediction | 0.322 | |

- Presence AUC on held-out stations: 0.992 for the classifier, 0.963 using the predicted share.
- Per-station RMSE runs from 0.135 (Saldanha Bay) to 0.185 (St Francis).
- Letting the held-out fold pick the round count changes RMSE by only 0.0007, so the estimate is not
  optimistic.

<p align="center">
  <img src="docs/images/fig2_heldout.png" alt="Held-out predictions" width="85%"><br>
  <sub>Held-out predictions against the true share, and RMSE per station against both baselines.</sub>
</p>

### Leaderboard

| Submission | Trained on | Zindi public score |
|---|---|---|
| **v2: synthetic passages** (final pick) | 8 stations | **0.729** |
| v3: half real NOAA ship passages | 8 stations | 0.711 |
| v4: simulated passages + false-alarm check | 8 stations | 0.721 |
| v5: v2 recipe on all 10 stations | 10 stations | not yet scored |

The gap between held-out error on synthetic mixes (0.153) and the public score (error 0.271) most
likely reflects the difference between simulated and real vessels. Mixing in real recorded ships
(v3) made it worse: the model began flagging the stations' own passing ships, which the target does
not count. The write-up covers this in detail.

<p align="center">
  <img src="docs/images/fig3_events.png" alt="Predictions on real recordings by event level" width="85%"><br>
  <sub>On real recordings, predictions rise with each station's own loud events.</sub>
</p>

## The data

Ten hydrophone stations along the South African coast. The three data figures below are drawn from
the challenge recordings by [`docs/make_readme_figures.py`](docs/make_readme_figures.py).

<p align="center">
  <img src="docs/images/fig4_map.png" alt="Station map" width="70%"><br>
  <sub>Station locations.</sub>
</p>

<p align="center">
  <img src="docs/images/data_days.png" alt="One day of band levels at six stations" width="100%"><br>
  <sub>One busy, typical day of one-minute band levels at six stations. Bright vertical streaks are
  loud broadband events such as passing ships; white means no recording.</sub>
</p>

<p align="center">
  <img src="docs/images/data_spectra.png" alt="Median spectrum per station" width="85%"><br>
  <sub>Median spectrum per station, with the 10th to 90th percentile range.</sub>
</p>

<p align="center">
  <img src="docs/images/data_coverage.png" alt="Recording coverage by month" width="85%"><br>
  <sub>Recorded minutes per station and month.</sub>
</p>

## Reproduce

```bash
git clone https://github.com/coldrazer/underwater.git
cd underwater
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Download the challenge files from the Zindi competition page and place them like this (the
`data/` folder is git-ignored):

```text
data/
├── Test.csv
├── sample_submission.csv
└── sa_acoustics/acoustics/*.parquet   # one file per station, from South_African_Real_Acoustics.zip
```

Train, predict and rebuild the figures and write-up:

```bash
# train the final models and run the held-out evaluation (writes artifacts/ and metrics.json)
python train.py --acoustics data/sa_acoustics/acoustics --out artifacts

# predict the test windows in sample-submission order
python predict.py --test data/Test.csv --sample data/sample_submission.csv \
                  --models artifacts --out submission.csv

# README data figures and banner
python docs/make_readme_figures.py --acoustics data/sa_acoustics/acoustics
python docs/make_banner.py

# write-up: held-out analysis, figures, then the PDF
python writeup/analysis.py --acoustics data/sa_acoustics/acoustics
python writeup/figures.py  --acoustics data/sa_acoustics/acoustics
python writeup/fill.py && python writeup/build_pdf.py
```

Training on all ten stations took about 16 minutes and 2.8 GB of memory in our runs.
No challenge data handy? `python make_fake_data.py --out /tmp/vnoise_fake` builds stand-in files
for a smoke test.

### Optional: real ship references (v3)

The v3 experiment mixed in real ship passages from NOAA's public SanctSound archive. Those extracts
are not in the repository; fetch them with:

```bash
python tools/fetch_sanctsound.py data/ext_sanctsound 4 <deployment> [<deployment> ...]
python train.py --acoustics data/sa_acoustics/acoustics --ext data/ext_sanctsound --p-real 0.5
```

## Repository layout

```text
vnoise/            core library: backgrounds, passage simulator, mixing, features
train.py           leave-stations-out CV, baselines, final models
predict.py         inference on Test.csv
exp_real.py        v3 experiment: real vs simulated passages
exp_v4.py          v4 experiment: false alarms on quiet windows
make_fake_data.py  stand-in data for smoke tests
tools/             SanctSound download and minute-band conversion
writeup/           analysis, figures and PDF build for the write-up
docs/              write-up PDF, README figures and the scripts that draw them
```

## Data and rules

- **Challenge data is not included.** It is provided for this competition only; get it from the
  Zindi competition page.
- **Test data is used for inference only**: no training, tuning or calibration on it.
- **External data**: NOAA SanctSound (US government, public domain) for the v3 experiment only;
  coastline from Natural Earth (public domain) for the map.
- No pretrained models and no AutoML.

## Licence

Code released under the [MIT Licence](LICENSE). The banner background was generated with Figma's AI
image tool; `docs/make_banner.py` adds the title text.
