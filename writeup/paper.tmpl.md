% Source of the write-up. writeup/fill.py puts the numbers from writeup/out/stats.json into
% {placeholders} and writes paper.md; writeup/build_pdf.py renders paper.md to writeup.pdf.
# Finding added vessel energy in 15-minute band-level windows: synthetic mixtures on real South African backgrounds with gradient boosting

@ Christopher Guerrero (Zindi username: coldrazer). Underwater Vessel Noise Challenge by the French Embassy in South Africa. December 2026.

## Abstract

The challenge asks, for each 15-minute window of 25 one-minute deci-decade band levels (31.6 Hz to 7.9 kHz), what share of the window's energy comes from a vessel recording that was added to it. No labelled training data is released, so we made our own: we took {N_BG} real background windows from {N_ST} South African stations, added parametric vessel-passage references scaled to an exactly known share, and trained a LightGBM model on 188 per-window features. On stations the model never saw (leave-stations-out, {N_SD} station-days, with the stopping round also chosen without them), it reaches an RMSE of {RMSE_M} (95% CI {RMSE_M_CI}), against {RMSE_F} for a received-energy floor baseline and {RMSE_C} for a constant. The submitted predictions, from the same configuration trained on the eight stations we had at the time, scored 0.729 on the public leaderboard (RMSE 0.271), whose additions are real recordings. Two follow-ups are reported as findings: training on real ship passages from NOAA SanctSound (external data) made the leaderboard score worse (0.711), because the model began to flag the stations' own passing ships; adding empty examples on eventful windows reduced those false alarms locally but did not beat the first model publicly (0.721). The difference between simulated and recorded passages, not the model class, is the main limit.

## 1. Research question

For a window with a vessel passage added to an unknown real background, can the added share of total energy be recovered from one-minute band levels alone, on stations the model has not seen, and better than an energy-only baseline? The scored target is `share_added_vessel` = added energy / mixture energy over observed cells, in linear units; the score is 1 − RMSE. A presence score (`score_added_vessel`, AUC only) is also submitted. Two questions follow from what the leaderboard showed: does training on real ship recordings close the gap between our held-out error and the leaderboard error, and why not?

## 2. Data and method

### 2.1 Data

We used the released South African acoustics (one-minute band levels) for all ten stations (Table 1). Richards Bay and St Croix Island reached our working environment only after our submissions (file-size limits on transfer): the submitted model was trained on the other eight, and every held-out number in this paper uses all ten. Each station's minutes were cut into non-overlapping 15-minute windows (at most 4,000 per station, drawn with a fixed seed). Levels are used as exported; we did not verify calibration across stations or that export clocks are UTC. AIS was not used. No test window was used for training, tuning, calibration or model choice; the test file was read only to featurize each window on its own and predict.

### 2.2 Labelled mixtures

For each background window we drew a target share *s* (zero with probability 0.25, otherwise uniform on 0.01 to 0.97), generated a vessel-passage reference *v* and added *s*/(1 − *s*) · *E*bg/*E*v · *v* in linear energy, so that the label equals the challenge definition exactly (error below 10^-7). The passage generator draws one of three source families (a Wales–Heitmeyer large-ship spectrum, an outboard-like high-frequency bump, or a blend) with random tilt and tonal bumps, propagates it along a straight track past the hydrophone (spreading 15 to 20 log r, Thorp absorption, a shallow-water low-frequency cut-off), adds a weak reference floor of its own, and averages ten sub-minute samples into each minute (Fig. 1). The closest approach may fall outside the window; 30% of references cover only part of it (the test clips are shorter than some windows), 8% contain a second passage, and family weights follow the class mix of the VTUAD archive that the test additions come from. This gives {N_MIX} mixtures.

Table 1. Stations. Coordinates are the working site-level values supplied with the data. Windows: 15-minute background windows used (each yields three training mixtures). RMSE: held-out, model / floor baseline.
{TABLE_STATIONS}

![Figure 1. One held-out training mixture at its actual scale. The added passage (centre) is the difference between mixture and background in linear energy. Colour is band level as exported (uncalibrated). The passage lifts most minutes, including the quiet ones the floor baseline treats as background.](out/fig1_example.png)

### 2.3 Features, model and validation

Each window is described by 188 features computed from that window alone: within-window relative levels per band (max − median, median − min), the broadband minute profile (peakiness, lag correlation, fit to Lorentzian passage templates), cross-band coherence of minute deviations, spectral shape (band-group slopes, centroid, slope of the excess over the floor), background-floor residual shares, and missingness. Absolute band levels were dropped: they helped within a station but hurt on held-out stations, which is expected when recorders differ. The model is LightGBM with a cross-entropy objective on the share (learning rate 0.05, 31 leaves; the submitted model, trained on eight stations, uses 1.1 times the mean early-stopping round across folds, 4,819 rounds). The presence score is a separate binary LightGBM with the same features.

Validation is leave-stations-out (GroupKFold, 4 folds by station), so every number below is on stations absent from training. Mixtures that share a background window or a station-day are not independent, so confidence intervals use a block bootstrap that resamples station-days within each station (1,000 draws). The only design choices informed by validation were dropping absolute levels and the number of boosting rounds. To keep the held-out stations out of the second, each outer fold chooses its round count on an inner leave-stations-out split of its own training stations (3 inner folds, 1.1 times the mean best round, the same rule as the final model; {ROUNDS} rounds). The submitted run instead stopped on the held-out fold itself; scored that way, the same folds give {RMSE_EX} against {RMSE_MX} with inner folds. {OPT_SENT}

**Baselines.** The constant baseline predicts the training mean share. The received-energy baseline estimates the background as each band's 10th-percentile minute, takes the energy above that floor as the added share, and fits a linear correction on the training folds. It uses only how much energy rises above the window's own floor, with no spectral or temporal shape.

## 3. Evidence and map

### 3.1 Held-out accuracy on synthetic additions

Table 2. Held-out results on synthetic mixtures (leave-stations-out, {N_MIX} mixtures, {N_SD} station-days; 95% station-day block bootstrap CIs). Lower RMSE is better; challenge score = 1 − RMSE.
| Predictor | RMSE (95% CI) | Score | AUC, any addition (share as score) |
| Constant training mean | {RMSE_C} ({RMSE_C_CI}) | {SC_C} | 0.50 |
| Received-energy floor baseline | {RMSE_F} ({RMSE_F_CI}) | {SC_F} | {AUC_F} |
| LightGBM, rounds chosen on inner folds | **{RMSE_M}** ({RMSE_M_CI}) | **{SC_M}** | {AUC_M} |
| LightGBM, stopped on the held-out fold (as in the submitted run) | {RMSE_E} ({RMSE_E_CI}) | {SC_E} | – |

The model beats both baselines on every held-out station, with RMSE from {RMSE_LO} to {RMSE_HI} against about 0.32 for both baselines (Fig. 2, right). Windows with nothing added get a mean predicted share of {ZERO_MEAN}. The floor baseline is no better than a constant: a passage that lifts most minutes of the window also lifts the floor, so energy above the floor says little about what was added, and the fitted correction shrinks it to about 0.37 whatever the true share (Fig. 2, left; its presence AUC is {AUC_F}). The model is well calibrated in the middle of the range and compresses the extremes. The separate presence classifier, which gives the submitted `score_added_vessel`, reached an AUC of {AUC_CLS} on the same held-out mixtures.

![Figure 2. Left: mean prediction against the true added share in ten bins (shaded: 10th to 90th percentile; squares: windows with nothing added). Right: RMSE per held-out station with 95% station-day bootstrap intervals.](out/fig2_heldout.png)

**Ablation** (from the submitted run's eight-station check). On the Saldanha fold (all features: 0.136), removing spectral-shape features raised RMSE to 0.169 and removing the temporal-template features to 0.164; relative levels (0.143), coherence (0.141), floor shares (0.136) and missingness (0.137) mattered less. Both the spectral and the temporal evidence carry the prediction, which an energy-only rule cannot use. A shift in vessel type also costs accuracy: trained on large and medium vessels and tested on small craft, RMSE was 0.180 against 0.170 within family.

### 3.2 What the model does on real windows with nothing added

The stations contain their own passing ships, which the target does not count. Following the template's suggestion for unlabelled data, we split each held-out station's unaltered windows ({N_BGW} in all) by eventfulness (loudest minute over median minute, broadband energy) and compared the most eventful 10% with the calm half (Fig. 3). We have no independent confirmation of which windows hold ships: AIS was not used because the export clocks are not verified as UTC, so eventfulness is an acoustic proxy only.

Two patterns appear. First, the model responds to the stations' own events: its mean prediction rises from {EV_CALM} on the calm half to {EV_LOUD} in the most eventful decile, most clearly at Saldanha ({SAL_CALM} to {SAL_LOUD}), Durban ({DUR_CALM} to {DUR_LOUD}) and St Francis ({STF_CALM} to {STF_LOUD}). At Richards Bay, the busiest port, it does not rise ({RB_CALM} to {RB_LOUD}), perhaps because ships are heard in its calm windows too. The floor baseline stays near 0.37 everywhere. Second, two stations carry an offset that does not depend on events: at St Francis ({STF_CALM}) and Sea Point ({SEA_CALM}) even calm windows get sizeable predictions. They are also the two stations with the highest held-out RMSE ({STF_RMSE} and {SEA_RMSE}), so this is the model meeting backgrounds unlike any in training rather than reacting to ships.

![Figure 3. Held-out model response on real windows with nothing added (true share 0). Left: mean prediction by eventfulness decile within station. Right: calm half against the most eventful 10%, per station.](out/fig3_events.png)

### 3.3 Map

Figure 4 separates total sound from the inferred vessel contribution. The left panel is each station's median broadband level relative to the median station. Levels are not calibrated across recorders, so the 30 dB spread between the western Cape stations and Algoa Bay mixes real differences with recorder gain; it is a relative proxy only. The right panel is the share of unaltered windows in which the held-out model predicts a share above 0.2. It is not a measured vessel energy and has no ground truth. Sea Point ({FLAG_SEA}) and St Francis ({FLAG_STF}) stand out and Richards Bay ({FLAG_RB}) comes next; Durban ({FLAG_DUR}, 95% CI {FLAG_DUR_CI}), Saldanha ({FLAG_SAL}) and St Croix Island ({FLAG_STC}) are low, and the other Algoa Bay stations near zero. Given Section 3.2, the high values mark where the model is least sure about the background as much as where ships pass. Coverage differs widely by station (Table 1).

![Figure 4. Left: total sound, median broadband level per station relative to the median station (dB, uncalibrated). Right: inferred vessel-like energy, the share of unaltered 15-minute windows where the held-out model predicts more than 0.2. Stations: 1 Richards Bay, 2 Durban, 3 Cape Recife, 4 Bird Island, 5 St Croix Island, 6 Riy Banks, 7 St Francis, 9 Fish Hoek, 10 Sea Point, 13 Saldanha Bay (cross: alternative coordinate). Inset: Algoa Bay. Land: Natural Earth.](out/fig4_map.png)

### 3.4 Follow-up experiments (findings, not the submission)

The submitted run's eight-station held-out RMSE (0.165) is far from the public leaderboard RMSE (0.271). Since the test additions are real recorded passages (VTUAD clips from the Strait of Georgia), we tested whether real recordings close the gap.

**v3, real ship passages.** We built 464 ship passages and 349 ship-free stretches from 21 NOAA SanctSound sites (external public data, Section 5), reduced to the same minute bands, and trained on half real, half simulated additions. A validation that held out South African stations and SanctSound sites together said this would help on real passages (Table 3). The leaderboard said the opposite. The cause was false alarms: on the most eventful 10% of unaltered windows at Durban and St Francis, the half-real model predicted 0.40 against 0.20 for the simulated-only model. Real ship recordings look like the stations' own ships, so the model learned to count those too. Our earlier validation measured only how well added passages were sized, never false alarms.

**v4, more empty examples on eventful windows.** Keeping simulated passages, we gave the 20% most eventful backgrounds a 70% chance of having nothing added (20% elsewhere). In a four-fold false-alarm check this cut the mean prediction on the most eventful unaltered windows from 0.074 to 0.040 at unchanged accuracy. Publicly it scored 0.721, below v2. With about 450 public windows, a bootstrap gives a standard deviation of about 0.005 for the difference between two close models, so the 0.008 gap is mostly chance; v4 also predicts lower shares on the loudest test windows, which may contain real large additions.

**v5, ten stations.** After the submissions we retrained the v2 configuration on all ten stations (5,307 rounds). Its test predictions run about a fifth lower (mean 0.219 against 0.273, correlation 0.92); with no public score yet, the eight-station model remains the final pick.

Table 3. The three submitted versions (all trained on eight stations). v2 and v4 columns come from the same four-fold false-alarm check (`exp_v4.py`); v3's local RMSEs come from the earlier check that also held out SanctSound sites (`exp_real.py`). False alarms: mean prediction on the most eventful 10% of unaltered held-out windows. Public scores come from the challenge's test set, whose additions are recorded passages mixed into real backgrounds (public part, about 30% of the test windows).
| Version | Training additions | Held-out RMSE, simulated | Held-out RMSE, real SanctSound | False alarms, eventful windows | Public score |
| v2 (submitted, final pick) | simulated | 0.168 | 0.230 | 0.074 | **0.729** |
| v3 | half real SanctSound | 0.191 | 0.178 | 0.40 at Durban and St Francis (v2: 0.20) | 0.711 |
| v4 | simulated, eventful windows mostly empty | 0.169 | 0.249 | 0.040 | 0.721 |

## 4. Interpretation and limitations

The acoustic evidence supports a clear but narrow claim. In one-minute band levels, an added passage leaves a spectral and temporal signature (a rise and fall coherent across bands, with a ship-like spectral slope) that a model can size on unseen stations far better than an energy-above-floor rule. That signature is also what the stations' own ships produce, and the target asks us to ignore those; and a station whose background looks unlike any training station can be read as a passage too. Every gain we tried on one side cost us on the other: real recordings sized added ships better and flagged native ships more; teaching the model to ignore eventful windows reduced false alarms but also its predictions on loud real additions.

Limitations: (1) all labels are synthetic, and the passage generator's spectra and time profiles differ from the test's recorded clips; the family-shift ablation suggests a mismatch in source type alone costs about 0.01, while the leaderboard gap is about 0.1. (2) The prior on the share (25% zero, uniform otherwise) is an assumption; the test distribution is not published. (3) The submitted model never saw Richards Bay, the busiest port, or St Croix Island; both enter only the held-out numbers here. Coverage is uneven (244 to 4,000 windows per station). (4) Band levels are uncalibrated across recorders and the export clocks were not checked against UTC, so the map's left panel is relative and AIS could not be used safely. (5) The public leaderboard has about 450 windows, so differences below about 0.01 are not meaningful, and we chose the final submission on the first public score rather than on further leaderboard probing. (6) There is no independent ground truth for the native ships in Section 3.2: eventfulness is an acoustic proxy, not a confirmed vessel.

## 5. Reproducibility

Code: `github.com/coldrazer/underwater` (Python 3, numpy, pandas, scikit-learn, LightGBM 4.7.0; seed 20261205). The code does not include the competition data, which comes from the challenge page. `train.py --acoustics <folder> --folds 4` trains the submitted model (eight stations) or v5 (ten) and writes `metrics.json`; `predict.py` writes the submission; `writeup/analysis.py` and `writeup/figures.py` regenerate every number and figure here from the training data alone; `exp_real.py` and `exp_v4.py` reproduce Table 3's local columns. Training the submitted model took 829 s on 4 CPU threads (x86_64) with 2.1 GB peak memory; the two models total 34 MB. The ten-station check with inner folds takes about {CV_MIN} minutes. Inference is per window and needs no test statistics.

**External data and tools.** NOAA SanctSound (Sanctuary Soundscape Monitoring Project) passive acoustic recordings and ship-detection tables, public US-government data from the NOAA/NCEI archive (`gs://noaa-passive-bioacoustic/sanctsound`), used only for the v3 experiment and not in the submitted model; we used derived one-minute band power only. Natural Earth land outlines (public domain), for Figure 4 only. No pretrained models.

## References and supplementary material

- Ke, G. et al. (2017). LightGBM: a highly efficient gradient boosting decision tree. *NeurIPS 30*.
- Wales, S. C. and Heitmeyer, R. M. (2002). An ensemble source spectra model for merchant ship-radiated noise. *J. Acoust. Soc. Am.* 111(3), 1211–1231.
- Thorp, W. H. (1967). Analytic description of the low-frequency attenuation coefficient. *J. Acoust. Soc. Am.* 42(1), 270.
- Domingos, L., Skelton, P. and Santos, P. (2022). VTUAD: Vessel Type Underwater Acoustic Data. IEEE DataPort, doi:10.21227/msg0-ag12 (source of the test additions, per the challenge description; not used by us).
- NOAA Office of National Marine Sanctuaries and US Navy. SanctSound: Sanctuary Soundscape Monitoring Project, passive acoustic data and ship detections. NOAA National Centers for Environmental Information.
- Supplementary: `writeup/out/stats.json` (all numbers in Section 3), `artifacts/exp_real.json`, `artifacts/exp_v4.json`, and the repository README.
