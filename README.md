# TitikApi — 7-day wildfire forecasts for Sumatra & Kalimantan

*Titik api* is Indonesian for "hotspot". TitikApi forecasts, for every ~11 km land cell in Sumatra
and Kalimantan, the probability that a fire is detected there on each of the next 7 days, using
public satellite fire detections, weather reanalysis, ECMWF weather forecasts and land-cover maps.

Indonesia's peatland fires cause regional haze crises in El Niño years (2015, 2019, 2023, and
again in 2026). Fire agencies patrol with limited people. The question this project answers is
practical: **if patrols could cover only 5% of the region each day, where should they go?**

> **Live:** [titikapi.vercel.app](https://titikapi.vercel.app) shows today's forecast map, updated every day at 19:00 WIB by a GitHub Action. Forecasts, scores and models are public on Hugging Face ([forecasts](https://huggingface.co/datasets/Alb138/titikapi-live), [models](https://huggingface.co/Alb138/titikapi-model)).

![Forecast issued 14 September 2026 vs fires observed](docs/figures/res_example_2026-09-14.png)

## Results

Test period **January 2023 – October 2026**, never used for training, tuning or model choice.
The final model was picked *before* looking at the test set (best validation score, 2021–22).

| Model | PR-AUC, day 1 | PR-AUC, day 7 | Riskiest 5% of the map catches… (day 1) | …new fires, day 1 / day 7 |
|---|---|---|---|---|
| Climatology (cell's historical fire rate for the month) | 0.110 | 0.109 | 25% | 12% / 14% |
| Persistence (carry today's fire state forward) | 0.258 | 0.167 | 37% | 2% / 3% |
| LightGBM, 42 per-cell features | 0.358 | 0.230 | 42% | 14% / 12% |
| U-Net ensemble | 0.356 | **0.244** | 42% | **16% / 15%** |
| **Final model** (U-Net ensemble + LightGBM) | **0.363** | 0.242 | 42% | 15% / 14% |

Labels exclude **persistent industrial heat** (gas flares, coal mines, smelters: ~550 m spots that
show up in 9+ calendar months and 24+ months overall; 976 of them). FIRMS labels many of these as
vegetation fires, and they are easy, repeated "hits" that inflated the first version's scores by
~0.002 PR-AUC. The 68 grid cells dominated by them are greyed out on the map.

*New fires* are fires in cells with no fire in the previous 14 days; persistence cannot predict them.

**How to read PR-AUC here.** Only 1.3% of land cells burn on a given day, so a random guess scores
0.013. The final model scores **28× random at day 1 and 19× at day 7**. (Its ROC-AUC is 0.93 / 0.91,
but ROC-AUC is flattered by the 98.7% easy no-fire cells, so it isn't the headline.) Even two
satellites carrying the same instrument ~50 minutes apart agree on only 27–52% of fire cell-days
(see below), so no forecast can come close to 1.

![Skill by lead day](docs/figures/res_skill_by_lead.png)

### What the experiments showed

1. **Validated as deployed**: replaying the 2026 fire season with the live inputs (NOAA-20 fires,
   real-time ECMWF weather) gives the same skill as the test (see below).
2. **Large, consistent gains over the baselines**: ~40% higher PR-AUC than persistence at both
   day 1 and day 7 over the test period, and ahead of persistence in every test year.
3. **Deep learning earns its place at longer leads and on new fires, not at day 1.** LightGBM with
   hand-built neighbourhood features ties the U-Net next-day; from day 2 on the U-Net is ahead, and
   it is the only model that beats climatology on new fires at every lead (LightGBM falls below
   it from day 3). Averaging the two gives the best overall model.
4. **Overfitting fixed, ceiling unchanged.** Random-crop augmentation and stronger regularisation
   stopped the U-Net from overfitting after 5 epochs, but did not raise its best score, and a 4×
   smaller U-Net scores the same. The limit is the information in the inputs, not model size.
5. **New fires a week ahead are only marginally predictable** from past weather and fire history
   (U-Net 14.3% vs climatology 13.9%). Most are set by people clearing land. **A weather forecast
   for the week ahead is what moves this**: +38% PR-AUC on new fires at day 7 with real ECMWF
   forecasts (below), the largest gain in the project.
6. **The probabilities are calibrated** (recalibrated on the validation years), with
   under-forecasting in fire-heavy seasons, which the live system now corrects (below).

![New fires by lead day](docs/figures/res_new_fires_by_lead.png)

### What drives the forecasts

Group permutation importance (`titikapi explain`): scramble one input group and measure the drop in
PR-AUC. Recent fire history dominates day 1 for both models. **At day 7 the U-Net relies on
rainfall memory** (scrambling it costs a quarter of its day-7 score), while LightGBM barely uses
rain and leans on the fire climatology instead. The deep model has learned the physical signal
behind its edge at longer leads: weeks without rain make land burnable.

![Which inputs each model relies on](docs/figures/res_importance.png)

### Forecast weather, tested on real forecasts

The models above see weather only up to the issue day. Rain or a dry spell in the coming week
should matter, but training on archived forecasts needs years of them. So the models are trained
on the weather that **actually happened** in the following week (ERA5: "perfect prognosis", an
upper bound), then tested on the **real ECMWF IFS forecasts available on each issue day** (00 UTC
open data, archived since March 2024, processed exactly as the live job does). The gap between
the two is the cost of forecast error. 2024 was used to decide; 2025–Oct 2026 was not looked at
until then:

| Final model, S-NPP, test 2025 – Oct 2026 | PR-AUC day 1 / 7 | New fires PR-AUC day 1 / 7 | Riskiest 5% catches, day 7 |
|---|---|---|---|
| No forecast weather | 0.417 / 0.313 | 0.053 / 0.066 | 33.0% |
| **+ real ECMWF forecasts** | **0.434 / 0.347** | **0.067 / 0.091** | **34.8%** |
| + the weather that happened (upper bound) | 0.434 / 0.367 | 0.064 / 0.108 | 36.7% |

**60–80% of the possible gain survives forecast error**, and it grows with lead time, where
today's weather says least. Fine-tuned on NOAA-20 (as below) and compared with the previous live
models in the live setup (NOAA-20 fires, real ECMWF forecasts), on 2025, a quiet year in which the
weather decides more:

| NOAA-20 + ECMWF IFS, 2025 | PR-AUC day 1 / 7 | New fires PR-AUC day 1 / 7 | Riskiest 5% catches, day 7 |
|---|---|---|---|
| Previous live models | 0.183 / 0.073 | 0.067 / 0.066 | 33.2% |
| **Live since 11 Dec 2026** | **0.212 / 0.134** | **0.086 / 0.111** | **36.7%** |

### Validated as deployed

(Replay of the previous live models, before forecast weather.) Live forecasts run on different inputs from the test: **NOAA-20** fire detections and **ECMWF IFS**
real-time weather instead of ERA5 reanalysis. `titikapi live-replay` replays the deployed code day by
day through the 2026 El Niño fire season (1 Aug – 24 Oct, 85 forecasts) using only those inputs:

| Same 85 issue days | PR-AUC day 1 | PR-AUC day 7 | Riskiest 5% catches (day 1 / 7) |
|---|---|---|---|
| As tested: S-NPP fires + ERA5 weather | 0.561 | 0.422 | 40% / 33% |
| **As deployed: NOAA-20 + ECMWF IFS** | **0.573** | **0.428** | **40% / 33%** |
| Persistence (NOAA-20) | 0.473 | 0.361 | 35% / 28% |

Real-time weather costs nothing measurable. One honest finding: about 8% of land cells burned per
day in that season, far more than in the wet 2021–22 years used for calibration, so **probabilities
were conservative** (forecasts averaging 50% verified 60% of the time at day 1). The ranking was
unaffected.

**Season-aware calibration.** The live system refits the calibration every day on the last 60 days
of forecasts whose outcomes are known (never looking ahead; it waits for 14 settled days before
replacing the fixed calibration). On the test years, for cells forecast at 30%+, the fixed
calibration said 47% when 58% burned; rolling calibration says 49% when 50% burned. Rankings are
unchanged by design. Because the problem was found on test data, the real verdict comes from live
forecasts: the archive keeps both versions and the scorecard compares their Brier scores.

### The satellite retired mid-project

The training labels come from VIIRS on **Suomi NPP**, which stopped delivering data on
**2 November 2026**. NOAA-20 carries the same instrument. Over 2019–2025 it sees a similar amount of
fire (1–16% more, by year), but the two agree on only 27–52% of individual fire cell-days.
Re-scoring the trained models with NOAA-20 fire history as input *and* NOAA-20 fires as the target
(2023–25) costs **~5% PR-AUC at day 1 and ~0% at day 7** (`titikapi sensor-transfer`).

The live models are then **fine-tuned on NOAA-20** (2019–20, low learning rate) and recalibrated
on NOAA-20 2021–22. The gain is small but consistent, largest on new fires a week ahead:

| NOAA-20, test 2023–25 | PR-AUC day 1 / 7 | New fires PR-AUC day 1 / 7 | Riskiest 5% catches, day 7 |
|---|---|---|---|
| Trained on S-NPP only | 0.237 / 0.130 | 0.053 / 0.049 | 34.0% |
| **Fine-tuned on NOAA-20** (live) | **0.239 / 0.135** | **0.055 / 0.056** | **34.6%** |

Validation improved only marginally and peaked after one epoch: the models already transfer well,
so a light touch is all that helps.

## How it works

| | |
|---|---|
| **Target** | NASA FIRMS VIIRS 375 m active fires (nominal/high confidence, vegetation fires), on a 0.1° grid, by local solar day |
| **Inputs at issue day *t*** | 14 days of fire history (+ counts, FRP, days since fire) · ERA5 weather at 13:00 WIB and noon-to-noon rain · ECMWF IFS forecast for days 1–7 (temperature, humidity, wind, rain; the weather that happened during training) · Canadian Fire Weather Index codes (xclim) · 7–90-day rain memory · peat fraction (PEATMAP) · elevation (Copernicus DEM) · tree cover and *prior-year* forest loss (Hansen GFC) · fire climatology (training years only) · season · ENSO index lagged to what was known at *t* |
| **Models** | Persistence and climatology baselines · LightGBM, one model per lead day · U-Net (GroupNorm, depth 4) predicting 7 lead-day maps at once, weather resampled from 0.25° inside the network · ensembles of calibrated probabilities |
| **Evaluation** | Train 2012–2020 · validate 2021–22 (early stopping, Platt calibration, model choice) · test 2023 – Oct 2026 · PR-AUC, Brier, top-5% coverage, reliability · all metrics also on new ignitions |
| **Leakage guards** | Tests check that inputs at *t* use only data up to *t*, that forest loss only counts years before the issue year, and that climatology uses training days only |
| **Compute** | Data prep on a laptop; training on free Kaggle T4 GPUs (`scripts/kaggle_build.py` uploads the inputs once and runs any command remotely) |

Notebooks: [`01_eda_fire.ipynb`](notebooks/01_eda_fire.ipynb) (what the target looks like) ·
[`02_results.ipynb`](notebooks/02_results.ipynb) (everything above, with per-year results and
calibration).

## Limitations

* **Imperfect labels:** VIIRS misses fires under cloud and between overpasses.
* **Calibration needs a few weeks of live outcomes** before the rolling refit takes over.
* **Near-real-time fire data has no fire-type flag** (Aug–Oct 2026 S-NPP labels; all live NOAA-20
  inputs). Detections at locations the science-quality record flags as gas flares, volcanoes or
  offshore platforms are removed. On held-out 2025 data that filter catches 97% of those and
  wrongly drops 3% of vegetation fires.
* **Forecast-weather models learn from the weather that happened**, not from forecasts, and only
  ~1.7 years of archived open-data forecasts exist to test them, so that test is shorter than the
  main one. Training on archived forecasts (reforecasts) would close part of the remaining gap.
* **Human ignitions** (land clearing) are not observed by any input.

## Reproduce

```bash
uv sync
uv run titikapi build-static                      # provinces, peat, elevation, forest
uv run titikapi build-fire --end-year 2026 --last-day 2026-10-31   # needs FIRMS_MAP_KEY for 2026
uv run titikapi download-era5                     # needs a Copernicus CDS account (~/.cdsapirc)
uv run titikapi build-weather && uv run titikapi build-arrays
uv run titikapi evaluate-baselines
uv run titikapi train --name unet_reg --epochs 12 --dropout 0.2 --weight-decay 0.05
uv run titikapi evaluate-model --name unet_reg    # likewise for the other runs
uv run titikapi train-lgbm
uv run titikapi evaluate-ensemble --name ens_unet --members unet_reg unet_crop unet_crop16
uv run titikapi evaluate-ensemble --name ens_mix --members ens_unet lgbm
uv run titikapi sensor-transfer                   # S-NPP vs NOAA-20
uv run titikapi explain                           # group permutation importance
bash scripts/kaggle_future_weather.sh             # forecast-week models + test on archived IFS forecasts
bash scripts/kaggle_fw_n20.sh                     # their NOAA-20 fine-tune (the live models)
uv run titikapi live-bootstrap                    # model bundle + ERA5-seeded weather state
uv run titikapi live-replay                       # backtest the deployed pipeline
uv run titikapi live-daily --local                # one daily forecast (the GitHub Action runs this)
uv run pytest
```

## Data sources

NASA FIRMS VIIRS active fires (S-NPP, NOAA-20) · ERA5 reanalysis, Copernicus Climate Change
Service · ECMWF open data (CC BY 4.0) · PEATMAP (Xu et al. 2018) · Hansen/UMD/Google/USGS/NASA
Global Forest Change v1.13 (CC BY 4.0) · Copernicus DEM GLO-90 · NOAA CPC Oceanic Niño Index ·
geoBoundaries (CC BY 4.0).
