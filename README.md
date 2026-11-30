# Day-ahead PV power forecasting with XGBoost


## Abstract

This report evaluates **XGBoost** for day-ahead forecasting of the hourly AC power of the `power_cittadella` PV plant from numerical weather prediction (NWP) inputs. Four input-feature scenarios (F0–F3) and up to three experiment variants were tested with the same data split, grid search and metrics as the other 16 models of the benchmark. In the main 24-hour setting, the scenario selected on the validation set (**F3**) reaches a test nRMSE of **8.01 %** (R² = 0.855) and **5.75 %** on the external 2026 test. This places XGBoost **6 of 17** on the test set and **5 of 17** on the 2026 test.

## 1. Introduction

Accurate day-ahead forecasts of PV power are needed for scheduling, energy trading and grid operation. The forecast has to be made from weather forecasts only, since measured irradiance of the next day is not available. This benchmark compares classical regression, tree ensembles and modern sequence models under identical conditions, so that differences in error can be attributed to the model rather than to the data or the tuning procedure. This report covers **XGBoost**.

## 2. Model

Gradient-boosted trees (`xgboost.XGBRegressor`, `tree_method='hist'`, `objective='reg:squarederror'`). `multi_strategy='multi_output_tree'` is used, so a single model predicts the whole daily profile: every tree is shared by all hours and each leaf holds one value per hour (requires XGBoost ≥ 2.0).

One sample is one complete day: the standardised hourly features are flattened into a single vector and the model outputs the whole daily power profile.

## 3. Experimental setup

**Data.** Hourly measurements of the plant and NWP forecasts, October 2022 – December 2025 for development, plus 1 Jan – 5 Feb 2026 (35 days) as an external temporal test that is never used for training or model selection. Quality control removes days with more than 2 missing daylight hours, interpolates short gaps, clips negative physical values and sets night-time power to zero.

**Split.** Inside every month the days are randomly divided (seed 42) into 80 % training (861 days), 10 % validation (97 days) and 10 % test (135 days). Inputs and target are standardised with statistics of the training set only.

**Input scenarios.**

| Scenario | Inputs |
|---|---|
| F0 | forecast plane-of-array irradiance (`G_tilted_HDKR_forecast`), forecast temperature (`temp_fore`) |
| F1 | F0 + sun elevation and azimuth |
| F2 | F0 + total, low, medium and high cloud cover |
| F3 | F0 + sun position + cloud cover |

**Variants.** *24-hour*: the full day is the input and output sequence, night predictions are set to zero. *16-hour*: only 05:00–20:00 UTC is modelled. *Historical irradiance*: training and validation use the measured plane-of-array irradiance instead of the forecast one, while the test uses the forecast (real day-ahead conditions).

**Training.** Exhaustive grid search on the validation set, selection by lowest validation RMSE, then retraining on the training set with seed 42. Grid (108 configurations per scenario): `n_estimators` [100, 300, 500]; `learning_rate` [0.01, 0.05, 0.1]; `max_depth` [4, 6, 8]; `subsample` [0.8, 1.0]; `colsample_bytree` [0.8, 1.0].

**Metrics.** RMSE, MAE and MBE are normalised by the nominal power (605) and reported as nRMSE, nMAE and nMBE in %. R² and MASE (MAE relative to one-step persistence) are also given. All metrics are computed on daylight hours 05:00–20:00 UTC.

## 4. Results

### 4.1 Main results (24-hour variant)

| Scenario | Val nRMSE | Test nRMSE | Test nMAE | Test nMBE | Test R² | Test MASE | 2026 nRMSE | 2026 nMAE | 2026 R² |
|---|---|---|---|---|---|---|---|---|---|
| F0 | 7.69 | 8.12 | 4.64 | 0.65 | 0.851 | 0.708 | 5.57 | 2.70 | 0.811 |
| F1 | 7.69 | 8.18 | 4.62 | 0.62 | 0.849 | 0.705 | 5.43 | 2.62 | 0.820 |
| F2 | 7.42 | 7.98 | 4.32 | 0.76 | 0.856 | 0.659 | 5.75 | 2.52 | 0.799 |
| **F3** | 7.39 | 8.01 | 4.31 | 0.70 | 0.855 | 0.657 | 5.75 | 2.50 | 0.799 |

*Errors in % of nominal power. Bold: scenario selected on the validation set.*

Selected hyperparameters: **F0** colsample_bytree=0.8, learning_rate=0.01, max_depth=4, n_estimators=300, subsample=0.8; **F1** colsample_bytree=0.8, learning_rate=0.01, max_depth=4, n_estimators=300, subsample=0.8; **F2** colsample_bytree=0.8, learning_rate=0.01, max_depth=6, n_estimators=500, subsample=0.8; **F3** colsample_bytree=0.8, learning_rate=0.01, max_depth=8, n_estimators=500, subsample=0.8.

### 4.2 Effect of the input features

Compared with F0, adding the sun position (F1) gives a deterioration of 0.06 percentage points (pp) on the test set, adding cloud cover (F2) gives an improvement of 0.14 percentage points (pp), and adding both (F3) gives an improvement of 0.11 percentage points (pp). The four scenarios lie within 0.20 pp of each other, so the forecast irradiance and temperature already carry most of the information. The best test scenario is **F2** and the best 2026 scenario is **F1**, which shows that the ranking of the scenarios is not stable across test periods.

### 4.3 Comparison of the variants

| Variant | Scenario (selected on validation) | Val nRMSE | Test nRMSE | Test R² | 2026 nRMSE |
|---|---|---|---|---|---|
| 24-hour | F3 | 7.39 | 8.01 | 0.855 | 5.75 |
| 16-hour (daylight only) | results not available | – | – | – | – |
| Historical irradiance | F1 | 3.03 | 11.30 | 0.712 | 6.81 |

Training on measured irradiance gives a much lower validation error (3.03 %) but a higher test error (11.30 %, +3.29 pp versus the 24-hour variant). The model learns the relation between *measured* irradiance and power, and does not learn to correct the errors of the irradiance forecast that it receives at test time. Training on forecast inputs is therefore the better choice for day-ahead use.


## 5. Conclusions

- The choice of input scenario has a small effect (0.20 pp between the best and the worst scenario): forecast irradiance and temperature are the dominant inputs.
- Training on measured instead of forecast irradiance increases the day-ahead error, so the model should be trained on forecast inputs.
- The full grid search for one scenario took about 15 min (CPU).

> **Note:** 16-hour results are not available for this model; results of the MAE-selection variant (`*_mae.py`) are not included; the Monte Carlo script is available but its results are not included.
