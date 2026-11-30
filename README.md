# Next-Day PM2.5 Forecasting for Bangkok with Machine Learning

**2107541 Machine Learning for Environmental Application – Project 2**
Phone Thant Kyaw (6770268221), Chulalongkorn University

![Model comparison](figures/fig02_model_comparison.png)

## Environmental problem

Bangkok's dry-season PM2.5 regularly exceeds the Thai 24-h standard of 37.5 µg/m³. The Bangkok Metropolitan Administration responds with health warnings, school measures and work-from-home requests, and these need a reliable **forecast for tomorrow**. Tomorrow's pollution depends both on how polluted the air is today and on whether tomorrow's weather traps or flushes it, for example through mixing height, wind and rain.

## Dataset source

| File | Source | Content |
|---|---|---|
| `data/bkk_pm25_daily_by_station.csv` | Air4Thai (PCD and BMA stations) via the OpenAQ public archive. Cleaned in my Data Science project ([Environmental-DS-Project](https://github.com/4nDrEwOaK/Environmental-DS-Project)) | Daily PM2.5 (≥ 18 valid hours) at 16 Bangkok stations, Jul 2021 – Nov 2026 |
| `data/bkk_era5_hourly_2021_2026.csv` | ERA5 reanalysis via the Open-Meteo Historical Weather API (13.75 °N, 100.52 °E) | Hourly temperature, RH, rain, wind, boundary-layer height, pressure |
| `data/model_results.csv` | Output of the notebook | Test metrics of all models |

## Research questions

1. Which of eight ML models, compared with a persistence baseline, best forecasts tomorrow's city-wide PM2.5?
2. How well does the best model flag exceedance days (> 37.5 µg/m³)?
3. Which drivers control the forecast: recent PM2.5, mixing height, wind, rain, humidity or season?

## Methods

The code follows the course labs: Lab 4 (L05 pipelines and scaling), Lab 5 (L06 regularised regression, KNN, SVR), Lab 6 (L07 ensembles with `GridSearchCV`), L10 (permutation importance, SHAP) and Lab 10 (L11 lag and rolling features).

| Step | What was done |
|---|---|
| Preparation | City-wide daily mean from days with ≥ 4 stations. ERA5 hourly → daily, including night-time (20:00–05:00) boundary-layer height; wind as u/v vectors. Missing boundary-layer height (Jan–Jun 2024) filled with the same-month mean from other years. Continuous daily calendar, so lags are true days. |
| Feature engineering | **Target: PM2.5 at t + 1.** Lags 1, 2, 3 and 7; 7-day rolling mean (L11); today's and tomorrow's weather (tomorrow's stands in for a weather forecast); 3-day rain; month as sin/cos; day of week. 21 features, 1,081 modelling days. |
| Split | Chronological, no shuffling (L11): train Jul 2021 – Jun 2025 (711 days), test Jul 2025 – Nov 2026 (370 days, including the 2025/26 dry season). |
| Models | Persistence baseline (tomorrow = today); Linear Regression, Ridge, Lasso, KNN, SVR (with `StandardScaler` pipelines); Random Forest, Gradient Boosting, XGBoost. |
| Tuning | `GridSearchCV` with `TimeSeriesSplit(n_splits=5)` on the training period, scored by RMSE. |
| Evaluation | R², MAE, RMSE (L06); exceedance recall, precision and F1 at 37.5 µg/m³; confusion matrix. |
| Explainability | Permutation importance on the test set; SHAP beeswarm and dependence plots (TreeExplainer) (L10). |

## Main results (test set, Jul 2025 – Nov 2026)

| Model | R² | MAE | RMSE | Exceedance recall | Exceedance precision |
|---|---|---|---|---|---|
| **Gradient Boosting** | **0.828** | **3.13** | **4.16** | 0.83 | 0.62 |
| Random Forest | 0.815 | 3.24 | 4.32 | 0.83 | 0.58 |
| XGBoost | 0.808 | 3.18 | 4.40 | 0.80 | 0.58 |
| Lasso | 0.802 | 3.50 | 4.47 | 0.74 | 0.65 |
| Ridge | 0.794 | 3.41 | 4.56 | 0.86 | 0.65 |
| Linear Regression | 0.794 | 3.41 | 4.56 | 0.86 | 0.65 |
| SVR | 0.793 | 3.43 | 4.57 | 0.83 | 0.58 |
| Persistence (baseline) | 0.777 | 3.29 | 4.74 | 0.66 | 0.66 |
| KNN | 0.670 | 4.62 | 5.77 | 0.77 | 0.53 |

![Forecast](figures/fig03_best_model_forecast.png)

## Best model

**Gradient Boosting** (200 trees, learning rate 0.03, max depth 3) has the lowest test error: RMSE 4.16 µg/m³, **12% lower than persistence**, with R² 0.83.
- **Exceedance days:** it caught 29 of the 35 days above 37.5 µg/m³ in the test period (recall 0.83, against 0.66 for persistence), with 18 false alarms.
- **Choice of model:** within the training period, Lasso had the lowest cross-validation RMSE. The top seven models are within 0.4 µg/m³ of each other, so the choice among them matters less than beating persistence.

## Feature importance

![SHAP](figures/fig05_shap_beeswarm.png)

- **Today's PM2.5 (Lag_1) dominates.** Shuffling it raises RMSE by 6.2 µg/m³. Past-PM2.5 features carry 54% of the mean |SHAP|, against 43% for weather and 3% for calendar.
- **Tomorrow's night-time mixing height is the most important weather driver.** A shallow layer (< 100 m) adds about +2 to +3 µg/m³; a deep layer (> 400 m) subtracts about 2 µg/m³.
- **Humidity and rain lower tomorrow's PM2.5**, through wet removal and cleaner monsoon air. Tomorrow's east–west wind component also matters.

![Dependence](figures/fig06_shap_dependence.png)

## Environmental interpretation

- **Pollution persists.** Bangkok's PM2.5 changes slowly from day to day: today's level carries over, so persistence is a strong baseline (R² 0.78).
- **Weather adds the gain.** ML adds value by reading tomorrow's weather: when the night-time mixing layer collapses and the air is dry and calm, the model raises the forecast before the observations do. This is why recall of exceedance days improves from 66% to 83%, which matters for early health warnings.
- **Practical use.** A model like this, fed with a numerical weather forecast, could support the BMA's 7-day air-quality warnings and school dust-free-room decisions. Its false-alarm rate (about 4 in 10 warnings) is acceptable for a precautionary health message.

**Limitations.**
- Tomorrow's weather comes from ERA5 reanalysis (a perfect forecast); an operational forecast would add error.
- The test period has only 35 exceedance days.
- There are no fire-hotspot or emission features, and the data are city-wide averages from an archive with gaps.

## Repository structure

```
Environmental-ML-Project/
├── README.md
├── data/
├── notebooks/
│   └── ML_analysis.ipynb
├── figures/
└── requirements.txt
```

## How to run

```bash
pip install -r requirements.txt
cd notebooks
jupyter notebook ML_analysis.ipynb
```
