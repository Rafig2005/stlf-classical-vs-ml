# Short-term electricity consumption forecasting: classical vs. machine learning methods

Code for the master thesis *Comparison of Classical and Machine Learning Methods for
Short-Term Electricity Consumption Forecasting* (Rafig Aliyev, KTmfu-26, VILNIUS TECH,
Faculty of Electronics; supervisor Assoc. Prof. Nerijus Paulauskas).

The current stage (Stage 1) contains the baseline experiment from Section 4.4 of the
Stage 1 report: day-ahead hourly forecasts for one household with three reference methods.

| Baseline | Forecast for hour h of day D |
| --- | --- |
| Naive (persistence) | last observed value of day D-1 |
| Seasonal naive, 24 h | same hour one day earlier |
| Seasonal naive, 168 h | same hour one week earlier |

## How to run

```bash
pip install -r requirements.txt
python baselines_starter.py data/household_power_consumption.txt
```

Download the dataset first, as described in [data/README.md](data/README.md).
The run takes a few seconds and writes all tables to `results/`.

## What the script does

1. Reads the one-minute data and resamples it to hourly mean power (kW, equal to kWh per hour).
2. Fills gaps of up to 3 hours by linear interpolation and longer gaps with the value from one
   week earlier. Filled hours are used as forecast inputs but are never scored as actual values.
3. Uses the last 365 complete days (26 Nov 2009 to 25 Nov 2010) as the test year, with a forecast
   origin at the end of each previous day.
4. Reports MAE, RMSE, MAPE and rMAE overall and by hour, day type (French public holidays) and
   season, a paired bootstrap of daily MAE differences, a MAPE diagnosis and two robustness checks.

## Results on the test year (8,469 measured hours)

| Baseline | MAE (kWh) | RMSE (kWh) | MAPE (%) | rMAE |
| --- | --- | --- | --- | --- |
| Naive (persistence) | 0.728 | 0.999 | 85.7 | 1.25 |
| Seasonal naive, 24 h | 0.572 | 0.842 | 69.0 | 0.98 |
| Seasonal naive, 168 h | 0.583 | 0.844 | 72.8 | 1.00 |

The full tables are in [results/](results/), and `results/run_log.txt` is the complete console output.

## Files

| Path | Content |
| --- | --- |
| `baselines_starter.py` | Data loading, gap filling, baseline forecasts, metrics and analysis |
| `results/` | Output tables of the baseline experiment |
| `data/` | Place for the dataset (not included) |

Machine learning and classical models (SARIMA, exponential smoothing, random forest,
gradient boosting, neural networks) will be added in the next stages.
