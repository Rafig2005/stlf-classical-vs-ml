"""
Starter script for the first baseline experiment (Section 4.4 of the Stage 1 report).

What it does
------------
1. Reads the UCI "Individual household electric power consumption" file.
2. Aggregates it to hourly mean power (kW). Hourly mean kW equals hourly energy in kWh.
3. Fills short gaps, flags every filled hour.
4. Runs three baselines with a daily rolling origin over the last 365 days:
     - naive (persistence): the last value known at the origin (23:00 of day D-1)
     - seasonal naive 24 h: the same hour on the previous day
     - seasonal naive 168 h: the same hour one week earlier
5. Prints MAE, RMSE, MAPE and rMAE overall and by hour, day type and season,
   and saves the tables as CSV files in ./results
6. Also writes the dataset description (Section 3.3), a MAPE diagnosis, a paired
   bootstrap of daily MAE differences and two robustness checks.

Filled hours are used as forecast inputs but are never scored as actual values.

How to run
----------
    pip install pandas numpy
    pip install holidays        # optional, adds public holidays to the day-type split
    python baselines_starter.py path/to/household_power_consumption.txt

Data: Hebrail, G. & Berard, A. (2006). Individual household electric power
consumption. UCI Machine Learning Repository. https://doi.org/10.24432/C58K54
(CC BY 4.0). Download the zip from the UCI page and unzip it.

Read the code before you use the numbers. Every line is simple on purpose, so you
can explain it to your supervisor.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

TEST_DAYS = 365          # length of the test period
MAX_FILL_HOURS = 3       # linear interpolation only for gaps up to this length
HOURS_PER_WEEK = 168
OUT_DIR = Path("results")


# ----------------------------------------------------------------------------
# 1. Load and aggregate
# ----------------------------------------------------------------------------
def longest_run(mask: pd.Series) -> int:
    """Length of the longest run of True values in a boolean series."""
    if not mask.any():
        return 0
    groups = (mask != mask.shift()).cumsum()
    return int(mask.groupby(groups).sum().max())


def load_hourly(path: str, stats: dict) -> pd.DataFrame:
    """Return a DataFrame with columns: y (kW) and imputed (bool), hourly index.

    Also fills `stats` with the dataset description used in Section 3.3.
    """
    raw = pd.read_csv(
        path,
        sep=";",
        na_values=["?", ""],
        low_memory=False,
        usecols=["Date", "Time", "Global_active_power"],
    )
    ts = pd.to_datetime(raw["Date"] + " " + raw["Time"], format="%d/%m/%Y %H:%M:%S")
    series = pd.Series(
        pd.to_numeric(raw["Global_active_power"], errors="coerce").values,
        index=ts,
        name="y",
    ).sort_index()
    n_duplicates = int(series.index.duplicated().sum())
    series = series[~series.index.duplicated(keep="first")]

    # Raw (one-minute) description, to compare with the UCI documentation
    full_minutes = pd.date_range(series.index.min(), series.index.max(), freq="1min")
    stats["raw_rows"] = len(raw)
    stats["raw_first_timestamp"] = str(series.index.min())
    stats["raw_last_timestamp"] = str(series.index.max())
    stats["raw_duplicate_timestamps"] = n_duplicates
    stats["raw_minutes_absent_from_file"] = int(len(full_minutes) - len(series))
    stats["raw_rows_without_measurement"] = int(series.isna().sum())
    stats["raw_share_without_measurement_%"] = round(100 * series.isna().mean(), 3)

    # Hourly mean power. An hour is missing only if all of its minute values are missing.
    hourly = series.resample("60min").mean()
    hourly = hourly.asfreq("60min")

    # Hourly description (before any filling)
    stats["hourly_observations"] = len(hourly)
    stats["hourly_missing"] = int(hourly.isna().sum())
    stats["hourly_missing_%"] = round(100 * hourly.isna().mean(), 3)
    stats["longest_gap_hours"] = longest_run(hourly.isna())
    gaps = hourly.isna()
    if gaps.any():
        run_id = (gaps != gaps.shift()).cumsum()
        run_len = gaps.groupby(run_id).transform("sum")
        longest_start = hourly.index[(gaps & (run_len == stats["longest_gap_hours"]))][0]
        stats["longest_gap_start"] = str(longest_start)
    stats["gaps_longer_than_3h"] = int(
        (gaps.groupby((gaps != gaps.shift()).cumsum()).sum() > MAX_FILL_HOURS).sum()
    )
    valid = hourly.dropna()
    stats["mean_kWh"] = round(valid.mean(), 3)
    stats["median_kWh"] = round(valid.median(), 3)
    stats["std_kWh"] = round(valid.std(), 3)
    stats["min_kWh"] = round(valid.min(), 3)
    stats["max_kWh"] = round(valid.max(), 3)
    stats["max_hour"] = str(valid.idxmax())
    stats["share_hours_below_0.3kWh_%"] = round(100 * (valid < 0.3).mean(), 2)
    stats["share_hours_below_0.05kWh_%"] = round(100 * (valid <= 0.05).mean(), 3)
    # autocorr on the full hourly index (with gaps as NaN) keeps lags in real hours
    stats["lag24_autocorrelation"] = round(hourly.autocorr(24), 3)
    stats["lag168_autocorrelation"] = round(hourly.autocorr(168), 3)

    missing_before = hourly.isna()
    # Short gaps: linear interpolation (uses values on both sides, applied to the
    # whole series; acceptable for a first exploration, revisit for the final pipeline).
    filled = hourly.interpolate(limit=MAX_FILL_HOURS, limit_area="inside")
    # Longer gaps: copy the value from one week earlier (a past value only).
    still_missing = filled.isna()
    filled = filled.where(~still_missing, hourly.shift(HOURS_PER_WEEK))
    imputed = missing_before & filled.notna()

    out = pd.DataFrame({"y": filled, "imputed": imputed})
    stats["hours_still_missing_after_filling"] = int(out["y"].isna().sum())
    stats["hours_imputed"] = int(imputed.sum())
    print("=== Dataset description (Section 3.3) ===")
    for k, v in stats.items():
        print(f"{k:38s} {v}")
    return out


# ----------------------------------------------------------------------------
# 2. Baseline forecasts for every hour of every test day
# ----------------------------------------------------------------------------
def build_forecasts(df: pd.DataFrame) -> pd.DataFrame:
    """Add forecast columns. Each forecast uses only information known at 23:00 of D-1."""
    y = df["y"]
    day = df.index.normalize()

    # Naive: value at 23:00 of the previous day, repeated for all 24 hours of day D.
    last_of_day = y.groupby(day).last()
    df["naive"] = last_of_day.shift(1).reindex(day).values

    # Seasonal naive: same hour one day / one week earlier.
    df["snaive_24"] = y.shift(24)
    df["snaive_168"] = y.shift(HOURS_PER_WEEK)
    return df


# ----------------------------------------------------------------------------
# 3. Metrics
# ----------------------------------------------------------------------------
def metrics(actual: pd.Series, forecast: pd.Series) -> dict:
    ok = actual.notna() & forecast.notna()
    a, f = actual[ok].values, forecast[ok].values
    err = a - f
    nonzero = a > 0.05  # kW; MAPE is meaningless for values near zero
    mape = np.mean(np.abs(err[nonzero] / a[nonzero])) * 100 if nonzero.any() else np.nan
    return {
        "n_hours": int(ok.sum()),
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "MAPE_%": float(mape),
        "share_low_values": float(1 - nonzero.mean()),
    }


def summary_table(test: pd.DataFrame, models: list) -> pd.DataFrame:
    rows = {m: metrics(test["y"], test[m]) for m in models}
    table = pd.DataFrame(rows).T
    ref = table.loc["snaive_168", "MAE"]
    table["rMAE"] = table["MAE"] / ref
    return table


def breakdown(test: pd.DataFrame, models: list, by, name: str) -> pd.DataFrame:
    out = []
    for key, part in test.groupby(by):
        for m in models:
            r = metrics(part["y"], part[m])
            out.append({name: key, "model": m, "MAE": r["MAE"], "RMSE": r["RMSE"]})
    return pd.DataFrame(out).pivot(index=name, columns="model", values="MAE")


def season_of(month: int) -> str:
    # Meteorological seasons, as in Vasulkar et al. (2026)
    if month in (12, 1, 2):
        return "winter"
    if month in (3, 4, 5):
        return "spring"
    if month in (6, 7, 8):
        return "summer"
    return "autumn"


def day_type(index: pd.DatetimeIndex) -> pd.Series:
    types = pd.Series("working day", index=index)
    types[index.dayofweek >= 5] = "weekend"
    try:
        import holidays

        years = sorted(set(index.year))
        fr_holidays = holidays.country_holidays("FR", years=years)
        is_holiday = pd.Series([d.date() in fr_holidays for d in index], index=index)
        types[is_holiday] = "holiday"
    except Exception:
        print("Note: package 'holidays' not available; day types are working day / weekend only.")
    return types


# ----------------------------------------------------------------------------
# 4. Main
# ----------------------------------------------------------------------------
def main(path: str) -> None:
    OUT_DIR.mkdir(exist_ok=True)
    stats = {}
    df = load_hourly(path, stats)
    pd.Series(stats, name="value").to_csv(OUT_DIR / "dataset_stats.csv", header=True)
    df = build_forecasts(df)

    # The test period ends with the last COMPLETE day in the file (the UCI file stops at
    # 21:02 on its last day, so that day is left out).
    last_hour = df.index.max()
    end = last_hour.normalize() + pd.Timedelta(days=1)  # first hour after the last day
    if last_hour.hour != 23:
        end -= pd.Timedelta(days=1)
    start = end - pd.Timedelta(days=TEST_DAYS)
    test = df.loc[start: end - pd.Timedelta(hours=1)].copy()
    print(f"\nTest period: {test.index.min()} to {test.index.max()} "
          f"({TEST_DAYS} days, {len(test):,} hourly targets)")

    models = ["naive", "snaive_24", "snaive_168"]

    # Score only hours whose actual value was measured. Filled hours may still be used
    # as forecast inputs, but never as the truth: a gap filled with the value from one
    # week earlier would make the 168 h seasonal naive forecast exact by construction.
    n_imputed_targets = int(test["imputed"].sum())
    print(f"Imputed hours in the test period (not scored): {n_imputed_targets}")
    full_test = test
    test = test[~test["imputed"]]

    overall = summary_table(test, models)
    print("\n=== Overall accuracy (kW; rMAE relative to seasonal naive 168 h) ===")
    print(overall.round(3).to_string())
    overall.to_csv(OUT_DIR / "baselines_overall.csv")

    by_hour = breakdown(test, models, test.index.hour, "hour")
    by_type = breakdown(test, models, day_type(test.index).values, "day_type")
    by_season = breakdown(test, models, test.index.month.map(season_of), "season")

    print("\n=== MAE by day type ===")
    print(by_type.round(3).to_string())
    print("\n=== MAE by season ===")
    print(by_season.round(3).to_string())
    print("\n=== MAE by hour of day (first 24 rows) ===")
    print(by_hour.round(3).to_string())

    by_hour.to_csv(OUT_DIR / "baselines_by_hour.csv")
    by_type.to_csv(OUT_DIR / "baselines_by_day_type.csv")
    by_season.to_csv(OUT_DIR / "baselines_by_season.csv")

    # Why MAPE is high: share of hours where the forecast is more than twice the actual
    # value (percentage error above 100%) and their share of the total percentage error.
    diag = []
    for m in models:
        ape = (test["y"] - test[m]).abs() / test["y"]
        over = ape > 1
        diag.append({"model": m, "share_hours_APE_over_100%": over.mean(),
                     "share_of_total_APE_from_them": ape[over].sum() / ape.sum(),
                     "all_of_them_overforecasts": bool((test[m] > test["y"])[over].all()),
                     "median_APE_%": ape.median() * 100})
    diag = pd.DataFrame(diag).set_index("model")
    print("\n=== MAPE diagnosis ===")
    print(diag.round(3).to_string())
    diag.to_csv(OUT_DIR / "baselines_mape_diagnosis.csv")

    # Paired bootstrap on daily MAE (Section 5.6): resample whole days with replacement.
    daily = test[models].sub(test["y"], axis=0).abs().groupby(test.index.normalize()).mean()
    rng = np.random.default_rng(42)
    rows = []
    for a, b in [("snaive_24", "snaive_168"), ("naive", "snaive_168")]:
        diff = (daily[a] - daily[b]).values
        boots = np.array([diff[rng.integers(0, len(diff), len(diff))].mean()
                          for _ in range(10_000)])
        lo, hi = np.percentile(boots, [2.5, 97.5])
        rows.append({"comparison": f"{a} - {b}", "days": len(diff),
                     "mean_daily_MAE_diff": diff.mean(), "ci95_low": lo, "ci95_high": hi,
                     "share_days_first_better": (diff < 0).mean()})
    boot = pd.DataFrame(rows).set_index("comparison")
    print("\n=== Paired bootstrap of daily MAE differences (kWh, 10,000 resamples) ===")
    print(boot.round(4).to_string())
    boot.to_csv(OUT_DIR / "baselines_bootstrap.csv")

    # For comparison: scoring every hour, including filled ones (biased, see above).
    all_hours = summary_table(full_test, models)
    print("\n=== For comparison only: scoring filled hours as if they were measured ===")
    print(all_hours.round(3).to_string())
    all_hours.to_csv(OUT_DIR / "baselines_overall_including_filled_hours.csv")

    # Robustness check: drop every day that contains an imputed hour.
    days_with_imputed = full_test.loc[full_test["imputed"]].index.normalize().unique()
    clean = full_test[~full_test.index.normalize().isin(days_with_imputed)]
    print(f"\nDays with imputed values: {len(days_with_imputed)}; "
          f"remaining clean hours: {len(clean):,}")
    clean_table = summary_table(clean, models)
    print(clean_table.round(3).to_string())
    clean_table.to_csv(OUT_DIR / "baselines_overall_clean_days.csv")

    types = day_type(full_test.index)
    print("\nDays per day type in the test period:")
    print((types.groupby(types.values).size() // 24).to_string())

    print(f"\nTables saved in ./{OUT_DIR}/. Copy the numbers into Table 4.4 of the report "
          "and write two sentences on what the breakdowns show.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1])
