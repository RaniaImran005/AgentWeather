"""Shared by training and live forecasting, so both build features the same way.

Imputation: gaps of up to 6 hours are forward-filled (only past values are used).
Longer gaps stay empty, and those rows are left out of training.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
AIR_QUALITY_FILE = ROOT_DIR / "data" / "historical" / "air_quality.csv"
MAX_GAP_HOURS = 6
DAY_AHEAD_FILE = ROOT_DIR / "data" / "historical" / "day_ahead_forecasts.csv"

# Weather-model forecasts for the hour being predicted
FORECAST_INPUTS = [
    "temperature", "humidity", "dew_point", "precipitation", "pressure",
    "cloud_cover", "wind_speed", "wind_direction"
]

WEATHER_COLUMNS = [
    "temperature", "humidity", "dew_point", "feels_like", "precipitation", "rain",
    "pressure", "cloud_cover", "wind_speed", "wind_direction",
    "shortwave_radiation", "weather_code", "uv_index"
]
AIR_COLUMNS = ["aqi", "pm2_5", "pm10", "no2", "so2", "o3", "co"]
CHANGE_COLUMNS = ["temperature", "humidity", "pressure", "wind_speed"]
AIR_ROLLING_COLUMNS = ["aqi", "pm2_5"]


def merge_air_quality(weather, path=AIR_QUALITY_FILE):
    if not path.exists():
        raise FileNotFoundError(f"Run scripts.backfill_air_quality first. Missing: {path}")
    air = pd.read_csv(path, parse_dates=["timestamp"])
    return weather.merge(air, on="timestamp", how="left", validate="one_to_one")


def fill_short_gaps(df):
    """Make the timeline hourly, then fill short gaps and record how many."""
    df = df.set_index("timestamp").sort_index()
    df = df.reindex(pd.date_range(df.index.min(), df.index.max(), freq="h", name="timestamp"))
    filled = 0

    for column in [c for c in WEATHER_COLUMNS + AIR_COLUMNS if c in df.columns]:
        empty = df[column].isna()
        gap_length = empty.groupby((~empty).cumsum()).transform("sum")
        fill = empty & (gap_length <= MAX_GAP_HOURS)
        df.loc[fill, column] = df[column].ffill()[fill]
        filled += int((fill & df[column].notna()).sum())

    for column in ("city", "source"):
        if column in df.columns:
            df[column] = df[column].ffill()

    print(f"Imputed values (short gaps): {filled}")
    return df.reset_index()


def add_forecast_inputs(df, forecasts):
    """Give the row at time t the weather forecast for time t + 24 hours.

    `forecasts` is indexed by the hour being forecast. In training it holds what
    was forecast a day earlier, so no future observation leaks into the inputs.
    """
    future = forecasts[["timestamp"] + FORECAST_INPUTS].copy()
    future["timestamp"] = pd.to_datetime(future["timestamp"]) - pd.Timedelta(hours=24)

    radians = np.deg2rad(future.pop("wind_direction"))
    future["wind_direction_sin"] = np.sin(radians)
    future["wind_direction_cos"] = np.cos(radians)

    future = future.rename(
        columns={c: f"fc_{c}_24h" for c in future.columns if c != "timestamp"}
    )
    return df.merge(future, on="timestamp", how="left", validate="one_to_one")


def add_derived_features(df):
    """Rate of change, plus rolling averages for air quality."""
    new = {}
    for column in CHANGE_COLUMNS + AIR_ROLLING_COLUMNS:
        if column in df.columns:
            for hours in (1, 3, 24):
                new[f"{column}_change_{hours}h"] = df[column].diff(hours)

    for column in AIR_ROLLING_COLUMNS:
        if column in df.columns:
            for window in (3, 6, 24):
                rolling = df[column].rolling(window, min_periods=window)
                new[f"{column}_rolling_mean_{window}h"] = rolling.mean()
                new[f"{column}_rolling_std_{window}h"] = rolling.std()

    return pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)