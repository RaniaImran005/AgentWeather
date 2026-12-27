from pathlib import Path

import numpy as np
import pandas as pd

from features.preprocessing import (
    AIR_COLUMNS, DAY_AHEAD_FILE, WEATHER_COLUMNS, add_derived_features,
    add_forecast_inputs, fill_short_gaps, merge_air_quality
)


ROOT_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = ROOT_DIR / "data" / "historical" / "historical_weather_enriched.csv"
OUTPUT_DIR = ROOT_DIR / "data" / "processed"
TARGET_DIR = OUTPUT_DIR / "targets"

TARGET_COLUMNS = [
    "temperature",
    "humidity",
    "precipitation",
    "rain_probability",
    "uv_index",
    "wind_speed",
    "wind_direction",
    "aqi"
]

ROLLING_COLUMNS = [
    "temperature",
    "humidity",
    "precipitation",
    "wind_speed",
    "pressure"
]

ROLLING_WINDOWS = [3, 6, 24]


def load_historical_data():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Historical dataset not found: {INPUT_FILE}")

    df = pd.read_csv(INPUT_FILE)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    if df["timestamp"].duplicated().any():
        raise ValueError("Duplicate timestamps found.")

    df = fill_short_gaps(merge_air_quality(df))

    time_gaps = df["timestamp"].diff().dropna()

    if not (time_gaps == pd.Timedelta(hours=1)).all():
        raise ValueError("Dataset contains missing or irregular hourly timestamps.")

    required_columns = [
        "temperature",
        "humidity",
        "precipitation",
        "rain_probability",
        "uv_index",
        "wind_speed",
        "wind_direction",
        "pressure"
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    return df


def create_time_features(df):
    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["day_of_year"] = df["timestamp"].dt.dayofyear
    df["month"] = df["timestamp"].dt.month
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

    df["day_sin"] = np.sin(2 * np.pi * df["day_of_year"] / 365.25)
    df["day_cos"] = np.cos(2 * np.pi * df["day_of_year"] / 365.25)

    df["wind_direction_sin"] = np.sin(
        np.radians(df["wind_direction"])
    )
    df["wind_direction_cos"] = np.cos(
        np.radians(df["wind_direction"])
    )

    return df


def create_rolling_features(df):
    for column in ROLLING_COLUMNS:
        for window in ROLLING_WINDOWS:
            df[f"{column}_rolling_mean_{window}h"] = (
                df[column].rolling(window=window, min_periods=window).mean()
            )

            df[f"{column}_rolling_std_{window}h"] = (
                df[column].rolling(window=window, min_periods=window).std()
            )

    return df


def create_future_targets(df):
    for column in TARGET_COLUMNS:
        df[f"target_{column}_24h"] = df[column].shift(-24)

    return df


def make_features(df, forecasts):
    """Turn hourly weather and air quality into model inputs and targets.

    Used for the full history and by the hourly pipeline for recent days.
    """
    df = create_time_features(df.copy())
    df = create_rolling_features(df)
    df = add_derived_features(df)
    df = add_forecast_inputs(df, forecasts)
    df = create_future_targets(df)

    derived_columns = [
        column for column in df.columns
        if "_change_" in column or "_rolling_" in column or column.startswith("fc_")
    ]
    required_features = derived_columns + [
        column for column in WEATHER_COLUMNS + AIR_COLUMNS
        if column in df.columns
    ]

    df = df.dropna(
        subset=required_features
    ).reset_index(drop=True)

    df["city"] = "Karachi"
    return df


def build_features():
    if not DAY_AHEAD_FILE.exists():
        raise FileNotFoundError("Run scripts.backfill_matched_weather first.")
    df = make_features(load_historical_data(), pd.read_csv(DAY_AHEAD_FILE))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    TARGET_DIR.mkdir(parents=True, exist_ok=True)

    shared_file = OUTPUT_DIR / "training_dataset.csv"
    df.to_csv(shared_file, index=False)

    print("\n========== AGENTWEATHER FEATURE ENGINEERING ==========")
    print("Feature engineering completed successfully.")
    print("Shared dataset records:", len(df))
    print("Columns:", len(df.columns))
    print("Saved to:", shared_file)

    print("\nTARGET-SPECIFIC TRAINING DATASETS")

    for column in TARGET_COLUMNS:
        target_column = f"target_{column}_24h"

        target_df = df.dropna(
            subset=[target_column]
        ).reset_index(drop=True)

        output_file = TARGET_DIR / f"training_{column}.csv"
        target_df.to_csv(output_file, index=False)

        print(
            f"{column}: {len(target_df)} records | "
            f"saved to {output_file}"
        )

    print("\nShared dataset missing values:")
    print(df.isnull().sum()[df.isnull().sum() > 0].to_string())

    print("\nFirst five records:")
    print(df.head().to_string(index=False))


if __name__ == "__main__":
    build_features()