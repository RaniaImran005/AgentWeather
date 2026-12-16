
from pathlib import Path

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = ROOT_DIR / "data" / "historical" / "historical_weather.csv"
OUTPUT_DIR = ROOT_DIR / "data" / "processed"

TARGET_COLUMNS = [
    "temperature",
    "humidity",
    "precipitation",
    "wind_speed",
    "wind_direction"
]

ROLLING_COLUMNS = [
    "temperature",
    "humidity",
    "precipitation",
    "wind_speed",
    "pressure"
]


def load_historical_data():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Historical dataset not found: {INPUT_FILE}")

    df = pd.read_csv(INPUT_FILE)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    if df["timestamp"].duplicated().any():
        raise ValueError("Duplicate timestamps found.")

    time_gaps = df["timestamp"].diff().dropna()

    if not (time_gaps == pd.Timedelta(hours=1)).all():
        raise ValueError("Dataset contains missing or irregular hourly timestamps.")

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
        for window in [3, 6, 24]:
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


def build_features():
    df = load_historical_data()

    df = create_time_features(df)
    df = create_rolling_features(df)
    df = create_future_targets(df)

    df = df.dropna().reset_index(drop=True)

    df["city"] = "Karachi"

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_file = OUTPUT_DIR / "training_dataset.csv"
    df.to_csv(output_file, index=False)

    print("\n========== AGENTWEATHER FEATURE ENGINEERING ==========")
    print("Feature engineering completed successfully.")
    print("Records:", len(df))
    print("Columns:", len(df.columns))
    print("Saved to:", output_file)
    print("\nTarget columns:")

    for column in TARGET_COLUMNS:
        print(f"target_{column}_24h")

    print("\nMissing values:", int(df.isnull().sum().sum()))
    print("\nFirst five records:")
    print(df.head().to_string(index=False))


if __name__ == "__main__":
    build_features()
