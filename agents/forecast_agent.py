import numpy as np
import pandas as pd
import requests
import joblib

from pathlib import Path

from features.preprocessing import add_derived_features, add_forecast_inputs
from scripts.backfill_air_quality import clean, fetch_chunk


BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = BASE_DIR / "models" / "trained"

LATITUDE = 24.8607
LONGITUDE = 67.0011

API_URL = "https://api.open-meteo.com/v1/forecast"

HOURLY_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "apparent_temperature",
    "precipitation",
    "rain",
    "pressure_msl",
    "cloud_cover",
    "wind_speed_10m",
    "wind_direction_10m",
    "shortwave_radiation",
    "weather_code",
    "precipitation_probability",
    "uv_index"
]

COLUMN_MAPPING = {
    "temperature_2m": "temperature",
    "relative_humidity_2m": "humidity",
    "dew_point_2m": "dew_point",
    "apparent_temperature": "feels_like",
    "precipitation": "precipitation",
    "rain": "rain",
    "pressure_msl": "pressure",
    "cloud_cover": "cloud_cover",
    "wind_speed_10m": "wind_speed",
    "wind_direction_10m": "wind_direction",
    "shortwave_radiation": "shortwave_radiation",
    "weather_code": "weather_code",
    "uv_index": "uv_index"
}

MODEL_FILES = {
    "temperature": "temperature_best.joblib",
    "humidity": "humidity_best.joblib",
    "precipitation": "precipitation_best.joblib",
    "rain_probability": "rain_probability_best.joblib",
    "uv_index": "uv_index_best.joblib",
    "wind_speed": "wind_speed_best.joblib",
    "wind_direction": "wind_direction_best.joblib"
}


def fetch_weather_history(forecast_hours=1):
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "hourly": ",".join(HOURLY_VARIABLES),
        "past_hours": 47,
        "forecast_hours": forecast_hours,
        "timezone": "Asia/Karachi",
        "wind_speed_unit": "ms",
        "precipitation_unit": "mm",
        "temperature_unit": "celsius"
    }

    response = requests.get(API_URL, params=params, timeout=60)
    response.raise_for_status()

    hourly_data = response.json()["hourly"]
    df = pd.DataFrame(hourly_data)

    expected = 47 + forecast_hours
    if len(df) != expected:
        raise ValueError(f"Expected {expected} hourly records, received {len(df)}")

    if df.isnull().any().any():
        raise ValueError("Weather API returned missing values")

    df["timestamp"] = pd.to_datetime(df["time"])
    df = df.drop(columns=["time"])

    if not df["timestamp"].diff().dropna().eq(pd.Timedelta(hours=1)).all():
        raise ValueError("Weather records are not consecutive hourly records")

    df = df.rename(columns=COLUMN_MAPPING)

    return df


def create_time_features(df):
    df = df.copy()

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
    df = df.copy()

    rolling_columns = [
        "temperature",
        "humidity",
        "precipitation",
        "wind_speed",
        "pressure"
    ]

    for column in rolling_columns:
        for window in [3, 6, 24]:
            rolling = df[column].rolling(
                window=window,
                min_periods=window
            )

            df[f"{column}_rolling_mean_{window}h"] = rolling.mean()
            df[f"{column}_rolling_std_{window}h"] = rolling.std()

    return df


def add_recent_air_quality(df):
    now = df["timestamp"].iloc[-1]
    air = clean(fetch_chunk(now - pd.Timedelta(days=3), now), now)
    merged = df.merge(air, on="timestamp", how="left")
    columns = [c for c in air.columns if c != "timestamp"]
    merged[columns] = merged[columns].ffill(limit=6)
    return merged


def load_models():
    models = {}

    for target, filename in MODEL_FILES.items():
        model_path = MODEL_DIR / filename

        if not model_path.exists():
            raise FileNotFoundError(f"Missing model: {model_path}")

        models[target] = joblib.load(model_path)

    return models


def generate_forecast():
    print("Fetching latest Karachi weather history...")

    # 47 past hours + the current hour, then the next 24 forecast hours
    full = fetch_weather_history(forecast_hours=25)
    df = full.iloc[:48].copy()

    models = load_models()
    feature_columns = list(models["temperature"].feature_names_in_)

    # Only models trained with air quality need the live readings
    if any(c.startswith(("aqi", "pm2_5")) for c in feature_columns):
        df = add_recent_air_quality(df)

    print("Creating time features...")
    df = create_time_features(df)

    print("Creating rolling features...")
    df = create_rolling_features(df)
    df = add_derived_features(df)

    if any(c.startswith("fc_") for c in feature_columns):
        df = add_forecast_inputs(df, full)

    for target, model in models.items():
        if target == "wind_direction":
            model_features = model["sin_model"].feature_names_in_
        else:
            model_features = model.feature_names_in_

        if list(model_features) != feature_columns:
            raise ValueError(
                f"Feature mismatch detected for {target}"
            )

    input_data = df[feature_columns].iloc[-24:].copy()

    if input_data.isnull().any().any():
        raise ValueError("Model input contains missing values")

    print("Generating predictions...")

    predictions = {}

    for target, model in models.items():
        if target == "wind_direction":
            sin_prediction = model["sin_model"].predict(input_data)
            cos_prediction = model["cos_model"].predict(input_data)

            direction = np.degrees(
                np.arctan2(sin_prediction, cos_prediction)
            ) % 360

            predictions[target] = direction

        else:
            predictions[target] = model.predict(input_data)

    forecast = pd.DataFrame(predictions)

    forecast["temperature"] = forecast["temperature"]
    forecast["humidity"] = forecast["humidity"].clip(0, 100)
    forecast["precipitation"] = forecast["precipitation"].clip(lower=0)
    forecast["rain_probability"] = forecast["rain_probability"].clip(0, 100)
    forecast["uv_index"] = forecast["uv_index"].clip(lower=0)
    forecast["wind_speed"] = forecast["wind_speed"].clip(lower=0)
    forecast["wind_direction"] = forecast["wind_direction"] % 360

    forecast.insert(
        0,
        "timestamp",
        df["timestamp"].iloc[-24:].reset_index(drop=True)
        + pd.Timedelta(hours=24)
    )

    forecast = forecast.round(2)

    return forecast


if __name__ == "__main__":
    result = generate_forecast()

    print("\n" + "=" * 90)
    print("KARACHI - NEXT 24 HOURS WEATHER FORECAST")
    print("=" * 90)

    print(result.to_string(index=False))

    print("\nForecast records:", len(result))
    print("First forecast:", result["timestamp"].iloc[0])
    print("Last forecast:", result["timestamp"].iloc[-1])