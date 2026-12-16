
from pathlib import Path

import pandas as pd
import requests


ROOT_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = ROOT_DIR / "data" / "historical" / "historical_weather.csv"
OUTPUT_FILE = ROOT_DIR / "data" / "historical" / "historical_weather_enriched.csv"

LATITUDE = 24.8607
LONGITUDE = 67.0011

START_DATE = "2024-01-01"
END_DATE = "2026-12-15"

API_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"


def fetch_year(start_date, end_date):
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": "precipitation_probability,uv_index",
        "timezone": "Asia/Karachi"
    }

    response = requests.get(API_URL, params=params, timeout=120)
    response.raise_for_status()

    data = response.json()

    if "hourly" not in data:
        raise ValueError(f"Unexpected API response: {data}")

    hourly = data["hourly"]

    if not all(key in hourly for key in [
        "time",
        "precipitation_probability",
        "uv_index"
    ]):
        raise ValueError("Required variables are missing from API response.")

    return pd.DataFrame({
        "timestamp": pd.to_datetime(hourly["time"]),
        "rain_probability": hourly["precipitation_probability"],
        "uv_index": hourly["uv_index"]
    })


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Historical dataset not found: {INPUT_FILE}")

    print("Loading existing historical weather data...")

    historical = pd.read_csv(INPUT_FILE)
    historical["timestamp"] = pd.to_datetime(historical["timestamp"])

    yearly_data = []

    periods = [
        ("2024-01-01", "2024-12-31"),
        ("2025-01-01", "2025-12-31"),
        ("2026-01-01", "2026-12-15")
    ]

    for start_date, end_date in periods:
        print(f"Downloading {start_date} to {end_date}...")

        yearly_data.append(fetch_year(start_date, end_date))

    extra_weather = pd.concat(yearly_data, ignore_index=True)

    if extra_weather["timestamp"].duplicated().any():
        raise ValueError("Duplicate timestamps found in downloaded data.")

    enriched = historical.merge(
        extra_weather,
        on="timestamp",
        how="left",
        validate="one_to_one"
    )

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    enriched.to_csv(OUTPUT_FILE, index=False)

    print("\n========== HISTORICAL WEATHER ENRICHMENT ==========")
    print("Original records:", len(historical))
    print("Downloaded records:", len(extra_weather))
    print("Enriched records:", len(enriched))
    print("Saved to:", OUTPUT_FILE)

    print("\nMissing values:")
    print(enriched[["rain_probability", "uv_index"]].isnull().sum())

    print("\nFirst five records:")
    print(
        enriched[
            ["timestamp", "temperature", "rain_probability", "uv_index"]
        ].head().to_string(index=False)
    )


if __name__ == "__main__":
    main()
