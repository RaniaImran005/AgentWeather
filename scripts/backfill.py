
import os
import requests
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

CITY = os.getenv("CITY", "Karachi")
LATITUDE = float(os.getenv("LATITUDE", "24.8607"))
LONGITUDE = float(os.getenv("LONGITUDE", "67.0011"))

START_DATE = "2024-01-01"
END_DATE = "2026-12-15"

API_URL = "https://archive-api.open-meteo.com/v1/archive"

OUTPUT_DIR = Path("data/historical")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "historical_weather.csv"


def fetch_historical_weather():
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "hourly": [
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
            "weather_code"
        ],
        "timezone": "Asia/Karachi",
        "wind_speed_unit": "ms",
        "precipitation_unit": "mm",
        "temperature_unit": "celsius"
    }

    print("Requesting historical weather data from Open-Meteo...")

    response = requests.get(API_URL, params=params, timeout=120)
    response.raise_for_status()

    data = response.json()

    if "hourly" not in data or "time" not in data["hourly"]:
        raise ValueError("The API response does not contain hourly weather data.")

    hourly = data["hourly"]

    column_mapping = {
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
        "weather_code": "weather_code"
    }

    df = pd.DataFrame({
        "timestamp": pd.to_datetime(hourly["time"])
    })

    for api_column, dataset_column in column_mapping.items():
        if api_column in hourly:
            df[dataset_column] = hourly[api_column]

    df["city"] = CITY
    df["source"] = "Open-Meteo Historical Weather API"

    df["timestamp"] = pd.to_datetime(df["timestamp"])

    df = df.sort_values("timestamp")
    df = df.drop_duplicates(subset=["timestamp"])
    df = df.reset_index(drop=True)

    return df


def main():
    try:
        df = fetch_historical_weather()

        df.to_csv(OUTPUT_FILE, index=False)

        print("\nHistorical data downloaded successfully.")
        print("Date range:", df["timestamp"].min(), "to", df["timestamp"].max())
        print("Total records:", len(df))
        print("Total columns:", len(df.columns))
        print("Saved to:", OUTPUT_FILE)

        print("\nMissing values:")
        print(df.isnull().sum())

        print("\nFirst five records:")
        print(df.head().to_string(index=False))

    except requests.RequestException as error:
        print("API request failed:", error)

    except (ValueError, KeyError, TypeError) as error:
        print("Data processing failed:", error)


if __name__ == "__main__":
    main()
