
import os
import json
import requests
import pandas as pd
from pathlib import Path
from datetime import datetime, timezone
from dotenv import load_dotenv

load_dotenv()

CITY = os.getenv("CITY", "Karachi")
LATITUDE = float(os.getenv("LATITUDE", "24.8607"))
LONGITUDE = float(os.getenv("LONGITUDE", "67.0011"))

OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY")
AQICN_API_TOKEN = os.getenv("AQICN_API_TOKEN")

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")

RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

TIMEOUT = 30


def save_json(data, filename):
    path = RAW_DIR / filename

    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)

    return path


def fetch_openweather():
    if not OPENWEATHER_API_KEY:
        raise ValueError("OPENWEATHER_API_KEY is missing from .env")

    url = "https://api.openweathermap.org/data/2.5/weather"

    params = {
        "lat": LATITUDE,
        "lon": LONGITUDE,
        "appid": OPENWEATHER_API_KEY,
        "units": "metric"
    }

    response = requests.get(url, params=params, timeout=TIMEOUT)
    response.raise_for_status()

    data = response.json()
    save_json(data, "openweather_current.json")

    observation = {
        "timestamp": datetime.fromtimestamp(
            data["dt"], timezone.utc
        ).isoformat(),
        "city": data.get("name", CITY),
        "temperature": data["main"].get("temp"),
        "feels_like": data["main"].get("feels_like"),
        "humidity": data["main"].get("humidity"),
        "pressure": data["main"].get("pressure"),
        "wind_speed": data.get("wind", {}).get("speed"),
        "wind_direction": data.get("wind", {}).get("deg"),
        "weather_description": data["weather"][0].get("description")
        if data.get("weather") else None,
        "source": "OpenWeather"
    }

    return observation



def fetch_aqicn():
    from math import radians, sin, cos, sqrt, atan2

    if not AQICN_API_TOKEN:
        raise ValueError("AQICN_API_TOKEN is missing from .env")

    url = (
        f"https://api.waqi.info/feed/geo:"
        f"{LATITUDE};{LONGITUDE}/"
    )

    params = {"token": AQICN_API_TOKEN}

    response = requests.get(url, params=params, timeout=TIMEOUT)
    response.raise_for_status()

    data = response.json()

    if data.get("status") != "ok":
        raise ValueError(f"AQICN API error: {data.get('data')}")

    station = data["data"]
    city = station.get("city", {})

    station_name = city.get("name", "Unknown station")
    station_geo = city.get("geo")

    if not station_geo or len(station_geo) < 2:
        return {
            "station": station_name,
            "aqi": None,
            "observation_time": station.get("time", {}).get("iso"),
            "pollutants": {},
            "source": "WAQI/AQICN",
            "location_valid": False,
            "distance_km": None,
            "message": "Station coordinates unavailable. AQI rejected."
        }

    station_lat = float(station_geo[0])
    station_lon = float(station_geo[1])

    lat1 = radians(float(LATITUDE))
    lon1 = radians(float(LONGITUDE))
    lat2 = radians(station_lat)
    lon2 = radians(station_lon)

    delta_lat = lat2 - lat1
    delta_lon = lon2 - lon1

    a = (
        sin(delta_lat / 2) ** 2
        + cos(lat1) * cos(lat2) * sin(delta_lon / 2) ** 2
    )

    distance_km = 6371 * 2 * atan2(
        sqrt(a),
        sqrt(1 - a)
    )

    max_distance_km = 30

    if distance_km > max_distance_km:
        return {
            "station": station_name,
            "aqi": None,
            "observation_time": station.get("time", {}).get("iso"),
            "pollutants": {},
            "source": "WAQI/AQICN",
            "location_valid": False,
            "distance_km": round(distance_km, 2),
            "message": (
                f"Station is {distance_km:.1f} km away from Karachi. "
                "AQI rejected because it is outside the allowed "
                f"{max_distance_km} km radius."
            )
        }

    return {
        "station": station_name,
        "aqi": station.get("aqi"),
        "observation_time": station.get("time", {}).get("iso"),
        "pollutants": station.get("iaqi", {}),
        "source": "WAQI/AQICN",
        "location_valid": True,
        "distance_km": round(distance_km, 2),
        "message": "Station location verified."
    }



def fetch_openmeteo():
    url = "https://api.open-meteo.com/v1/forecast"

    variables = [
        "temperature_2m",
        "relative_humidity_2m",
        "precipitation",
        "precipitation_probability",
        "uv_index",
        "wind_speed_10m",
        "wind_direction_10m"
    ]

    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "hourly": ",".join(variables),
        "forecast_hours": 24,
        "timezone": "Asia/Karachi",
        "wind_speed_unit": "ms"
    }

    response = requests.get(url, params=params, timeout=TIMEOUT)
    response.raise_for_status()

    data = response.json()
    save_json(data, "openmeteo_forecast.json")

    hourly = data["hourly"]

    dataframe = pd.DataFrame({
        "timestamp": hourly["time"],
        "temperature": hourly["temperature_2m"],
        "humidity": hourly["relative_humidity_2m"],
        "precipitation": hourly["precipitation"],
        "rain_probability": hourly["precipitation_probability"],
        "uv_index": hourly["uv_index"],
        "wind_speed": hourly["wind_speed_10m"],
        "wind_direction": hourly["wind_direction_10m"]
    })

    dataframe["city"] = CITY
    dataframe["source"] = "Open-Meteo"

    return dataframe


def collect_all_data():
    results = {}

    print("\nFetching current OpenWeather observations...")

    try:
        results["openweather"] = fetch_openweather()
        print("OpenWeather collection successful")
    except (requests.RequestException, ValueError, KeyError) as error:
        print("OpenWeather collection failed:", error)

    print("\nFetching live AQI observations...")

    try:
        results["aqicn"] = fetch_aqicn()
        print("AQICN collection successful")
    except (requests.RequestException, ValueError, KeyError) as error:
        print("AQICN collection failed:", error)

    print("\nFetching hourly Open-Meteo forecast...")

    try:
        results["openmeteo"] = fetch_openmeteo()
        print("Open-Meteo collection successful")
    except (requests.RequestException, ValueError, KeyError) as error:
        print("Open-Meteo collection failed:", error)

    if "openweather" in results:
        current_df = pd.DataFrame([results["openweather"]])
        current_df.to_csv(
            PROCESSED_DIR / "current_weather.csv",
            index=False
        )

    if "openmeteo" in results:
        results["openmeteo"].to_csv(
            PROCESSED_DIR / "weather_forecast.csv",
            index=False
        )

    return results


if __name__ == "__main__":
    collected = collect_all_data()

    print("\n========== COLLECTION SUMMARY ==========")

    if "openweather" in collected:
        print("\nCurrent weather:")
        print(collected["openweather"])

    if "aqicn" in collected:
        print("\nLive air quality:")
        print("Station:", collected["aqicn"]["station"])
        print("AQI:", collected["aqicn"]["aqi"])
        print("Observation time:",
              collected["aqicn"]["observation_time"])

    if "openmeteo" in collected:
        print("\nHourly forecast:")
        print(collected["openmeteo"].head())

    print("\nData collection completed.")
