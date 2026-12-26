import os
import json
import requests
import pandas as pd
from pathlib import Path
from datetime import datetime, timezone
from math import radians, sin, cos, sqrt, atan2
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


def get_json(url, params):
    """GET a JSON response. Errors never include the URL, which carries the API key."""
    try:
        response = requests.get(url, params=params, timeout=TIMEOUT)
    except requests.RequestException as error:
        raise ValueError(f"Network error ({type(error).__name__})") from None
    if not response.ok:
        raise ValueError(f"API returned HTTP {response.status_code}")
    return response.json()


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

    data = get_json(url, params)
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



# Karachi stations listed on aqicn.org, then whatever WAQI thinks is nearest.
WAQI_FEEDS = ["A401143", "A471613", f"geo:{LATITUDE};{LONGITUDE}"]
MAX_DISTANCE_KM = 30
MAX_AGE_HOURS = 6


def distance_from_city(lat, lon):
    a = (sin(radians(lat - LATITUDE) / 2) ** 2
         + cos(radians(LATITUDE)) * cos(radians(lat)) * sin(radians(lon - LONGITUDE) / 2) ** 2)
    return 6371 * 2 * atan2(sqrt(a), sqrt(1 - a))


def us_aqi_from_pm25(concentration):
    """US EPA AQI for PM2.5. Applied to an hourly value, so it is an approximation."""
    c = int(concentration * 10) / 10
    for c_low, c_high, i_low, i_high in [
        (0.0, 9.0, 0, 50), (9.1, 35.4, 51, 100), (35.5, 55.4, 101, 150),
        (55.5, 125.4, 151, 200), (125.5, 225.4, 201, 300), (225.5, 325.4, 301, 500)
    ]:
        if c <= c_high:
            return round((i_high - i_low) / (c_high - c_low) * (c - c_low) + i_low)
    return 500


def read_waqi_station(feed):
    """Return a verified reading from one WAQI feed, or raise with the reason."""
    data = get_json(f"https://api.waqi.info/feed/{feed}/", {"token": AQICN_API_TOKEN})
    if data.get("status") != "ok":
        raise ValueError(str(data.get("data")))

    station = data["data"]
    city = station.get("city", {})
    geo = city.get("geo") or []
    if len(geo) < 2:
        raise ValueError("station has no coordinates")

    distance = distance_from_city(float(geo[0]), float(geo[1]))
    if distance > MAX_DISTANCE_KM:
        raise ValueError(f"station is {distance:.0f} km away")

    observed = station.get("time", {}).get("iso")
    age = datetime.now(timezone.utc) - datetime.fromisoformat(str(observed).replace("Z", "+00:00"))
    if age.total_seconds() > MAX_AGE_HOURS * 3600:
        raise ValueError(f"reading is older than {MAX_AGE_HOURS} hours ({observed})")

    return {
        "station": city.get("name", "Unknown station"),
        "aqi": float(station.get("aqi")),   # "-" means no data and raises here
        "observation_time": observed,
        "pollutants": station.get("iaqi", {}),
        "source": "WAQI/AQICN station",
        "location_valid": True,
        "distance_km": round(distance, 2),
        "message": "Station location and reading time verified."
    }


def read_openweather_air():
    """Modelled air quality for Karachi's coordinates, used when no station works."""
    if not OPENWEATHER_API_KEY:
        raise ValueError("OPENWEATHER_API_KEY is missing from .env")

    data = get_json(
        "https://api.openweathermap.org/data/2.5/air_pollution",
        {"lat": LATITUDE, "lon": LONGITUDE, "appid": OPENWEATHER_API_KEY}
    )
    item = data["list"][0]

    return {
        "station": "Karachi city coordinates",
        "aqi": us_aqi_from_pm25(item["components"]["pm2_5"]),
        "observation_time": datetime.fromtimestamp(item["dt"], timezone.utc).isoformat(),
        "pollutants": item["components"],
        "source": "OpenWeather model estimate",
        "location_valid": True,
        "distance_km": None,
        "message": "Estimated from modelled PM2.5, not measured by a station."
    }


def fetch_aqicn():
    problems = []

    if AQICN_API_TOKEN:
        for feed in WAQI_FEEDS:
            try:
                return read_waqi_station(feed)
            except (ValueError, KeyError, TypeError) as error:
                problems.append(f"{feed}: {error}")
    else:
        problems.append("AQICN_API_TOKEN is missing from .env")

    try:
        result = read_openweather_air()
    except (ValueError, KeyError, TypeError, IndexError) as error:
        problems.append(f"OpenWeather: {error}")
        raise ValueError("No air-quality source worked. " + "; ".join(problems)) from None

    result["message"] += " Station problems: " + "; ".join(problems)
    return result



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

    data = get_json(url, params)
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