"""Step 4: train on the same kind of data the live forecast uses.

Downloads two files from Open-Meteo:
  historical_weather_enriched.csv  weather history from its forecast models
  day_ahead_forecasts.csv          what was forecast one day before each hour

Run from the project root:  python -m scripts.backfill_matched_weather
"""
import shutil
from pathlib import Path

import pandas as pd

from agents.forecast_agent import COLUMN_MAPPING, HOURLY_VARIABLES
from features.ingestion import LATITUDE, LONGITUDE
from features.preprocessing import DAY_AHEAD_FILE, FORECAST_INPUTS
from scripts.backfill_air_quality import request_json

ROOT = Path(__file__).resolve().parents[1]
WEATHER_FILE = ROOT / "data" / "historical" / "historical_weather_enriched.csv"
OLD_COPY = ROOT / "data" / "historical" / "historical_weather_archive_backup.csv"
HISTORY_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
PREVIOUS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
SOURCE = "Open-Meteo Historical Forecast API"
START = "2024-01-01"
CHUNK_DAYS = 90

NAMES = {**COLUMN_MAPPING, "precipitation_probability": "rain_probability"}
API_NAMES = {ours: theirs for theirs, ours in NAMES.items()}


def download(url, variables, now, since=START):
    """Hourly data from `since` until now, in chunks."""
    frames = []
    start = pd.Timestamp(since)
    while start <= now:
        end = min(start + pd.Timedelta(days=CHUNK_DAYS - 1), now.normalize())
        print(f"  {start:%d %b %Y} to {end:%d %b %Y}")
        data = request_json({
            "latitude": LATITUDE, "longitude": LONGITUDE, "timezone": "Asia/Karachi",
            "hourly": ",".join(variables), "wind_speed_unit": "ms",
            "start_date": f"{start:%Y-%m-%d}", "end_date": f"{end:%Y-%m-%d}"
        }, url=url)
        frames.append(pd.DataFrame(data["hourly"]))
        start = end + pd.Timedelta(days=1)

    df = pd.concat(frames, ignore_index=True).rename(columns={"time": "timestamp"})
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df[df["timestamp"] <= now].drop_duplicates("timestamp")


def report(name, df):
    missing = df.isna().sum()
    print(f"\n{name}: {len(df)} hours, {df['timestamp'].min()} to {df['timestamp'].max()}")
    print("Missing values:", missing[missing > 0].to_dict() or "none")


def main():
    now = pd.Timestamp.now(tz="Asia/Karachi").tz_localize(None).floor("h")

    print("Downloading weather history...")
    weather = download(HISTORY_URL, HOURLY_VARIABLES, now).rename(columns=NAMES)
    weather["city"] = "Karachi"
    weather["source"] = SOURCE

    print("Downloading day-ahead forecasts...")
    variables = [f"{API_NAMES[c]}_previous_day1" for c in FORECAST_INPUTS]
    forecasts = download(PREVIOUS_URL, variables, now).rename(
        columns={f"{API_NAMES[c]}_previous_day1": c for c in FORECAST_INPUTS}
    )

    # Save only after both downloads succeed
    WEATHER_FILE.parent.mkdir(parents=True, exist_ok=True)
    if WEATHER_FILE.exists() and not OLD_COPY.exists():
        shutil.copy(WEATHER_FILE, OLD_COPY)
    weather.to_csv(WEATHER_FILE, index=False)
    forecasts.to_csv(DAY_AHEAD_FILE, index=False)

    report("Weather history", weather)
    report("Day-ahead forecasts", forecasts)


if __name__ == "__main__":
    main()