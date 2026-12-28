"""Hourly pipeline: fetch recent data, build features, store them in Hopsworks.

Run from the project root:  python -m scripts.run_pipeline
"""
import pandas as pd

from features.feature_engineering import make_features
from features.hopsworks_store import FEATURES, OBSERVATIONS, connect_to_hopsworks, insert_rows
from features.ingestion import fetch_aqicn, fetch_openweather
from features.preprocessing import FORECAST_INPUTS, fill_short_gaps
from monitoring.event_logs import record_failure
from scripts.backfill_air_quality import clean, fetch_chunk
from scripts.backfill_matched_weather import (
    API_NAMES, HISTORY_URL, HOURLY_VARIABLES, NAMES, PREVIOUS_URL, download
)

WINDOW_DAYS = 10      # enough history for 24-hour rolling features
STATION = ("karachi_station_readings",
           "Live OpenWeather and air-quality readings, kept separate from model data.")


def recent_data(now):
    since = now.normalize() - pd.Timedelta(days=WINDOW_DAYS)

    weather = download(HISTORY_URL, HOURLY_VARIABLES, now, since).rename(columns=NAMES)
    air = clean(fetch_chunk(since, now), now)

    variables = [f"{API_NAMES[c]}_previous_day1" for c in FORECAST_INPUTS]
    forecasts = download(PREVIOUS_URL, variables, now, since).rename(
        columns={f"{API_NAMES[c]}_previous_day1": c for c in FORECAST_INPUTS})

    return fill_short_gaps(weather.merge(air, on="timestamp", how="left")), forecasts


def live_reading(now):
    """One row of station data. A source that fails is left empty."""
    row = {"timestamp": now}
    try:
        current = fetch_openweather()
        for key in ("temperature", "humidity", "pressure", "wind_speed", "wind_direction"):
            row[f"owm_{key}"] = current.get(key)
    except Exception as error:
        print("OpenWeather failed:", error)
        record_failure("OpenWeather", error)
    try:
        air = fetch_aqicn()
        row["live_aqi"] = air.get("aqi") if air.get("location_valid") else None
        row["aqi_from_station"] = float(air.get("source") == "WAQI/AQICN station")
    except Exception as error:
        print("Air quality failed:", error)
        record_failure("Air quality", error)

    columns = ["timestamp", "owm_temperature", "owm_humidity", "owm_pressure",
               "owm_wind_speed", "owm_wind_direction", "live_aqi", "aqi_from_station"]
    return pd.DataFrame([row]).reindex(columns=columns)


def main():
    now = pd.Timestamp.now(tz="Asia/Karachi").tz_localize(None).floor("h")

    print("Fetching recent data...")
    observations, forecasts = recent_data(now)
    features = make_features(observations, forecasts)
    if features.empty:
        raise SystemExit("No complete feature rows. Check the sources above for gaps.")

    project = connect_to_hopsworks()
    added, failures = {}, []
    for label, rows, group in [("station", live_reading(now), STATION),
                               ("observation", observations, OBSERVATIONS),
                               ("feature", features, FEATURES)]:
        try:                                  # one failed table must not stop the others
            added[label] = insert_rows(project, rows, group)
        except Exception as error:
            record_failure(f"Feature pipeline ({label} rows)", error)
            failures.append(label)

    print(f"Added rows: {added}. Latest observation: {observations['timestamp'].max()}")
    if failures:
        raise SystemExit(f"Could not store these rows: {', '.join(failures)}")


if __name__ == "__main__":
    main()