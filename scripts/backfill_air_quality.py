"""Step 2: download hourly Karachi air-quality history for model training.

Source: Open-Meteo Air Quality API (CAMS model data). No API key needed.
Run from the project root:  python -m scripts.backfill_air_quality
"""
import time
from pathlib import Path

import pandas as pd
import requests

from features.ingestion import LATITUDE, LONGITUDE, us_aqi_from_pm25

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data" / "historical" / "air_quality.csv"
API_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
START = "2024-01-01"            # same start as the weather backfill
CHUNK_DAYS = 90
ATTEMPTS = 5
MAX_GAP_HOURS = 6               # longer gaps are left empty, not guessed
SOURCE_COLUMNS = {
    "pm2_5": "pm2_5", "pm10": "pm10", "nitrogen_dioxide": "no2",
    "sulphur_dioxide": "so2", "ozone": "o3", "carbon_monoxide": "co"
}
POLLUTANTS = list(SOURCE_COLUMNS.values())


def request_json(params, url=API_URL):
    """Retry slow or failed requests."""
    for attempt in range(1, ATTEMPTS + 1):
        try:
            response = requests.get(url, params=params, timeout=(20, 120))
            if response.ok:
                return response.json()
            problem = f"HTTP {response.status_code}"
            if response.status_code == 400:
                raise SystemExit(f"{problem}: {response.text[:200]}")
        except (requests.RequestException, ValueError) as error:
            problem = type(error).__name__
        if attempt < ATTEMPTS:
            print(f"  {problem}. Retrying ({attempt + 1} of {ATTEMPTS})...")
            time.sleep(5 * attempt)
    raise SystemExit(f"Still failing ({problem}). Wait a few minutes and run the command again.")


def fetch_chunk(start, end):
    data = request_json({
        "latitude": LATITUDE, "longitude": LONGITUDE, "timezone": "Asia/Karachi",
        "hourly": ",".join(SOURCE_COLUMNS),
        "start_date": f"{start:%Y-%m-%d}", "end_date": f"{end:%Y-%m-%d}"
    })
    frame = pd.DataFrame(data["hourly"]).rename(columns={"time": "timestamp", **SOURCE_COLUMNS})
    return frame


def clean(frame, now):
    """One row per past hour, with short gaps filled and marked."""
    df = frame.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df[df["timestamp"] <= now]                      # drop hours that are still forecasts
    df = df.drop_duplicates("timestamp").set_index("timestamp").sort_index()
    df[POLLUTANTS] = df[POLLUTANTS].apply(pd.to_numeric, errors="coerce")
    df[POLLUTANTS] = df[POLLUTANTS].where(df[POLLUTANTS] >= 0)   # negative values are errors
    df = df.reindex(pd.date_range(df.index.min(), df.index.max(), freq="h", name="timestamp"))

    empty = df["pm2_5"].isna()
    gap_length = empty.groupby((~empty).cumsum()).transform("sum")
    fill = empty & (gap_length <= MAX_GAP_HOURS)
    # forward fill only: a value never uses information from later hours
    df.loc[fill, POLLUTANTS] = df[POLLUTANTS].ffill()[fill]
    df["aqi_imputed"] = fill.astype(int)
    df["aqi"] = df["pm2_5"].map(lambda v: us_aqi_from_pm25(v) if pd.notna(v) else None)
    return df.reset_index()


def main():
    now = pd.Timestamp.now(tz="Asia/Karachi").tz_localize(None).floor("h")
    frames = []
    start = pd.Timestamp(START)
    while start <= now:
        end = min(start + pd.Timedelta(days=CHUNK_DAYS - 1), now.normalize())
        print(f"Downloading {start:%d %b %Y} to {end:%d %b %Y}...")
        frames.append(fetch_chunk(start, end))
        start = end + pd.Timedelta(days=1)

    df = clean(pd.concat(frames, ignore_index=True), now)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT, index=False)

    print("\nSaved to:", OUTPUT)
    print("Hours:", len(df), "|", df["timestamp"].min(), "to", df["timestamp"].max())
    print("Filled short gaps:", int(df["aqi_imputed"].sum()))
    print("Still missing:", int(df["aqi"].isna().sum()))
    print("\nAQI summary:\n", df["aqi"].describe().round(1).to_string())


if __name__ == "__main__":
    main()