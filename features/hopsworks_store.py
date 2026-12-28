"""Hopsworks Feature Store and Model Registry for AgentWeather."""
import hashlib
import os
import shutil
import tempfile
import time
from pathlib import Path

import hopsworks
import pandas as pd
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
TRAINING_FILE = ROOT / "data" / "processed" / "training_dataset.csv"
WEATHER_FILE = ROOT / "data" / "historical" / "historical_weather_enriched.csv"
AIR_FILE = ROOT / "data" / "historical" / "air_quality.csv"
MODEL_DIR = ROOT / "models" / "trained"

FEATURES = ("karachi_features", "Model inputs and 24-hour-ahead targets, one row per hour.")
OBSERVATIONS = ("karachi_observations", "Raw hourly weather and air quality for Karachi.")


def connect_to_hopsworks():
    load_dotenv(ROOT / ".env", override=False)
    project_name = os.getenv("HOPSWORKS_PROJECT_NAME")
    api_key = os.getenv("HOPSWORKS_API_KEY")
    if not project_name:
        raise ValueError("HOPSWORKS_PROJECT_NAME is missing from .env")
    if not api_key:
        raise ValueError("HOPSWORKS_API_KEY is missing from .env")
    return hopsworks.login(project=project_name, api_key_value=api_key, engine="python")


# ------------------------------------------------------------ feature store
def prepare(frame):
    """Same types on every insert, one row per city and hour."""
    df = frame.drop(columns=["source"], errors="ignore").copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["city"] = "Karachi"
    numbers = [c for c in df.columns if c not in ("timestamp", "city")]
    df[numbers] = df[numbers].apply(pd.to_numeric, errors="coerce").astype("float64")
    return df.drop_duplicates(["city", "timestamp"], keep="last").sort_values("timestamp")


def only_new(feature_group, df):
    """Drop hours that are already stored.

    Updating a stored row crashes the Hopsworks job (Hudi cannot compare the
    timestamps), so the pipeline only ever adds rows.
    """
    if feature_group.id is None:                     # group not created yet
        return df
    stored = pd.to_datetime(feature_group.select(["timestamp"]).read()["timestamp"])
    if stored.dt.tz is not None:
        stored = stored.dt.tz_convert("UTC").dt.tz_localize(None)
    return df[~df["timestamp"].isin(stored)]


def add_rows(feature_group, frame, attempts=3, wait=30):
    """Insert the hours not stored yet, retrying if the Hopsworks job fails.

    Hudi's metadata writes can fail at random on the server (apache/hudi issue
    20812). A failed job commits nothing, so trying again is safe.
    """
    for attempt in range(1, attempts + 1):
        df = only_new(feature_group, frame)
        if df.empty:
            return 0
        try:
            # skip_offsets: do not replay the rows left behind by an earlier failed job
            feature_group.insert(df, write_options={"wait_for_job": True, "skip_offsets": True})
            return len(df)
        except Exception as error:
            if attempt == attempts:
                raise
            print(f"Insert attempt {attempt} failed ({type(error).__name__}), retrying...")
            time.sleep(wait)


def insert_rows(project, frame, group):
    """Add the rows that are not stored yet. Returns how many were added."""
    name, description = group
    feature_group = project.get_feature_store().get_or_create_feature_group(
        name=name, version=1, description=description + " Times are Asia/Karachi.",
        primary_key=["city", "timestamp"], event_time="timestamp",
        online_enabled=False, time_travel_format="HUDI")
    return add_rows(feature_group, prepare(frame))


def log_group(store, group, keys):
    name, description = group
    return store.get_or_create_feature_group(
        name=name, version=1, description=description + " Times are Asia/Karachi.",
        primary_key=keys, event_time="timestamp",
        online_enabled=False, time_travel_format="HUDI")


def append_log(project, frame, group, keys):
    """Add log rows. A time that is already logged is skipped, never updated."""
    return add_rows(log_group(project.get_feature_store(), group, keys), frame)


def read_log(project, group, keys):
    """All rows of a log, oldest first. Empty if nothing has been logged yet."""
    feature_group = log_group(project.get_feature_store(), group, keys)
    if feature_group.id is None:
        return pd.DataFrame()
    df = feature_group.read()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    if df["timestamp"].dt.tz is not None:
        df["timestamp"] = df["timestamp"].dt.tz_convert("UTC").dt.tz_localize(None)
    return df.sort_values("timestamp").reset_index(drop=True)


def upload_history():
    """Upload the backfilled features and raw observations."""
    features = pd.read_csv(TRAINING_FILE)
    raw = pd.read_csv(WEATHER_FILE).merge(pd.read_csv(AIR_FILE), on="timestamp", how="left")
    project = connect_to_hopsworks()
    insert_rows(project, raw, OBSERVATIONS)
    insert_rows(project, features, FEATURES)
    return len(raw), len(features)


def read_training_data():
    store = connect_to_hopsworks().get_feature_store()
    df = store.get_feature_group(FEATURES[0], version=1).read()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    if df["timestamp"].dt.tz is not None:                # stored clock time is Karachi time
        df["timestamp"] = df["timestamp"].dt.tz_convert("UTC").dt.tz_localize(None)
    return df.sort_values("timestamp").reset_index(drop=True)


# ------------------------------------------------------------ model registry
def latest_model(registry, name):
    try:
        versions = registry.get_models(name)
    except Exception as error:          # raised when the name is not registered yet
        print(f"  {name}: not found in the registry ({type(error).__name__})")
        return None
    return max(versions, key=lambda m: m.version) if versions else None


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def publish_model(registry, target, path, metrics):
    """Upload a new version, unless this exact file is already the latest one."""
    name, marker = f"karachi_{target}", f"file={file_hash(path)}"
    current = latest_model(registry, name)
    if current is not None and marker in (current.description or ""):
        return "unchanged"
    model = registry.python.create_model(
        name, metrics={k: v for k, v in metrics.items() if v == v},     # drop NaN
        description=f"Forecasts {target} 24 hours ahead. {marker}")
    with tempfile.TemporaryDirectory() as folder:
        shutil.copy(path, Path(folder) / path.name)
        model.save(folder)
    return "uploaded"


def download_models(targets):
    """Fetch the latest version of each model, for GitHub Actions and deployment."""
    registry = connect_to_hopsworks().get_model_registry()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    fetched = []
    for target in targets:
        model = latest_model(registry, f"karachi_{target}")
        if model is None:
            continue
        folder = Path(model.download())
        shutil.copy(folder / f"{target}_best.joblib", MODEL_DIR / f"{target}_best.joblib")
        fetched.append(target)
    return fetched