
import os
from pathlib import Path

import hopsworks
import pandas as pd
from dotenv import load_dotenv


FEATURE_GROUP_NAME = "karachi_weather_features"
FEATURE_GROUP_VERSION = 1
DATASET_PATH = Path("data/processed/training_dataset.csv")


def connect_to_hopsworks():
    load_dotenv(override=True)

    project_name = os.getenv("HOPSWORKS_PROJECT_NAME")
    api_key = os.getenv("HOPSWORKS_API_KEY")

    if not project_name:
        raise ValueError("HOPSWORKS_PROJECT_NAME is missing from .env")

    if not api_key:
        raise ValueError("HOPSWORKS_API_KEY is missing from .env")

    return hopsworks.login(
        project=project_name,
        api_key_value=api_key,
        engine="python"
    )


def get_feature_store():
    project = connect_to_hopsworks()
    return project.get_feature_store()


def prepare_weather_features(data_path=DATASET_PATH):
    if not Path(data_path).exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    df = pd.read_csv(data_path)

    required_columns = {"timestamp", "city", "source"}

    missing_columns = required_columns.difference(df.columns)

    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    if df["source"].isna().any():
        raise ValueError("Source column contains missing values")

    allowed_sources = {"Open-Meteo Historical Weather API"}

    if not set(df["source"].unique()).issubset(allowed_sources):
        raise ValueError("Unexpected data source detected. Upload cancelled.")

    if df["city"].isna().any() or df["timestamp"].isna().any():
        raise ValueError("City or timestamp contains missing values")

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="raise")

    if df.duplicated(subset=["city", "timestamp"]).any():
        raise ValueError("Duplicate city and timestamp combinations detected")

    target_columns = [
        column for column in df.columns
        if column.startswith("target_")
    ]

    feature_df = df.drop(
        columns=target_columns + ["source"]
    )

    if any("aqi" in column.lower() for column in feature_df.columns):
        raise ValueError("AQI data detected. Upload cancelled.")

    if any(column.startswith("target_") for column in feature_df.columns):
        raise ValueError("Target leakage detected")

    feature_df = feature_df.sort_values(
        ["city", "timestamp"]
    ).reset_index(drop=True)

    return feature_df


def create_weather_feature_group(feature_store):
    return feature_store.get_or_create_feature_group(
        name=FEATURE_GROUP_NAME,
        version=FEATURE_GROUP_VERSION,
        description=(
            "Historical hourly Karachi weather features from "
            "Open-Meteo. Timestamps represent Asia/Karachi local time. "
            "Future forecasting targets are excluded."
        ),
        primary_key=["city"],
        event_time="timestamp",
        online_enabled=False,
        time_travel_format="HUDI"
    )


def upload_weather_features():
    feature_df = prepare_weather_features()
    feature_store = get_feature_store()
    feature_group = create_weather_feature_group(feature_store)

    feature_group.insert(
        feature_df,
        write_options={"wait_for_job": True}
    )

    return len(feature_df)
