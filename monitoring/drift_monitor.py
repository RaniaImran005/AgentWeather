
import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import ks_2samp

from agents.forecast_agent import fetch_weather_history

BASE_DIR = Path(__file__).resolve().parents[1]
REFERENCE_FILE = BASE_DIR / "data" / "processed" / "training_dataset.csv"

SIGNIFICANCE_LEVEL = 0.05
MINIMUM_SAMPLES = 20
RANDOM_STATE = 42

MONITORED_FEATURES = [
    "temperature",
    "humidity",
    "dew_point",
    "feels_like",
    "precipitation",
    "pressure",
    "cloud_cover",
    "wind_speed",
    "wind_direction_sin",
    "wind_direction_cos",
    "shortwave_radiation",
    "uv_index"
]


def load_reference_data():
    if not REFERENCE_FILE.exists():
        raise FileNotFoundError(
            f"Reference dataset not found: {REFERENCE_FILE}"
        )

    reference = pd.read_csv(REFERENCE_FILE)
    reference["timestamp"] = pd.to_datetime(reference["timestamp"])

    missing = [
        feature for feature in MONITORED_FEATURES
        if feature not in reference.columns
    ]

    if missing:
        raise ValueError(
            f"Missing reference features: {missing}"
        )

    return reference


def load_recent_data():
    print("Fetching recent live weather data from Open-Meteo...")

    recent = fetch_weather_history()

    if not isinstance(recent, pd.DataFrame):
        raise TypeError("Live weather data must be a pandas DataFrame.")

    if recent.empty:
        raise ValueError("No recent weather records were returned.")

    recent = recent.copy()
    recent["timestamp"] = pd.to_datetime(recent["timestamp"])

    if "wind_direction" not in recent.columns:
        raise ValueError("Live data is missing wind_direction.")

    wind_radians = np.deg2rad(recent["wind_direction"])

    recent["wind_direction_sin"] = np.sin(wind_radians)
    recent["wind_direction_cos"] = np.cos(wind_radians)

    missing = [
        feature for feature in MONITORED_FEATURES
        if feature not in recent.columns
    ]

    if missing:
        raise ValueError(
            f"Missing live weather features: {missing}"
        )

    return recent

def prepare_reference_sample(reference, recent):
    latest_month = recent["timestamp"].max().month

    seasonal_reference = reference[
        reference["timestamp"].dt.month == latest_month
    ].copy()

    if len(seasonal_reference) < MINIMUM_SAMPLES:
        raise ValueError(
            "Not enough historical observations for the matching month."
        )

    sample_size = min(len(seasonal_reference), len(recent))

    reference_sample = seasonal_reference.sample(
        n=sample_size,
        random_state=RANDOM_STATE
    )

    recent_sample = recent.sample(
        n=sample_size,
        random_state=RANDOM_STATE
    )

    return reference_sample, recent_sample


def detect_feature_drift(reference, recent):
    results = []
    number_of_tests = len(MONITORED_FEATURES)
    corrected_significance = SIGNIFICANCE_LEVEL / number_of_tests

    for feature in MONITORED_FEATURES:
        reference_values = pd.to_numeric(
            reference[feature],
            errors="coerce"
        ).dropna()

        recent_values = pd.to_numeric(
            recent[feature],
            errors="coerce"
        ).dropna()

        if (
            len(reference_values) < MINIMUM_SAMPLES
            or len(recent_values) < MINIMUM_SAMPLES
        ):
            results.append({
                "feature": feature,
                "reference_samples": len(reference_values),
                "recent_samples": len(recent_values),
                "ks_statistic": None,
                "p_value": None,
                "drift_detected": None,
                "status": "INSUFFICIENT_DATA"
            })
            continue

        statistic, p_value = ks_2samp(
            reference_values,
            recent_values
        )

        drift_detected = p_value < corrected_significance

        results.append({
            "feature": feature,
            "reference_samples": len(reference_values),
            "recent_samples": len(recent_values),
            "ks_statistic": round(float(statistic), 4),
            "p_value": round(float(p_value), 6),
            "drift_detected": bool(drift_detected),
            "status": "DRIFT" if drift_detected else "STABLE"
        })

    return pd.DataFrame(results)


def generate_drift_report(recent):
    reference = load_reference_data()

    reference_sample, recent_sample = prepare_reference_sample(
        reference,
        recent
    )

    results = detect_feature_drift(
        reference_sample,
        recent_sample
    )

    valid_results = results[
        results["drift_detected"].notna()
    ]

    drift_count = int(
        valid_results["drift_detected"].sum()
    )

    insufficient_count = int(
        (results["status"] == "INSUFFICIENT_DATA").sum()
    )

    return {
        "total_features": len(MONITORED_FEATURES),
        "features_tested": len(valid_results),
        "drifted_features": drift_count,
        "stable_features": len(valid_results) - drift_count,
        "insufficient_features": insufficient_count,
        "retraining_recommended": drift_count > 0,
        "results": results
    }


if __name__ == "__main__":
    print("Loading historical reference dataset...")

    reference = load_reference_data()

    recent = load_recent_data()

    print("Matching historical observations by calendar month...")

    report = generate_drift_report(recent)

    print("\n" + "=" * 79)
    print("AGENTWEATHER - LIVE FEATURE DRIFT REPORT")
    print("=" * 79)

    print(report["results"].to_string(index=False))

    print("\n" + "-" * 75)
    print(f"Total features: {report['total_features']}")
    print(f"Features tested: {report['features_tested']}")
    print(f"Drifted features: {report['drifted_features']}")
    print(f"Stable features: {report['stable_features']}")
    print(f"Insufficient data: {report['insufficient_features']}")
    print(
        "Retraining recommended:",
        report["retraining_recommended"]
    )
    print("-" * 75)
