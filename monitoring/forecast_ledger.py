
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
LEDGER_FILE = BASE_DIR / "monitoring" / "forecast_ledger.csv"

TARGETS = [
    "temperature",
    "humidity",
    "precipitation",
    "rain_probability",
    "uv_index",
    "wind_speed",
    "wind_direction"
]

LEDGER_COLUMNS = [
    "forecast_generated_at",
    "forecast_timestamp",
    "target",
    "predicted_value",
    "actual_value",
    "absolute_error",
    "data_source"
]


def record_forecast(forecast):
    if not isinstance(forecast, pd.DataFrame):
        raise TypeError("Forecast must be a pandas DataFrame.")

    if forecast.empty:
        raise ValueError("Forecast is empty.")

    if "timestamp" not in forecast.columns:
        raise ValueError("Forecast is missing its timestamp column.")

    missing = [
        target for target in TARGETS
        if target not in forecast.columns
    ]

    if missing:
        raise ValueError(f"Forecast is missing targets: {missing}")

    generated_at = pd.Timestamp.now(
        tz="Asia/Karachi"
    ).isoformat()

    records = []

    for _, row in forecast.iterrows():
        for target in TARGETS:
            records.append({
                "forecast_generated_at": generated_at,
                "forecast_timestamp": pd.Timestamp(
                    row["timestamp"]
                ).isoformat(),
                "target": target,
                "predicted_value": float(row[target]),
                "actual_value": None,
                "absolute_error": None,
                "data_source": "Open-Meteo"
            })

    new_records = pd.DataFrame(records, columns=LEDGER_COLUMNS)

    if LEDGER_FILE.exists():
        existing = pd.read_csv(LEDGER_FILE)
        combined = pd.concat(
            [existing, new_records],
            ignore_index=True
        )
    else:
        combined = new_records

    combined = combined.drop_duplicates(
        subset=[
            "forecast_generated_at",
            "forecast_timestamp",
            "target"
        ],
        keep="last"
    )

    combined.to_csv(LEDGER_FILE, index=False)

    print(f"Forecast records added: {len(new_records)}")
    print(f"Ledger location: {LEDGER_FILE}")

    return new_records


def update_actuals(actuals):
    if not isinstance(actuals, pd.DataFrame):
        raise TypeError("Actual weather data must be a pandas DataFrame.")

    if not LEDGER_FILE.exists():
        raise FileNotFoundError("Forecast ledger does not exist.")

    if "timestamp" not in actuals.columns:
        raise ValueError("Actual weather data is missing timestamp.")

    ledger = pd.read_csv(LEDGER_FILE)

    ledger["forecast_timestamp"] = pd.to_datetime(
        ledger["forecast_timestamp"],
        utc=True
    )

    actuals = actuals.copy()
    actuals["timestamp"] = pd.to_datetime(
        actuals["timestamp"],
        utc=True
    )

    updated_count = 0

    for target in TARGETS:
        if target not in actuals.columns:
            continue

        target_actuals = actuals[
            ["timestamp", target]
        ].dropna()

        actual_lookup = dict(
            zip(
                target_actuals["timestamp"],
                target_actuals[target]
            )
        )

        mask = (
            (ledger["target"] == target)
            & ledger["forecast_timestamp"].isin(actual_lookup)
        )

        for index in ledger.index[mask]:
            timestamp = ledger.at[index, "forecast_timestamp"]
            actual_value = float(actual_lookup[timestamp])

            ledger.at[index, "actual_value"] = actual_value

            predicted_value = float(
                ledger.at[index, "predicted_value"]
            )

            ledger.at[index, "absolute_error"] = abs(
                predicted_value - actual_value
            )

            updated_count += 1

    ledger.to_csv(LEDGER_FILE, index=False)

    print(f"Actual values matched: {updated_count}")
    print("Forecast ledger updated.")

    return ledger


if __name__ == "__main__":
    from agents.forecast_agent import generate_forecast

    print("Generating forecast for ledger...")

    forecast = generate_forecast()

    print("Recording forecast...")
    record_forecast(forecast)

    print("\nForecast ledger preview:")
    print(pd.read_csv(LEDGER_FILE).tail(10).to_string(index=False))
