
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data" / "processed" / "model_datasets"
HISTORY_FILE = ROOT_DIR / "data" / "historical" / "historical_weather_enriched.csv"
OUTPUT_DIR = ROOT_DIR / "reports"

TARGETS = [
    "temperature",
    "humidity",
    "precipitation",
    "rain_probability",
    "uv_index",
    "wind_speed",
    "wind_direction"
]

def evaluate_target(target, history):
    dataset_file = DATA_DIR / f"{target}_dataset.csv"
    df = pd.read_csv(dataset_file, parse_dates=["timestamp"])

    current_values = history[["timestamp", target]].copy()
    current_values = current_values.rename(
        columns={target: "baseline_prediction"}
    )

    df = df.merge(current_values, on="timestamp", how="left")
    validation = df[df["split"] == "validation"].copy()
    validation = validation.dropna(
        subset=["baseline_prediction", "target"]
    )

    actual = validation["target"].to_numpy()
    predicted = validation["baseline_prediction"].to_numpy()

    if len(validation) == 0:
        raise ValueError(f"No baseline samples available for {target}")

    if target == "wind_direction":
        errors = ((predicted - actual + 180) % 360) - 180
        mae = np.mean(np.abs(errors))
        rmse = np.sqrt(np.mean(errors ** 2))
        r2 = np.nan
    else:
        mae = mean_absolute_error(actual, predicted)
        rmse = np.sqrt(mean_squared_error(actual, predicted))
        r2 = r2_score(actual, predicted)

    return {
        "target": target,
        "validation_samples": len(validation),
        "mae": mae,
        "rmse": rmse,
        "r2": r2
    }

def main():
    history = pd.read_csv(
        HISTORY_FILE,
        parse_dates=["timestamp"]
    )

    results = []

    for target in TARGETS:
        result = evaluate_target(target, history)
        results.append(result)

        print("\n" + "=" * 45)
        print(target.upper())
        print("=" * 45)
        print("Validation samples:", result["validation_samples"])
        print("MAE:", round(result["mae"], 4))
        print("RMSE:", round(result["rmse"], 4))
        print(
            "R2:",
            round(result["r2"], 4)
            if pd.notna(result["r2"])
            else "Not applicable"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results_df = pd.DataFrame(results)
    output_file = OUTPUT_DIR / "baseline_validation_metrics.csv"
    results_df.to_csv(output_file, index=False)

    print("\nBaseline evaluation completed.")
    print("Saved to:", output_file)

if __name__ == "__main__":
    main()
