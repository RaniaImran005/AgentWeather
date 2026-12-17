
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data" / "processed" / "model_datasets"
MODEL_DIR = ROOT_DIR / "models" / "trained"
REPORT_DIR = ROOT_DIR / "reports"

HISTORY_FILE = ROOT_DIR / "data" / "historical" / "historical_weather_enriched.csv"

TARGETS = [
    "temperature",
    "humidity",
    "precipitation",
    "rain_probability",
    "uv_index",
    "wind_speed",
    "wind_direction"
]


def calculate_metrics(actual, predicted, target):
    if target == "wind_direction":
        errors = ((predicted - actual + 180) % 360) - 180
        mae = np.mean(np.abs(errors))
        rmse = np.sqrt(np.mean(errors ** 2))
        r2 = np.nan
    else:
        mae = mean_absolute_error(actual, predicted)
        rmse = np.sqrt(mean_squared_error(actual, predicted))
        r2 = r2_score(actual, predicted)

    return mae, rmse, r2


def get_feature_columns(df):
    excluded = ["timestamp", "target", "split"]

    return [
        column
        for column in df.select_dtypes(include="number").columns
        if column not in excluded
    ]


def load_validation_candidates():
    candidates = []

    baseline = pd.read_csv(
        REPORT_DIR / "baseline_validation_metrics.csv"
    )

    for _, row in baseline.iterrows():
        candidates.append({
            "target": row["target"],
            "model": "persistence",
            "mae": float(row["mae"]),
            "rmse": float(row["rmse"]),
            "r2": float(row["r2"])
        })

    classical = pd.read_csv(
        REPORT_DIR / "classical_model_validation_metrics.csv"
    )

    for _, row in classical.iterrows():
        candidates.append({
            "target": row["target"],
            "model": row["algorithm"],
            "mae": float(row["mae"]),
            "rmse": float(row["rmse"]),
            "r2": float(row["r2"])
        })

    lstm_file = REPORT_DIR / "lstm_sequence_comparison.csv"

    if lstm_file.exists():
        lstm = pd.read_csv(lstm_file)

        best_lstm = lstm.sort_values("rmse").iloc[0]

        candidates.append({
            "target": best_lstm["target"],
            "model": "lstm",
            "mae": float(best_lstm["mae"]),
            "rmse": float(best_lstm["rmse"]),
            "r2": float(best_lstm["r2"])
        })

    return pd.DataFrame(candidates)


def select_models(validation_results):
    selections = []

    for target in TARGETS:
        target_results = validation_results[
            validation_results["target"] == target
        ].copy()

        target_results = target_results.sort_values("rmse")

        winner = target_results.iloc[0]

        if winner["model"] == "lstm":
            raise ValueError(
                "LSTM was selected, but this script does not "
                "yet support its test evaluation."
            )

        selections.append({
            "target": target,
            "selected_model": winner["model"],
            "validation_mae": winner["mae"],
            "validation_rmse": winner["rmse"],
            "validation_r2": winner["r2"]
        })

    return pd.DataFrame(selections)


def evaluate_persistence(target, test, history):
    current_values = history[["timestamp", target]].copy()

    current_values = current_values.rename(
        columns={target: "prediction"}
    )

    merged = test[["timestamp", "target"]].merge(
        current_values,
        on="timestamp",
        how="left"
    )

    merged = merged.dropna(
        subset=["target", "prediction"]
    )

    return (
        merged["target"].to_numpy(),
        merged["prediction"].to_numpy(),
        merged["timestamp"].to_numpy()
    )


def evaluate_classical(target, model_name, test):
    feature_columns = get_feature_columns(test)

    X_test = test[feature_columns]
    actual = test["target"].to_numpy()

    model_path = MODEL_DIR / f"{target}_{model_name}.joblib"
    model = joblib.load(model_path)

    if target == "wind_direction":
        predicted_sin = model["sin_model"].predict(X_test)
        predicted_cos = model["cos_model"].predict(X_test)

        predicted = np.rad2deg(
            np.arctan2(predicted_sin, predicted_cos)
        ) % 360
    else:
        predicted = model.predict(X_test)

    return actual, predicted, test["timestamp"].to_numpy()


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    history = pd.read_csv(
        HISTORY_FILE,
        parse_dates=["timestamp"]
    )

    history["timestamp"] = pd.to_datetime(
        history["timestamp"]
    )

    validation_results = load_validation_candidates()

    validation_results.to_csv(
        REPORT_DIR / "unified_validation_comparison.csv",
        index=False
    )

    selected = select_models(validation_results)

    selected.to_csv(
        REPORT_DIR / "selected_models.csv",
        index=False
    )

    print("\nUNIFIED VALIDATION COMPARISON")
    print("=" * 70)

    for target in TARGETS:
        print(f"\n{target.upper()}")

        rows = validation_results[
            validation_results["target"] == target
        ].sort_values("rmse")

        print(
            rows[["model", "mae", "rmse", "r2"]].to_string(
                index=False
            )
        )

    print("\nSELECTED MODELS")
    print("=" * 70)
    print(selected.to_string(index=False))

    test_metrics = []
    all_predictions = []

    for _, selection in selected.iterrows():
        target = selection["target"]
        model_name = selection["selected_model"]

        print(f"\nEvaluating {target}: {model_name}")

        dataset = pd.read_csv(
            DATA_DIR / f"{target}_dataset.csv",
            parse_dates=["timestamp"]
        )

        test = dataset[
            dataset["split"] == "test"
        ].copy()

        if model_name == "persistence":
            actual, predicted, timestamps = evaluate_persistence(
                target,
                test,
                history
            )
        else:
            actual, predicted, timestamps = evaluate_classical(
                target,
                model_name,
                test
            )

        mae, rmse, r2 = calculate_metrics(
            actual,
            predicted,
            target
        )

        test_metrics.append({
            "target": target,
            "selected_model": model_name,
            "test_samples": len(actual),
            "mae": mae,
            "rmse": rmse,
            "r2": r2
        })

        prediction_df = pd.DataFrame({
            "timestamp": timestamps,
            "target": target,
            "selected_model": model_name,
            "actual": actual,
            "predicted": predicted,
            "absolute_error": np.abs(
                ((predicted - actual + 180) % 360) - 180
                if target == "wind_direction"
                else actual - predicted
            )
        })

        all_predictions.append(prediction_df)

        print("Test samples:", len(actual))
        print("MAE:", round(mae, 4))
        print("RMSE:", round(rmse, 4))
        print(
            "R2:",
            round(r2, 4) if pd.notna(r2)
            else "Not applicable"
        )

    metrics_df = pd.DataFrame(test_metrics)

    metrics_df.to_csv(
        REPORT_DIR / "unified_test_metrics.csv",
        index=False
    )

    predictions_df = pd.concat(
        all_predictions,
        ignore_index=True
    )

    predictions_df.to_csv(
        REPORT_DIR / "unified_test_predictions.csv",
        index=False
    )

    print("\n" + "=" * 70)
    print("UNIFIED MODEL EVALUATION COMPLETED")
    print("=" * 70)

    print("\nFinal test metrics:")
    print(metrics_df.to_string(index=False))

    print("\nSaved reports:")
    print(REPORT_DIR / "unified_validation_comparison.csv")
    print(REPORT_DIR / "selected_models.csv")
    print(REPORT_DIR / "unified_test_metrics.csv")
    print(REPORT_DIR / "unified_test_predictions.csv")


if __name__ == "__main__":
    main()
