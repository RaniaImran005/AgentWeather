
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data" / "processed" / "model_datasets"
MODEL_DIR = ROOT_DIR / "models" / "trained"
REPORT_DIR = ROOT_DIR / "reports"

TARGET = "temperature"
SEQUENCE_LENGTH = 72

FEATURES = [
    "temperature",
    "humidity",
    "pressure",
    "wind_speed",
    "hour_sin",
    "hour_cos"
]


def main():
    df = pd.read_csv(
        DATA_DIR / f"{TARGET}_dataset.csv"
    )

    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    X = df[FEATURES].to_numpy(dtype=np.float32)
    y = df["target"].to_numpy(dtype=np.float32)
    splits = df["split"].to_numpy()

    scaler_path = MODEL_DIR / "temperature_lstm_scalers.joblib"

    scalers = joblib.load(scaler_path)

    x_scaler = scalers["x_scaler"]
    y_scaler = scalers["y_scaler"]

    X_scaled = x_scaler.transform(X).astype(np.float32)

    y_scaled = y_scaler.transform(
        y.reshape(-1, 1)
    ).flatten()

    sequences = []
    targets = []
    timestamps = []
    sequence_splits = []

    for i in range(SEQUENCE_LENGTH - 1, len(X_scaled)):
        sequences.append(
            X_scaled[i - SEQUENCE_LENGTH + 1:i + 1]
        )

        targets.append(y_scaled[i])
        timestamps.append(df.loc[i, "timestamp"])
        sequence_splits.append(splits[i])

    X_sequences = np.asarray(
        sequences,
        dtype=np.float32
    )

    y_sequences = np.asarray(
        targets,
        dtype=np.float32
    )

    sequence_splits = np.asarray(sequence_splits)

    test_mask = sequence_splits == "test"

    X_test = X_sequences[test_mask]
    y_test = y_sequences[test_mask]

    test_timestamps = np.asarray(timestamps)[test_mask]

    model_path = MODEL_DIR / "temperature_lstm_seq72.keras"

    model = tf.keras.models.load_model(model_path)

    predictions_scaled = model.predict(
        X_test,
        verbose=0
    )

    predictions = y_scaler.inverse_transform(
        predictions_scaled
    ).flatten()

    actual = y_scaler.inverse_transform(
        y_test.reshape(-1, 1)
    ).flatten()

    mae = mean_absolute_error(actual, predictions)

    rmse = np.sqrt(
        mean_squared_error(actual, predictions)
    )

    r2 = r2_score(actual, predictions)

    print("\nBEST LSTM TEST RESULTS")
    print("=" * 50)
    print("Sequence length:", SEQUENCE_LENGTH)
    print("Test samples:", len(actual))
    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))
    print("R2:", round(r2, 4))

    predictions_df = pd.DataFrame({
        "timestamp": test_timestamps,
        "actual_temperature": actual,
        "predicted_temperature": predictions,
        "absolute_error": np.abs(actual - predictions)
    })

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    predictions_path = REPORT_DIR / "best_lstm_test_predictions.csv"

    predictions_df.to_csv(
        predictions_path,
        index=False
    )

    metrics = pd.DataFrame([{
        "target": TARGET,
        "model": "LSTM",
        "sequence_length": SEQUENCE_LENGTH,
        "test_samples": len(actual),
        "mae": mae,
        "rmse": rmse,
        "r2": r2
    }])

    metrics_path = REPORT_DIR / "best_lstm_test_metrics.csv"

    metrics.to_csv(
        metrics_path,
        index=False
    )

    print("\nSaved predictions:", predictions_path)
    print("Saved metrics:", metrics_path)


if __name__ == "__main__":
    main()
