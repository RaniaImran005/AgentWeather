
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tensorflow.keras.callbacks import EarlyStopping

from models.lstm_model import build_lstm

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data" / "processed" / "model_datasets"
MODEL_DIR = ROOT_DIR / "models" / "trained"
REPORT_DIR = ROOT_DIR / "reports"

TARGET = "temperature"
SEQUENCE_LENGTH = 24

FEATURES = [
    "temperature",
    "humidity",
    "pressure",
    "wind_speed",
    "hour_sin",
    "hour_cos"
]


def create_sequences(X, y, sequence_length):
    sequences = []
    targets = []
    indices = []

    for i in range(sequence_length - 1, len(X)):
        sequences.append(
            X[i - sequence_length + 1:i + 1]
        )
        targets.append(y[i])
        indices.append(i)

    return (
        np.array(sequences, dtype=np.float32),
        np.array(targets, dtype=np.float32),
        np.array(indices)
    )


def calculate_metrics(actual, predictions):
    mae = mean_absolute_error(actual, predictions)
    rmse = np.sqrt(mean_squared_error(actual, predictions))
    r2 = r2_score(actual, predictions)

    return mae, rmse, r2


def main():
    tf.keras.utils.set_random_seed(42)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    file_path = DATA_DIR / f"{TARGET}_dataset.csv"

    df = pd.read_csv(file_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    X = df[FEATURES].to_numpy(dtype=np.float32)
    y = df["target"].to_numpy(dtype=np.float32)
    splits = df["split"].to_numpy()

    train_mask = splits == "train"

    x_scaler = StandardScaler()
    y_scaler = StandardScaler()

    x_scaler.fit(X[train_mask])

    y_scaler.fit(
        y[train_mask].reshape(-1, 1)
    )

    X_scaled = x_scaler.transform(X).astype(np.float32)

    y_scaled = y_scaler.transform(
        y.reshape(-1, 1)
    ).flatten()

    X_sequences, y_sequences, indices = create_sequences(
        X_scaled,
        y_scaled,
        SEQUENCE_LENGTH
    )

    sequence_splits = splits[indices]

    X_train = X_sequences[sequence_splits == "train"]
    y_train = y_sequences[sequence_splits == "train"]

    X_val = X_sequences[sequence_splits == "validation"]
    y_val = y_sequences[sequence_splits == "validation"]

    X_test = X_sequences[sequence_splits == "test"]
    y_test = y_sequences[sequence_splits == "test"]

    print("\nLSTM TRAINING")
    print("=" * 45)
    print("Target:", TARGET)
    print("Features:", FEATURES)
    print("Sequence length:", SEQUENCE_LENGTH)
    print("Training sequences:", len(X_train))
    print("Validation sequences:", len(X_val))
    print("Testing sequences:", len(X_test))

    model = build_lstm(
        SEQUENCE_LENGTH,
        len(FEATURES)
    )

    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    )

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=30,
        batch_size=64,
        callbacks=[early_stopping],
        shuffle=False,
        verbose=1
    )

    val_predictions_scaled = model.predict(
        X_val,
        verbose=0
    )

    val_predictions = y_scaler.inverse_transform(
        val_predictions_scaled
    ).flatten()

    val_actual = y_scaler.inverse_transform(
        y_val.reshape(-1, 1)
    ).flatten()

    val_mae, val_rmse, val_r2 = calculate_metrics(
        val_actual,
        val_predictions
    )

    test_predictions_scaled = model.predict(
        X_test,
        verbose=0
    )

    test_predictions = y_scaler.inverse_transform(
        test_predictions_scaled
    ).flatten()

    test_actual = y_scaler.inverse_transform(
        y_test.reshape(-1, 1)
    ).flatten()

    test_mae, test_rmse, test_r2 = calculate_metrics(
        test_actual,
        test_predictions
    )

    print("\nLSTM VALIDATION RESULTS")
    print("=" * 45)
    print("MAE:", round(val_mae, 4))
    print("RMSE:", round(val_rmse, 4))
    print("R2:", round(val_r2, 4))

    print("\nLSTM TEST RESULTS")
    print("=" * 45)
    print("MAE:", round(test_mae, 4))
    print("RMSE:", round(test_rmse, 4))
    print("R2:", round(test_r2, 4))

    model_path = MODEL_DIR / f"{TARGET}_lstm.keras"

    scaler_path = MODEL_DIR / f"{TARGET}_lstm_scalers.joblib"

    model.save(model_path)

    joblib.dump(
        {
            "x_scaler": x_scaler,
            "y_scaler": y_scaler,
            "features": FEATURES,
            "sequence_length": SEQUENCE_LENGTH
        },
        scaler_path
    )

    test_comparison = pd.DataFrame({
        "timestamp": df.loc[
            indices[sequence_splits == "test"],
            "timestamp"
        ].values,
        "actual": test_actual,
        "predicted": test_predictions
    })

    test_comparison.to_csv(
        REPORT_DIR / "lstm_temperature_test_predictions.csv",
        index=False
    )

    report = pd.DataFrame([{
        "target": TARGET,
        "algorithm": "LSTM",
        "sequence_length": SEQUENCE_LENGTH,
        "best_epoch": int(
            np.argmin(history.history["val_loss"]) + 1
        ),
        "validation_samples": len(X_val),
        "validation_mae": val_mae,
        "validation_rmse": val_rmse,
        "validation_r2": val_r2,
        "test_samples": len(X_test),
        "test_mae": test_mae,
        "test_rmse": test_rmse,
        "test_r2": test_r2
    }])

    report.to_csv(
        REPORT_DIR / "lstm_validation_metrics.csv",
        index=False
    )

    print("\nSAVED FILES")
    print("=" * 45)
    print("Model:", model_path)
    print("Scalers:", scaler_path)
    print("Metrics:", REPORT_DIR / "lstm_validation_metrics.csv")
    print("Test predictions:", REPORT_DIR / "lstm_temperature_test_predictions.csv")


if __name__ == "__main__":
    main()
