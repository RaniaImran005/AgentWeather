
from pathlib import Path
import numpy as np
import pandas as pd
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
SEQUENCE_LENGTHS = [24, 48, 72]

FEATURES = [
    "temperature",
    "humidity",
    "pressure",
    "wind_speed",
    "hour_sin",
    "hour_cos"
]


def create_sequences(X, y, splits, sequence_length):
    sequences = []
    targets = []
    sequence_splits = []

    for i in range(sequence_length - 1, len(X)):
        sequences.append(
            X[i - sequence_length + 1:i + 1]
        )
        targets.append(y[i])
        sequence_splits.append(splits[i])

    return (
        np.asarray(sequences, dtype=np.float32),
        np.asarray(targets, dtype=np.float32),
        np.asarray(sequence_splits)
    )


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(
        DATA_DIR / f"{TARGET}_dataset.csv"
    )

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

    results = []

    for sequence_length in SEQUENCE_LENGTHS:

        print("\nTRAINING LSTM")
        print("=" * 50)
        print("Sequence length:", sequence_length)

        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(42)

        X_sequences, y_sequences, sequence_splits = create_sequences(
            X_scaled,
            y_scaled,
            splits,
            sequence_length
        )

        X_train = X_sequences[sequence_splits == "train"]
        y_train = y_sequences[sequence_splits == "train"]

        X_val = X_sequences[sequence_splits == "validation"]
        y_val = y_sequences[sequence_splits == "validation"]

        print("Training sequences:", len(X_train))
        print("Validation sequences:", len(X_val))

        model = build_lstm(
            sequence_length,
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

        predictions_scaled = model.predict(
            X_val,
            verbose=0
        )

        predictions = y_scaler.inverse_transform(
            predictions_scaled
        ).flatten()

        actual = y_scaler.inverse_transform(
            y_val.reshape(-1, 1)
        ).flatten()

        mae = mean_absolute_error(actual, predictions)

        rmse = np.sqrt(
            mean_squared_error(actual, predictions)
        )

        r2 = r2_score(actual, predictions)

        best_epoch = int(
            np.argmin(history.history["val_loss"]) + 1
        )

        model_path = MODEL_DIR / (
            f"{TARGET}_lstm_seq{sequence_length}.keras"
        )

        model.save(model_path)

        results.append({
            "target": TARGET,
            "algorithm": "LSTM",
            "sequence_length": sequence_length,
            "best_epoch": best_epoch,
            "validation_samples": len(X_val),
            "mae": mae,
            "rmse": rmse,
            "r2": r2,
            "model_path": str(model_path)
        })

        print("\nVALIDATION RESULTS")
        print("MAE:", round(mae, 4))
        print("RMSE:", round(rmse, 4))
        print("R2:", round(r2, 4))
        print("Best epoch:", best_epoch)
        print("Saved:", model_path)

    comparison = pd.DataFrame(results)
    comparison = comparison.sort_values("rmse")

    report_path = REPORT_DIR / "lstm_sequence_comparison.csv"

    comparison.to_csv(
        report_path,
        index=False
    )

    print("\nFINAL LSTM SEQUENCE COMPARISON")
    print("=" * 65)
    print(
        comparison[
            [
                "sequence_length",
                "best_epoch",
                "mae",
                "rmse",
                "r2"
            ]
        ].to_string(index=False)
    )

    print(
        "\nBest sequence length:",
        int(comparison.iloc[0]["sequence_length"])
    )

    print("\nSaved comparison:", report_path)


if __name__ == "__main__":
    main()
