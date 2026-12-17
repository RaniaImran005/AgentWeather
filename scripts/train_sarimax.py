
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import joblib

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from models.sarimax_model import WeatherSARIMAX

warnings.filterwarnings("default")

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data" / "processed" / "model_datasets"
MODEL_DIR = ROOT_DIR / "models" / "trained"
REPORT_DIR = ROOT_DIR / "reports"

TARGET = "temperature"

FEATURES = [
    "temperature",
    "humidity",
    "pressure",
    "wind_speed",
    "hour_sin",
    "hour_cos"
]


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    file_path = DATA_DIR / f"{TARGET}_dataset.csv"
    df = pd.read_csv(file_path)

    train = df[df["split"] == "train"].copy()
    validation = df[df["split"] == "validation"].copy()

    X_train = train[FEATURES]
    X_val = validation[FEATURES]

    y_train = train["target"].to_numpy()
    y_val = validation["target"].to_numpy()

    print("Training SARIMAX for:", TARGET)
    print("Training records:", len(train))
    print("Validation records:", len(validation))
    print("Features:", FEATURES)
    print("Order: (1, 0, 1)")

    model = WeatherSARIMAX(order=(1, 0, 1))

    model.fit(X_train, y_train)

    print("\nModel training completed.")
    print("Generating validation predictions...")

    predictions = model.predict(X_val)

    mae = mean_absolute_error(y_val, predictions)
    rmse = np.sqrt(mean_squared_error(y_val, predictions))
    r2 = r2_score(y_val, predictions)

    print("\nSARIMAX VALIDATION RESULTS")
    print("=" * 45)
    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))
    print("R2:", round(r2, 4))

    model_path = MODEL_DIR / f"{TARGET}_sarimax.joblib"

    joblib.dump(
        {
            "model": model,
            "features": FEATURES,
            "target": TARGET
        },
        model_path
    )

    report = pd.DataFrame([{
        "target": TARGET,
        "algorithm": "SARIMAX",
        "order": "(1,0,1)",
        "validation_samples": len(validation),
        "mae": mae,
        "rmse": rmse,
        "r2": r2
    }])

    report_path = REPORT_DIR / "sarimax_validation_metrics.csv"
    report.to_csv(report_path, index=False)

    print("\nSaved model:", model_path)
    print("Saved report:", report_path)


if __name__ == "__main__":
    main()
