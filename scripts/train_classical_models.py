
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data" / "processed" / "model_datasets"
MODEL_DIR = ROOT_DIR / "models" / "trained"
REPORT_DIR = ROOT_DIR / "reports"

TARGETS = [
    "temperature",
    "humidity",
    "precipitation",
    "rain_probability",
    "uv_index",
    "wind_speed",
    "wind_direction"
]

def create_models():
    return {
        "ridge": Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=1.0))
        ]),
        "random_forest": RandomForestRegressor(
            n_estimators=150,
            max_features=0.8,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
    }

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


def train_wind_direction(model, X_train, y_train, X_val):
    radians = np.deg2rad(y_train)

    sin_model = clone(model)
    cos_model = clone(model)

    sin_model.fit(X_train, np.sin(radians))
    cos_model.fit(X_train, np.cos(radians))

    predicted_sin = sin_model.predict(X_val)
    predicted_cos = cos_model.predict(X_val)

    predicted_angles = np.rad2deg(
        np.arctan2(predicted_sin, predicted_cos)
    ) % 360

    return {
        "sin_model": sin_model,
        "cos_model": cos_model
    }, predicted_angles

def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    results = []
    

    for target in TARGETS:
        print("\n" + "=" * 55)
        print("TRAINING:", target.upper())
        print("=" * 55)

        file_path = DATA_DIR / f"{target}_dataset.csv"
        df = pd.read_csv(file_path)

        excluded = ["timestamp", "target", "split"]
        feature_columns = [
            column for column in df.select_dtypes(include="number").columns
            if column not in excluded
        ]

        train = df[df["split"] == "train"]
        validation = df[df["split"] == "validation"]

        X_train = train[feature_columns]
        X_val = validation[feature_columns]
        y_train = train["target"].to_numpy()
        y_val = validation["target"].to_numpy()

        for model_name, model in create_models().items():
            print("\nAlgorithm:", model_name)

            if target == "wind_direction":
                trained_model, predictions = train_wind_direction(
                    model,
                    X_train,
                    y_train,
                    X_val
                )
            else:
                model.fit(X_train, y_train)
                trained_model = model
                predictions = model.predict(X_val)

            mae, rmse, r2 = calculate_metrics(
                y_val,
                predictions,
                target
            )

            model_file = MODEL_DIR / f"{target}_{model_name}.joblib"
            joblib.dump(trained_model, model_file)

            result = {
                "target": target,
                "algorithm": model_name,
                "validation_samples": len(validation),
                "mae": mae,
                "rmse": rmse,
                "r2": r2
            }

            results.append(result)

            print("MAE:", round(mae, 4))
            print("RMSE:", round(rmse, 4))
            print(
                "R2:",
                round(r2, 4) if pd.notna(r2) else "Not applicable"
            )
            print("Saved:", model_file)

    results_df = pd.DataFrame(results)
    results_file = REPORT_DIR / "classical_model_validation_metrics.csv"
    results_df.to_csv(results_file, index=False)

    best_models = []

    for target in TARGETS:
        target_results = results_df[results_df["target"] == target]
        winner = target_results.loc[target_results["rmse"].idxmin()]

        source_file = (
            MODEL_DIR /
            f"{target}_{winner['algorithm']}.joblib"
        )
        selected_file = MODEL_DIR / f"{target}_best.joblib"

        joblib.dump(joblib.load(source_file), selected_file)

        best_models.append({
            "target": target,
            "best_algorithm": winner["algorithm"],
            "validation_mae": winner["mae"],
            "validation_rmse": winner["rmse"],
            "validation_r2": winner["r2"]
        })

        print(
            f"\nBest for {target}: {winner['algorithm']} "
            f"(RMSE: {winner['rmse']:.4f})"
        )

    best_df = pd.DataFrame(best_models)
    best_file = REPORT_DIR / "best_classical_models.csv"
    best_df.to_csv(best_file, index=False)

    print("\n" + "=" * 55)
    print("CLASSICAL MODEL TRAINING COMPLETED")
    print("=" * 55)
    print("Metrics:", results_file)
    print("Best models:", best_file)
    print("Saved models:", MODEL_DIR)

if __name__ == "__main__":
    main()
