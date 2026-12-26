from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    precision_score,
    recall_score,
    f1_score
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed" / "model_datasets"
MODEL_DIR = ROOT / "models" / "trained"
REPORT_DIR = ROOT / "reports"

TARGETS = ["precipitation", "rain_probability"]
THRESHOLDS = np.arange(0.05, 1.00, 0.05)


def calculate_metrics(actual, predicted):
    return {
        "mae": mean_absolute_error(actual, predicted),
        "rmse": np.sqrt(mean_squared_error(actual, predicted)),
        "r2": r2_score(actual, predicted)
    }


def clip_predictions(predictions, target):
    if target == "rain_probability":
        return np.clip(predictions, 0, 100)

    return np.clip(predictions, 0, None)


def add_result(results, target, model_name, actual, predicted, threshold=None):
    predicted = clip_predictions(predicted, target)
    metrics = calculate_metrics(actual, predicted)

    results.append({
        "target": target,
        "model": model_name,
        "threshold": threshold,
        "mae": metrics["mae"],
        "rmse": metrics["rmse"],
        "r2": metrics["r2"],
        "predicted_zero_percentage": (predicted == 0).mean() * 100
    })


def run_experiment(target, results):
    print("\n" + "=" * 70)
    print("EXPERIMENT:", target.upper())
    print("=" * 70)

    df = pd.read_csv(DATA_DIR / f"{target}_dataset.csv")

    excluded = ["timestamp", "target", "split"]
    features = [
        column
        for column in df.select_dtypes(include="number").columns
        if column not in excluded
    ]

    train = df[df["split"] == "train"]
    validation = df[df["split"] == "validation"]

    X_train = train[features]
    X_val = validation[features]

    y_train = train["target"].to_numpy()
    y_val = validation["target"].to_numpy()

    wet_train = y_train > 0

    print("Training samples:", len(train))
    print("Validation samples:", len(validation))
    print("Positive training samples:", wet_train.sum())
    print("Positive validation samples:", (y_val > 0).sum())

    add_result(
        results,
        target,
        "zero_baseline",
        y_val,
        np.zeros(len(y_val))
    )

    add_result(
        results,
        target,
        "training_mean_baseline",
        y_val,
        np.full(len(y_val), y_train.mean())
    )

    existing_path = MODEL_DIR / f"{target}_best.joblib"

    if existing_path.exists():
        existing_model = joblib.load(existing_path)
        existing_predictions = existing_model.predict(X_val)

        add_result(
            results,
            target,
            "existing_selected_model",
            y_val,
            existing_predictions
        )

    if wet_train.sum() < 20:
        raise ValueError("Not enough positive training observations.")

    amount_model = RandomForestRegressor(
        n_estimators=250,
        max_features=0.8,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1
    )

    amount_model.fit(
        X_train.loc[wet_train],
        y_train[wet_train]
    )

    conditional_amount = amount_model.predict(X_val)

    classifiers = {
        "logistic_balanced": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                class_weight="balanced",
                max_iter=2000,
                random_state=42
            ))
        ]),
        "random_forest_balanced": RandomForestClassifier(
            n_estimators=250,
            max_features=0.8,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1
        )
    }

    for classifier_name, classifier in classifiers.items():
        print("\nTraining:", classifier_name)

        classifier.fit(
            X_train,
            wet_train.astype(int)
        )

        probabilities = classifier.predict_proba(X_val)[:, 1]

        expected_predictions = (
            probabilities * conditional_amount
        )

        add_result(
            results,
            target,
            f"{classifier_name}_expected",
            y_val,
            expected_predictions
        )

        for threshold in THRESHOLDS:
            predicted = np.where(
                probabilities >= threshold,
                conditional_amount,
                0
            )

            model_name = f"{classifier_name}_two_stage"

            add_result(
                results,
                target,
                model_name,
                y_val,
                predicted,
                threshold
            )

            results[-1]["precision"] = precision_score(
                y_val > 0,
                predicted > 0,
                zero_division=0
            )

            results[-1]["recall"] = recall_score(
                y_val > 0,
                predicted > 0,
                zero_division=0
            )

            results[-1]["f1"] = f1_score(
                y_val > 0,
                predicted > 0,
                zero_division=0
            )

    target_results = pd.DataFrame([
        result for result in results
        if result["target"] == target
    ])

    print("\nBest candidates by RMSE:")
    print(
        target_results.sort_values("rmse")
        .head(8)
        .to_string(index=False)
    )


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    results = []

    for target in TARGETS:
        run_experiment(target, results)

    results_df = pd.DataFrame(results)

    output_file = REPORT_DIR / "rain_model_experiments.csv"
    results_df.to_csv(output_file, index=False)

    print("\n" + "=" * 70)
    print("RAIN MODEL EXPERIMENTS COMPLETED")
    print("=" * 70)
    print("Results saved to:", output_file)

    for target in TARGETS:
        target_results = results_df[
            results_df["target"] == target
        ]

        print("\nFINAL COMPARISON:", target.upper())

        print(
            target_results.sort_values("rmse")
            .head(5)
            .to_string(index=False)
        )


if __name__ == "__main__":
    main()
