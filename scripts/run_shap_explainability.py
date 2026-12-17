
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt

from matplotlib.colors import LinearSegmentedColormap

ROOT_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = ROOT_DIR / "models" / "trained"
DATA_DIR = ROOT_DIR / "data" / "processed" / "model_datasets"
REPORT_DIR = ROOT_DIR / "reports"
SHAP_DIR = REPORT_DIR / "shap"

TARGET = "temperature"

MODELS = {
    "Ridge": "temperature_ridge.joblib",
    "Random Forest": "temperature_random_forest.joblib"
}

FEATURES = [
    "temperature",
    "humidity",
    "dew_point",
    "feels_like",
    "precipitation",
    "rain",
    "pressure",
    "cloud_cover",
    "wind_speed",
    "wind_direction",
    "shortwave_radiation",
    "weather_code",
    "uv_index",
    "hour",
    "day_of_week",
    "day_of_year",
    "month",
    "is_weekend",
    "hour_sin",
    "hour_cos",
    "day_sin",
    "day_cos",
    "wind_direction_sin",
    "wind_direction_cos",
    "temperature_rolling_mean_3h",
    "temperature_rolling_std_3h",
    "temperature_rolling_mean_6h",
    "temperature_rolling_std_6h",
    "temperature_rolling_mean_24h",
    "temperature_rolling_std_24h",
    "humidity_rolling_mean_3h",
    "humidity_rolling_std_3h",
    "humidity_rolling_mean_6h",
    "humidity_rolling_std_6h",
    "humidity_rolling_mean_24h",
    "humidity_rolling_std_24h",
    "precipitation_rolling_mean_3h",
    "precipitation_rolling_std_3h",
    "precipitation_rolling_mean_6h",
    "precipitation_rolling_std_6h",
    "precipitation_rolling_mean_24h",
    "precipitation_rolling_std_24h",
    "wind_speed_rolling_mean_3h",
    "wind_speed_rolling_std_3h",
    "wind_speed_rolling_mean_6h",
    "wind_speed_rolling_std_6h",
    "wind_speed_rolling_mean_24h",
    "wind_speed_rolling_std_24h",
    "pressure_rolling_mean_3h",
    "pressure_rolling_std_3h",
    "pressure_rolling_mean_6h",
    "pressure_rolling_std_6h",
    "pressure_rolling_mean_24h",
    "pressure_rolling_std_24h"
]

COLORMAP = LinearSegmentedColormap.from_list(
    "pink_purple",
    ["#EC4899", "#C084FC", "#6D28D9"]
)


def save_shap_plots(shap_values, X_explain, model_name):
    safe_name = model_name.lower().replace(" ", "_")

    plt.figure(figsize=(12, 8))

    shap.summary_plot(
        shap_values.values,
        X_explain,
        feature_names=FEATURES,
        max_display=15,
        cmap=COLORMAP,
        show=False
    )

    plt.title(
        f"{model_name} SHAP Feature Impact",
        fontsize=15,
        color="#7E22CE",
        fontweight="bold"
    )

    plt.tight_layout()

    beeswarm_path = SHAP_DIR / f"{safe_name}_shap_beeswarm.png"

    plt.savefig(
        beeswarm_path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close()

    plt.figure(figsize=(12, 8))

    shap.summary_plot(
        shap_values.values,
        X_explain,
        feature_names=FEATURES,
        plot_type="bar",
        max_display=15,
        color="#C084FC",
        show=False
    )

    plt.title(
        f"{model_name} SHAP Feature Importance",
        fontsize=15,
        color="#7E22CE",
        fontweight="bold"
    )

    plt.tight_layout()

    bar_path = SHAP_DIR / f"{safe_name}_shap_importance.png"

    plt.savefig(
        bar_path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close()

    importance = pd.DataFrame({
        "feature": FEATURES,
        "mean_absolute_shap": np.abs(
            shap_values.values
        ).mean(axis=0)
    })

    importance = importance.sort_values(
        "mean_absolute_shap",
        ascending=False
    )

    csv_path = SHAP_DIR / f"{safe_name}_shap_importance.csv"

    importance.to_csv(
        csv_path,
        index=False
    )

    print("Saved beeswarm plot:", beeswarm_path)
    print("Saved importance plot:", bar_path)
    print("Saved importance CSV:", csv_path)

    print("\nTop 10 important features:")
    print(importance.head(10).to_string(index=False))


def main():
    SHAP_DIR.mkdir(parents=True, exist_ok=True)

    dataset_path = DATA_DIR / f"{TARGET}_dataset.csv"

    df = pd.read_csv(dataset_path)

    df = df.sort_values("timestamp").reset_index(drop=True)

    validation_df = df[df["split"] == "validation"].copy()

    X_validation = validation_df[FEATURES]

    background = X_validation.sample(
        n=100,
        random_state=42
    )

    X_explain = X_validation.sample(
        n=100,
        random_state=123
    )

    print("SHAP EXPLAINABILITY")
    print("=" * 60)
    print("Target:", TARGET)
    print("Features:", len(FEATURES))
    print("Background samples:", len(background))
    print("Explanation samples:", len(X_explain))

    for model_name, filename in MODELS.items():

        print("\nEXPLAINING:", model_name)
        print("=" * 60)

        model = joblib.load(MODEL_DIR / filename)

        if model_name == "Ridge":

            explainer = shap.PermutationExplainer(
                model.predict,
                background
            )

            shap_values = explainer(
                X_explain,
                max_evals=2 * len(FEATURES) + 1
            )

        else:

            explainer = shap.TreeExplainer(
                model,
                data=background,
                feature_perturbation="interventional"
            )

            shap_values = explainer(
                X_explain
            )

        save_shap_plots(
            shap_values,
            X_explain,
            model_name
        )

    print("\nSHAP EXPLAINABILITY COMPLETED")
    print("All outputs saved in:", SHAP_DIR)


if __name__ == "__main__":
    main()
