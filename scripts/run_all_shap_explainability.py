
from pathlib import Path
import joblib
import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT_DIR / "models" / "trained"
DATA_DIR = ROOT_DIR / "data" / "processed" / "model_datasets"
REPORT_DIR = ROOT_DIR / "reports" / "shap"

TARGETS = [
    "humidity",
    "precipitation",
    "rain_probability",
    "uv_index",
    "wind_speed",
    "wind_direction"
]

SAMPLE_SIZE = 100
RANDOM_STATE = 42


def normalize_shap_values(values):
    values = np.asarray(values)

    if values.ndim == 3:
        values = values[:, :, 0]

    if values.ndim != 2:
        raise ValueError(f"Unexpected SHAP array shape: {values.shape}")

    return values


def save_importance_plot(importance_df, output_dir, filename, title):
    top_features = importance_df.head(15).sort_values(
        "mean_absolute_shap"
    )

    plt.figure(figsize=(10, 7))
    plt.barh(
        top_features["feature"],
        top_features["mean_absolute_shap"],
        color=plt.cm.plasma(
            np.linspace(0.25, 0.85, len(top_features))
        )
    )
    plt.xlabel("Mean Absolute SHAP Value")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(
        output_dir / filename,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()


def save_plots(values, features, target, model_name):
    output_dir = REPORT_DIR / target
    output_dir.mkdir(parents=True, exist_ok=True)

    values = normalize_shap_values(values)

    if values.shape[1] != features.shape[1]:
        raise ValueError(
            f"SHAP feature count {values.shape[1]} does not match "
            f"input feature count {features.shape[1]}"
        )

    importance = np.mean(np.abs(values), axis=0)

    importance_df = pd.DataFrame({
        "feature": features.columns.tolist(),
        "mean_absolute_shap": importance
    }).sort_values("mean_absolute_shap", ascending=False)

    importance_df.to_csv(
        output_dir / f"{model_name}_importance.csv",
        index=False
    )

    plt.figure(figsize=(11, 8))
    shap.summary_plot(
        values,
        features,
        feature_names=features.columns.tolist(),
        show=False,
        max_display=15,
        plot_type="dot"
    )
    plt.gcf().set_size_inches(11, 8)
    plt.savefig(
        output_dir / f"{model_name}_beeswarm.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()

    save_importance_plot(
        importance_df,
        output_dir,
        f"{model_name}_importance.png",
        f"{target.replace('_', ' ').title()} - {model_name} SHAP Importance"
    )

    print("\nTop 10 features:")
    print(importance_df.head(10).to_string(index=False))


def calculate_model_shap(model, X_background, X_explain, model_name):
    if model_name == "random_forest":
        explainer = shap.TreeExplainer(
            model,
            data=X_background,
            feature_perturbation="interventional"
        )
        values = explainer.shap_values(
    X_explain,
    check_additivity=False
)

    else:
        explainer = shap.PermutationExplainer(
            model.predict,
            X_background
        )
        explanation = explainer(
            X_explain,
            max_evals=2 * X_explain.shape[1] + 1
        )
        values = explanation.values

    return normalize_shap_values(values)


def explain_standard_model(model, X_background, X_explain, target, model_name):
    print(f"\nExplaining {target} - {model_name}")

    shap_values = calculate_model_shap(
        model,
        X_background,
        X_explain,
        model_name
    )

    print("SHAP array shape:", shap_values.shape)
    print("Input feature shape:", X_explain.shape)

    save_plots(
        shap_values,
        X_explain,
        target,
        model_name
    )


def explain_wind_direction(models, X_background, X_explain, model_name):
    print(f"\nExplaining wind direction - {model_name}")

    component_importance = {}

    for component in ["sin_model", "cos_model"]:
        print(f"\nCalculating {component} SHAP values")

        model = models[component]

        values = calculate_model_shap(
            model,
            X_background,
            X_explain,
            model_name
        )

        component_importance[component] = np.mean(
            np.abs(values),
            axis=0
        )

    combined_importance = np.sqrt(
        (
            component_importance["sin_model"] ** 2
            + component_importance["cos_model"] ** 2
        ) / 2
    )

    importance_df = pd.DataFrame({
        "feature": X_explain.columns.tolist(),
        "mean_absolute_shap": combined_importance
    }).sort_values("mean_absolute_shap", ascending=False)

    output_dir = REPORT_DIR / "wind_direction"
    output_dir.mkdir(parents=True, exist_ok=True)

    importance_df.to_csv(
        output_dir / f"{model_name}_importance.csv",
        index=False
    )

    save_importance_plot(
        importance_df,
        output_dir,
        f"{model_name}_importance.png",
        f"Wind Direction - {model_name} Combined SHAP Importance"
    )

    print("\nTop 10 combined features:")
    print(importance_df.head(10).to_string(index=False))


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    for target in TARGETS:
        print("\n" + "=" * 65)
        print("TARGET:", target)
        print("=" * 65)

        dataset_path = DATA_DIR / f"{target}_dataset.csv"
        dataset = pd.read_csv(dataset_path)

        train = dataset[dataset["split"] == "train"]
        validation = dataset[dataset["split"] == "validation"]

        feature_columns = [
            column for column in dataset.columns
            if column not in ["timestamp", "target", "split"]
        ]

        X_train = train[feature_columns]
        X_validation = validation[feature_columns]

        X_background = X_train.sample(
            n=min(SAMPLE_SIZE, len(X_train)),
            random_state=RANDOM_STATE
        )

        X_explain = X_validation.sample(
            n=min(SAMPLE_SIZE, len(X_validation)),
            random_state=RANDOM_STATE
        )

        for model_name in ["ridge", "random_forest"]:
            model_path = MODEL_DIR / f"{target}_{model_name}.joblib"

            if not model_path.exists():
                print("Skipping missing model:", model_path.name)
                continue

            model = joblib.load(model_path)

            if target == "wind_direction":
                explain_wind_direction(
                    model,
                    X_background,
                    X_explain,
                    model_name
                )
            else:
                explain_standard_model(
                    model,
                    X_background,
                    X_explain,
                    target,
                    model_name
                )

    print("\nSHAP EXPLAINABILITY COMPLETED")
    print("Results saved in:", REPORT_DIR)


if __name__ == "__main__":
    main()
