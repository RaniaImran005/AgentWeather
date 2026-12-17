
from pathlib import Path
import joblib
import pandas as pd
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = ROOT_DIR / "models" / "trained"
DATA_DIR = ROOT_DIR / "data" / "processed" / "model_datasets"

TARGETS = [
    "humidity",
    "precipitation",
    "rain_probability",
    "uv_index",
    "wind_speed",
    "wind_direction"
]


def main():
    for target in TARGETS:
        print("\n" + "=" * 65)
        print("TARGET:", target)
        print("=" * 65)

        dataset_path = DATA_DIR / f"{target}_dataset.csv"
        df = pd.read_csv(dataset_path)

        features = [
            column for column in df.columns
            if column not in ["timestamp", "target", "split"]
        ]

        X = df[df["split"] == "validation"][features].head(5)

        print("Feature count:", len(features))

        model_types = ["ridge", "random_forest"]

        for model_type in model_types:
            filename = f"{target}_{model_type}.joblib"
            model_path = MODEL_DIR / filename

            if not model_path.exists():
                print(f"\n{model_type}: Model not available")
                continue

            model = joblib.load(model_path)

            print(f"\nModel: {filename}")
            print("Object type:", type(model))
            print("Feature count:", getattr(model, "n_features_in_", "Not available"))

            try:
                predictions = model.predict(X)
                print("Prediction shape:", np.asarray(predictions).shape)
            except Exception as error:
                print("Prediction error:", str(error))

            feature_names = getattr(model, "feature_names_in_", None)

            if feature_names is not None:
                print("Feature names match dataset:", list(feature_names) == features)


if __name__ == "__main__":
    main()
