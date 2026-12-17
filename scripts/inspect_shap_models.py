
from pathlib import Path
import joblib
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = ROOT_DIR / "models" / "trained"
DATA_DIR = ROOT_DIR / "data" / "processed" / "model_datasets"

MODELS = [
    "temperature_ridge.joblib",
    "temperature_random_forest.joblib"
]


def main():
    for filename in MODELS:
        model_path = MODEL_DIR / filename
        model = joblib.load(model_path)

        print("\nMODEL:", filename)
        print("Object type:", type(model))
        print("Has predict:", hasattr(model, "predict"))
        print("Feature count:", getattr(model, "n_features_in_", "Not available"))

        feature_names = getattr(model, "feature_names_in_", None)

        if feature_names is not None:
            print("Feature names:", list(feature_names))

    dataset_path = DATA_DIR / "temperature_dataset.csv"
    df = pd.read_csv(dataset_path)

    print("\nDATASET INFORMATION")
    print("Rows:", len(df))
    print("Columns:", len(df.columns))
    print("Split counts:")
    print(df["split"].value_counts().to_string())

    print("\nPredictor columns:")
    excluded = {"timestamp", "target", "split"}
    print([column for column in df.columns if column not in excluded])


if __name__ == "__main__":
    main()
