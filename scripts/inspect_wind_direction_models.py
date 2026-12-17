
from pathlib import Path
import joblib

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT_DIR / "models" / "trained"

FILES = [
    "wind_direction_ridge.joblib",
    "wind_direction_random_forest.joblib",
    "wind_direction_best.joblib"
]


def main():
    for filename in FILES:
        path = MODEL_DIR / filename

        print("\n" + "=" * 60)
        print("FILE:", filename)
        print("=" * 60)

        model = joblib.load(path)

        print("Object type:", type(model))

        if isinstance(model, dict):
            print("Dictionary keys:", list(model.keys()))

            for key, value in model.items():
                print("\nKey:", key)
                print("Value type:", type(value))

                if hasattr(value, "n_features_in_"):
                    print("Feature count:", value.n_features_in_)

                if hasattr(value, "feature_names_in_"):
                    print("Feature names:", list(value.feature_names_in_))

        else:
            print("Model:", model)


if __name__ == "__main__":
    main()
