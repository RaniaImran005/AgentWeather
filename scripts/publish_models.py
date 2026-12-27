"""Upload the saved models to the Hopsworks Model Registry with their scores.

Run from the project root:  python -m scripts.publish_models
"""
import warnings

import joblib
import pandas as pd

from features.hopsworks_store import MODEL_DIR, connect_to_hopsworks, publish_model
from models.train import DATA_FILE, TARGETS, evaluate, split_data
from models.wrappers import as_wrapper


def main():
    warnings.filterwarnings("ignore", module="statsmodels")
    data = pd.read_csv(DATA_FILE, parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    registry = connect_to_hopsworks().get_model_registry()

    for target in TARGETS:
        path = MODEL_DIR / f"{target}_best.joblib"
        if not path.exists():
            print(f"{target}: no saved model, run models.train first")
            continue
        split = split_data(data.dropna(subset=[f"target_{target}_24h"]))["validation"]
        metrics = evaluate(as_wrapper(joblib.load(path)), data, target, split)
        print(f"{target}: {publish_model(registry, target, path, metrics)} "
              f"(validation RMSE {metrics['rmse']:.3f})", flush=True)


if __name__ == "__main__":
    main()