"""Step 5: train and compare models for all eight metrics.

Families: naive baseline, Ridge, Random Forest (classical), SARIMAX
(statistical), LSTM (deep learning). The winner has the lowest validation RMSE,
and it replaces the current model only if it beats it on the same data.

Run from the project root:  python -m models.train
Quicker trial without LSTM: python -m models.train --skip-lstm
Read from Hopsworks:        python -m models.train --feature-store
"""
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from models.evaluate import score
from models.wrappers import Circular, Lstm, Persistence, Sarimax, Tabular, as_wrapper

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "processed" / "training_dataset.csv"
MODEL_DIR = ROOT / "models" / "trained"
REPORT_DIR = ROOT / "reports"

TARGETS = ["temperature", "humidity", "precipitation", "rain_probability",
           "uv_index", "wind_speed", "wind_direction", "aqi"]


def split_data(data):
    """70% train, 15% validation, 15% test in time order, 24 hours apart."""
    times = data["timestamp"]
    first, second = times.iloc[int(len(data) * 0.70)], times.iloc[int(len(data) * 0.85)]
    gap = pd.Timedelta(hours=24)
    return {"train": data[times < first - gap],
            "validation": data[(times >= first) & (times < second - gap)],
            "test": data[times >= second]}


def inputs_for(series):
    """A small input list for the SARIMAX and LSTM models."""
    forecast = {
        "rain_probability": ["fc_precipitation_24h", "fc_cloud_cover_24h", "fc_humidity_24h"],
        "uv_index": ["fc_cloud_cover_24h"],
        "aqi": ["fc_wind_speed_24h", "fc_humidity_24h"],
        "wind_direction_sin": ["fc_wind_direction_sin_24h"],
        "wind_direction_cos": ["fc_wind_direction_cos_24h"],
    }.get(series, [f"fc_{series}_24h"])
    return list(dict.fromkeys([series] + forecast + ["hour_sin", "hour_cos"]))


def with_target(data, series):
    if series.startswith("wind_direction_"):
        function = np.sin if series.endswith("sin") else np.cos
        angle = data["target_wind_direction_24h"]
        return data.assign(y=function(np.radians(angle)))
    return data.assign(y=data[f"target_{series}_24h"])


def train_series(data, series, features, use_lstm):
    """Train every family for one numeric series. Returns {name: model}."""
    splits = split_data(with_target(data, series).dropna(subset=["y", series]))
    train, validation = splits["train"], splits["validation"]

    models = {"persistence": Persistence(series)}
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    forest = RandomForestRegressor(n_estimators=100, max_features=0.5,
                                   min_samples_leaf=5, random_state=42, n_jobs=-1)
    for name, estimator in [("ridge", ridge), ("random_forest", forest)]:
        estimator.fit(train[features], train["y"])
        models[name] = Tabular(estimator, features)

    models["sarimax"] = Sarimax(series, inputs_for(series)).fit(train)

    if use_lstm:
        columns = list(dict.fromkeys(inputs_for(series) + ["temperature", "humidity",
                                                          "pressure", "wind_speed"]))
        models["lstm"] = Lstm(columns).fit(train, train["y"], validation, validation["y"])
    return models


def evaluate(model, data, target, split):
    """Predict with the full timeline as context, then score one split."""
    predicted = pd.Series(model.predict(data), index=data.index)
    rows = split[f"target_{target}_24h"].dropna().index
    pairs = pd.DataFrame({"actual": split.loc[rows, f"target_{target}_24h"],
                          "predicted": predicted.loc[rows]}).dropna()
    if target in ("humidity", "rain_probability"):
        pairs["predicted"] = pairs["predicted"].clip(0, 100)
    elif target in ("precipitation", "uv_index", "wind_speed", "aqi"):
        pairs["predicted"] = pairs["predicted"].clip(lower=0)
    return score(pairs["actual"], pairs["predicted"], circular=target == "wind_direction")


def main():
    use_lstm = "--skip-lstm" not in sys.argv
    warnings.filterwarnings("ignore", module="statsmodels")
    if "--feature-store" in sys.argv:
        from features.hopsworks_store import read_training_data
        data = read_training_data()
    else:
        data = pd.read_csv(DATA_FILE, parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    features = [c for c in data.select_dtypes("number").columns
                if not c.startswith("target_") and c != "rain_probability"]
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    rows, chosen = [], []
    for target in TARGETS:
        print(f"\n=== {target.upper()} ===", flush=True)
        if target == "wind_direction":
            sine = train_series(data, "wind_direction_sin", features, use_lstm)
            cosine = train_series(data, "wind_direction_cos", features, use_lstm)
            models = {name: Circular(sine[name], cosine[name]) for name in sine}
            models["persistence"] = Persistence("wind_direction")
        else:
            models = train_series(data, target, features, use_lstm)

        splits = split_data(data.dropna(subset=[f"target_{target}_24h"]))
        results = {}
        for name, model in models.items():
            results[name] = {part: evaluate(model, data, target, splits[part])
                             for part in ("validation", "test")}
            for part, metrics in results[name].items():
                rows.append({"target": target, "model": name, "split": part, **metrics})
            v = results[name]["validation"]
            print(f"{name:14s} RMSE {v['rmse']:8.3f}  MAE {v['mae']:8.3f}  R2 {v['r2']:6.3f}", flush=True)

        winner = min(results, key=lambda n: results[n]["validation"]["rmse"])
        best_file = MODEL_DIR / f"{target}_best.joblib"
        status = "saved"
        if best_file.exists():
            try:
                current = evaluate(as_wrapper(joblib.load(best_file)), data, target, splits["validation"])
                if current["rmse"] <= results[winner]["validation"]["rmse"]:
                    status = "kept current model"
            except Exception:
                pass                      # old format or old features: replace it
        if status == "saved":
            joblib.dump(models[winner], best_file, compress=3)

        test = results[winner]["test"]
        baseline = results["persistence"]["test"]
        chosen.append({"target": target, "best_model": winner, "status": status,
                       "test_rmse": test["rmse"], "test_mae": test["mae"], "test_r2": test["r2"],
                       "baseline_test_rmse": baseline["rmse"]})
        print(f"-> {winner} ({status})")

        # Save after every metric so an interruption does not lose the reports
        pd.DataFrame(rows).to_csv(REPORT_DIR / "model_comparison.csv", index=False)
        pd.DataFrame(chosen).to_csv(REPORT_DIR / "selected_models.csv", index=False)

    print("\n=== WINNERS, scored on unseen test data ===")
    print(pd.DataFrame(chosen).round(3).to_string(index=False))


if __name__ == "__main__":
    main()