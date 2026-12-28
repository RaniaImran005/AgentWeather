"""SHAP explanations for the model in use for each metric, saved to the Feature Store.

Run from the project root:  python -m scripts.explain_models
(scripts.run_training also runs it after each daily training.)

One method covers every model family: SHAP's permutation explainer switches
inputs between their real value and their average, and measures how much the
forecast moves. For the sequence models a whole input column is switched at once.
"""
import warnings

import joblib
import numpy as np
import pandas as pd
import shap

from features.hopsworks_store import MODEL_DIR, append_log, read_training_data
from models.train import DATA_FILE, TARGETS
from models.wrappers import Circular, Lstm, Persistence, Sarimax, Tabular, as_wrapper
from monitoring.forecast_ledger import get_project

EXPLANATIONS = ("karachi_explanations", "Mean absolute SHAP value of each model input.")
EXPLANATION_KEYS = ["city", "timestamp", "metric", "feature"]
SAMPLES = 20            # forecasts explained per model, spread over the last year
CONTEXT_HOURS = 72      # history the sequence models see
TOP = 12


def explain_one(predict, features):
    """SHAP values for one forecast. `predict` takes a table of on/off switches."""
    n = len(features)
    masker = shap.maskers.Independent(np.zeros((1, n)), max_samples=1)
    explainer = shap.explainers.Permutation(predict, masker)
    return explainer(np.ones((1, n)), max_evals=2 * n + 1, silent=True).values[0]


def importance(model, data):
    """Returns (model family, {feature: mean |SHAP|})."""
    if isinstance(model, Circular):             # wind direction: add up both halves
        family, total = importance(model.sin_model, data)
        for feature, value in importance(model.cos_model, data)[1].items():
            total[feature] = total.get(feature, 0) + value
        return family, total
    if isinstance(model, Persistence):
        return "Persistence", {model.column: 1.0}

    if isinstance(model, Tabular):
        family = type(model.estimator).__name__
        if hasattr(model.estimator, "steps"):
            family = type(model.estimator.steps[-1][1]).__name__
        features = model.features
    elif isinstance(model, Sarimax):
        family, features = "SARIMAX", list(dict.fromkeys(model.exog + [model.column]))
    elif isinstance(model, Lstm):
        family, features = "LSTM", list(model.features)
    else:
        raise TypeError(f"Cannot explain {type(model).__name__}")

    recent = data.tail(24 * 365).reset_index(drop=True)
    average = recent[features].mean()
    usable = recent.index[recent[features].notna().all(axis=1) & (recent.index >= CONTEXT_HOURS)]
    rows = usable[np.linspace(0, len(usable) - 1, min(SAMPLES, len(usable))).astype(int)]

    values = []
    for row in rows:
        if isinstance(model, Tabular):
            real = recent.loc[row, features].to_numpy(float)

            def predict(switches):
                inputs = np.where(switches > 0.5, real, average.to_numpy())
                return model.estimator.predict(pd.DataFrame(inputs, columns=features))
        else:
            window = recent.iloc[row - CONTEXT_HOURS:row + 1]

            def predict(switches):
                results = []
                for switch in switches:
                    history = window.copy()
                    for feature, on in zip(features, switch):
                        if on < 0.5:
                            history[feature] = average[feature]
                    results.append(model.predict(history)[-1])
                return np.array(results)
        values.append(np.abs(explain_one(predict, features)))
    return family, dict(zip(features, np.mean(values, axis=0)))


def main():
    warnings.filterwarnings("ignore")
    if DATA_FILE.exists():
        data = pd.read_csv(DATA_FILE, parse_dates=["timestamp"])
    else:
        data = read_training_data()
    data = data.sort_values("timestamp").reset_index(drop=True)

    now = pd.Timestamp.now(tz="Asia/Karachi").tz_localize(None)
    rows = []
    for target in TARGETS:
        path = MODEL_DIR / f"{target}_best.joblib"
        if not path.exists():
            continue
        family, values = importance(as_wrapper(joblib.load(path)), data)
        top = sorted(values.items(), key=lambda item: item[1], reverse=True)[:TOP]
        print(f"{target} ({family}): " + ", ".join(name for name, _ in top[:3]), flush=True)
        rows += [{"city": "Karachi", "timestamp": now, "metric": target, "model": family,
                  "feature": name, "importance": float(value)} for name, value in top]

    append_log(get_project(), pd.DataFrame(rows), EXPLANATIONS, EXPLANATION_KEYS)
    print(f"Saved {len(rows)} explanation rows.")


if __name__ == "__main__":
    main()