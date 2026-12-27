"""Drift Agent: checks data and model drift, logs it, and asks for retraining."""
import os

import pandas as pd
import requests

from features.hopsworks_store import OBSERVATIONS, append_log, latest_model, read_log
from monitoring.drift_monitor import METRICS, data_drift, model_drift
from monitoring.event_logs import record_failure
from monitoring.forecast_ledger import LEDGER, LEDGER_KEYS, get_project

DRIFT_LOG = ("karachi_drift_log", "Drift checks: time, metric, type, score, threshold, action.")
DRIFT_KEYS = ["city", "timestamp", "metric", "type"]
DATA_METRICS_FOR_RETRAINING = 3     # one unusual metric alone is just weather
COOLDOWN_HOURS = 24
TRAINING_WORKFLOW = "daily_training.yml"


def usual_errors():
    """Validation RMSE of the latest registered model for each metric."""
    registry = get_project().get_model_registry()
    errors = {}
    for metric in METRICS:
        model = latest_model(registry, f"karachi_{metric}")
        if model is not None and model.training_metrics:
            errors[metric] = float(model.training_metrics["rmse"])
    return errors


def request_training():
    """Start the training workflow. Only possible inside GitHub Actions."""
    token, repository = os.getenv("GITHUB_TOKEN"), os.getenv("GITHUB_REPOSITORY")
    if not (token and repository):
        return "retraining needed (not running on GitHub)", False
    try:
        requests.post(
            f"https://api.github.com/repos/{repository}/actions/workflows/{TRAINING_WORKFLOW}/dispatches",
            headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"},
            json={"ref": os.getenv("GITHUB_REF_NAME", "main")}, timeout=30).raise_for_status()
    except requests.RequestException as error:
        record_failure("DriftAgent", error)
        return "retraining request failed", False
    return "retraining requested", True


def run_drift_agent(last_retrain=None):
    project = get_project()
    observations = read_log(project, OBSERVATIONS, ["city", "timestamp"])
    ledger = read_log(project, LEDGER, LEDGER_KEYS)
    results = data_drift(observations) + model_drift(ledger, observations, usual_errors())

    data_count = sum(r["drifted"] for r in results if r["type"] == "data")
    model_count = sum(r["drifted"] for r in results if r["type"] == "model")
    needed = model_count > 0 or data_count >= DATA_METRICS_FOR_RETRAINING

    now = pd.Timestamp.now(tz="Asia/Karachi").tz_localize(None)
    action = "none"
    if needed:
        if last_retrain and now - pd.Timestamp(last_retrain) < pd.Timedelta(hours=COOLDOWN_HOURS):
            action = "already requested in the last 24 hours"
        else:
            action, started = request_training()
            if started:
                last_retrain = str(now)

    if results:
        rows = pd.DataFrame(results)
        rows["action"] = rows.pop("drifted").map({True: action, False: "none"})
        rows["timestamp"], rows["city"] = now, "Karachi"
        append_log(project, rows, DRIFT_LOG, DRIFT_KEYS)

    return {
        "results": results,
        "drifted_features": data_count,
        "drifted_models": model_count,
        "retraining_recommended": needed,
        "action": action,
        "last_retrain": last_retrain,
    }


if __name__ == "__main__":
    for row in run_drift_agent()["results"]:
        print(row)