"""Forecast Ledger: every forecast, and the agents' shared state, kept in Hopsworks.

`timestamp` is the hour a forecast was issued. Actual values are not written back;
they are joined from karachi_observations when errors are calculated.
"""
import json

import pandas as pd

from features.hopsworks_store import append_log, connect_to_hopsworks, read_log

LEDGER = ("karachi_forecast_ledger", "Forecast ledger: time, metric, forecast.")
LEDGER_KEYS = ["city", "timestamp", "forecast_time", "metric"]
STATE = ("karachi_agent_state", "Shared state of the agent graph after each run.")
STATE_KEYS = ["city", "timestamp"]

_project = None


def get_project():
    global _project
    if _project is None:
        _project = connect_to_hopsworks()
    return _project


def ledger_rows(forecast, issued_at):
    """One row per forecast hour and metric."""
    if forecast is None or forecast.empty:
        raise ValueError("Forecast is empty.")
    rows = forecast.melt(id_vars="timestamp", var_name="metric", value_name="forecast")
    rows = rows.rename(columns={"timestamp": "forecast_time"})
    rows["forecast_time"] = pd.to_datetime(rows["forecast_time"])
    rows["forecast"] = rows["forecast"].astype("float64")
    rows["timestamp"] = pd.Timestamp(issued_at)
    rows["city"] = "Karachi"
    return rows[["city", "timestamp", "forecast_time", "metric", "forecast"]]


def record_forecast(forecast, issued_at):
    return append_log(get_project(), ledger_rows(forecast, issued_at), LEDGER, LEDGER_KEYS)


def save_state(state, issued_at):
    row = pd.DataFrame([{"city": "Karachi", "timestamp": pd.Timestamp(issued_at),
                         "state": json.dumps(state, default=str)}])
    return append_log(get_project(), row, STATE, STATE_KEYS)


def load_state():
    """State saved by the previous run, or {} on the very first run."""
    history = read_log(get_project(), STATE, STATE_KEYS)
    return {} if history.empty else json.loads(history["state"].iloc[-1])