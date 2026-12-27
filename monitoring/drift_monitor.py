"""Data drift and model drift checks for the eight forecast metrics and pressure.

Data drift: the mean of the last 7 days is compared with 7-day means from the same
time of year in earlier data. Score = distance in standard deviations. (Comparing
individual hours, as before, flagged almost everything, because neighbouring hours
are not independent.)

Model drift: RMSE of recent forecasts in the Forecast Ledger divided by the model's
usual validation RMSE from the Model Registry.
"""
import numpy as np
import pandas as pd

from models.evaluate import score

METRICS = ["temperature", "humidity", "precipitation", "rain_probability",
           "uv_index", "wind_speed", "wind_direction", "aqi"]
DATA_METRICS = METRICS + ["pressure"]

DATA_THRESHOLD = 2.5        # standard deviations
MODEL_THRESHOLD = 1.5       # recent RMSE / validation RMSE
RECENT_DAYS = 7
SEASON_DAYS = 15            # reference: this many days either side, any year
MIN_REFERENCE_WEEKS = 4
ERROR_HOURS = 48
MIN_ERROR_HOURS = 24


def naive_times(values):
    times = pd.to_datetime(values)
    if times.dt.tz is not None:
        times = times.dt.tz_convert("UTC").dt.tz_localize(None)
    return times


def split_recent_and_reference(observations):
    data = observations.sort_values("timestamp")
    latest = data["timestamp"].max()
    recent = data[data["timestamp"] > latest - pd.Timedelta(days=RECENT_DAYS)]
    older = data[data["timestamp"] <= latest - pd.Timedelta(days=30)]
    apart = (older["timestamp"].dt.dayofyear - latest.dayofyear).abs()
    return recent, older[np.minimum(apart, 365 - apart) <= SEASON_DAYS]


def shift_score(recent, reference, times, overall_std):
    """How unusual the recent mean is among the weekly means of the reference."""
    week = (times - pd.Timestamp("2000-01-01")).dt.days // 7
    weekly = reference.groupby(week).agg(["mean", "count"])
    means = weekly.loc[weekly["count"] >= 120, "mean"]
    if len(means) < MIN_REFERENCE_WEEKS or recent.count() < 72:
        return None
    # the floor stops a season with no variation (dry months) from flagging a drizzle
    spread = max(means.std(), 0.1 * overall_std, 1e-6)
    return abs(recent.mean() - means.mean()) / spread


def data_drift(observations):
    """One result per metric: {metric, type, score, threshold, drifted}."""
    recent, reference = split_recent_and_reference(observations)
    results = []
    for metric in DATA_METRICS:
        if metric not in observations.columns:
            continue
        if metric == "wind_direction":          # an angle: compare its two components
            parts = [(f(np.radians(recent[metric])), f(np.radians(reference[metric])), 0.7)
                     for f in (np.sin, np.cos)]
        else:
            parts = [(recent[metric], reference[metric], observations[metric].std())]
        scores = [shift_score(now, before, reference["timestamp"], std) for now, before, std in parts]
        if any(s is None for s in scores):
            continue
        results.append(result(metric, "data", max(scores), DATA_THRESHOLD))
    return results


def model_drift(ledger, observations, usual_rmse):
    """Compare forecasts made before each hour with what was then observed."""
    if ledger.empty:
        return []
    ledger = ledger.copy()
    ledger["forecast_time"] = naive_times(ledger["forecast_time"])
    ledger = ledger[ledger["timestamp"] < ledger["forecast_time"]]
    ledger = ledger.sort_values("timestamp").drop_duplicates(["forecast_time", "metric"], keep="last")

    since = observations["timestamp"].max() - pd.Timedelta(hours=ERROR_HOURS)
    actuals = observations[observations["timestamp"] > since]
    results = []
    for metric in METRICS:
        usual = usual_rmse.get(metric)
        if not usual or metric not in actuals.columns:
            continue
        pairs = ledger[ledger["metric"] == metric].merge(
            actuals[["timestamp", metric]].rename(columns={"timestamp": "forecast_time"}),
            on="forecast_time").dropna(subset=["forecast", metric])
        if len(pairs) < MIN_ERROR_HOURS:
            continue
        with np.errstate(divide="ignore", invalid="ignore"):   # R2 of a constant (no rain)
            error = score(pairs[metric], pairs["forecast"], circular=metric == "wind_direction")["rmse"]
        results.append(result(metric, "model", error / usual, MODEL_THRESHOLD))
    return results


def result(metric, kind, value, threshold):
    return {"metric": metric, "type": kind, "score": round(float(value), 3),
            "threshold": float(threshold), "drifted": bool(value > threshold)}