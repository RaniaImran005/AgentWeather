"""LLM call log and failure log, stored in the Feature Store.

Entries are first written to a local file, so logging never slows down or breaks
an agent. `upload()` sends what is waiting; scripts.run_agents calls it.
"""
import json
import os
from pathlib import Path

import pandas as pd

from features.hopsworks_store import append_log
from monitoring.forecast_ledger import get_project

PENDING_DIR = Path(__file__).resolve().parents[1] / "logs" / "pending"
KEYS = ["city", "timestamp"]
LOGS = {
    "llm_calls": ("karachi_llm_calls", "Every LLM call: prompt, response, latency, status."),
    "failures": ("karachi_failures", "Failures in the pipeline and agents."),
}
SECRETS = ("GROQ_API_KEY", "OPENWEATHER_API_KEY", "AQICN_API_TOKEN", "HOPSWORKS_API_KEY")


def hide_secrets(text):
    text = str(text)
    for name in SECRETS:
        if os.getenv(name):
            text = text.replace(os.getenv(name), "***")
    return text


def write(log, entry):
    entry = {"timestamp": str(pd.Timestamp.now(tz="Asia/Karachi").tz_localize(None)), **entry}
    try:
        PENDING_DIR.mkdir(parents=True, exist_ok=True)
        with open(PENDING_DIR / f"{log}.jsonl", "a", encoding="utf-8") as file:
            file.write(json.dumps(entry) + "\n")
    except OSError as error:
        print("Could not write the log:", error)


def record_llm_call(agent, model, prompt, response, latency, status, error=""):
    write("llm_calls", {
        "agent": agent, "model": model, "prompt": hide_secrets(prompt),
        "response": hide_secrets(response), "latency_seconds": round(float(latency), 3),
        "status": status, "error": hide_secrets(error)})


def record_failure(component, error):
    message = f"{type(error).__name__}: {error}" if isinstance(error, Exception) else error
    write("failures", {"component": component, "error": hide_secrets(message)})


def pending(log):
    path = PENDING_DIR / f"{log}.jsonl"
    if not path.exists():
        return pd.DataFrame()
    lines = path.read_text(encoding="utf-8").splitlines()
    return pd.DataFrame([json.loads(line) for line in lines if line.strip()])


def upload():
    """Send waiting entries to Hopsworks. They are kept if the upload fails."""
    for log, group in LOGS.items():
        rows = pending(log)
        if rows.empty:
            continue
        rows["timestamp"] = pd.to_datetime(rows["timestamp"])
        rows["city"] = "Karachi"
        try:
            print(f"Logged {append_log(get_project(), rows, group, KEYS)} rows to {group[0]}.")
        except Exception as error:
            print(f"Could not upload {log}: {hide_secrets(error)}")
            continue
        (PENDING_DIR / f"{log}.jsonl").unlink()