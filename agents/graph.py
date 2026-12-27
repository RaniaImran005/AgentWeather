"""The four agents as nodes of one LangGraph graph.

load_state -> forecast -> alerts -> (report, when due) -> drift -> save_state

A node that fails records the problem in `errors` and the run carries on.
"""
from typing import Any, TypedDict

import pandas as pd
from langgraph.graph import END, START, StateGraph

from agents.alert_agent import run_alert_agent
from agents.drift_agent import run_drift_agent
from agents.forecast_agent import generate_forecast
from agents.report_agent import FALLBACK_TITLE, generate_weather_report
from features.ingestion import fetch_aqicn
from monitoring import forecast_ledger
from monitoring.agent_logger import log_agent_event
from monitoring.event_logs import record_failure


class AgentState(TypedDict, total=False):
    issued_at: str
    previous: dict          # state saved by the last run
    forecast: Any
    aqi_value: Any
    alerts: list
    new_alerts: list
    report: str
    report_date: str
    drift_report: Any
    errors: list


def failed(state, agent, error):
    message = f"{agent}: {type(error).__name__}: {error}"
    log_agent_event(agent, message, level="error")
    record_failure(agent, message)
    return state.get("errors", []) + [message]


def alert_key(alert):
    return f"{alert['audience']}|{alert['hazard']}|{alert['severity']}"


def load_state_node(state: AgentState):
    issued_at = str(pd.Timestamp.now(tz="Asia/Karachi").tz_localize(None).floor("h"))
    try:
        previous = forecast_ledger.load_state()
    except Exception as error:
        return {"issued_at": issued_at, "previous": {}, "errors": failed(state, "Ledger", error)}
    return {"issued_at": issued_at, "previous": previous, "errors": []}


def forecast_node(state: AgentState):
    forecast = generate_forecast()                  # without a forecast nothing else can run
    log_agent_event("ForecastAgent", f"Generated {len(forecast)} forecast records.")
    update = {"forecast": forecast, "aqi_value": None}

    try:
        air = fetch_aqicn()
        if air.get("location_valid"):
            update["aqi_value"] = air.get("aqi")
    except Exception as error:
        update["errors"] = failed(state, "ForecastAgent", error)

    try:
        added = forecast_ledger.record_forecast(forecast, state["issued_at"])
        log_agent_event("ForecastAgent", f"Added {added} rows to the Forecast Ledger.")
    except Exception as error:
        update["errors"] = failed({"errors": update.get("errors", state.get("errors", []))},
                                  "Ledger", error)
    return update


def alert_node(state: AgentState):
    alerts = run_alert_agent(forecast=state["forecast"], aqi_value=state.get("aqi_value"))
    seen = set(state["previous"].get("alert_keys", []))
    new_alerts = [a for a in alerts if alert_key(a) not in seen]
    log_agent_event("AlertAgent", f"{len(alerts)} alerts, {len(new_alerts)} new.")
    return {"alerts": alerts, "new_alerts": new_alerts}


def report_is_due(state: AgentState):
    """Written once a day, after a new alert, and to replace a fallback report."""
    previous = state["previous"]
    today = state["issued_at"][:10]
    old = previous.get("report") or ""
    if (not old or old.startswith(FALLBACK_TITLE) or previous.get("report_date") != today
            or state["new_alerts"]):
        return "report"
    return "drift"


def report_node(state: AgentState):
    try:
        report = generate_weather_report(
            forecast=state["forecast"], alerts=state["alerts"], aqi_value=state.get("aqi_value"))
    except Exception as error:
        return {"errors": failed(state, "ReportAgent", error)}
    log_agent_event("ReportAgent", "Weather report generated.")
    return {"report": report, "report_date": state["issued_at"][:10]}


def drift_node(state: AgentState):
    try:
        report = run_drift_agent(state["previous"].get("last_retrain"))
    except Exception as error:
        return {"errors": failed(state, "DriftAgent", error)}
    log_agent_event("DriftAgent", f"Data drift: {report['drifted_features']}, "
                    f"model drift: {report['drifted_models']}, action: {report['action']}")
    return {"drift_report": report}


def save_state_node(state: AgentState):
    previous = state["previous"]
    drift = state.get("drift_report")
    keys = [alert_key(a) for a in state["alerts"]]
    # if the new report failed, forget the new alerts so the next run tries again
    if state["new_alerts"] and "report" not in state:
        keys = [k for k in keys if k in previous.get("alert_keys", [])]
    saved = {
        "issued_at": state["issued_at"],
        "alerts": state["alerts"],
        "alert_keys": sorted(set(keys)),
        "report": state.get("report", previous.get("report")),
        "report_date": state.get("report_date", previous.get("report_date")),
        "drifted_features": None if drift is None else drift["drifted_features"],
        "drifted_models": None if drift is None else drift["drifted_models"],
        "last_retrain": previous.get("last_retrain") if drift is None else drift["last_retrain"],
        "aqi": state.get("aqi_value"),
        "errors": state.get("errors", []),
    }
    try:
        forecast_ledger.save_state(saved, state["issued_at"])
    except Exception as error:
        return {"errors": failed(state, "Ledger", error)}
    return {}


def build_agent_graph():
    workflow = StateGraph(AgentState)

    workflow.add_node("load_state", load_state_node)
    workflow.add_node("forecast_agent", forecast_node)
    workflow.add_node("alert_agent", alert_node)
    workflow.add_node("report_agent", report_node)
    workflow.add_node("drift_agent", drift_node)
    workflow.add_node("save_state", save_state_node)

    workflow.add_edge(START, "load_state")
    workflow.add_edge("load_state", "forecast_agent")
    workflow.add_edge("forecast_agent", "alert_agent")
    workflow.add_conditional_edges(
        "alert_agent", report_is_due, {"report": "report_agent", "drift": "drift_agent"})
    workflow.add_edge("report_agent", "drift_agent")
    workflow.add_edge("drift_agent", "save_state")
    workflow.add_edge("save_state", END)

    return workflow.compile()


agent_graph = build_agent_graph()