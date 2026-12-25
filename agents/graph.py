
from typing import TypedDict, Any

from langgraph.graph import StateGraph, START, END

from agents.forecast_agent import generate_forecast
from agents.alert_agent import run_alert_agent
from agents.report_agent import generate_weather_report
from agents.drift_agent import run_drift_agent

from monitoring.agent_logger import log_agent_event


class AgentState(TypedDict, total=False):
    forecast: Any
    alerts: Any
    report: str
    drift_report: Any


def forecast_node(state: AgentState):
    log_agent_event("ForecastAgent", "Generating 24-hour forecast.")

    forecast = generate_forecast()

    log_agent_event(
        "ForecastAgent",
        f"Generated {len(forecast)} forecast records."
    )

    return {"forecast": forecast}


def alert_node(state: AgentState):
    log_agent_event("AlertAgent", "Evaluating forecast alerts.")

    alerts = run_alert_agent(
        forecast=state["forecast"]
    )

    log_agent_event("AlertAgent", "Alert evaluation completed.")

    return {"alerts": alerts}


def report_node(state: AgentState):
    log_agent_event("ReportAgent", "Generating weather report.")

    report = generate_weather_report(
        forecast=state["forecast"],
        alerts=state["alerts"]
    )

    log_agent_event("ReportAgent", "Weather report generated.")

    return {"report": report}


def drift_node(state: AgentState):
    log_agent_event("DriftAgent", "Starting feature drift analysis.")

    drift_report = run_drift_agent()

    log_agent_event(
        "DriftAgent",
        f"Drift analysis completed. "
        f"Drifted features: {drift_report['drifted_features']}"
    )

    return {"drift_report": drift_report}


def build_agent_graph():
    workflow = StateGraph(AgentState)

    workflow.add_node("forecast", forecast_node)
    workflow.add_node("alerts", alert_node)
    workflow.add_node("report", report_node)
    workflow.add_node("drift", drift_node)

    workflow.add_edge(START, "forecast")
    workflow.add_edge("forecast", "alerts")
    workflow.add_edge("alerts", "report")
    workflow.add_edge("report", "drift")
    workflow.add_edge("drift", END)

    return workflow.compile()


agent_graph = build_agent_graph()
