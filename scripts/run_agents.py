
from agents.graph import agent_graph
from monitoring.agent_logger import log_agent_event


def main():
    print("\n" + "=" * 79)
    print("AGENTWEATHER - MULTI-AGENT WORKFLOW")
    print("=" * 79)

    log_agent_event("Workflow", "Starting complete AgentWeather workflow.")

    try:
        result = agent_graph.invoke({})

        forecast = result["forecast"]
        alerts = result["alerts"]
        report = result["report"]
        drift = result["drift_report"]

        print("\n" + "=" * 79)
        print("24-HOUR FORECAST")
        print("=" * 79)
        print(forecast.to_string(index=False))

        print("\n" + "=" * 79)
        print("WEATHER ALERTS")
        print("=" * 79)
        print(alerts)

        print("\n" + "=" * 79)
        print("WEATHER REPORT")
        print("=" * 79)
        print(report)

        print("\n" + "=" * 79)
        print("FEATURE DRIFT SUMMARY")
        print("=" * 79)
        print(drift["results"].to_string(index=False))
        print(f"\nDrifted features: {drift['drifted_features']}")
        print(f"Stable features: {drift['stable_features']}")

        log_agent_event("Workflow", "Complete workflow executed successfully.")

        print("\n" + "=" * 79)
        print("AGENTWEATHER WORKFLOW COMPLETED SUCCESSFULLY")
        print("=" * 79)

    except Exception as error:
        log_agent_event(
            "Workflow",
            f"Workflow failed: {error}",
            level="error"
        )
        raise


if __name__ == "__main__":
    main()
