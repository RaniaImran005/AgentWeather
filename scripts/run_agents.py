"""Run the agent graph once. The hourly workflow does this after the pipeline.

Run from the project root:  python -m scripts.run_agents
"""
from agents.graph import agent_graph
from features.hopsworks_store import download_models
from models.train import TARGETS
from monitoring import event_logs


def prepare_files():
    """A fresh computer (GitHub Actions) has no models yet."""
    print("Downloaded models:", download_models(TARGETS))


def main():
    try:
        prepare_files()
        result = agent_graph.invoke({})
    except Exception as error:
        event_logs.record_failure("run_agents", error)
        raise
    finally:
        event_logs.upload()

    print("\n24-HOUR FORECAST\n" + result["forecast"].to_string(index=False))
    print(f"\nAlerts: {len(result['alerts'])} ({len(result['new_alerts'])} new)")
    for alert in result["new_alerts"]:
        print(f"  [{alert['severity']}] {alert['audience']}: {alert['message']}")
    print("\n" + (result.get("report") or "No new report this run."))
    drift = result.get("drift_report")
    if drift:
        print("\nDRIFT CHECKS")
        for row in drift["results"]:
            flag = "DRIFT" if row["drifted"] else "ok"
            print(f"  {row['type']:5} {row['metric']:16} {row['score']:6.2f} / {row['threshold']}  {flag}")
        print("Action:", drift["action"])
    if result.get("errors"):
        print("\nProblems:")
        print("\n".join(result["errors"]))
        # the run finished, but mark it red on GitHub so it gets noticed
        raise SystemExit(1)


if __name__ == "__main__":
    main()