
from monitoring.drift_monitor import (
    load_recent_data,
    generate_drift_report
)


def run_drift_agent(recent=None):
    print("Drift Agent: Starting feature drift analysis...")

    if recent is None:
        recent = load_recent_data()

    report = generate_drift_report(recent)

    print("\nDrift Agent: Analysis completed.")
    print(f"Features tested: {report['features_tested']}")
    print(f"Drifted features: {report['drifted_features']}")
    print(f"Stable features: {report['stable_features']}")
    print(
        "Retraining recommendation:",
        report["retraining_recommended"]
    )

    if report["drifted_features"] > 0:
        print("Warning: Statistical feature drift detected.")
    else:
        print("No statistically significant feature drift detected.")

    return report


if __name__ == "__main__":
    result = run_drift_agent()

    print("\nDetailed drift results:")
    print(result["results"].to_string(index=False))
