"""Download the log of a failed Hopsworks job using your API key (no website login).

Run from the project root:  python -m scripts.get_job_logs
"""
from pathlib import Path

from features.hopsworks_store import connect_to_hopsworks

JOB = "karachi_observations_1_offline_fg_materialization"
KEYWORDS = ("Exception", "Caused by", " ERROR ")


def main():
    job = connect_to_hopsworks().get_job_api().get_job(JOB)
    executions = sorted(job.get_executions(), key=lambda e: e.id, reverse=True)
    failed = next((e for e in executions if str(e.final_status).upper() == "FAILED"), None)
    if failed is None:
        raise SystemExit("No failed run found for this job.")

    for path in failed.download_logs():
        if not path:
            continue
        lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
        first = next((i for i, line in enumerate(lines) if any(k in line for k in KEYWORDS)), None)
        print(f"\n===== {path} ({len(lines)} lines) =====")
        start = max(0, first - 5) if first is not None else max(0, len(lines) - 30)
        print("\n".join(lines[start:start + 35]))


if __name__ == "__main__":
    main()