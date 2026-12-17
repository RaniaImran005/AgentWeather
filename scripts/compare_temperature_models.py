from pathlib import Path
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
REPORT_DIR = ROOT_DIR / "reports"

baseline = pd.read_csv(
    REPORT_DIR / "baseline_validation_metrics.csv"
)

classical = pd.read_csv(
    REPORT_DIR / "classical_model_validation_metrics.csv"
)

sarimax = pd.read_csv(
    REPORT_DIR / "sarimax_validation_metrics.csv"
)

results = []

for _, row in baseline.iterrows():
    if row["target"] == "temperature":
        results.append({
            "model": "Persistence",
            "mae": row["mae"],
            "rmse": row["rmse"],
            "r2": row["r2"]
        })

for _, row in classical.iterrows():
    if row["target"] == "temperature":
        results.append({
            "model": row["algorithm"],
            "mae": row["mae"],
            "rmse": row["rmse"],
            "r2": row["r2"]
        })

for _, row in sarimax.iterrows():
    results.append({
        "model": "SARIMAX",
        "mae": row["mae"],
        "rmse": row["rmse"],
        "r2": row["r2"]
    })

comparison = pd.DataFrame(results)
comparison = comparison.sort_values("rmse")

comparison.to_csv(
    REPORT_DIR / "temperature_model_comparison.csv",
    index=False
)

print("\nTEMPERATURE MODEL COMPARISON")
print("=" * 55)
print(comparison.to_string(index=False))
print("\nBest model:", comparison.iloc[0]["model"])
print("\nSaved temperature_model_comparison.csv")