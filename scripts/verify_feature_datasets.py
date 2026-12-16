
from pathlib import Path

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent.parent
TARGET_DIR = ROOT_DIR / "data" / "processed" / "targets"
SHARED_FILE = ROOT_DIR / "data" / "processed" / "training_dataset.csv"

targets = [
    "temperature",
    "humidity",
    "precipitation",
    "rain_probability",
    "uv_index",
    "wind_speed",
    "wind_direction"
]

print("\n========== DATASET VERIFICATION ==========")

shared = pd.read_csv(SHARED_FILE)

print("\nShared dataset:")
print("Rows:", len(shared))
print("Columns:", len(shared.columns))
print("Missing values:", int(shared.isna().sum().sum()))

print("\nTarget-specific datasets:")

for target in targets:
    file_path = TARGET_DIR / f"training_{target}.csv"
    df = pd.read_csv(file_path)

    target_column = f"target_{target}_24h"

    print(f"\n{target}")
    print("Rows:", len(df))
    print("Missing target values:", int(df[target_column].isna().sum()))
    print("Missing input values:", int(df.drop(columns=[target_column]).isna().sum().sum()))

print("\nVerification completed.")
