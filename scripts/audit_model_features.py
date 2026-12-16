
from pathlib import Path

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = ROOT_DIR / "data" / "processed" / "training_dataset.csv"

df = pd.read_csv(INPUT_FILE)

target_columns = [
    column for column in df.columns
    if column.startswith("target_")
]

excluded_columns = [
    "timestamp",
    "city",
    "source"
]

feature_columns = [
    column for column in df.select_dtypes(include="number").columns
    if column not in target_columns
    and column not in excluded_columns
]

print("\n========== MODEL FEATURE AUDIT ==========")

print("\nCandidate predictor columns:", len(feature_columns))

missing = df[feature_columns].isna().sum()
missing = missing[missing > 0]

print("\nPredictors containing missing values:")

if missing.empty:
    print("None")
else:
    print(missing.to_string())

print("\nTotal missing predictor values:", int(df[feature_columns].isna().sum().sum()))

print("\nAudit after excluding current rain probability:")

clean_features = [
    column for column in feature_columns
    if column != "rain_probability"
]

print("Remaining predictor columns:", len(clean_features))
print(
    "Remaining missing values:",
    int(df[clean_features].isna().sum().sum())
)

print("\nRemaining columns with missing values:")
remaining = df[clean_features].isna().sum()
remaining = remaining[remaining > 0]

if remaining.empty:
    print("None")
else:
    print(remaining.to_string())
