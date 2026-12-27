from pathlib import Path

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent.parent
TARGET_DIR = ROOT_DIR / "data" / "processed" / "targets"
OUTPUT_DIR = ROOT_DIR / "data" / "processed" / "model_datasets"

TARGETS = [
    "temperature",
    "humidity",
    "precipitation",
    "rain_probability",
    "uv_index",
    "wind_speed",
    "wind_direction",
    "aqi"
]

TARGET_COLUMNS = [
    f"target_{target}_24h"
    for target in TARGETS
]

EXCLUDED_COLUMNS = [
    "timestamp",
    "city",
    "source",
    "rain_probability"
]


def prepare_dataset(target):
    input_file = TARGET_DIR / f"training_{target}.csv"

    if not input_file.exists():
        raise FileNotFoundError(f"Dataset not found: {input_file}")

    df = pd.read_csv(input_file, parse_dates=["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    target_column = f"target_{target}_24h"

    feature_columns = [
        column
        for column in df.select_dtypes(include="number").columns
        if column not in TARGET_COLUMNS
        and column not in EXCLUDED_COLUMNS
    ]

    model_df = df[["timestamp"] + feature_columns + [target_column]].copy()
    model_df = model_df.rename(columns={target_column: "target"})

    if model_df[feature_columns].isna().any().any():
        raise ValueError(f"Missing predictor values found for {target}.")

    if model_df["target"].isna().any():
        raise ValueError(f"Missing target values found for {target}.")

    total = len(model_df)
    train_end = int(total * 0.70)
    validation_end = int(total * 0.85)

    model_df["split"] = "test"
    model_df.loc[:train_end - 1, "split"] = "train"
    model_df.loc[train_end:validation_end - 1, "split"] = "validation"

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_file = OUTPUT_DIR / f"{target}_dataset.csv"
    model_df.to_csv(output_file, index=False)

    print(f"\n{target.upper()}")
    print("Total records:", total)
    print("Training:", int((model_df["split"] == "train").sum()))
    print("Validation:", int((model_df["split"] == "validation").sum()))
    print("Testing:", int((model_df["split"] == "test").sum()))
    print("Predictor columns:", len(feature_columns))
    print("Missing predictor values:", int(model_df[feature_columns].isna().sum().sum()))
    print("Saved to:", output_file)


def main():
    print("\n========== CHRONOLOGICAL DATASET PREPARATION ==========")

    for target in TARGETS:
        prepare_dataset(target)

    print("\nAll eight model datasets prepared successfully.")


if __name__ == "__main__":
    main()