
from pathlib import Path
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data" / "processed" / "model_datasets"

TARGETS = [
    "temperature",
    "humidity",
    "precipitation",
    "rain_probability",
    "uv_index",
    "wind_speed",
    "wind_direction"
]

for target in TARGETS:
    file_path = DATA_DIR / f"{target}_dataset.csv"
    df = pd.read_csv(file_path, parse_dates=["timestamp"])

    predictors = [
        column for column in df.select_dtypes(include="number").columns
        if column != "target"
    ]

    print("\n" + "=" * 55)
    print(target.upper())
    print("=" * 55)

    print("Total records:", len(df))
    print("Predictor columns:", len(predictors))
    print("Missing predictor values:", df[predictors].isna().sum().sum())
    print("Missing target values:", df["target"].isna().sum())
    print("Duplicate timestamps:", df["timestamp"].duplicated().sum())
    print("Target minimum:", df["target"].min())
    print("Target maximum:", df["target"].max())

    print("\nSplit counts:")
    print(df["split"].value_counts().to_string())

    print("\nDate ranges:")
    for split in ["train", "validation", "test"]:
        part = df[df["split"] == split]
        print(
            f"{split}: {part['timestamp'].min()} "
            f"to {part['timestamp'].max()}"
        )

    split_order = df["split"].map({
        "train": 0,
        "validation": 1,
        "test": 2
    })

    print("\nChronological split:", split_order.is_monotonic_increasing)

    if target == "rain_probability":
        print("Rain probability within 0-100:",
              df["target"].between(0, 100).all())

    if target == "humidity":
        print("Humidity within 0-100:",
              df["target"].between(0, 100).all())

    if target == "wind_direction":
        print("Wind direction within 0-360:",
              df["target"].between(0, 360).all())

print("\nAll seven datasets checked.")
