
from pathlib import Path
import pandas as pd

file_path = Path("data/historical/historical_weather_enriched.csv")

df = pd.read_csv(file_path, parse_dates=["timestamp"])

targets = [
    "temperature",
    "humidity",
    "precipitation",
    "rain_probability",
    "uv_index",
    "wind_speed",
    "wind_direction"
]

results = []

for column in targets:
    shifted = df[column].shift(-24)

    results.append({
        "target": column,
        "available": int(shifted.notna().sum()),
        "missing": int(shifted.isna().sum())
    })

print("\n24-HOUR TARGET AVAILABILITY\n")
print(pd.DataFrame(results).to_string(index=False))

print("\nOriginal records:", len(df))
print("Expected records after 24-hour shift:", len(df) - 24)
