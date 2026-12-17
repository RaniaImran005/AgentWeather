
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT_DIR = Path(__file__).resolve().parent.parent
REPORT_DIR = ROOT_DIR / "reports"

INPUT_PATH = REPORT_DIR / "best_lstm_test_predictions.csv"
OUTPUT_PATH = REPORT_DIR / "lstm_actual_vs_predicted.png"


def main():
    df = pd.read_csv(INPUT_PATH)

    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp")

    mae = df["absolute_error"].mean()

    plt.figure(figsize=(16, 6))

    plt.plot(
        df["timestamp"],
        df["actual_temperature"],
        label="Actual Temperature",
        color="#EC4899",
        linewidth=1.5
    )

    plt.plot(
        df["timestamp"],
        df["predicted_temperature"],
        label="Predicted Temperature",
        color="#8B5CF6",
        linewidth=1.5
    )

    plt.title(
        f"Actual vs Predicted Temperature - LSTM (72-hour sequence)\nTest MAE: {mae:.4f} °C",
        color="#7E22CE",
        fontsize=14,
        fontweight="bold"
    )

    plt.xlabel("Date", color="#9D174D")
    plt.ylabel("Temperature (°C)", color="#9D174D")

    plt.legend(
        facecolor="#FDF2F8",
        edgecolor="#E9D5FF",
        labelcolor="#701A75"
    )

    plt.grid(
        True,
        color="#E9D5FF",
        linestyle="--",
        alpha=0.7
    )

    plt.gca().set_facecolor("#FFF7FB")
    plt.gcf().set_facecolor("#FFFFFF")

    plt.tick_params(colors="#9D174D")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_PATH,
        dpi=300,
        bbox_inches="tight",
        facecolor="#FFFFFF"
    )

    plt.close()

    print("Pink and purple plot generated successfully.")
    print("Test samples:", len(df))
    print("Test MAE:", round(mae, 4))
    print("Saved plot:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
