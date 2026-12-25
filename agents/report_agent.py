
import os
import json

import pandas as pd

from pathlib import Path
from dotenv import load_dotenv
from groq import Groq

from agents.forecast_agent import generate_forecast
from agents.alert_agent import run_alert_agent


BASE_DIR = Path(__file__).resolve().parents[1]

load_dotenv(BASE_DIR / ".env")

MODEL_NAME = "qwen/qwen3.8-27b"


def prepare_report_data(forecast, alerts, aqi_value=None):
    forecast_data = forecast.copy()

    forecast_data["timestamp"] = (
        forecast_data["timestamp"].astype(str)
    )

    return {
        "city": "Karachi",
        "forecast_period": "Next 24 hours",
        "forecast": forecast_data.to_dict(orient="records"),
        "alerts": alerts,
        "current_aqi": aqi_value
    }


def generate_weather_report(forecast=None, alerts=None, aqi_value=None):
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError("GROQ_API_KEY is missing from .env")

    if forecast is None:
        forecast = generate_forecast()

    if alerts is None:
        alerts = run_alert_agent(
            forecast=forecast,
            aqi_value=aqi_value
        )

    report_data = prepare_report_data(
        forecast,
        alerts,
        aqi_value
    )

    client = Groq(api_key=api_key)

    system_prompt = """
You are the weather reporting agent for AgentWeather,
a Karachi weather forecasting project.

Create a clear and professional weather report using
only the information provided in the input data.

Requirements:
1. Summarize the next 24 hours of weather in Karachi.
2. Identify temperature trends and daily highs and lows.
3. Describe humidity, precipitation, rain probability,
   UV index, wind speed and wind direction.
4. Clearly communicate all supplied weather alerts.
5. If there are no alerts, explicitly state that no
   configured alert thresholds were triggered.
6. If AQI is null, say that current AQI data is unavailable.
7. Do not invent weather conditions, measurements,
   warnings, or recommendations.
8. Explain that forecasts are model-generated estimates.
9. Use readable headings and concise language.
10. Do not claim that a forecast is an official warning.
11. Rain probability values are already percentages on a 0–100 scale.
    Never multiply them by 100 or interpret 1.0 as 100%.
    For example, 1.0 means 1%, and 0.37 means 0.37%.
12. Always describe rain probability using the exact percentage values
    supplied in the forecast data.
"""

    user_prompt = (
        "Generate the Karachi weather report from this data:\n\n"
        + json.dumps(report_data, indent=2, default=str)
    )

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],
        temperature=0.2,
        max_tokens=1000
    )

    report = response.choices[0].message.content

    if not report:
        raise ValueError("Groq returned an empty report")

    return report


if __name__ == "__main__":
    print("Generating Karachi weather forecast...")

    forecast = generate_forecast()

    print("\nEvaluating weather alerts...")

    alerts = run_alert_agent(forecast=forecast)

    print("\nGenerating AI weather report using Groq...")

    report = generate_weather_report(
        forecast=forecast,
        alerts=alerts
    )

    print("\n" + "=" * 80)
    print("AGENTWEATHER - KARACHI WEATHER REPORT")
    print("=" * 80)

    print(report)

    print("\n" + "=" * 80)
    print("Report generation completed successfully.")
