"""Weather Report Agent: a news-style bulletin written by an LLM (Groq).

If the LLM cannot be used, a plain report is built from the same data, so a
report is always available. Every LLM call is logged.
"""
import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq

from agents.alert_agent import AUDIENCES, run_alert_agent
from agents.forecast_agent import generate_forecast
from monitoring.event_logs import record_failure, record_llm_call

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

MODEL_NAME = "qwen/qwen3.8-27b"      # change with GROQ_MODEL in .env
ATTEMPTS = 2
FALLBACK_TITLE = "## Karachi weather: automatic summary"
UNITS = {
    "temperature": "°C", "humidity": "%", "precipitation": "mm in the hour",
    "rain_probability": "percent, 0 to 100", "uv_index": "UV index", "wind_speed": "m/s",
    "wind_direction": "degrees the wind comes from", "aqi": "US AQI",
}

SYSTEM_PROMPT = """You write the AgentWeather bulletin for Karachi in the style of a TV or
newspaper weather report.

- Start with a headline, then a short lead paragraph on what matters most.
- Cover temperature, humidity, rain, UV, wind and air quality for the next 24 hours.
- Then give advice from the supplied alerts for: the general public, sensitive
  groups and outdoor workers. If a group has no alerts, say so.
- Use only the supplied data, with its units. Never invent numbers or warnings.
- Rain probability is already a percentage: 0.8 means 0.8%, not 80%.
- Name wind directions (north, south-west and so on) instead of listing degrees.
- Say that these are model estimates, not an official warning.
- At most 300 words."""


def prepare_report_data(forecast, alerts, aqi_value=None):
    hourly = forecast.copy()
    hourly["timestamp"] = hourly["timestamp"].astype(str)
    return {
        "city": "Karachi",
        "units": UNITS,
        "current_aqi": aqi_value,
        "alerts": [{k: a[k] for k in ("audience", "hazard", "severity", "message")} for a in alerts],
        "forecast": hourly.round(1).to_dict(orient="records"),
    }


def compass(degrees):
    names = ["north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west"]
    return names[int((degrees % 360 + 22.5) // 45) % 8]


def fallback_report(forecast, alerts, aqi_value=None):
    """Built by rules, without any LLM."""
    def span(column, digits=0):
        return f"{forecast[column].min():.{digits}f} to {forecast[column].max():.{digits}f}"

    lines = [
        FALLBACK_TITLE,
        "The AI writer is unavailable, so this summary was built directly from the forecast.",
        "",
        f"- **Temperature:** {span('temperature')} °C",
        f"- **Humidity:** {span('humidity')}%",
        f"- **Rain:** {forecast['precipitation'].sum():.1f} mm in total, "
        f"highest chance {forecast['rain_probability'].max():.0f}%",
        f"- **UV index:** up to {forecast['uv_index'].max():.0f}",
        f"- **Wind:** {span('wind_speed', 1)} m/s, mostly from the "
        f"{forecast['wind_direction'].map(compass).mode().iloc[0]}",
    ]
    if "aqi" in forecast.columns:
        now = "" if aqi_value is None else f" (now {aqi_value:.0f})"
        lines.append(f"- **Air quality (AQI):** {span('aqi')}{now}")
    for audience in AUDIENCES:
        lines += ["", f"**{audience}**"]
        lines += [f"- {a['message']}" for a in alerts if a["audience"] == audience] or ["- No alerts."]
    lines += ["", "These are model estimates, not an official warning."]
    return "\n".join(lines)


def ask_llm(prompt):
    """One logged request per attempt. Returns None if every attempt fails."""
    api_key = os.getenv("GROQ_API_KEY")
    model = os.getenv("GROQ_MODEL") or MODEL_NAME
    if not api_key:
        record_llm_call("ReportAgent", model, prompt, "", 0, "failed", "GROQ_API_KEY is missing")
        record_failure("ReportAgent", "GROQ_API_KEY is missing")
        return None

    for attempt in range(1, ATTEMPTS + 1):
        started = time.perf_counter()
        try:
            client = Groq(api_key=api_key, timeout=30, max_retries=0)
            response = client.chat.completions.create(
                model=model, temperature=0.2, max_tokens=1200,
                messages=[{"role": "system", "content": SYSTEM_PROMPT},
                          {"role": "user", "content": prompt}])
            text = (response.choices[0].message.content or "").strip()
            if len(text) < 200:
                raise ValueError("The reply was empty or too short")
        except Exception as error:
            record_llm_call("ReportAgent", model, prompt, "", time.perf_counter() - started,
                            "failed", f"{type(error).__name__}: {error}")
            record_failure("ReportAgent", error)
            if attempt < ATTEMPTS:
                time.sleep(5)
            continue
        record_llm_call("ReportAgent", model, prompt, text, time.perf_counter() - started, "success")
        return text
    return None


def generate_weather_report(forecast=None, alerts=None, aqi_value=None):
    if forecast is None:
        forecast = generate_forecast()
    if alerts is None:
        alerts = run_alert_agent(forecast=forecast, aqi_value=aqi_value)

    prompt = "Write today's bulletin from this data:\n" + json.dumps(
        prepare_report_data(forecast, alerts, aqi_value), default=str)
    return ask_llm(prompt) or fallback_report(forecast, alerts, aqi_value)


if __name__ == "__main__":
    print(generate_weather_report())