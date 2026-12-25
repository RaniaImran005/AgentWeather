
import pandas as pd

from agents.forecast_agent import generate_forecast


THRESHOLDS = {
    "temperature": {
        "moderate": 35,
        "high": 40
    },
    "uv_index": {
        "moderate": 6,
        "high": 8
    },
    "wind_speed": {
        "moderate": 10,
        "high": 15
    },
    "precipitation": {
        "moderate": 5,
        "high": 10
    },
    "rain_probability": {
        "moderate": 70,
        "high": 90
    }
}


def create_alert(severity, hazard, timestamp, value, message):
    return {
        "severity": severity,
        "hazard": hazard,
        "timestamp": timestamp,
        "value": round(float(value), 2),
        "message": message
    }


def evaluate_forecast(forecast):
    required_columns = [
        "timestamp",
        "temperature",
        "uv_index",
        "wind_speed",
        "precipitation",
        "rain_probability"
    ]

    missing_columns = [
        column for column in required_columns
        if column not in forecast.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Forecast is missing columns: {missing_columns}"
        )

    if forecast[required_columns].isnull().any().any():
        raise ValueError("Forecast contains missing values")

    alerts = []

    for _, row in forecast.iterrows():
        timestamp = row["timestamp"]

        for hazard, limits in THRESHOLDS.items():
            value = float(row[hazard])

            if value >= limits["high"]:
                severity = "HIGH"
            elif value >= limits["moderate"]:
                severity = "MODERATE"
            else:
                continue

            if hazard == "temperature":
                message = f"High temperature expected: {value:.1f}°C"

            elif hazard == "uv_index":
                message = f"Elevated UV exposure expected: {value:.1f}"

            elif hazard == "wind_speed":
                message = f"Strong winds expected: {value:.1f} m/s"

            elif hazard == "precipitation":
                message = f"Heavy hourly precipitation expected: {value:.2f} mm"

            else:
                message = f"Elevated rain probability: {value:.1f}%"

            alerts.append(
                create_alert(
                    severity,
                    hazard,
                    timestamp,
                    value,
                    message
                )
            )

    return alerts


def evaluate_aqi(aqi_value):
    if aqi_value is None:
        return []

    try:
        aqi_value = float(aqi_value)
    except (TypeError, ValueError):
        raise ValueError("AQI must be a numeric value")

    if not 0 <= aqi_value <= 500:
        raise ValueError("AQI must be between 0 and 500")

    if aqi_value <= 50:
        return []

    if aqi_value <= 100:
        severity = "MODERATE"
        category = "Moderate"

    elif aqi_value <= 150:
        severity = "MODERATE"
        category = "Unhealthy for sensitive groups"

    elif aqi_value <= 200:
        severity = "HIGH"
        category = "Unhealthy"

    elif aqi_value <= 300:
        severity = "HIGH"
        category = "Very unhealthy"

    else:
        severity = "HIGH"
        category = "Hazardous"

    return [
        create_alert(
            severity,
            "air_quality",
            pd.Timestamp.now(),
            aqi_value,
            f"Current AQI is {aqi_value:.0f}: {category}"
        )
    ]


def run_alert_agent(forecast=None, aqi_value=None):
    if forecast is None:
        forecast = generate_forecast()

    weather_alerts = evaluate_forecast(forecast)
    aqi_alerts = evaluate_aqi(aqi_value)

    alerts = weather_alerts + aqi_alerts

    return alerts


if __name__ == "__main__":
    forecast = generate_forecast()
    alerts = run_alert_agent(forecast)

    print("\n" + "=" * 75)
    print("KARACHI WEATHER ALERT REPORT")
    print("=" * 75)

    if not alerts:
        print("No alert thresholds were triggered.")
    else:
        for alert in alerts:
            print(
                f"\n[{alert['severity']}] {alert['hazard'].upper()}"
            )
            print("Time:", alert["timestamp"])
            print("Value:", alert["value"])
            print("Message:", alert["message"])

    high_count = sum(
        alert["severity"] == "HIGH" for alert in alerts
    )

    moderate_count = sum(
        alert["severity"] == "MODERATE" for alert in alerts
    )

    print("\n" + "-" * 75)
    print("Total alerts:", len(alerts))
    print("High alerts:", high_count)
    print("Moderate alerts:", moderate_count)
