"""Alert Agent: fixed rules on the next 24 hours, for three audiences.

These are this project's own rules, not official warnings. The AQI levels follow
the US EPA categories and the UV levels follow the WHO UV Index bands.
"""
import pandas as pd

from agents.forecast_agent import generate_forecast

PUBLIC, SENSITIVE, WORKERS = "General public", "Sensitive groups", "Outdoor workers"
AUDIENCES = [PUBLIC, SENSITIVE, WORKERS]     # sensitive: children, older, pregnant, ill

# (moderate, high) limit for each audience, in AUDIENCES order.
# "above" rules trigger at or over the limit, "below" rules at or under it.
RULES = {
    # hazard:         (column, direction, limits, label, unit, advice per audience)
    "heat": ("temperature", "above", [(35, 40), (32, 37), (33, 38)], "Temperature", " °C", [
        "Drink water often and avoid the afternoon sun.",
        "Stay somewhere cool and have someone check on you.",
        "Rest in shade often and drink water before you feel thirsty."]),
    "cold": ("temperature", "below", [(8, 5), (12, 8), (10, 6)], "Temperature", " °C", [
        "Wear warm layers.",
        "Keep warm, especially overnight and in the early morning.",
        "Dress in layers for early shifts."]),
    "humid_heat": ("humidity", "above", [(70, 85), (65, 80), (65, 80)], "Humidity", "%", [
        "Sweat dries slowly, so take it easy.",
        "Limit activity and stay in moving air.",
        "Take longer and more frequent breaks."]),
    "dry_air": ("humidity", "below", [(15, 8), (25, 15), (20, 10)], "Humidity", "%", [
        "Keep drinking water.",
        "Dry air can irritate breathing and skin; keep inhalers close.",
        "Drink water regularly and protect skin and lips."]),
    "uv": ("uv_index", "above", [(6, 8), (3, 6), (3, 6)], "UV index", "", [
        "Use sunscreen and seek shade around midday.",
        "Avoid midday sun and cover up.",
        "Wear a hat, long sleeves and sunscreen; reapply during the shift."]),
    "wind": ("wind_speed", "above", [(10, 15), (8, 12), (8, 12)], "Wind speed", " m/s", [
        "Secure loose objects.",
        "Avoid being out in gusty, dusty conditions.",
        "Take care at height and with loose materials."]),
    "heavy_rain": ("precipitation", "above", [(5, 10), (5, 10), (2.5, 7.5)], "Hourly rain", " mm", [
        "Avoid low-lying and flooded roads.",
        "Stay indoors if you can.",
        "Stop outdoor electrical work and watch for flooding."]),
    "rain_chance": ("rain_probability", "above", [(70, 90), (60, 85), (50, 80)], "Chance of rain", "%", [
        "Carry an umbrella.",
        "Plan trips around the rain.",
        "Plan cover and protect equipment."]),
    "air_quality": ("aqi", "above", [(151, 201), (101, 151), (101, 151)], "AQI", "", [
        "Cut down on long or hard activity outdoors.",
        "Stay indoors with windows closed where possible.",
        "Wear a well-fitted N95 mask and take breaks indoors."]),
}

# In Karachi the sea breeze comes from the south-west. Wind from the land side
# (north to east-south-east) together with heat or dirty air is flagged.
LAND_WIND = (0, 120)
LAND_WIND_ADVICE = [
    "Expect little relief from the sea breeze.",
    "Stay indoors during the hottest or haziest hours.",
    "Plan heavy work for other hours."]


def clock(timestamp):
    timestamp = pd.Timestamp(timestamp)
    return f"{timestamp:%a} {timestamp.hour % 12 or 12} {'AM' if timestamp.hour < 12 else 'PM'}"


def period(times):
    first, last = times.iloc[0], times.iloc[-1]
    if len(times) == 1:
        return f"at {clock(first)}"
    steady = last - first == pd.Timedelta(hours=len(times) - 1)
    return f"{'from' if steady else 'at times between'} {clock(first)} {'to' if steady else 'and'} {clock(last)}"


def create_alert(severity, hazard, audience, times, value, message):
    return {
        "severity": severity,
        "hazard": hazard,
        "audience": audience,
        "timestamp": times.iloc[0],
        "end": times.iloc[-1],
        "value": round(float(value), 2),
        "message": message,
    }


def evaluate_rule(forecast, hazard):
    column, direction, limits, label, unit, advice = RULES[hazard]
    values = forecast[column].astype(float)
    sign = 1 if direction == "above" else -1
    alerts = []
    for audience, (moderate, high), tip in zip(AUDIENCES, limits, advice):
        hit = values * sign >= moderate * sign
        if not hit.any():
            continue
        worst = values[hit].max() if sign == 1 else values[hit].min()
        severity = "HIGH" if worst * sign >= high * sign else "MODERATE"
        times = forecast.loc[hit, "timestamp"]
        number = f"{worst:.1f}" if column in ("precipitation", "wind_speed") else f"{worst:.0f}"
        message = f"{label} {'up to' if sign == 1 else 'down to'} {number}{unit} {period(times)}. {tip}"
        alerts.append(create_alert(severity, hazard, audience, times, worst, message))
    return alerts


def evaluate_land_wind(forecast):
    temperature = forecast["temperature"]
    aqi = forecast["aqi"] if "aqi" in forecast.columns else temperature * 0
    hit = forecast["wind_direction"].between(*LAND_WIND) & ((temperature >= 35) | (aqi >= 101))
    if not hit.any():
        return []
    severe = (temperature[hit] >= 40).any() or (aqi[hit] >= 201).any()
    times = forecast.loc[hit, "timestamp"]
    direction = forecast.loc[hit, "wind_direction"].median()
    return [create_alert("HIGH" if severe else "MODERATE", "land_wind", audience, times, direction,
                         f"Hot or polluted wind from the land side {period(times)}. {tip}")
            for audience, tip in zip(AUDIENCES, LAND_WIND_ADVICE)]


def evaluate_forecast(forecast):
    required = ["timestamp", "temperature", "humidity", "uv_index", "wind_speed",
                "wind_direction", "precipitation", "rain_probability"]
    missing = [c for c in required if c not in forecast.columns]
    if missing:
        raise ValueError(f"Forecast is missing columns: {missing}")
    if forecast[required].isnull().any().any():
        raise ValueError("Forecast contains missing values")

    forecast = forecast.sort_values("timestamp").reset_index(drop=True)
    alerts = []
    for hazard, rule in RULES.items():
        column = rule[0]
        if column not in forecast.columns:       # aqi before its model exists
            continue
        data = forecast
        if hazard == "humid_heat":               # humidity matters here only when warm
            data = forecast[forecast["temperature"] >= 30]
        alerts += evaluate_rule(data, hazard)
    return alerts + evaluate_land_wind(forecast)


def evaluate_aqi(aqi_value):
    """Alerts for the air right now, from the live reading."""
    if aqi_value is None:
        return []
    try:
        aqi_value = float(aqi_value)
    except (TypeError, ValueError):
        raise ValueError("AQI must be a numeric value")
    if not 0 <= aqi_value <= 500:
        raise ValueError("AQI must be between 0 and 500")

    _, _, limits, _, _, advice = RULES["air_quality"]
    now = pd.Series([pd.Timestamp.now(tz="Asia/Karachi").tz_localize(None).floor("min")])
    return [create_alert("HIGH" if aqi_value >= high else "MODERATE", "air_quality_now",
                         audience, now, aqi_value, f"AQI is {aqi_value:.0f} right now. {tip}")
            for audience, (moderate, high), tip in zip(AUDIENCES, limits, advice)
            if aqi_value >= moderate]


def run_alert_agent(forecast=None, aqi_value=None):
    if forecast is None:
        forecast = generate_forecast()
    return evaluate_forecast(forecast) + evaluate_aqi(aqi_value)


if __name__ == "__main__":
    for alert in run_alert_agent():
        print(f"[{alert['severity']}] {alert['audience']} - {alert['hazard']}: {alert['message']}")