from pathlib import Path
import base64
import html
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from features.ingestion import fetch_openweather, fetch_aqicn
from agents.forecast_agent import generate_forecast
from agents.alert_agent import AUDIENCES, run_alert_agent
from agents.report_agent import generate_weather_report
from agents.drift_agent import run_drift_agent

KARACHI = ZoneInfo("Asia/Karachi")
INK, MUTED, PINK, BLUE = "#46315F", "#7A678F", "#E7619C", "#5B8DEF"
SPRITE = Path(__file__).resolve().parent / "assets" / "saiki_weather_guy.png"
REQUIRED = ["timestamp", "temperature", "humidity", "precipitation",
            "rain_probability", "uv_index", "wind_speed", "wind_direction"]

st.set_page_config(page_title="AgentWeather | Karachi", page_icon="🌸",
                   layout="wide", initial_sidebar_state="expanded")

# ---------------------------------------------------------------- styles
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fredoka:wght@500;600;700&family=Nunito:wght@500;600;700;800&display=swap');
.stApp {background:linear-gradient(135deg,#FFF0F7 0%,#F7F2FF 50%,#EAF4FF 100%);}
.stApp, .stApp p, .stApp li, .stApp label, .stApp button {font-family:'Nunito',sans-serif;}
.stApp h1,.stApp h2,.stApp h3 {font-family:'Fredoka',sans-serif;color:#46315F;letter-spacing:0;}
header[data-testid="stHeader"] {background:transparent;}
footer {visibility:hidden;}
.block-container {max-width:1320px;padding:2.2rem 2rem 2rem;}

/* Sidebar navigation */
section[data-testid="stSidebar"] {background:linear-gradient(180deg,#FFD3E6 0%,#E6D9FF 52%,#CFE4FF 100%);border-right:0!important;border-radius:0 32px 32px 0;}
.brand {font:700 25px 'Fredoka',sans-serif;color:#46315F;text-align:center;margin:0 0 14px;}
section[data-testid="stSidebar"] .stButton button {justify-content:flex-start;gap:8px;min-height:48px;padding:8px 18px;border:0;border-radius:18px;background:transparent;color:#46315F;box-shadow:none;}
section[data-testid="stSidebar"] .stButton button>div {justify-content:flex-start;}
section[data-testid="stSidebar"] .stButton button p {font-weight:800;font-size:15px;}
section[data-testid="stSidebar"] .stButton button:hover {background:rgba(255,255,255,.55);color:#46315F;}
section[data-testid="stSidebar"] .stButton button[kind="primary"] {background:#fff;color:#C93F7E;box-shadow:0 8px 18px rgba(151,103,170,.20);}
.stApp button:focus-visible {outline:3px solid #5B8DEF!important;outline-offset:2px;}

/* Cards */
[class*="st-key-card"] {background:rgba(255,255,255,.86);border:1px solid #fff;border-radius:26px;padding:20px 22px;box-shadow:0 12px 30px rgba(141,110,180,.13);}
.title {font:600 19px 'Fredoka',sans-serif;color:#46315F;margin:0 0 8px;}
.note {font-size:13px;color:#7A678F;line-height:1.55;}

.greet h1 {font-size:clamp(30px,3.4vw,42px);padding:0;margin:0;line-height:1.15;}
.greet p {color:#7A678F;margin:4px 0 0;font-weight:700;}

/* Hour strip: scrolls sideways */
.hours {display:flex;gap:10px;overflow-x:auto;padding:4px 2px 12px;scrollbar-width:thin;scrollbar-color:#F4A9CA transparent;}
.hour {flex:0 0 94px;background:rgba(255,255,255,.86);border-radius:24px;padding:12px 4px;text-align:center;box-shadow:0 8px 14px rgba(141,110,180,.10);}
.hour img {width:52px;height:52px;}
.hour div {font-size:13px;font-weight:800;color:#7A678F;}
.hour strong {display:block;font:600 23px 'Fredoka',sans-serif;color:#46315F;}
.hour small {display:block;font-size:11px;font-weight:700;color:#7A678F;}
.hour.now {background:linear-gradient(160deg,#B9D7FF,#D8C8FF);}
.hour.now div,.hour.now small {color:#46315F;}

/* Today card and Saiki */
.today {background:linear-gradient(165deg,#BBDCFF 0%,#D3D0FF 55%,#FFCCE2 100%);border-radius:32px;padding:22px 20px;text-align:center;color:#46315F;box-shadow:0 18px 34px rgba(126,128,205,.24);}
.today .place {font-weight:800;text-align:left;}
.today img {width:132px;height:132px;margin:-2px auto -8px;}
.today .temp {font:600 76px/1 'Fredoka',sans-serif;}
.today .sky {font:600 21px 'Fredoka',sans-serif;margin:4px 0 14px;}
.facts {display:grid;grid-template-columns:1fr 1fr;gap:10px;}
.facts div {background:rgba(255,255,255,.62);border-radius:18px;padding:9px;font-size:12px;font-weight:700;}
.facts b {display:block;font:600 20px 'Fredoka',sans-serif;}
.saiki {margin-top:10px;text-align:center;}
.bubble {position:relative;background:#fff;border:2px solid #FFB8D4;border-radius:24px;padding:14px 16px;color:#46315F;font-weight:700;font-size:14px;line-height:1.5;}
.bubble:after {content:"";position:absolute;left:calc(50% - 8px);bottom:-9px;width:14px;height:14px;background:#fff;border-right:2px solid #FFB8D4;border-bottom:2px solid #FFB8D4;transform:rotate(45deg);}
.saiki img {width:145px;max-width:75%;margin-top:12px;filter:drop-shadow(0 10px 12px rgba(190,90,150,.22));}
.saiki span {display:block;font:600 17px 'Fredoka',sans-serif;color:#C93F7E;}

/* Small tiles, rows, alerts */
.tiles {display:grid;grid-template-columns:repeat(auto-fit,minmax(110px,1fr));gap:10px;margin:10px 0 4px;}
.tile {border-radius:18px;padding:12px;color:#46315F;font-size:12px;font-weight:700;}
.tile b {display:block;font:600 22px 'Fredoka',sans-serif;}
.pink {background:#FFE3EF}.blue {background:#E2EFFF}.lilac {background:#EEE6FF}.butter {background:#FFF1CF}.mint {background:#DDF5EA}
.scale {display:grid;grid-template-columns:repeat(6,1fr);gap:4px;margin:12px 0 8px;}
.scale i {height:10px;border-radius:9px;}
.alert {border-radius:20px;padding:14px 18px;margin-bottom:10px;color:#46315F;line-height:1.55;}

.stApp .stDownloadButton button, .stApp [data-testid="stMain"] .stButton button {border-radius:18px;border:2px solid #F4A9CA;background:#fff;color:#B5326C;font-weight:800;}
.stApp [data-testid="stMain"] .stButton button[kind="primary"] {background:#C93F7E;border-color:#C93F7E;color:#fff;}
[data-testid="stSelectbox"] [data-baseweb="select"]>div {border-radius:16px;}
@media(max-width:800px){.block-container{padding:3.5rem 1rem 2rem}}
/* Short laptop screens: tighten the sidebar so Saiki stays fully visible */
@media(max-height:800px){
 section[data-testid="stSidebar"] [data-testid="stSidebarHeader"] {height:2rem;min-height:0;padding-top:.3rem;padding-bottom:0;margin-bottom:0;}
 section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {gap:.3rem;}
 section[data-testid="stSidebar"] .stButton button {min-height:36px;padding:4px 16px;}
 .brand {font-size:21px;margin-bottom:20px;}
 .saiki {margin-top:4px;}
 .bubble {padding:8px 10px;font-size:12px;line-height:1.35;}
 .saiki img {width:105px;margin-top:10px;}
 .saiki span {font-size:14px;}
}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- helpers
def html_block(markup):
    st.markdown(markup, unsafe_allow_html=True)


def safe_number(value, default=None):
    try:
        if value is None or pd.isna(value):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def fmt(value, unit="", digits=0):
    number = safe_number(value)
    return "N/A" if number is None else f"{number:.{digits}f}{unit}"


def weather_icon(hour, rain):
    """Small soft-shaded weather icons, drawn as SVG so they match the theme."""
    night = hour < 7 or hour >= 18
    sun = '<circle cx="{x}" cy="{y}" r="{r}" fill="#FFC94D"/><circle cx="{x}" cy="{y}" r="{r2}" fill="#FFDF7E"/>'
    moon = '<path d="M40 8a22 22 0 1 0 16 34A19 19 0 0 1 40 8z" fill="#9D8CF0"/>'
    stars = '<circle cx="50" cy="16" r="3" fill="#FFC94D"/><circle cx="56" cy="29" r="2" fill="#FFC94D"/>'
    cloud = ('<g fill="#fff" stroke="#B7C6F2" stroke-width="1.5">'
             '<path d="M18 46a11 11 0 0 1 1-22 15 15 0 0 1 28 3 10 10 0 0 1-1 19z"/></g>')
    drops = '<g stroke="#5B8DEF" stroke-width="4" stroke-linecap="round"><path d="M23 51l-3 7M34 51l-3 7M45 51l-3 7"/></g>'
    if rain >= 50:
        body = cloud + drops
    elif rain >= 25:
        body = (moon if night else sun.format(x=43, y=21, r=14, r2=9)) + cloud
    elif night:
        body = moon + stars
    else:
        rays = ('<g stroke="#FFC94D" stroke-width="4" stroke-linecap="round">'
                '<path d="M32 4v6M32 54v6M4 32h6M54 32h6M12 12l4 4M48 48l4 4M52 12l-4 4M16 48l-4 4"/></g>')
        body = rays + sun.format(x=32, y=32, r=16, r2=11)
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">{body}</svg>'
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


def aqi_info(value):
    levels = [(50, "Good", "mint"), (100, "Moderate", "butter"),
              (150, "Unhealthy for sensitive groups", "butter"), (200, "Unhealthy", "pink"),
              (300, "Very unhealthy", "lilac")]
    for limit, label, css in levels:
        if value <= limit:
            return label, css
    return "Hazardous", "pink"


def normalize_alerts(alerts):
    if alerts is None:
        return []
    if isinstance(alerts, pd.DataFrame):
        return alerts.to_dict(orient="records")
    if isinstance(alerts, dict):
        return [alerts]
    try:
        return list(alerts)
    except TypeError:
        return []


def prepare_forecast(frame):
    """Return (clean forecast, error message)."""
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        return None, "The forecast is unavailable. Check the API connection and model files, then refresh."
    missing = [c for c in REQUIRED if c not in frame.columns]
    if missing:
        return None, "The forecast is missing these columns: " + ", ".join(missing)
    frame = frame.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
    if frame["timestamp"].dt.tz is not None:
        frame["timestamp"] = frame["timestamp"].dt.tz_convert(KARACHI).dt.tz_localize(None)
    for column in REQUIRED[1:]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    return (frame, None) if not frame.empty else (None, "The forecast has no valid timestamps.")


def refresh_dashboard():
    results = {"current": None, "aqi": None, "aqi_data": None, "forecast": None,
               "alerts": [], "alerts_ok": False, "report": None, "errors": []}
    with st.spinner("Saiki is checking Karachi's weather..."):
        try:
            results["current"] = fetch_openweather()
        except Exception as error:
            results["errors"].append(f"Current weather: {error}")
        try:
            aqi_data = fetch_aqicn()
            results["aqi_data"] = aqi_data
            if aqi_data.get("location_valid") is True:
                results["aqi"] = safe_number(aqi_data.get("aqi"))
        except Exception as error:
            results["errors"].append(f"Live AQI: {error}")
        try:
            results["forecast"] = generate_forecast()
        except Exception as error:
            results["errors"].append(f"Forecast: {error}")
        if results["forecast"] is not None:
            try:
                results["alerts"] = normalize_alerts(
                    run_alert_agent(forecast=results["forecast"], aqi_value=results["aqi"]))
                results["alerts_ok"] = True
            except Exception as error:
                results["errors"].append(f"Alert agent: {error}")
        if results["alerts_ok"]:
            try:
                results["report"] = generate_weather_report(
                    forecast=results["forecast"], alerts=results["alerts"], aqi_value=results["aqi"])
            except Exception as error:
                results["errors"].append(f"AI report: {error}")
    results["updated_at"] = datetime.now(KARACHI).strftime("%d %b, %I:%M %p")
    st.session_state["dashboard_data"] = results


def saiki_message(current, forecast, alerts, alerts_ok):
    if any(str(a.get("severity", "")).upper() == "HIGH" for a in alerts):
        return "There's a serious weather alert. Open Alerts. I'm not repeating myself."
    if alerts:
        return "A few weather notices came in. Nothing to panic about, but do read them."
    if forecast is None or not alerts_ok:
        return "I couldn't finish checking the forecast. Try refreshing."
    if safe_number(forecast["rain_probability"].max(), 0) >= 60:
        return "Rain is likely. Carry an umbrella. It's a suggestion, not a command."
    temperature = safe_number(current.get("temperature"))
    if temperature is not None and temperature >= 35:
        return "It's hot. Drink water. I refuse to deal with a heat emergency."
    return "Things look calm. You can stop refreshing every five seconds now."


# ---------------------------------------------------------------- views
def current_hour():
    """Karachi time rounded to the nearest hour (6:29 -> 6 PM, 6:30 -> 7 PM)."""
    now = datetime.now(KARACHI).replace(tzinfo=None)
    return (pd.Timestamp(now) + pd.Timedelta(minutes=30)).floor("h")


def hour_strip(current, forecast):
    start = current_hour()
    this_hour = forecast[forecast["timestamp"] == start]
    later = forecast[forecast["timestamp"] > start]

    # First card: the live observation. Forecast values fill in only if it is missing.
    first = this_hour.iloc[0].to_dict() if not this_hour.empty else {}
    for key in ("temperature", "humidity"):
        if safe_number(current.get(key)) is not None:
            first[key] = current[key]
    first["timestamp"] = start

    cards = ""
    for position, row in enumerate([first] + later.head(23).to_dict(orient="records")):
        when = row["timestamp"]
        label = when.strftime("%I %p").lstrip("0")
        day = "Now" if position == 0 else when.strftime("%a")
        icon = weather_icon(when.hour, safe_number(row.get("rain_probability"), 0))
        cards += (f'<div class="hour{" now" if position == 0 else ""}"><div>{label}</div><small>{day}</small>'
                  f'<img src="{icon}" alt=""><strong>{fmt(row.get("temperature"), "°")}</strong></div>')
    html_block(f'<div class="hours" tabindex="0" aria-label="Hourly weather">{cards}</div>')


def today_card(current, forecast):
    now = datetime.now(KARACHI)
    upcoming = None if forecast is None else forecast[forecast["timestamp"] >= current_hour()]
    rain = None if upcoming is None or upcoming.empty else safe_number(upcoming["rain_probability"].iloc[0])
    sky = html.escape(str(current.get("weather_description", "Conditions unavailable")).capitalize())
    aqi_text = fmt(st.session_state["dashboard_data"]["aqi"])
    html_block(
        f'<div class="today"><div class="place">📍 Karachi</div>'
        f'<img src="{weather_icon(now.hour, rain or 0)}" alt="">'
        f'<div class="temp">{fmt(current.get("temperature"), "°")}</div><div class="sky">{sky}</div>'
        f'<div class="facts"><div>Wind<b>{fmt(current.get("wind_speed"), " m/s", 1)}</b></div>'
        f'<div>Humidity<b>{fmt(current.get("humidity"), "%")}</b></div>'
        f'<div>Air quality<b>{aqi_text}</b></div>'
        f'<div>Rain chance<b>{fmt(rain, "%")}</b></div></div></div>')


def saiki_card(message):
    picture = ""
    if SPRITE.exists():
        encoded = base64.b64encode(SPRITE.read_bytes()).decode()
        picture = f'<img src="data:image/png;base64,{encoded}" alt="Saiki Kusuo, your weather agent">'
    html_block(f'<div class="saiki"><div class="bubble">{html.escape(message)}</div>'
               f'{picture}<span>Saiki, your weather agent</span></div>')


def air_card(data):
    aqi = data["aqi"]
    details = data.get("aqi_data") or {}
    with st.container(key="card_air"):
        html_block('<p class="title">Air quality</p>')
        if aqi is not None:
            label, css = aqi_info(aqi)
            colors = ["#8FDDB7", "#FFE08A", "#FFBC85", "#FF92A9", "#C3A0F0", "#B9728F"]
            limits = [50, 100, 150, 200, 300, float("inf")]
            active = next(i for i, limit in enumerate(limits) if aqi <= limit)
            bars = "".join(f'<i style="background:{c};{"outline:3px solid #46315F;" if i == active else ""}"></i>'
                           for i, c in enumerate(colors))
            html_block(f'<div class="tile {css}"><b>{fmt(aqi)} · {label}</b></div><div class="scale">{bars}</div>'
                       f'<div class="note">Source: {html.escape(str(details.get("source", "Unknown")))}</div>')
        else:
            html_block('<div class="tile lilac"><b>Not available</b>No air-quality source returned a reading. '
                       'Press Refresh to try again.</div>')
        with st.expander("Station details"):
            st.write(f"Returned station: {details.get('station', 'Not supplied')}")
            st.write(f"Observed: {details.get('observation_time', 'Not supplied')}")
            distance = safe_number(details.get("distance_km"))
            if distance is not None:
                st.write(f"Distance: {distance:,.1f} km")
            st.caption(details.get("message", ""))


def plan_card(forecast):
    with st.container(key="card_plan"):
        html_block('<p class="title">Next 24 hours</p>')
        if forecast is None:
            st.info("Refresh to load the forecast.")
            return
        tiles = ""
        for label, column, pick, unit, css in [
            ("Warmest", "temperature", "max", "°", "pink"), ("Coolest", "temperature", "min", "°", "blue"),
            ("Peak UV", "uv_index", "max", "", "butter"), ("Peak rain chance", "rain_probability", "max", "%", "lilac")]:
            series = forecast[column].dropna()
            if series.empty:
                tiles += f'<div class="tile {css}">{label}<b>N/A</b></div>'
                continue
            index = series.idxmax() if pick == "max" else series.idxmin()
            when = forecast.loc[index, "timestamp"].strftime("%I %p").lstrip("0")
            tiles += f'<div class="tile {css}">{label}<b>{fmt(series[index], unit)}</b>at {when}</div>'
        html_block(f'<div class="tiles" style="grid-template-columns:1fr 1fr">{tiles}</div>')


def chart(frame, column, unit, color, label, height=250):
    r, g, b = (int(color[i:i + 2], 16) for i in (1, 3, 5))
    low, high = frame[column].min(), frame[column].max()
    padding = max((high - low) * 0.18, 1) if pd.notna(low) else 1
    floor = 0 if column in ("precipitation", "rain_probability", "uv_index") else low - padding
    figure = go.Figure()
    if pd.notna(low):
        # invisible baseline so the soft fill starts at the bottom of the visible range
        figure.add_scatter(x=frame["timestamp"], y=[floor] * len(frame), line=dict(width=0), hoverinfo="skip")
    figure.add_scatter(x=frame["timestamp"], y=frame[column], mode="lines",
                       line=dict(color=color, width=4, shape="spline", smoothing=0.6),
                       fill="tonexty", fillcolor=f"rgba({r},{g},{b},.14)",
                       name=label,
                       hovertemplate=(f"<b>%{{x|%a, %I:%M %p}}</b><br>"
                                      f"{label}: <b>%{{y:.1f}} {unit}</b><extra></extra>"))
    figure.update_layout(height=height, margin=dict(l=44, r=16, t=8, b=34), showlegend=False,
                         paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                         font=dict(family="Nunito", color=MUTED), hovermode="closest", hoverdistance=-1,
                         hoverlabel=dict(bgcolor="#FFFFFF", bordercolor=color, align="left",
                                         font=dict(family="Nunito", size=16, color=INK)))
    figure.update_xaxes(showgrid=False, tickformat="%I %p", fixedrange=True, showspikes=True,
                        spikemode="across", spikesnap="data", spikethickness=1, spikedash="dot", spikecolor=color)
    figure.update_yaxes(gridcolor="#EFE7F6", zeroline=False, ticksuffix="°" if unit == "°C" else unit if unit in ("°", "%") else "",
                        range=None if pd.isna(low) else [floor, high + padding], fixedrange=True)
    st.plotly_chart(figure, width="stretch", theme=None, config={"displayModeBar": False})


def home_page(data, current, forecast):
    main, side = st.columns([2.35, 1], gap="large")
    with main:
        if forecast is not None:
            hour_strip(current, forecast)
        left, right = st.columns(2)
        with left:
            air_card(data)
        with right:
            plan_card(forecast)
        if forecast is not None:
            with st.container(key="card_trend"):
                html_block('<p class="title">Temperature through the day</p>')
                chart(forecast, "temperature", "°C", PINK, "Temperature")
    with side:
        today_card(current, forecast)
    humidity = safe_number(current.get("humidity"))
    if humidity is not None and not 0 <= humidity <= 100:
        st.warning("The humidity reading is outside 0 to 100%. Check the OpenWeather response.")


def forecast_page(forecast):
    options = {"Temperature": ("temperature", "°", PINK), "Humidity": ("humidity", "%", "#9B7BE8"),
               "Rain chance": ("rain_probability", "%", BLUE), "Precipitation": ("precipitation", "mm", "#3FA9D6"),
               "UV index": ("uv_index", "", "#E99A2E"), "Wind speed": ("wind_speed", "m/s", "#2FAE98"),
               "Wind direction": ("wind_direction", "°", "#9B7BE8")}
    if "aqi" in forecast.columns:
        options["Air quality (AQI)"] = ("aqi", "", "#B9728F")
    with st.container(key="card_explore"):
        selected = st.selectbox("What do you want to see?", list(options))
        column, unit, color = options[selected]
        series = forecast[column]
        if column != "wind_direction":   # an average of compass angles is misleading
            html_block('<div class="tiles">' + "".join(
                f'<div class="tile {css}">{label}<b>{fmt(value, " " + unit if unit in ("mm", "m/s") else unit, 1)}</b></div>'
                for label, value, css in [("Lowest", series.min(), "blue"), ("Average", series.mean(), "lilac"),
                                          ("Highest", series.max(), "pink")]) + '</div>')
        chart(forecast, column, "°C" if column == "temperature" else unit, color, selected, height=340)
    view = forecast.copy()
    view["timestamp"] = view["timestamp"].astype(str)
    with st.expander("Hourly records"):
        st.dataframe(view, width="stretch", hide_index=True)
    st.download_button("Download forecast (CSV)", view.to_csv(index=False).encode("utf-8"),
                       "karachi_24_hour_forecast.csv", "text/csv", icon=":material/download:")


def alerts_page(data):
    with st.container(key="card_alerts"):
        html_block('<p class="title">Weather alerts</p>')
        if not data["alerts_ok"]:
            st.warning("Alerts could not be checked. Refresh to try again.")
        else:
            order = {"HIGH": 0, "MODERATE": 1}
            for tab, audience in zip(st.tabs(AUDIENCES), AUDIENCES):
                with tab:
                    mine = [x for x in data["alerts"] if x.get("audience") == audience]
                    if not mine:
                        html_block('<div class="alert mint"><b>No alert thresholds were triggered.</b><br>'
                                   'This does not guarantee risk-free conditions.</div>')
                    for alert in sorted(mine, key=lambda x: order.get(x["severity"], 2)):
                        css, icon = ("pink", "🚨") if alert["severity"] == "HIGH" else ("butter", "⚠️")
                        hazard = "UV" if alert["hazard"] == "uv" else alert["hazard"].replace("_", " ").capitalize()
                        html_block(f'<div class="alert {css}"><b>{icon} {html.escape(hazard)} '
                                   f'({alert["severity"].title()})</b><br>{html.escape(alert["message"])}</div>')
        st.caption("Thresholds are set by this project. They are not official meteorological warnings.")
    with st.container(key="card_report"):
        html_block('<p class="title">AI weather briefing</p>')
        if data["report"]:
            st.write(data["report"])
        else:
            st.warning("The briefing is unavailable. Check your Groq connection and API key, then refresh.")


def model_page():
    with st.container(key="card_drift"):
        html_block('<p class="title">Feature drift check</p><p class="note">Compares recent weather data with what the '
                   'model learned from. Drift is a warning sign, not proof that accuracy has dropped.</p>')
        if st.button("Run drift check", type="primary"):
            with st.spinner("Checking recent weather features..."):
                try:
                    st.session_state["drift_result"] = run_drift_agent()
                    st.session_state["drift_error"] = None
                except Exception as error:
                    st.session_state["drift_result"] = None
                    st.session_state["drift_error"] = str(error)
        if st.session_state.get("drift_error"):
            st.error(f"Drift check failed: {st.session_state['drift_error']}")
        drift = st.session_state.get("drift_result")
        if not drift:
            return
        result = drift.get("results")
        tested = drift.get("features_tested", 0 if result is None else len(result))
        html_block(f'<div class="tiles"><div class="tile blue">Tested<b>{tested}</b></div>'
                   f'<div class="tile pink">Drifted<b>{drift.get("drifted_features", 0)}</b></div>'
                   f'<div class="tile mint">Stable<b>{drift.get("stable_features", 0)}</b></div></div>')
        if drift.get("retraining_recommendation"):
            st.warning("Drift was detected. Check model performance before deciding whether to retrain.")
        else:
            st.success("No retraining recommended by this check.")
        if result is not None:
            st.dataframe(pd.DataFrame(result), width="stretch", hide_index=True)


# ---------------------------------------------------------------- app
PAGES = {"Home": ":material/home:", "Forecast": ":material/show_chart:",
         "Alerts": ":material/notifications:", "Model health": ":material/monitor_heart:"}

if "dashboard_data" not in st.session_state:
    refresh_dashboard()
st.session_state.setdefault("page", "Home")

data = st.session_state["dashboard_data"]
current = data.get("current") or {}
forecast, forecast_error = prepare_forecast(data.get("forecast"))
message = saiki_message(current, forecast, data["alerts"], data["alerts_ok"])

with st.sidebar:
    html_block('<div class="brand">🌸 AgentWeather</div>')
    for name, icon in PAGES.items():
        hazards = len({a.get("hazard") for a in data["alerts"]})
        label = f"{name} ({hazards})" if name == "Alerts" and hazards else name
        st.button(label, key=f"nav_{name}", icon=icon, width="stretch",
                  type="primary" if st.session_state["page"] == name else "secondary",
                  on_click=st.session_state.update, kwargs={"page": name})
    saiki_card(message)

page = st.session_state["page"]
title_col, action_col = st.columns([4, 1], vertical_alignment="center")
now = datetime.now(KARACHI)
with title_col:
    greeting = "Good morning" if 5 <= now.hour < 12 else "Good afternoon" if 12 <= now.hour < 17 else "Good evening"
    title = f"{greeting}! 🌷" if page == "Home" else page
    html_block(f'<div class="greet"><h1>{title}</h1><p>{now.strftime("%A, %d %B")}. '
               f'Updated {data["updated_at"]}.</p></div>')
with action_col:
    if st.button("Refresh", icon=":material/refresh:", width="stretch"):
        refresh_dashboard()
        st.rerun()

if data["errors"]:
    with st.expander(f"⚠️ {len(data['errors'])} data source problem(s)"):
        for error in data["errors"]:
            st.warning(error)
if forecast_error and page in ("Home", "Forecast"):
    st.error(forecast_error)

if page == "Home":
    home_page(data, current, forecast)
elif page == "Forecast" and forecast is not None:
    forecast_page(forecast)
elif page == "Alerts":
    alerts_page(data)
elif page == "Model health":
    model_page()

html_block('<p class="note" style="text-align:center;margin-top:18px">Forecasts are model estimates, not official '
           'meteorological forecasts.<br>AQI: World Air Quality Index (WAQI/AQICN) or OpenWeather.</p>')