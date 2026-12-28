"""Dashboard pages built from what the pipeline and agents stored in Hopsworks."""
import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from features.hopsworks_store import OBSERVATIONS, read_log
from monitoring.event_logs import KEYS, LOGS
from monitoring.forecast_ledger import STATE, STATE_KEYS, get_project

DRIFT_LOG = ("karachi_drift_log", ["city", "timestamp", "metric", "type"])
EXPLANATIONS = ("karachi_explanations", ["city", "timestamp", "metric", "feature"])
NAMES = {
    "temperature": "Temperature (°C)", "humidity": "Humidity (%)", "precipitation": "Precipitation (mm)",
    "rain_probability": "Rain probability (%)", "uv_index": "UV index", "wind_speed": "Wind speed (m/s)",
    "wind_direction": "Wind direction (°)", "aqi": "Air quality (AQI)", "pressure": "Pressure (hPa)",
}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
PINK, BLUE, INK = "#E7619C", "#5B8DEF", "#46315F"


@st.cache_data(ttl=600, show_spinner="Reading from the Feature Store...")
def load(name, keys):
    return read_log(get_project(), (name, ""), list(keys))


def stored(name, keys):
    """A stored table, or None with a message when it cannot be shown."""
    try:
        table = load(name, tuple(keys))
    except Exception as error:
        st.warning(f"Could not read {name}: {type(error).__name__}. Try Refresh in a few minutes.")
        return None
    if table.empty:
        st.info("Nothing has been logged here yet.")
        return None
    return table


def latest_state():
    """What the agents saved on their last run, or {}."""
    try:
        history = load(STATE[0], tuple(STATE_KEYS))
    except Exception:
        return {}
    return {} if history.empty else json.loads(history["state"].iloc[-1])


def title(text, note=""):
    st.markdown(f'<p class="title">{text}</p>' + (f'<p class="note">{note}</p>' if note else ""),
                unsafe_allow_html=True)


def show(figure, height=300):
    figure.update_layout(height=height, margin=dict(l=8, r=8, t=8, b=8), paper_bgcolor="rgba(0,0,0,0)",
                         plot_bgcolor="rgba(0,0,0,0)", font=dict(color=INK))
    st.plotly_chart(figure, width="stretch", config={"displayModeBar": False})


# ---------------------------------------------------------------- data analysis
def eda():
    data = stored(OBSERVATIONS[0], ["city", "timestamp"])
    if data is None:
        return
    columns = [c for c in NAMES if c in data.columns]
    title("What the data looks like",
          f"{len(data):,} hourly records, {data['timestamp'].min():%d %b %Y} to {data['timestamp'].max():%d %b %Y}.")
    metric = st.selectbox("Measure", [c for c in columns if c != "wind_direction"], format_func=NAMES.get)
    label = NAMES[metric]

    daily = data.set_index("timestamp")[metric].resample("D").mean().reset_index()
    st.markdown("**Daily average over time**")
    show(px.line(daily, x="timestamp", y=metric, labels={"timestamp": "", metric: label},
                 color_discrete_sequence=[PINK]))

    monthly = data.groupby(data["timestamp"].dt.month)[metric].mean()
    hourly = data.groupby(data["timestamp"].dt.hour)[metric].mean()
    left, right = st.columns(2)
    with left:
        st.markdown("**Average by month**")
        show(px.bar(x=[MONTHS[m - 1] for m in monthly.index], y=monthly.values,
                    labels={"x": "", "y": label}, color_discrete_sequence=[BLUE]))
        st.caption(f"Highest in {MONTHS[monthly.idxmax() - 1]}, lowest in {MONTHS[monthly.idxmin() - 1]}.")
    with right:
        st.markdown("**Typical day**")
        show(px.line(x=hourly.index, y=hourly.values, labels={"x": "Hour of day", "y": label},
                     color_discrete_sequence=[PINK], markers=True))
        st.caption(f"Peaks around {hourly.idxmax():02d}:00, lowest around {hourly.idxmin():02d}:00.")

    st.markdown("**Spread of hourly values**")
    show(px.histogram(data, x=metric, nbins=40, labels={metric: label}, color_discrete_sequence=[BLUE]), 260)

    st.markdown("**How the measures move together**")
    numbers = data[[c for c in columns if c != "wind_direction"]]
    correlation = numbers.corr().round(2)
    show(px.imshow(correlation, text_auto=True, zmin=-1, zmax=1, color_continuous_scale="RdBu_r",
                   aspect="auto"), 420)
    st.caption("1 means two measures rise together, -1 means one rises as the other falls.")

    missing = data[columns].isna().sum()
    st.markdown("**Missing values**")
    st.write("None in the stored data." if not missing.any() else missing[missing > 0])
    st.caption("Gaps of up to 6 hours are filled from the last earlier value; longer gaps are left empty.")


# ---------------------------------------------------------------- explanations
def explanations():
    table = stored(*EXPLANATIONS)
    if table is None:
        return
    title("What drives each forecast",
          "SHAP values: how much each input moves the forecast on average. Longer bars matter more.")
    latest = table[table["timestamp"] == table["timestamp"].max()]
    metric = st.selectbox("Forecast", [m for m in NAMES if m in set(latest["metric"])], format_func=NAMES.get)
    rows = latest[latest["metric"] == metric].sort_values("importance")
    show(px.bar(rows, x="importance", y="feature", orientation="h",
                labels={"importance": "Mean |SHAP|", "feature": ""}, color_discrete_sequence=[PINK]), 420)
    st.caption(f"Model: {rows['model'].iloc[0]}. Calculated {rows['timestamp'].iloc[0]:%d %b %Y, %H:%M}. "
               "Names starting fc_ are the weather forecast for the target hour.")


def insights_page():
    with st.container(key="card_insights"):
        data_tab, model_tab = st.tabs(["Data analysis", "Model explanations"])
        with data_tab:
            eda()
        with model_tab:
            explanations()


# ---------------------------------------------------------------- agent activity
def activity_page():
    with st.container(key="card_activity"):
        state = latest_state()
        title("Last agent run", f"Run for {state['issued_at']}." if state else "No run has been saved yet.")
        runs_tab, alerts_tab, calls_tab, failures_tab = st.tabs(["Runs", "Alerts", "LLM calls", "Failures"])

        with runs_tab:
            history = stored(STATE[0], STATE_KEYS)
            if history is not None:
                rows = []
                for _, record in history.tail(48).iloc[::-1].iterrows():
                    saved = json.loads(record["state"])
                    rows.append({"Run": saved.get("issued_at"), "Alerts": len(saved.get("alerts", [])),
                                 "Report written": saved.get("report_date"),
                                 "Data drift": saved.get("drifted_features"),
                                 "Model drift": saved.get("drifted_models"),
                                 "Problems": "; ".join(saved.get("errors", []))})
                st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

        with alerts_tab:
            alerts = pd.DataFrame(state.get("alerts", []))
            if alerts.empty:
                st.info("No alerts in the last run.")
            else:
                st.dataframe(alerts[["audience", "severity", "hazard", "message"]],
                             width="stretch", hide_index=True)

        with calls_tab:
            calls = stored(LOGS["llm_calls"][0], KEYS)
            if calls is not None:
                failed = int((calls["status"] != "success").sum())
                st.markdown(f'<div class="tiles"><div class="tile blue">Calls<b>{len(calls)}</b></div>'
                            f'<div class="tile pink">Failed<b>{failed}</b></div>'
                            f'<div class="tile mint">Average seconds<b>{calls["latency_seconds"].mean():.1f}</b></div></div>',
                            unsafe_allow_html=True)
                view = calls.iloc[::-1][["timestamp", "agent", "model", "status", "latency_seconds",
                                         "error", "prompt", "response"]]
                only_failed = st.toggle("Show failed calls only")
                if only_failed:
                    view = view[view["status"] != "success"]
                st.dataframe(view.head(100), width="stretch", hide_index=True)

        with failures_tab:
            failures = stored(LOGS["failures"][0], KEYS)
            if failures is not None:
                st.dataframe(failures.iloc[::-1][["timestamp", "component", "error"]].head(100),
                             width="stretch", hide_index=True)


# ---------------------------------------------------------------- drift
def drift_page():
    with st.container(key="card_drift"):
        title("Drift checks", "Data drift compares the last 7 days with the same season in earlier data. "
              "Model drift compares recent forecast errors with each model's usual error. "
              "A score above its threshold counts as drift.")
        log = stored(*DRIFT_LOG)
        if log is None:
            return
        log["drifted"] = log["score"] > log["threshold"]
        latest = log.sort_values("timestamp").drop_duplicates(["metric", "type"], keep="last")
        count = int(latest["drifted"].sum())
        st.markdown(f'<div class="tiles"><div class="tile blue">Checks<b>{len(latest)}</b></div>'
                    f'<div class="tile pink">Drifted<b>{count}</b></div>'
                    f'<div class="tile mint">Stable<b>{len(latest) - count}</b></div></div>',
                    unsafe_allow_html=True)
        st.dataframe(latest[["type", "metric", "score", "threshold", "drifted", "timestamp"]]
                     .sort_values(["type", "metric"]), width="stretch", hide_index=True)

        kind = st.radio("Score history", sorted(log["type"].unique()), horizontal=True,
                        format_func=lambda k: f"{k.capitalize()} drift")
        history = log[log["type"] == kind]
        figure = px.line(history, x="timestamp", y="score", color="metric", markers=True,
                         labels={"timestamp": "", "score": "Score", "metric": ""})
        figure.add_hline(y=history["threshold"].iloc[-1], line_dash="dash", annotation_text="Threshold")
        show(figure, 340)

        st.markdown("**Drift events**")
        events = log[log["drifted"]].sort_values("timestamp", ascending=False)
        if events.empty:
            st.success("No check has crossed its threshold so far.")
        else:
            st.dataframe(events[["timestamp", "metric", "type", "score", "threshold", "action"]],
                         width="stretch", hide_index=True)