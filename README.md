# AgentWeather

Forecasts weather and air quality for Karachi 24 hours ahead, with four AI agents that raise alerts, write a news report and watch for drift.

- **Dashboard:** https://agentweather-jdb9xc8ynuzyr7wghsptbz.streamlit.app/
- **Report:** [docs/AgentWeather_report.pdf](docs/AgentWeather_report.pdf) (data sources, imputation, models, issues and fixes, agent performance)

## What it forecasts

Temperature, humidity, precipitation, rain probability, UV index, wind speed, wind direction and AQI.

## How it works

| Part | What happens |
| --- | --- |
| Hourly pipeline | Collects data and stores raw observations and features in the Hopsworks Feature Store |
| Agents (one LangGraph graph) | Forecast, Alert, Weather Report (Groq LLM, with a fallback) and Drift agents |
| Daily training | Compares a naive baseline, Ridge, Random Forest, SARIMAX and LSTM, then updates the Hopsworks Model Registry only if a model is better |
| Dashboard | Forecasts, news report, alerts, data analysis, SHAP explanations, agent activity, drift and failed calls |

**Automation.** GitHub Actions runs `hourly_pipeline.yml` and `daily_training.yml`. GitHub can delay scheduled runs, so an external timer (cron-job.org) also starts the hourly workflow. The Drift Agent can start training when it finds drift.

## Results

On test data, the chosen model beat the "same value as 24 hours ago" baseline for seven of the eight measures. Rain probability did not. The report has the full table.

## Project layout

| Folder | Contents |
| --- | --- |
| `features/` | Data collection, imputation, feature engineering, Feature Store access |
| `models/` | Model training and evaluation |
| `agents/` | The four agents and the LangGraph graph |
| `monitoring/` | Forecast Ledger, drift checks, LLM call and failure logs |
| `dashboard/` | Streamlit app |
| `scripts/` | Commands for backfill, pipelines and training |

## Run it yourself

You need Python 3.11, a Hopsworks project and API keys for OpenWeather, AQICN and Groq.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env             # then add your keys to .env
```

First-time setup, in order:

```bash
python -m scripts.backfill_air_quality
python -m scripts.backfill_matched_weather
python -m scripts.build_features
python -m scripts.upload_features_to_hopsworks
python -m scripts.run_training
```

Everyday use:

```bash
python -m scripts.run_pipeline       # collect and store new data
python -m scripts.run_agents         # forecast, alerts, report, drift check
streamlit run dashboard/app.py       # open the dashboard
```

For GitHub Actions, add `OPENWEATHER_API_KEY`, `AQICN_API_TOKEN`, `GROQ_API_KEY`, `HOPSWORKS_API_KEY` and `HOPSWORKS_PROJECT_NAME` as separate repository secrets. For Streamlit Community Cloud, add the keys under the app's secrets. Never commit `.env`.

## Built with

Python, scikit-learn, TensorFlow, statsmodels (SARIMAX), Hopsworks, LangGraph, Groq, SHAP, Streamlit, Plotly, GitHub Actions, and data from Open-Meteo, AQICN/WAQI and OpenWeather.
