# Respirisk NSW

Respirisk NSW is a real-time respiratory disease risk and forecasting platform for New South Wales. It fuses high-frequency digital signals (Google Trends), community surveillance (FluTracking), official NSW Health reports, and vaccination coverage to produce nowcasts, short-term forecasts, and risk alerts.

## Key Components
- **Data Ingestion:** Modular connectors for Google Trends, FluTracking, NSW Health surveillance, and vaccination datasets.
- **Feature Engineering:** Lagged indicators, seasonal features, and fused signals stored as tidy parquet tables.
- **Modelling:** Ridge/Random Forest nowcasts alongside SARIMAX/XGBoost forecasts benchmarked against naive baselines.
- **Streamlit Dashboard:** Interactive risk dial, historical timelines, Google Trends visualisations, and vaccination context cards.
- **Alerting:** Optional Telegram/email notifications when risk indices cross configured thresholds.

See `docs/architecture.md` for the detailed solution design and development roadmap.

## Getting Started
1. Create and activate a Python 3.10+ virtual environment.
2. Install dependencies: `pip install -e .`
3. Copy `.env.example` (to be added) to `.env` and populate credentials (e.g., Google Trends proxy, alert webhooks).
4. Run data refresh: `python scripts/update_data.py`
5. Launch the dashboard: `streamlit run app/streamlit_app.py`

## Repository Layout
```
app/               # Streamlit application
alerts/            # Alerting integrations (Telegram, email)
config/            # Settings, thresholds, secrets loading
data/              # Raw, processed, features, metadata (gitignored)
docs/              # Architecture, analysis notes
ingestion/         # Data connectors for external sources
models/            # Training, evaluation, serialization
scripts/           # Automation scripts (data refresh, scheduling)
tests/             # Unit and integration tests
```
