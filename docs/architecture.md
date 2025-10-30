# Respirisk NSW – Solution Architecture

## 1. System Overview
- **Objective:** Deliver near real-time respiratory disease risk insights for NSW by fusing high-frequency digital signals with official surveillance and vaccination data.
- **Primary Outputs:** Streamlit dashboard (interactive analytics) and alerting service for threshold breaches.

## 2. Data Ingestion Layer
- **Sources & Frequency**
  - Google Trends (Pytrends) – daily/weekly pull for key symptom queries.
  - FluTracking weekly CSV feeds.
  - NSW Health respiratory surveillance PDFs/CSV extracts (weekly).
  - Vaccination coverage datasets (influenza, COVID-19) – monthly/seasonal refresh.
- **Ingestion Approach**
  - Modular connectors under `ingestion/` (one module per source) returning tidy DataFrames.
  - Cached raw snapshots under `data/raw/<source>/<date>.parquet` for reproducibility.
  - Lightweight orchestrator (`scripts/update_data.py`) to refresh all feeds and write to `data/processed/`.
- **Data Quality**
  - Basic schema validation with `pandera`.
  - Logging of refresh timestamps + record counts.

## 3. Feature Engineering & Storage
- Combine ILI signals, Trends indices, lagged features, seasonal dummy variables.
- Persist curated feature tables to `data/features/ili_features.parquet`.
- Maintain metadata (coverage notes, update latency) in `data/meta/`.

## 4. Modelling Layer
- **Baseline:** Last-week persistence.
- **Nowcasting Models:** Ridge Regression & Random Forest on engineered features.
- **Forecasting:** SARIMAX (statsmodels) and gradient boosting (XGBoost) for 1-week ahead predictions.
- **Model Ops**
  - Training pipeline in `models/pipelines.py`.
  - Evaluation module computing MAE, MAPE, calibration plots.
  - Model registry storing serialized artefacts (`models/artifacts/*.pkl`).
  - Uncertainty via residual-based prediction intervals.

## 5. Analytics & Visualisation
- **Streamlit App (`app/streamlit_app.py`):**
  - Nowcast & forecast line charts (Plotly/Altair).
  - Risk dial gauge (plotly indicator) reflecting thresholds.
  - Google Trends signal comparison.
  - Vaccination coverage cards with context text.
  - Data freshness banners & methodological notes.
- **Alerting (`alerts/notifier.py`):**
  - Configurable thresholds (WoW change, risk category).
  - Integrations: Telegram bot, email (SMTP) hooks.

## 6. Configuration & Secrets
- `.env` managed secrets (API keys, webhook URLs).
- `config/settings.yaml` capturing disease definitions, thresholds, model parameters.
- Use `python-decouple` or `pydantic-settings` for runtime configuration.

## 7. Testing & CI
- Unit tests with `pytest`.
- Mock data fixtures for Trends/FluTracking.
- Optional GitHub Actions workflow for lint (`ruff`), tests, and scheduled data refresh dry-run.

## 8. Roadmap (MVP → Extensions)
1. **Week 8–9**
   - Implement Google Trends + FluTracking ingestion.
   - Build feature assembly notebook (initial EDA).
2. **Week 9–10**
   - Train baseline + Ridge/RF nowcasting models.
   - Draft Streamlit dashboard with placeholder data.
3. **Week 10–11**
   - Integrate live pipelines, finalize risk dial & vaccine cards.
   - Configure alerting mechanism.
4. **Post-Assessment**
   - Expand to COVID/RSV modules, enhance forecasting horizon, publish documentation site.

## 9. Open Questions
- Availability & licensing of NSW Health granular datasets (automated fetch vs manual upload).
- Best channel for alert delivery (Telegram vs email) given stakeholder preferences.
- Hosting strategy (Streamlit Cloud vs internal server) and update cadence automation.
