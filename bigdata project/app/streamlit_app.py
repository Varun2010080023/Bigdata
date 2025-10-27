from __future__ import annotations

import yaml
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict

import altair as alt
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import numpy as np

st.set_page_config(
    page_title="Respirisk NSW",
    page_icon="🩺",
    layout="wide",
)

SETTINGS_PATH = Path("config/settings.yaml")


@st.cache_data(show_spinner=False)
def load_settings() -> Dict[str, float]:
    with SETTINGS_PATH.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file)
    return data


@st.cache_data(show_spinner=False)
def load_processed_data() -> pd.DataFrame:
    path = Path("data/processed/nowcast_features.parquet")
    if path.exists():
        df = pd.read_parquet(path)
        df["date"] = pd.to_datetime(df["date"])
        return df

    # Fallback synthetic data for first run
    today = datetime.utcnow().date()
    dates = pd.date_range(today - timedelta(weeks=26), periods=26, freq="W-MON")
    ili = pd.Series(0.015 + 0.01 * np.sin(np.linspace(0, np.pi, len(dates))))
    nowcast = ili + pd.Series(np.random.normal(0, 0.002, len(dates)))
    forecast = nowcast.shift(-1)
    df = pd.DataFrame(
        {
            "date": dates,
            "ili_percent": ili.clip(lower=0),
            "nowcast": nowcast.clip(lower=0),
            "forecast": forecast.clip(lower=0),
        }
    ).dropna()
    return df


@st.cache_data(show_spinner=False)
def load_disease_summary() -> pd.DataFrame:
    path = Path("data/processed/disease_summary.parquet")
    if path.exists():
        df = pd.read_parquet(path)
        return df

    # Synthetic snapshot used until curated metrics are generated
    df = pd.DataFrame(
        [
            {
                "disease": "COVID-19",
                "weekly_cases": 980,
                "vaccinated_people": 5_700_000,
                "vaccination_rate": 0.72,
                "risk_score": 0.052,
                "infection_rate": 0.15,
                "fatality_rate": 0.0012,
            },
            {
                "disease": "Influenza",
                "weekly_cases": 1_250,
                "vaccinated_people": 3_750_000,
                "vaccination_rate": 0.48,
                "risk_score": 0.045,
                "infection_rate": 0.12,
                "fatality_rate": 0.0005,
            },
            {
                "disease": "RSV",
                "weekly_cases": 540,
                "vaccinated_people": 680_000,
                "vaccination_rate": 0.21,
                "risk_score": 0.035,
                "infection_rate": 0.08,
                "fatality_rate": 0.0003,
            },
        ]
    )
    return df


def get_risk_level(value: float, thresholds: Dict[str, float]) -> str:
    if value >= thresholds["high"]:
        return "High"
    if value >= thresholds["medium"]:
        return "Medium"
    if value >= thresholds["low"]:
        return "Elevated"
    return "Low"


def risk_gauge(value: float, thresholds: Dict[str, float]) -> go.Figure:
    max_value = max(thresholds["high"] * 1.5, 0.1)
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value,
            gauge={
                "axis": {"range": [0, max_value]},
                "steps": [
                    {"range": [0, thresholds["low"]], "color": "#6FCF97"},
                    {"range": [thresholds["low"], thresholds["medium"]], "color": "#F2C94C"},
                    {"range": [thresholds["medium"], thresholds["high"]], "color": "#F2994A"},
                    {"range": [thresholds["high"], max_value], "color": "#EB5757"},
                ],
            },
            number={"valueformat": ".2%"},
        )
    )
    fig.update_layout(height=300, margin=dict(t=20, b=20, l=20, r=20))
    return fig


def render_time_series(df: pd.DataFrame) -> alt.Chart:
    base = alt.Chart(df).encode(x="date:T")
    ili_line = base.mark_line(color="#3182bd").encode(y=alt.Y("ili_percent:Q", title="ILI %"))
    nowcast_line = base.mark_line(color="#e6550d").encode(y=alt.Y("nowcast:Q", title="Nowcast"))
    forecast_line = base.mark_line(color="#31a354").encode(y=alt.Y("forecast:Q", title="Forecast"))
    return alt.layer(ili_line, nowcast_line, forecast_line).resolve_scale(y="shared")


def main() -> None:
    settings = load_settings()
    thresholds = settings["risk_thresholds"]
    data = load_processed_data()
    disease_summary = load_disease_summary()
    disease_summary["risk_level"] = disease_summary["risk_score"].apply(
        lambda value: get_risk_level(value, thresholds)
    )

    latest = data.sort_values("date").iloc[-1]
    risk_level = get_risk_level(latest["nowcast"], thresholds)

    st.title("Respirisk NSW – Respiratory Disease Nowcast")
    st.caption(
        "Synthetic data shown until the ingestion pipeline is refreshed. "
        "Do not interpret as official public health advice."
    )

    col1, col2 = st.columns([1, 1])
    with col1:
        st.metric("Latest ILI (Nowcast)", f"{latest['nowcast']:.2%}", help="Latest model estimate.")
        st.metric("1-Week Forecast", f"{latest['forecast']:.2%}")
    with col2:
        st.plotly_chart(risk_gauge(float(latest["nowcast"]), thresholds), use_container_width=True)
        st.write(f"Risk level: **{risk_level}**")

    st.subheader("Time Series Overview")
    chart = render_time_series(data)
    st.altair_chart(chart, use_container_width=True)

    st.subheader("Data Freshness")
    st.table(
        pd.DataFrame(
            [
                {
                    "Dataset": "FluTracking ILI",
                    "Last Update": latest["date"].date(),
                    "Records": len(data),
                },
                {
                    "Dataset": "Google Trends",
                    "Last Update": latest["date"].date(),
                    "Records": len(data),
                },
            ]
        )
    )

    st.subheader("Disease Snapshot")
    if disease_summary.empty:
        st.warning("No disease summary available. Run data refresh to populate metrics.")
    else:
        snapshot_columns = st.columns(len(disease_summary))
        for col, row in zip(snapshot_columns, disease_summary.itertuples(index=False)):
            with col:
                st.markdown(f"**{row.disease}**")
                st.metric("Weekly cases", f"{int(row.weekly_cases):,}")
                st.metric("Vaccinated people", f"{int(row.vaccinated_people):,}")
                st.metric("Vaccination coverage", f"{row.vaccination_rate:.1%}")
                st.metric("Risk level", row.risk_level, f"{row.risk_score:.2%}")

        infection_rank = (
            disease_summary.sort_values("infection_rate", ascending=False)[["disease", "infection_rate"]]
            .reset_index(drop=True)
        )
        fatality_rank = (
            disease_summary.sort_values("fatality_rate", ascending=False)[["disease", "fatality_rate"]]
            .reset_index(drop=True)
        )
        infection_rank["infection_rate"] = infection_rank["infection_rate"].map(lambda x: f"{x:.2%}")
        fatality_rank["fatality_rate"] = fatality_rank["fatality_rate"].map(lambda x: f"{x:.2%}")

        ranking_cols = st.columns(2)
        with ranking_cols[0]:
            st.caption("Infection rate (highest to lowest)")
            st.table(infection_rank)
        with ranking_cols[1]:
            st.caption("Fatality rate (highest to lowest)")
            st.table(fatality_rank)

    st.info(
        "Forecasts are experimental. Monitor official NSW Health advisories for clinical decision making."
    )


if __name__ == "__main__":
    main()
