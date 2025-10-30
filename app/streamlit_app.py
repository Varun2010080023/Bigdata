from __future__ import annotations

from datetime import datetime, timedelta
from typing import Mapping, Optional, Tuple
import io

import altair as alt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import requests

st.set_page_config(
    page_title="Respirisk NSW",
    page_icon=":bar_chart:",
    layout="wide",
)

RISK_THRESHOLDS: Mapping[str, float] = {
    "low": 0.02,
    "medium": 0.035,
    "high": 0.055,
}
WEEKS_OF_HISTORY = 26
DAILY_HISTORY_DAYS = 45
PREDICTION_DAYS = 5
LOOKBACK_DAYS = 14
OWID_COVID_DATA_URL = (
    "https://raw.githubusercontent.com/owid/covid-19-data/master/public/data/owid-covid-data.csv"
)
DISEASE_PROFILES = {
    "COVID-19": {"baseline": 1200, "amplitude": 350, "noise": 75},
    "Influenza": {"baseline": 860, "amplitude": 240, "noise": 60},
    "RSV": {"baseline": 420, "amplitude": 110, "noise": 35},
}


@st.cache_data(show_spinner=False)
def load_processed_data() -> pd.DataFrame:
    base_date = datetime.utcnow().date()
    dates = pd.date_range(
        base_date - timedelta(weeks=WEEKS_OF_HISTORY - 1),
        periods=WEEKS_OF_HISTORY,
        freq="W-MON",
    )
    seasonal_trend = 0.015 + 0.01 * np.sin(np.linspace(0, 2 * np.pi, len(dates)))
    rng = np.random.default_rng(42)

    ili_percent = np.clip(seasonal_trend + rng.normal(0, 0.0015, len(dates)), 0, None)
    nowcast = np.clip(ili_percent + rng.normal(0, 0.0012, len(dates)), 0, None)
    forecast = np.clip(np.concatenate([nowcast[1:], [nowcast[-1] * 1.03]]), 0, None)

    return pd.DataFrame(
        {
            "date": dates,
            "ili_percent": ili_percent,
            "nowcast": nowcast,
            "forecast": forecast,
        }
    )


@st.cache_data(show_spinner=False)
def load_disease_summary() -> pd.DataFrame:
    return pd.DataFrame(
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


@st.cache_data(show_spinner=False)
def load_disease_daily_cases() -> pd.DataFrame:
    records = []

    for disease in DISEASE_PROFILES:
        actual_series, source_label, is_observed = get_daily_series(disease)

        if len(actual_series) < LOOKBACK_DAYS + PREDICTION_DAYS:
            continue

        recent_series = actual_series.sort_index().iloc[-(DAILY_HISTORY_DAYS + PREDICTION_DAYS):]
        predictions = generate_predictions(recent_series)

        for date, value in recent_series.items():
            records.append(
                {
                    "disease": disease,
                    "date": pd.Timestamp(date),
                    "cases": float(value),
                    "category": "Actual",
                    "source": source_label,
                    "observed": is_observed,
                }
            )

        for date, value in predictions.items():
            records.append(
                {
                    "disease": disease,
                    "date": pd.Timestamp(date),
                    "cases": float(value),
                    "category": "Predicted",
                    "source": source_label,
                    "observed": is_observed,
                }
            )

    return pd.DataFrame.from_records(records)


@st.cache_data(show_spinner=False, ttl=3600)
def fetch_covid_daily_series() -> Optional[pd.Series]:
    try:
        response = requests.get(OWID_COVID_DATA_URL, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
        response.raise_for_status()
        df = pd.read_csv(
            io.StringIO(response.text),
            usecols=["location", "date", "new_cases"],
        )
    except Exception:
        return None

    subset = df[df["location"] == "Australia"].copy()
    if subset.empty:
        return None

    subset["date"] = pd.to_datetime(subset["date"])
    subset = subset.dropna(subset=["new_cases"]).sort_values("date")
    daily = subset.set_index("date")["new_cases"].clip(lower=0)
    recent = daily.tail(DAILY_HISTORY_DAYS + PREDICTION_DAYS + LOOKBACK_DAYS)
    return recent


def generate_synthetic_series(params: Mapping[str, float], disease: str) -> pd.Series:
    base_date = datetime.utcnow().date()
    total_days = DAILY_HISTORY_DAYS + PREDICTION_DAYS + LOOKBACK_DAYS
    dates = pd.date_range(
        base_date - timedelta(days=total_days - 1),
        base_date,
        freq="D",
    )
    seed = abs(hash(disease)) % (2**32)
    rng = np.random.default_rng(seed)
    records = []

    phase = np.linspace(0, 2 * np.pi, len(dates))
    seasonal = params["amplitude"] * np.sin(phase)
    trend = np.linspace(-params["amplitude"] * 0.3, params["amplitude"] * 0.3, len(dates))
    series = np.clip(
        params["baseline"] + seasonal + trend + rng.normal(0, params["noise"], len(dates)),
        0,
        None,
    )
    return pd.Series(series, index=dates)


def generate_predictions(series: pd.Series) -> pd.Series:
    series = series.sort_index()
    prediction_dates = series.index[-PREDICTION_DAYS:]
    predictions = []

    for pred_date in prediction_dates:
        history_window = series.loc[:pred_date - pd.Timedelta(days=1)].tail(LOOKBACK_DAYS)
        if history_window.empty:
            predictions.append(np.nan)
            continue
        if len(history_window) < 3:
            prediction = float(history_window.mean())
        else:
            x = np.arange(len(history_window))
            y = history_window.values
            slope, intercept = np.polyfit(x, y, 1)
            prediction = slope * len(history_window) + intercept
        predictions.append(max(float(prediction), 0.0))

    return pd.Series(predictions, index=prediction_dates)


def get_daily_series(disease: str) -> Tuple[pd.Series, str, bool]:
    if disease == "COVID-19":
        series = fetch_covid_daily_series()
        if series is not None and not series.empty:
            return series, "OWID COVID data (observed)", True
    synthetic_series = generate_synthetic_series(DISEASE_PROFILES[disease], disease)
    return synthetic_series, "Synthetic placeholder", False


def get_risk_level(value: float, thresholds: Mapping[str, float]) -> str:
    if value >= thresholds["high"]:
        return "High"
    if value >= thresholds["medium"]:
        return "Medium"
    if value >= thresholds["low"]:
        return "Elevated"
    return "Low"


def risk_gauge(value: float, thresholds: Mapping[str, float]) -> go.Figure:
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


def render_disease_overview_chart(actual: pd.DataFrame, predicted: pd.DataFrame) -> alt.Chart:
    layers = []

    if not actual.empty:
        actual_area = (
            alt.Chart(actual)
            .mark_area(color="rgba(76, 120, 168, 0.35)")
            .encode(
                x=alt.X("date:T", title="Date"),
                y=alt.Y("cases:Q", title="Daily cases"),
                tooltip=["date:T", alt.Tooltip("cases:Q", title="Cases", format=",.0f")],
            )
        )
        actual_line = (
            alt.Chart(actual)
            .mark_line(color="#4C78A8", strokeWidth=2)
            .encode(
                x="date:T",
                y="cases:Q",
            )
        )
        layers.extend([actual_area, actual_line])

    if not predicted.empty:
        predicted_line = (
            alt.Chart(predicted)
            .mark_line(color="#F58518", strokeDash=[6, 4], strokeWidth=2)
            .encode(
                x="date:T",
                y="cases:Q",
            )
        )
        predicted_points = (
            alt.Chart(predicted)
            .mark_point(color="#F58518", size=80)
            .encode(
                x="date:T",
                y="cases:Q",
                tooltip=["date:T", alt.Tooltip("cases:Q", title="Predicted", format=",.0f")],
            )
        )
        layers.extend([predicted_line, predicted_points])

    if not layers:
        return (
            alt.Chart(pd.DataFrame({"date": [], "cases": []}))
            .mark_line()
            .encode(x="date:T", y="cases:Q")
            .properties(height=260)
        )

    return alt.layer(*layers).resolve_scale(y="shared").properties(height=260)


def main() -> None:
    data = load_processed_data()
    disease_summary = load_disease_summary()
    disease_summary["risk_level"] = disease_summary["risk_score"].apply(
        lambda value: get_risk_level(value, RISK_THRESHOLDS)
    )
    disease_daily = load_disease_daily_cases()

    latest = data.sort_values("date").iloc[-1]
    risk_level = get_risk_level(float(latest["nowcast"]), RISK_THRESHOLDS)

    st.title("Respirisk NSW - Respiratory Disease Nowcast")
    st.caption(
        "Synthetic data is displayed for demonstration purposes only; "
        "do not interpret as official public health advice."
    )

    col1, col2 = st.columns([1, 1])
    with col1:
        st.metric("Latest ILI (Nowcast)", f"{latest['nowcast']:.2%}", help="Model estimate for the most recent week.")
        st.metric("1-Week Forecast", f"{latest['forecast']:.2%}")
    with col2:
        st.plotly_chart(risk_gauge(float(latest["nowcast"]), RISK_THRESHOLDS), use_container_width=True)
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
        st.warning("No disease summary available.")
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

    st.info("Forecasts are experimental. Monitor official NSW Health advisories for clinical decision making.")

    st.subheader("Daily Case Trajectories")
    disease_names = sorted(disease_daily["disease"].unique())

    if not disease_names:
        st.warning("No daily case data available.")
    else:
        columns = st.columns(len(disease_names))
        for column, disease in zip(columns, disease_names):
            subset = disease_daily[disease_daily["disease"] == disease]
            actual = subset[subset["category"] == "Actual"]
            predicted = subset[subset["category"] == "Predicted"]

            column.markdown(f"**{disease}**")
            source_label = subset["source"].iloc[0] if not subset.empty else "Unknown"
            observed_flag = bool(subset["observed"].iloc[0]) if not subset.empty else False

            column.altair_chart(
                render_disease_overview_chart(actual, predicted),
                use_container_width=True,
            )

            observed_caption = (
                f"Source: {source_label}."
                if observed_flag
                else f"Source: {source_label}. Replace with observed data when available."
            )
            column.caption(observed_caption)
            column.caption(
                "Predicted values cover the latest five days and are derived from the preceding 14 days of observations."
            )

            comparison = (
                subset.pivot_table(index="date", columns="category", values="cases")[["Actual", "Predicted"]]
                if {"Actual", "Predicted"}.issubset(subset["category"].unique())
                else pd.DataFrame()
            ).dropna(subset=["Predicted"])

            if not comparison.empty:
                comparison = comparison.assign(
                    error=lambda df_: df_["Predicted"] - df_["Actual"],
                    abs_error=lambda df_: df_["error"].abs(),
                    ape=lambda df_: np.where(
                        df_["Actual"] > 0, (df_["abs_error"] / df_["Actual"]) * 100, np.nan
                    ),
                )
                mae = comparison["abs_error"].mean()
                ape_series = comparison["ape"].dropna()
                mape = ape_series.mean() if not ape_series.empty else np.nan

                metric_cols = column.columns(2)
                metric_cols[0].metric("MAE", f"{mae:,.1f} cases")
                metric_cols[1].metric("MAPE", f"{mape:.1f} %" if not np.isnan(mape) else "n/a")
            else:
                column.warning("Not enough data to compute prediction accuracy.")

            with column.expander("Show data"):
                if subset.empty:
                    st.info("No data available.")
                else:
                    st.dataframe(
                        subset.sort_values(["date", "category"])
                        .assign(cases=lambda df_: df_["cases"].map(lambda value: f"{value:,.0f}"))
                    )


if __name__ == "__main__":
    main()
