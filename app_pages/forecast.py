"""
Store-level forecast page.
Forecasts the days after the data ends, using the planned promo and holiday
schedule from Kaggle's test.csv.
"""

import sys
from pathlib import Path
import streamlit as st
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from data_pipeline import get_processed_df, load_stats, MODELS_DIR
from inference import (
    forecast,
    future_schedule,
    load_trained_model,
    load_training_summary,
)


@st.cache_data(ttl="1h", show_spinner="Loading data …")
def get_df():
    return get_processed_df()


@st.cache_resource(show_spinner="Loading model …")
def get_model(arch: str, checkpoint_time: float):
    return load_trained_model(arch)


st.title("Store-level demand forecast")
st.caption("Select a store and model to forecast daily sales from 1 August 2015.")

summary = load_training_summary()
available = [a for a in ["GRU", "LSTM", "RNN"] if (MODELS_DIR / f"{a.lower()}_best.pt").exists()]

if not summary or not available:
    st.warning(
        "No trained models found. Please go to **Train models** first.",
        icon=":material/warning:",
    )
    st.stop()

best = summary["best_arch"]
available.sort(key=lambda a: a != best)
results = {r["arch"]: r for r in summary["results"]}

# ── Sidebar controls ────────────────────────────────────────────────────────
with st.sidebar:
    st.header(":material/tune: Forecast settings")
    arch = st.selectbox(
        "Model architecture",
        options=available,
        help=f"{best} had the lowest validation MAPE",
    )
    store_id = st.number_input("Store ID (1–1115)", min_value=1, max_value=1115, value=1, step=1)
    horizon = st.slider("Forecast horizon (days)", min_value=1, max_value=42, value=7)
    show_history = st.slider("Historical days to display", min_value=14, max_value=180, value=60)

df = get_df()
stats = load_stats()

if store_id not in stats:
    st.error(f"Store {store_id} not found in processed data.")
    st.stop()

model = get_model(arch, (MODELS_DIR / f"{arch.lower()}_best.pt").stat().st_mtime)
store_df = df[df["Store"] == store_id].sort_values("Date")
start = df["Date"].max() + pd.Timedelta(days=1)

# ── Forecast ────────────────────────────────────────────────────────────────
schedule, source = future_schedule(store_id, start, horizon)
if source == "chain":
    st.info(
        f"Store {store_id} has no published schedule. Using the chain-wide promo calendar, "
        "closed Sundays and no holidays.",
        icon=":material/info:",
    )

open_days = schedule[schedule["Open"] == 1]
with st.spinner(f"Generating {horizon}-day forecast with {arch} …"):
    if len(open_days):
        predicted = forecast(model, store_df, open_days, stats).set_index("Date")["Forecast"]
    else:
        predicted = pd.Series(dtype=float)

forecast_df = schedule[["Date", "Open", "Promo"]].copy()
forecast_df["Sales"] = forecast_df["Date"].map(predicted).fillna(0.0)
open_sales = forecast_df.loc[forecast_df["Open"] == 1, "Sales"]
hist = store_df.tail(show_history)[["Date", "Sales", "Promo"]]

# ── Layout ───────────────────────────────────────────────────────────────────
st.subheader(f"Store {store_id} — historical sales & {horizon}-day forecast")

with st.container(horizontal=True):
    st.metric("Avg actual sales (shown period)", f"€{hist['Sales'].mean():,.0f}", border=True)
    st.metric("Avg open-day forecast", f"€{open_sales.mean() if len(open_sales) else 0:,.0f}", border=True)
    st.metric("Forecast total", f"€{open_sales.sum():,.0f}", border=True)
    st.metric("Promo days ahead", int(forecast_df.loc[forecast_df["Open"] == 1, "Promo"].sum()), border=True)

col1, col2 = st.columns([3, 2])
with col1:
    chart = pd.merge(
        hist[["Date", "Sales"]].rename(columns={"Sales": "Actual sales"}),
        forecast_df.loc[forecast_df["Open"] == 1, ["Date", "Sales"]].rename(
            columns={"Sales": f"{arch} forecast"}),
        on="Date",
        how="outer",
    )
    st.line_chart(chart, x="Date", y=["Actual sales", f"{arch} forecast"])

with col2:
    with st.container(border=True):
        st.markdown(f"**{horizon}-day forecast**")
        table = pd.DataFrame({
            "Date": forecast_df["Date"].dt.strftime("%a %d %b"),
            "Sales": [f"€{s:,.0f}" if o else "Closed"
                      for s, o in zip(forecast_df["Sales"], forecast_df["Open"])],
            "Promo": forecast_df["Promo"].map({1: "Yes", 0: "No"}),
        })
        st.dataframe(table, hide_index=True)

# ── Model info ────────────────────────────────────────────────────────────────
if arch in results:
    r = results[arch]
    st.caption(
        f":material/analytics: {arch} on the {summary['val_end']} → {summary['test_end']} test window: "
        f"{r['test_mape_next_day']:.1f}% MAPE one day ahead, {r['test_mape_7_day']:.1f}% one week ahead, "
        f"{r['test_mape_42_day']:.1f}% six weeks ahead."
    )
