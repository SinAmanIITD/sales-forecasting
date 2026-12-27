"""
Model evaluation page.
Shows training history, architecture comparison, and per-store MAPE.
"""

import sys
from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from data_pipeline import MODELS_DIR
from inference import load_training_summary


def models_available() -> list[str]:
    return [
        arch for arch in ["RNN", "LSTM", "GRU"]
        if (MODELS_DIR / f"{arch.lower()}_best.pt").exists()
    ]


st.title("Model evaluation")
st.caption("Compare RNN, LSTM, and GRU against a no-ML baseline.")

summary = load_training_summary()
trained = models_available()

if not summary or not trained:
    st.warning(
        "No training results found. Please train models first via the **Train models** page.",
        icon=":material/warning:",
    )
    st.stop()

config = summary.get("config", {})
results = summary.get("results", [])

# ── Config overview ───────────────────────────────────────────────────────────
with st.expander(":material/settings: Training configuration", expanded=False):
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Stores trained", summary.get("n_stores", "?"))
        st.metric("Sequence length", summary.get("seq_len", 30))
    with col2:
        st.metric("Epochs", config.get("epochs", "?"))
        st.metric("Batch size", config.get("batch_size", "?"))
    with col3:
        st.metric("Hidden size", config.get("hidden_size", "?"))
        st.metric("Learning rate", config.get("lr", "?"))

# ── Architecture comparison ────────────────────────────────────────────────
st.subheader("Test-window MAPE (lower is better)")

arch_results = {r["arch"]: r for r in results}
baseline = min(summary["baseline_test_mape"].values())

table = pd.DataFrame(
    [{"Model": r["arch"], "Validation": r["best_val_mape"], "Next day": r["test_mape_next_day"],
      "1 week ahead": r["test_mape_7_day"], "6 weeks ahead": r["test_mape_42_day"]} for r in results]
)
st.dataframe(table.round(2), hide_index=True)
st.caption(
    f"Baseline (median sales by store, weekday and promo): {baseline:.2f}%. "
    f"Test window: after {summary['val_end']}, up to {summary['test_end']}. "
    f"Best model by validation: {summary['best_arch']}."
)

# ── Training curves ────────────────────────────────────────────────────────
st.subheader("Training curves — validation MAPE per epoch")

tab_mape, tab_loss = st.tabs([":material/trending_down: Val MAPE", ":material/show_chart: Val Loss"])

with tab_mape:
    mape_frames = []
    for r in results:
        h = pd.DataFrame(r["history"])
        h["Architecture"] = r["arch"]
        mape_frames.append(h[["epoch", "val_mape", "Architecture"]])

    if mape_frames:
        mape_df = pd.concat(mape_frames)
        pivot = mape_df.pivot(index="epoch", columns="Architecture", values="val_mape")
        st.line_chart(pivot)
        st.caption("Lower MAPE is better.")

with tab_loss:
    loss_frames = []
    for r in results:
        h = pd.DataFrame(r["history"])
        h["Architecture"] = r["arch"]
        loss_frames.append(h[["epoch", "val_loss", "train_loss", "Architecture"]])

    if loss_frames:
        for arch, r in arch_results.items():
            h = pd.DataFrame(r["history"])[["epoch", "train_loss", "val_loss"]]
            h = h.set_index("epoch")
            with st.container(border=True):
                st.markdown(f"**{arch}**")
                st.line_chart(h)

# ── Per-architecture detail ────────────────────────────────────────────────
st.subheader("Epoch-by-epoch results")
selected_arch = st.segmented_control(
    "Select model",
    options=[r["arch"] for r in results],
    default=results[0]["arch"] if results else None,
)

if selected_arch and selected_arch in arch_results:
    history_df = pd.DataFrame(arch_results[selected_arch]["history"])
    best_epoch = history_df.loc[history_df["val_mape"].idxmin()]

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Best val MAPE", f"{best_epoch['val_mape']:.2f}%")
    with col2:
        st.metric("At epoch", int(best_epoch["epoch"]))
    with col3:
        st.metric("Total epochs trained", len(history_df))

    st.dataframe(
        history_df.style.highlight_min(subset=["val_mape"], color="#1a4731"),
        hide_index=True,
    )

# ── Key findings ──────────────────────────────────────────────────────────
st.subheader("Key findings")
best_result = arch_results[summary["best_arch"]]
close = [r["arch"] for r in results if r["arch"] != summary["best_arch"]
         and r["best_val_mape"] - best_result["best_val_mape"] < 0.1]
tie_note = f" (effectively tied with {', '.join(close)})" if close else ""
with st.container(border=True):
    st.markdown(f"""
- **{summary['best_arch']}** had the lowest validation MAPE{tie_note}. On the test window it scores
  {best_result['test_mape_next_day']:.1f}% one day ahead against {baseline:.1f}% for the baseline.
- Error grows with the horizon: {best_result['test_mape_7_day']:.1f}% one week ahead,
  {best_result['test_mape_42_day']:.1f}% six weeks ahead.
- The models are told the target day's promo, holidays and weekday, which a retailer plans in advance.
""")
