"""
Train models page — launch training from the dashboard.
"""

import sys
import subprocess
from pathlib import Path
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from data_pipeline import MODELS_DIR

TRAIN_SCRIPT = Path(__file__).resolve().parent.parent / "src" / "train.py"


def check_trained() -> list[str]:
    return [
        arch for arch in ["RNN", "LSTM", "GRU"]
        if (MODELS_DIR / f"{arch.lower()}_best.pt").exists()
    ]


st.title("Train models")
st.caption("Configure and launch model training directly from the dashboard.")

trained = check_trained()
if trained:
    st.success(
        f"Trained models found: {', '.join(trained)}. You can re-train to update them.",
        icon=":material/check_circle:",
    )

# ── Config panel ─────────────────────────────────────────────────────────────
with st.container(border=True):
    st.subheader(":material/settings: Training configuration")
    col1, col2, col3 = st.columns(3)
    with col1:
        arch = st.selectbox("Architecture", options=["all", "GRU", "LSTM", "RNN"],
                            help="'all' trains all three sequentially")
        epochs = st.slider("Max epochs", min_value=5, max_value=50, value=30)
    with col2:
        hidden = st.select_slider("Hidden size", options=[64, 128, 256], value=128)
    with col3:
        batch_size = st.select_slider("Batch size", options=[256, 512, 1024, 2048], value=1024)
        lr = st.select_slider("Learning rate", options=[5e-4, 1e-3, 2e-3, 3e-3], value=2e-3,
                              format_func=lambda x: f"{x:.4f}")

# ── Terminal command ──────────────────────────────────────────────────────────
cmd = (
    f"python3 src/train.py "
    f"--arch {arch} "
    f"--epochs {epochs} "
    f"--batch_size {batch_size} "
    f"--lr {lr:.4f} "
    f"--hidden {hidden}"
)

with st.expander(":material/code: Training command", expanded=True):
    st.code(cmd, language="bash")
    st.caption("Run this command in your terminal from the SalesForcasting/ directory.")

# ── Instructions ─────────────────────────────────────────────────────────────
with st.container(border=True):
    st.markdown(":material/info: **How to train**")
    st.markdown("""
Training runs as a Python script, outside Streamlit.

**Step 1** — Open a terminal in the project folder.

**Step 2** — Run the command above, or:
```bash
python3 src/train.py            # all three models
python3 src/train.py --arch GRU # one model
```

**Step 3** — Refresh this dashboard to see results on the **Model evaluation** page.
""")

# ── What happens during training ────────────────────────────────────────────
with st.expander(":material/school: What happens during training?"):
    st.markdown("""
**Pipeline:**
1. Load 1M+ Rossmann records from `train.csv` + `store.csv`
2. Keep open days with positive sales
3. Split by date: training, then 6 weeks of validation, then 6 weeks of test
4. Give each model the previous 30 open days plus the target day's promo, holidays and calendar
5. Train with AdamW, ReduceLROnPlateau and early stopping on validation MAPE
6. Score the test window one day, one week and six weeks ahead, next to a baseline
7. Save the best checkpoint to `models/`

**Output files:**
- `models/gru_best.pt` — best GRU weights
- `models/lstm_best.pt` — best LSTM weights
- `models/rnn_best.pt` — best RNN weights
- `models/store_stats.pkl` — per-store statistics
- `models/training_summary.json` — full training history & config
""")

# ── Progress placeholder after training ──────────────────────────────────────
if st.button(":material/refresh: Refresh model status", type="secondary"):
    st.rerun()

trained_after = check_trained()
if trained_after:
    st.markdown("**Currently trained models:**")
    for t in trained_after:
        ckpt = MODELS_DIR / f"{t.lower()}_best.pt"
        size_kb = ckpt.stat().st_size / 1024
        st.badge(f"{t} ({size_kb:.0f} KB)", color="green", icon=":material/done:")
