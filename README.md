# Rossmann Time-Series Demand Forecasting

**Time-Series Demand Forecasting | Python, SQL, GRU/RNNs, Streamlit**

> Processed 1M+ Rossmann retail records · Compared RNN, LSTM, and GRU forecasters · **8.0% next-day test MAPE** with GRU against a 10.8% baseline · Interactive Streamlit dashboard

---

## Project Structure

```
SalesForcasting/
├── rossmann-store-sales/          # Raw dataset (1M+ records)
│   ├── train.csv
│   ├── store.csv
│   └── test.csv               # Planned promo/holiday schedule, used by the forecast page
│
├── src/
│   ├── data_pipeline.py           # Data loading, cleaning, date split, features
│   ├── models.py                  # RNN, LSTM, GRU PyTorch architectures
│   ├── train.py                   # Training script with early stopping
│   ├── inference.py               # Model loading & multi-step forecasting
│   └── sql_analysis.py            # Loads cleaned data into SQLite, runs sql/rossmann_analysis.sql
│
├── sql/
│   └── rossmann_analysis.sql      # Weekly trend, promo/holiday impact, top stores, competition-distance queries
│
├── app_pages/
│   ├── home.py                    # Overview dashboard with KPIs
│   ├── eda.py                     # Interactive data explorer
│   ├── forecast.py                # Store-level demand forecast
│   ├── model_eval.py              # Architecture comparison & training curves
│   └── train_runner.py            # Launch training from the UI
│
├── models/                        # Saved model checkpoints (auto-created)
│   ├── gru_best.pt
│   ├── lstm_best.pt
│   ├── rnn_best.pt
│   ├── store_stats.pkl
│   └── training_summary.json
│
├── .streamlit/
│   └── config.toml                # Dark financial dashboard theme
│
├── streamlit_app.py               # Main Streamlit entry point
└── requirements.txt
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train models
```bash
# Train GRU only
python3 src/train.py --arch GRU

# Train all three architectures
python3 src/train.py
```

### 3. Launch dashboard
```bash
streamlit run streamlit_app.py
```

---

## Results

Data is split by date. Training runs to 8 May 2015, validation (8 May to 19 June, after the cutoff) picks the best epoch and model, and the test window (20 June to 31 July 2015, 40,282 store-days) is used only for scoring.

| Model | Params | Validation | Test, next day | Test, 1 week ahead | Test, 6 weeks ahead |
|-------|--------|-----------|----------------|--------------------|---------------------|
| Baseline (median by store, weekday, promo) | – | – | 10.8% | 10.8% | 10.8% |
| Vanilla RNN | 78,721 | 7.55% | 7.89% | 8.44% | 9.08% |
| LSTM | 230,401 | 8.42% | 8.60% | 9.13% | 9.81% |
| **GRU** | 179,841 | **7.55%** | **7.98%** | **8.60%** | **8.96%** |

All figures are MAPE on open days, from one training run with seed 42. GRU and RNN are effectively tied; the gap between them is too small to rank them. The baseline is the better of two fits (all data before the test window).

## Model Design

Each prediction uses two inputs:

| Input | Contents |
|-------|----------|
| History (previous 30 open days) | Normalised log sales, difference from baseline, promo, school and state holiday, weekday |
| Target day (known in advance) | Promo, holidays, weekday, month, day of month, days since last open day, store type, assortment, competition distance, baseline value |

A 2-layer recurrent encoder (hidden size 128) reads the history. A small feed-forward head combines it with the target-day facts and predicts a correction to the baseline. Sales are normalised per store using training-period statistics only. Training uses AdamW, ReduceLROnPlateau, Huber loss and early stopping (patience 6), on Apple MPS.

Multi-day forecasts feed each prediction back in as history.

---

## Dashboard Pages

| Page | Description |
|------|-------------|
| **Overview** | KPI cards, weekly trend, model status |
| **Data explorer** | Filter by store type, promo, date range; trend & distribution charts |
| **Store forecast** | 1–42 day forecasts from 1 Aug 2015 using the planned schedule |
| **Model evaluation** | Test scores against the baseline, training curves, epoch tables |
| **Train models** | Configure & launch training, command generator |

---

## SQL Analysis

```bash
python3 src/sql_analysis.py   # loads cleaned data into SQLite, runs sql/rossmann_analysis.sql, saves results to reports/
```

See [`sql/rossmann_analysis.sql`](sql/rossmann_analysis.sql) for the queries (weekly trend, promo/holiday impact, day-of-week seasonality, top stores, competition-distance analysis).

Key findings: average daily sales are ~39% higher on promo days than on
non-promo days overall, ranging from 18% (store type b) to 43% (type a);
Sunday has the highest average sales of any weekday among the stores open
that day, driven by a much higher customers-per-store count; and 14 of the top
20 stores by average daily sales are StoreType A, although StoreType B stores
have the highest average sales per store overall.
