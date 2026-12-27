"""
Inference helpers: load trained models and forecast one or many stores.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch

from data_pipeline import (
    DATA_DIR,
    HISTORY_COLS,
    KNOWN_COLS,
    MODELS_DIR,
    SEQ_LEN,
    expected_values,
    history_features,
    known_features,
    to_sales,
)
from models import build_model


def default_device() -> torch.device:
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def load_training_summary() -> dict | None:
    path = MODELS_DIR / "training_summary.json"
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def load_trained_model(arch: str, device: torch.device | None = None) -> torch.nn.Module:
    device = device or default_device()
    path = MODELS_DIR / f"{arch.lower()}_best.pt"
    summary = load_training_summary()
    if not path.exists() or not summary:
        raise FileNotFoundError(f"No checkpoint found at {path}. Run train.py first.")
    # The network must be rebuilt with the same sizes before loading its weights.
    config = summary["config"]
    model = build_model(
        arch, len(HISTORY_COLS), len(KNOWN_COLS),
        hidden_size=config["hidden_size"], num_layers=config["num_layers"],
        dropout=config["dropout"],
    )
    model.load_state_dict(torch.load(path, map_location=device))
    return model.to(device).eval()


@torch.no_grad()
def forecast(
    model: torch.nn.Module,
    history: pd.DataFrame,
    future: pd.DataFrame,
    stats: dict,
) -> pd.DataFrame:
    """
    Multi-step forecast for every store in `future`.

    history: cleaned open-day rows up to the forecast start.
    future:  the schedule to forecast, one row per store per OPEN day, with
             Store, Date, DayOfWeek, Promo, SchoolHoliday, StateHoliday.

    Each prediction is fed back as history for the next day. No actual sales
    from the forecast period are used.
    """
    device = next(model.parameters()).device
    # All stores are forecast together: one batch per forecast step.
    meta_cols = ["CompetitionDistance", "StoreType", "Assortment"]
    stores = sorted(future["Store"].unique())
    history = history[history["Store"].isin(stores)].sort_values(["Store", "Date"])
    tail = history.groupby("Store").tail(SEQ_LEN).reset_index(drop=True)

    # Seed each store's window with its last 30 real open days.
    mean = tail["Store"].map(lambda s: stats[s]["mean"]).to_numpy()
    std = tail["Store"].map(lambda s: stats[s]["std"]).to_numpy()
    y = ((np.log(tail["Sales"].to_numpy(float)) - mean) / std).astype(np.float32)
    feats = history_features(tail, y, expected_values(tail, stats))
    windows = {s: feats[idx] for s, idx in tail.groupby("Store").indices.items()}
    last_date = tail.groupby("Store")["Date"].max().to_dict()

    meta = tail.groupby("Store")[meta_cols].last()
    future = future.sort_values(["Store", "Date"]).reset_index(drop=True)
    future = future.drop(columns=[c for c in meta_cols if c in future]).join(meta, on="Store")
    step = future.groupby("Store").cumcount()

    predictions = np.zeros(len(future))
    # AUTOREGRESSIVE LOOP: predict one day, append that prediction to the window,
    # drop the oldest day, repeat. Errors can build on each other, which is why
    # longer horizons score slightly worse.
    for _, rows in future.groupby(step):
        ids = rows["Store"].tolist()
        expected = expected_values(rows, stats)
        gap = np.array([(d - last_date[s]).days for s, d in zip(ids, rows["Date"])])
        known = known_features(rows, expected, gap)
        window = np.stack([windows[s] for s in ids])
        correction = model(
            torch.tensor(window, device=device), torch.tensor(known, device=device)
        ).cpu().numpy()
        y_hat = (expected + correction).astype(np.float32)
        predictions[rows.index] = to_sales(y_hat, rows["Store"].to_numpy(), stats)

        new_rows = history_features(rows, y_hat, expected)
        for i, (s, d) in enumerate(zip(ids, rows["Date"])):
            windows[s] = np.vstack([windows[s][1:], new_rows[i]])
            last_date[s] = d

    return future[["Store", "Date", "Promo"]].assign(Forecast=predictions)


def future_schedule(store_id: int, start: pd.Timestamp, days: int) -> tuple[pd.DataFrame, str]:
    """
    Calendar for the `days` after the data ends, taken from Kaggle's test.csv
    (1 Aug to 17 Sep 2015), which lists planned openings, promos and holidays.

    Returns (schedule including closed days, "store" or "chain"). "chain" means
    this store is not in test.csv: the chain-wide promo calendar is used,
    Sundays are treated as closed and holidays as none.
    """
    # A forecast needs to know which days are open and have a promo.
    test = pd.read_csv(DATA_DIR / "test.csv", parse_dates=["Date"], low_memory=False)
    dates = pd.date_range(start, periods=days, freq="D")
    own = test[test["Store"] == store_id].set_index("Date").reindex(dates)

    if own["Promo"].notna().all():
        source = "store"
        schedule = own[["Open", "Promo", "StateHoliday", "SchoolHoliday"]].copy()
        schedule["StateHoliday"] = (schedule["StateHoliday"].astype(str) != "0").astype(int)
    else:
        source = "chain"
        schedule = pd.DataFrame(index=dates)
        schedule["Open"] = np.nan
        schedule["Promo"] = test.groupby("Date")["Promo"].max().reindex(dates)
        schedule["StateHoliday"] = 0
        schedule["SchoolHoliday"] = 0

    schedule["Open"] = schedule["Open"].fillna(pd.Series((dates.dayofweek != 6).astype(int), index=dates))
    schedule = schedule.rename_axis("Date").reset_index()
    schedule["Store"] = store_id
    schedule["DayOfWeek"] = schedule["Date"].dt.dayofweek + 1
    return schedule.astype({"Open": int, "Promo": int, "SchoolHoliday": int}), source
