"""
Data pipeline for Rossmann Store Sales demand forecasting.

Each sample predicts one open day of one store from two inputs:
  - history: the previous SEQ_LEN open days (what sold, and under what calendar)
  - known:   facts about the target day that a retailer knows in advance
             (promo, holidays, weekday, month, store attributes)

The network learns a correction to a simple baseline: the store's median sales
for that weekday and promo status during the training period.
"""

from __future__ import annotations

# ==============================================================================
# 1. IMPORTS, PATHS & CONSTANTS
# ==============================================================================
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "rossmann-store-sales"
MODELS_DIR = ROOT / "models"
STATS_PATH = MODELS_DIR / "store_stats.pkl"

# Split is by DATE, never random: a random split would let the model train on
# days that come after the ones it is tested on.
SEQ_LEN = 30     # open days of history fed to the recurrent network
VAL_DAYS = 42    # calendar days used to pick the best epoch and model
TEST_DAYS = 42   # most recent calendar days, used only for the final score

# What the network sees for each of the 30 past days. "y" is normalised log
# sales; "resid" is how far that day was above or below the store's usual level.
HISTORY_COLS = ["y", "resid", "Promo", "SchoolHoliday", "StateHoliday", "dow_sin", "dow_cos"]
# What the network is told about the day it is predicting. A retailer plans
# these in advance, so using them is not leakage. Customers is deliberately
# excluded: nobody knows tomorrow's footfall.
KNOWN_COLS = (
    ["Promo", "SchoolHoliday", "StateHoliday", "expected", "gap",
     "month_sin", "month_cos", "dom_sin", "dom_cos", "log_competition"]
    + [f"dow_{d}" for d in range(1, 8)]
    + [f"type_{t}" for t in "abcd"]
    + [f"assortment_{a}" for a in "abc"]
)


# ==============================================================================
# 2. LOADING & CLEANING
# ==============================================================================
def load_raw_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reads train.csv (1M+ daily records) and store.csv (1,115 stores)."""
    train = pd.read_csv(DATA_DIR / "train.csv", low_memory=False, parse_dates=["Date"])
    store = pd.read_csv(DATA_DIR / "store.csv")
    return train, store


def merge_and_clean(train: pd.DataFrame, store: pd.DataFrame) -> pd.DataFrame:
    """Joins store metadata and keeps open days with positive sales."""
    df = train.merge(store, on="Store", how="left")
    # A closed store sells 0 by rule, not because of demand. MAPE is also
    # undefined when actual sales are 0.
    df = df[(df["Open"] == 1) & (df["Sales"] > 0)].copy()

    # '0' means no holiday; 'a', 'b', 'c' are the three holiday kinds
    df["StateHoliday"] = (df["StateHoliday"].astype(str) != "0").astype(int)
    df["CompetitionDistance"] = df["CompetitionDistance"].fillna(df["CompetitionDistance"].median())
    for col in ["Promo2SinceWeek", "Promo2SinceYear",
                "CompetitionOpenSinceMonth", "CompetitionOpenSinceYear"]:
        df[col] = df[col].fillna(0)
    df["PromoInterval"] = df["PromoInterval"].fillna("None")

    return df.sort_values(["Store", "Date"]).reset_index(drop=True)


def get_processed_df() -> pd.DataFrame:
    return merge_and_clean(*load_raw_data())


def split_dates(df: pd.DataFrame) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Returns (last training date, last validation date). Later rows are test."""
    # Timeline:  [ ...... train ...... ][ 42 days val ][ 42 days test ]
    end = df["Date"].max()
    val_end = end - pd.Timedelta(days=TEST_DAYS)
    return val_end - pd.Timedelta(days=VAL_DAYS), val_end


# ==============================================================================
# 3. PER-STORE STATISTICS (fitted on the training period only)
# ==============================================================================
def fit_store_stats(df: pd.DataFrame, fit_end: pd.Timestamp) -> dict:
    """
    For each store: mean and std of log sales, and the median normalised log
    sales for every (weekday, promo) pair.
    """
    stats = {}
    # Stores differ hugely in size, so each is normalised with its own numbers.
    # Only rows up to fit_end are used, so val and test never influence them.
    # Log sales: errors become relative (close to percentage errors, like MAPE)
    # and large sales spikes are compressed.
    for sid, s in df[df["Date"] <= fit_end].groupby("Store"):
        log_sales = np.log(s["Sales"].to_numpy(float))
        mean, std = log_sales.mean(), log_sales.std() or 1.0
        y = pd.Series((log_sales - mean) / std, index=s.index)
        # The baseline: "what does this store usually sell on this weekday, with or
        # without a promo?" The median ignores one-off spikes.
        table = y.groupby([s["DayOfWeek"], s["Promo"]]).median().to_dict()
        by_promo = y.groupby(s["Promo"]).median().to_dict()
        stats[int(sid)] = {
            "mean": float(mean), "std": float(std),
            "table": {(int(d), int(p)): float(v) for (d, p), v in table.items()},
            "by_promo": {int(p): float(v) for p, v in by_promo.items()},
        }
    return stats


def expected_values(df: pd.DataFrame, stats: dict) -> np.ndarray:
    """Baseline (in normalised log space) for every row."""
    # by_promo is the fallback for a weekday/promo pair never seen in training.
    out = []
    for sid, dow, promo in zip(df["Store"], df["DayOfWeek"], df["Promo"]):
        s = stats[int(sid)]
        value = s["table"].get((dow, promo))
        out.append(value if value is not None else s["by_promo"].get(promo, 0.0))
    return np.array(out, dtype=np.float32)


def to_sales(y: np.ndarray, stores: np.ndarray, stats: dict) -> np.ndarray:
    """Converts normalised log sales back to sales, using each row's own store."""
    # Undo the two steps in reverse order: un-normalise, then exp() to undo log.
    mean = np.array([stats[int(s)]["mean"] for s in stores])
    std = np.array([stats[int(s)]["std"] for s in stores])
    return np.exp(np.asarray(y) * std + mean)


def save_stats(stats: dict) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with open(STATS_PATH, "wb") as f:
        pickle.dump(stats, f)


def load_stats() -> dict:
    with open(STATS_PATH, "rb") as f:
        return pickle.load(f)


# ==============================================================================
# 4. FEATURE MATRICES
# ==============================================================================
def known_features(df: pd.DataFrame, expected: np.ndarray, gap_days: np.ndarray) -> np.ndarray:
    """Features of the target day. None of them depends on that day's sales."""
    # sin/cos put months (and days of the month) on a circle, so December sits
    # next to January. Weekday, store type and assortment are one-hot columns.
    date = df["Date"].dt
    cols = {
        "Promo": df["Promo"], "SchoolHoliday": df["SchoolHoliday"],
        "StateHoliday": df["StateHoliday"], "expected": expected,
        # days since the previous open day (long after refurbishment closures)
        "gap": np.log1p(np.clip(gap_days, 0, 200)),
        "month_sin": np.sin(2 * np.pi * date.month / 12),
        "month_cos": np.cos(2 * np.pi * date.month / 12),
        "dom_sin": np.sin(2 * np.pi * date.day / 31),
        "dom_cos": np.cos(2 * np.pi * date.day / 31),
        "log_competition": np.log(df["CompetitionDistance"] + 1) / 10,
    }
    for d in range(1, 8):
        cols[f"dow_{d}"] = df["DayOfWeek"] == d
    for t in "abcd":
        cols[f"type_{t}"] = df["StoreType"] == t
    for a in "abc":
        cols[f"assortment_{a}"] = df["Assortment"] == a
    return np.column_stack([np.asarray(cols[c], dtype=np.float32) for c in KNOWN_COLS])


def history_features(df: pd.DataFrame, y: np.ndarray, expected: np.ndarray) -> np.ndarray:
    """Features of a past day, including what actually sold."""
    cols = {
        "y": y, "resid": y - expected, "Promo": df["Promo"],
        "SchoolHoliday": df["SchoolHoliday"], "StateHoliday": df["StateHoliday"],
        "dow_sin": np.sin(2 * np.pi * df["DayOfWeek"] / 7),
        "dow_cos": np.cos(2 * np.pi * df["DayOfWeek"] / 7),
    }
    return np.column_stack([np.asarray(cols[c], dtype=np.float32) for c in HISTORY_COLS])


def build_dataset(df: pd.DataFrame, stats: dict, seq_len: int = SEQ_LEN) -> dict:
    """
    Flat feature arrays plus the row indices of train / val / test targets.
    A row is a target once its store has `seq_len` earlier rows. Windows are
    cut on the fly during training, so no 3-D tensor is materialised.
    """
    # Sorting by store then date makes each store one continuous block of rows,
    # so "the 30 rows before row i" is that store's recent history.
    df = df[df["Store"].isin(stats)].sort_values(["Store", "Date"]).reset_index(drop=True)
    mean = df["Store"].map(lambda s: stats[s]["mean"]).to_numpy()
    std = df["Store"].map(lambda s: stats[s]["std"]).to_numpy()
    y = ((np.log(df["Sales"].to_numpy(float)) - mean) / std).astype(np.float32)
    expected = expected_values(df, stats)
    gap = df.groupby("Store")["Date"].diff().dt.days.fillna(1).to_numpy()

    # cumcount numbers each store's rows 0, 1, 2, ... A row with position >= 30
    # has a full window that stays inside its own store.
    position = df.groupby("Store").cumcount().to_numpy()
    train_end, val_end = split_dates(df)
    date = df["Date"]
    usable = position >= seq_len
    return {
        "df": df,
        "history": history_features(df, y, expected),
        "known": known_features(df, expected, gap),
        "y": y,
        "expected": expected,
        "train_idx": np.flatnonzero(usable & (date <= train_end)),
        "val_idx": np.flatnonzero(usable & (date > train_end) & (date <= val_end)),
        "test_idx": np.flatnonzero(usable & (date > val_end)),
    }
