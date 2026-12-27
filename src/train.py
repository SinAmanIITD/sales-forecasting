"""
Training script for Rossmann demand forecasting.

Data is split by date: everything up to the validation window trains the model,
the validation window picks the best epoch and architecture, and the final
TEST_DAYS are scored once and never used for any choice.

Usage:
    python src/train.py                  # train all models
    python src/train.py --arch GRU       # train only GRU
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_pipeline import (
    HISTORY_COLS, KNOWN_COLS, MODELS_DIR, SEQ_LEN, TEST_DAYS,
    build_dataset, fit_store_stats, get_processed_df, save_stats, split_dates, to_sales,
)
from inference import default_device, forecast
from models import build_model, mape_np

# batch_size: windows per weight update.  lr: step size.
# weight_decay: mild penalty on large weights.
# patience: stop after this many epochs without a better validation MAPE.
DEFAULT_CONFIG = {
    "hidden_size": 128,
    "num_layers": 2,
    "dropout": 0.2,
    "epochs": 30,
    "batch_size": 1024,
    "lr": 2e-3,
    "weight_decay": 1e-4,
    "patience": 6,
    "seed": 42,
}


# ONE-STEP prediction: every window is built from actual past sales.
# history[b[:, None] + offsets] picks rows b-30 ... b-1 for every b at once,
# giving shape (batch, 30, 7). Row b itself (the answer) is never included.
def predict(model, tensors, idx, offsets, batch_size=4096) -> np.ndarray:
    """One-step predictions (normalised log space) using actual history."""
    history, known, expected = tensors["history"], tensors["known"], tensors["expected"]
    model.eval()
    out = []
    with torch.no_grad():
        for b in idx.split(batch_size):
            out.append((expected[b] + model(history[b[:, None] + offsets], known[b])).cpu())
    return torch.cat(out).numpy()


def train_model(arch: str, data: dict, stats: dict, config: dict, device) -> tuple[dict, nn.Module]:
    print(f"\n{'=' * 60}\n  Training {arch}\n{'=' * 60}")
    # Same seed for all three, so runs are repeatable. One seed is not enough to
    # rank models that score within a fraction of a percent of each other.
    torch.manual_seed(config["seed"])

    tensors = {k: torch.tensor(data[k], device=device) for k in ["history", "known", "y", "expected"]}
    train_idx = torch.tensor(data["train_idx"], device=device)
    val_idx = torch.tensor(data["val_idx"], device=device)
    offsets = torch.arange(-SEQ_LEN, 0, device=device)

    val_stores = data["df"]["Store"].to_numpy()[data["val_idx"]]
    val_true = data["df"]["Sales"].to_numpy()[data["val_idx"]]

    model = build_model(
        arch, len(HISTORY_COLS), len(KNOWN_COLS),
        hidden_size=config["hidden_size"], num_layers=config["num_layers"],
        dropout=config["dropout"],
    ).to(device)
    # AdamW: adaptive step sizes with weight decay. The scheduler halves lr when
    # validation MAPE stops improving.
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=2)
    # Absolute error on log sales is close to percentage error, which MAPE measures
    # Huber: squared error for small misses, absolute error beyond delta, so a few
    # odd days cannot dominate training.
    criterion = nn.HuberLoss(delta=0.5)

    best_mape, best_state, stale, history = float("inf"), None, 0, []
    t0 = time.time()
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        total = 0.0
        order = train_idx[torch.randperm(len(train_idx), device=device)]
        # One mini-batch: predict, measure the error against (actual - baseline),
        # backpropagate, clip the gradient so one bad batch cannot blow up, update.
        for b in order.split(config["batch_size"]):
            optimizer.zero_grad()
            pred = model(tensors["history"][b[:, None] + offsets], tensors["known"][b])
            loss = criterion(pred, tensors["y"][b] - tensors["expected"][b])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total += loss.item() * len(b)

        # Validation picks the best epoch (early stopping) and later the best model.
        val_pred = predict(model, tensors, val_idx, offsets)
        val_loss = criterion(torch.tensor(val_pred), tensors["y"][val_idx].cpu()).item()
        val_mape = mape_np(val_true, to_sales(val_pred, val_stores, stats))
        scheduler.step(val_mape)
        history.append({"epoch": epoch, "train_loss": total / len(train_idx),
                        "val_loss": val_loss, "val_mape": val_mape})
        print(f"  Epoch {epoch:>3} | train_loss={total / len(train_idx):.5f} "
              f"| val_loss={val_loss:.5f} | val MAPE={val_mape:.2f}%", flush=True)

        if val_mape < best_mape:
            best_mape, stale = val_mape, 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= config["patience"]:
                print(f"  Early stop at epoch {epoch}.")
                break

    model.load_state_dict(best_state)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, MODELS_DIR / f"{arch.lower()}_best.pt")
    result = {"arch": arch, "best_val_mape": best_mape, "history": history,
              "train_seconds": round(time.time() - t0)}
    return result, model.eval()


# Three honest questions on unseen data:
#   next day : history is all real sales
#   7 days   : forecast a week, then move on to the next week
#   42 days  : forecast the whole test window from one starting point
def test_scores(model, data: dict, stats: dict, device) -> dict:
    """Scores the untouched test window one day, one week and six weeks ahead."""
    df = data["df"]
    idx = data["test_idx"]
    tensors = {k: torch.tensor(data[k], device=device) for k in ["history", "known", "expected"]}
    offsets = torch.arange(-SEQ_LEN, 0, device=device)
    pred = predict(model, tensors, torch.tensor(idx, device=device), offsets)
    scores = {"test_mape_next_day": mape_np(
        df["Sales"].to_numpy()[idx], to_sales(pred, df["Store"].to_numpy()[idx], stats))}

    _, val_end = split_dates(df)
    for name, block in [("test_mape_7_day", 7), ("test_mape_42_day", TEST_DAYS)]:
        true, preds = [], []
        for start in range(0, TEST_DAYS, block):
            first = val_end + pd.Timedelta(days=start + 1)
            window = df[(df["Date"] >= first) & (df["Date"] < first + pd.Timedelta(days=block))]
            out = forecast(model, df[df["Date"] < first], window.drop(columns="Sales"), stats)
            merged = out.merge(window[["Store", "Date", "Sales"]], on=["Store", "Date"])
            true.extend(merged["Sales"])
            preds.extend(merged["Forecast"])
        scores[name] = mape_np(true, preds)
    return scores


# A model is only worth using if it beats this. Always quote the two together.
def baseline_scores(df: pd.DataFrame) -> dict:
    """
    Median sales by store, weekday and promo on the test window. Reported twice:
    fitted on the training period (what the models see) and on all data before
    the test window. The lower of the two is the number to beat.
    """
    train_end, val_end = split_dates(df)
    test = df[df["Date"] > val_end]
    keys = ["Store", "DayOfWeek", "Promo"]
    out = {}
    for name, end in [("train_period", train_end), ("all_pre_test", val_end)]:
        fit = df[df["Date"] <= end]
        table = fit.groupby(keys)["Sales"].median().rename("pred")
        pred = test.join(table, on=keys)["pred"]
        pred = pred.fillna(test["Store"].map(fit.groupby("Store")["Sales"].median()))
        out[name] = mape_np(test["Sales"], pred)
    return out


def main():
    parser = argparse.ArgumentParser(description="Train RNN/LSTM/GRU for Rossmann forecasting")
    parser.add_argument("--arch", default="all", choices=["RNN", "LSTM", "GRU", "all"])
    parser.add_argument("--epochs", type=int, default=DEFAULT_CONFIG["epochs"])
    parser.add_argument("--batch_size", type=int, default=DEFAULT_CONFIG["batch_size"])
    parser.add_argument("--lr", type=float, default=DEFAULT_CONFIG["lr"])
    parser.add_argument("--hidden", type=int, default=DEFAULT_CONFIG["hidden_size"])
    args = parser.parse_args()

    config = DEFAULT_CONFIG | {"epochs": args.epochs, "batch_size": args.batch_size,
                               "lr": args.lr, "hidden_size": args.hidden}
    device = default_device()
    print(f"Device: {device}\nLoading and processing data …")

    df = get_processed_df()
    train_end, val_end = split_dates(df)
    stats = fit_store_stats(df, train_end)
    save_stats(stats)
    data = build_dataset(df, stats)
    print(f"  train={len(data['train_idx']):,}  val={len(data['val_idx']):,}  test={len(data['test_idx']):,}")

    # Keep earlier results for architectures not retrained now, if settings match
    path = MODELS_DIR / "training_summary.json"
    results = {}
    if args.arch != "all" and path.exists():
        old = json.loads(path.read_text())
        if old.get("config") == config:
            results = {r["arch"]: r for r in old["results"]}

    for arch in ["RNN", "LSTM", "GRU"] if args.arch == "all" else [args.arch]:
        result, model = train_model(arch, data, stats, config, device)
        result |= test_scores(model, data, stats, device)
        results[arch] = result

    summary = {
        "config": config,
        "n_stores": len(stats),
        "seq_len": SEQ_LEN,
        "train_end": str(train_end.date()),
        "val_end": str(val_end.date()),
        "test_end": str(df["Date"].max().date()),
        "baseline_test_mape": baseline_scores(data["df"]),
        "best_arch": min(results.values(), key=lambda r: r["best_val_mape"])["arch"],
        "results": list(results.values()),
    }
    path.write_text(json.dumps(summary, indent=2))

    print(f"\nBaseline test MAPE: {summary['baseline_test_mape']}")
    for r in results.values():
        print(f"  {r['arch']:5s} val={r['best_val_mape']:.2f}%  test next-day={r['test_mape_next_day']:.2f}%  "
              f"7-day={r['test_mape_7_day']:.2f}%  42-day={r['test_mape_42_day']:.2f}%")
    print(f"Best by validation: {summary['best_arch']}")


if __name__ == "__main__":
    main()
