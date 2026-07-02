"""
train_model.py — Phase 3: train a simple PyTorch forecaster on the CO2 series.

The model
---------
A small feed-forward net (2 layers) that reads the last WINDOW year-over-year
*changes* of a series and predicts the next change. This is a "windowed
autoregressive" approach on the differenced series: to forecast several years
ahead we predict the next change, add it to the running value, slide the
window, and repeat.

Why forecast changes instead of absolute values? Differencing makes the series
roughly stationary, so the model learns momentum ("trends tend to continue")
rather than reverting toward each series' average. This fixes the wrong-
direction forecasts you get when feeding absolute values to a pooled model.

One model is trained across ALL country/category series at once. Because the
series live on wildly different scales (World vs Brazil), each series's changes
are standardized (z-score) before training; the model learns scale-free dynamics.

What this script produces
-------------------------
  co2_model.pt      - trained weights (used later by the API in Phase 3.5)
  model_meta.json   - window size + per-series mean/std needed to un-standardize
  sanity_check.png  - predicted-vs-actual backtest plot for a few series

It also prints a backtest error (MAPE) so we can judge the model honestly:
we hold out the last 10 years, train only on older data, forecast the holdout,
and compare to what actually happened.

Run it with:  python train_model.py
"""

import json
import os
import sqlite3

import matplotlib
matplotlib.use("Agg")  # write PNG without needing a display window
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

# --- Configuration -----------------------------------------------------------

DB_PATH = os.path.join(os.path.dirname(__file__), "co2.db")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "co2_model.pt")
META_PATH = os.path.join(os.path.dirname(__file__), "model_meta.json")
PLOT_PATH = os.path.join(os.path.dirname(__file__), "sanity_check.png")

WINDOW = 5        # years of history fed to the model
HIDDEN = 16       # hidden-layer width (small on purpose)
EPOCHS = 400
LR = 0.01
HOLDOUT = 10      # years held out for the backtest
SEED = 42

# Series we display in the sanity plot (representative mix of scales/trends).
SHOWCASE = [
    ("United States", "coal"),
    ("China", "coal"),
    ("World", "gas"),
]

torch.manual_seed(SEED)
np.random.seed(SEED)


# --- The model ---------------------------------------------------------------

class Forecaster(nn.Module):
    """last WINDOW values -> next value. Two Linear layers with a ReLU."""

    def __init__(self, window=WINDOW, hidden=HIDDEN):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(window, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


# --- Data helpers ------------------------------------------------------------

def load_series():
    """Return {(country, category): (years np.array, values np.array)} sorted by year."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        """
        SELECT c.name AS country, e.category, e.year, e.value
        FROM emissions_by_category e
        JOIN countries c ON c.id = e.country_id
        ORDER BY c.name, e.category, e.year
        """
    ).fetchall()
    conn.close()

    series = {}
    for r in rows:
        key = (r["country"], r["category"])
        series.setdefault(key, []).append((r["year"], r["value"]))

    out = {}
    for key, pairs in series.items():
        pairs.sort()
        years = np.array([p[0] for p in pairs], dtype=float)
        values = np.array([p[1] for p in pairs], dtype=float)
        out[key] = (years, values)
    return out


def standardize(values):
    """Z-score a series; guard against a zero std (flat/near-zero series)."""
    mean = float(values.mean())
    std = float(values.std())
    if std < 1e-8:
        std = 1.0
    return (values - mean) / std, mean, std


def make_windows(std_values, window=WINDOW):
    """Turn one standardized series into (X, y) supervised samples."""
    X, y = [], []
    for i in range(len(std_values) - window):
        X.append(std_values[i:i + window])
        y.append(std_values[i + window])
    return X, y


def build_dataset(series, scalers, max_year=None):
    """
    Build the pooled training set across all series, working on year-over-year
    changes (np.diff). If max_year is given, only years <= max_year are used
    (for the backtest). scalers is filled in as {("US","coal"): (mean, std), ...}
    where mean/std standardize that series' *changes*.
    """
    all_X, all_y = [], []
    for key, (years, values) in series.items():
        if max_year is not None:
            values = values[years <= max_year]
        deltas = np.diff(values)  # year-over-year changes
        if len(deltas) <= WINDOW:
            continue
        std_deltas, mean, std = standardize(deltas)
        scalers[key] = (mean, std)
        X, y = make_windows(std_deltas)
        all_X.extend(X)
        all_y.extend(y)
    X = torch.tensor(np.array(all_X), dtype=torch.float32)
    y = torch.tensor(np.array(all_y), dtype=torch.float32)
    return X, y


# --- Training ----------------------------------------------------------------

def train(X, y, epochs=EPOCHS, lr=LR):
    """Full-batch Adam training (dataset is small — a few thousand rows)."""
    model = Forecaster()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    for epoch in range(epochs):
        opt.zero_grad()
        pred = model(X)
        loss = loss_fn(pred, y)
        loss.backward()
        opt.step()
        if (epoch + 1) % 100 == 0:
            print(f"  epoch {epoch + 1:>4}/{epochs}  loss={loss.item():.4f}")
    return model


def forecast(model, recent_values, mean, std, n_steps):
    """
    Autoregressive rollout. Given a series' recent actual values and its change-
    scaler (mean, std), predict the next n_steps values.

    We predict standardized changes, un-standardize them, add to the running
    value, and feed the change back in for the next step.
    """
    deltas = np.diff(recent_values)
    std_deltas = list((deltas - mean) / std)
    last_val = float(recent_values[-1])
    preds = []
    model.eval()
    with torch.no_grad():
        for _ in range(n_steps):
            x = torch.tensor(std_deltas[-WINDOW:], dtype=torch.float32).unsqueeze(0)
            d_std = float(model(x).item())
            change = d_std * std + mean
            last_val = max(0.0, last_val + change)  # emissions can't go negative
            preds.append(last_val)
            std_deltas.append(d_std)
    return preds


# --- Backtest + sanity plot --------------------------------------------------

def backtest(series):
    """
    Train on data up to (last_year - HOLDOUT), forecast the held-out years,
    and compare to actuals. Returns (overall MAPE, per-series results).
    """
    split_year = int(max(y.max() for y, _ in series.values())) - HOLDOUT
    print(f"[backtest] training on years <= {split_year}, forecasting the next {HOLDOUT}")

    bt_scalers = {}
    X, y = build_dataset(series, bt_scalers, max_year=split_year)
    model = train(X, y)

    results = {}
    errors = []
    for key, (years, values) in series.items():
        if key not in bt_scalers:
            continue
        mean, std = bt_scalers[key]
        train_vals = values[years <= split_year]
        actual = values[years > split_year]
        # Need WINDOW+1 recent values to form WINDOW changes for the first step.
        if len(actual) == 0 or len(train_vals) < WINDOW + 1:
            continue

        pred = np.array(forecast(model, train_vals, mean, std, len(actual)))

        # MAPE, ignoring near-zero actuals to avoid divide-by-tiny blowups.
        nz = actual > 1.0
        if nz.any():
            errors.append(np.mean(np.abs((pred[nz] - actual[nz]) / actual[nz])))
        results[key] = {
            "years": years[years > split_year],
            "actual": actual,
            "pred": pred,
        }

    mape = float(np.mean(errors)) * 100 if errors else float("nan")
    return mape, results, split_year


def make_plot(series, results, split_year):
    """Save a 3-panel predicted-vs-actual figure for the showcase series."""
    fig, axes = plt.subplots(1, len(SHOWCASE), figsize=(15, 4.5))
    for ax, key in zip(axes, SHOWCASE):
        country, category = key
        years, values = series[key]
        ax.plot(years, values, color="#4C78A8", label="actual (history)")
        if key in results:
            r = results[key]
            ax.plot(r["years"], r["pred"], color="#E45756", marker="o",
                    markersize=3, label="predicted")
            ax.plot(r["years"], r["actual"], color="#54A24B", marker="o",
                    markersize=3, label="actual (holdout)")
        ax.axvline(split_year, color="gray", linestyle="--", linewidth=1)
        ax.set_title(f"{country} — {category}")
        ax.set_xlabel("year")
        ax.set_ylabel("Mt CO2")
        ax.legend(fontsize=8)
    fig.suptitle(f"Backtest: forecast last {HOLDOUT} years (dashed line = train/test split)")
    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=110)
    print(f"[plot] saved {PLOT_PATH}")


# --- Main --------------------------------------------------------------------

def main():
    series = load_series()
    print(f"[data] loaded {len(series)} country/category series")

    # 1) Honest backtest for the sanity check.
    print("\n=== Backtest model (for validation) ===")
    mape, results, split_year = backtest(series)
    make_plot(series, results, split_year)
    print(f"\n[backtest] mean absolute % error on held-out years: {mape:.1f}%")

    # 2) Production model: train on ALL years, then save weights + scalers.
    print("\n=== Production model (trained on all years) ===")
    scalers = {}
    X, y = build_dataset(series, scalers)
    model = train(X, y)

    torch.save(model.state_dict(), MODEL_PATH)
    meta = {
        "window": WINDOW,
        "hidden": HIDDEN,
        # JSON keys must be strings -> join country/category with "||".
        "scalers": {f"{k[0]}||{k[1]}": {"mean": v[0], "std": v[1]}
                    for k, v in scalers.items()},
    }
    with open(META_PATH, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[save] weights -> {MODEL_PATH}")
    print(f"[save] metadata -> {META_PATH}")
    print("\n[done] Review sanity_check.png before we wire this into the API.")


if __name__ == "__main__":
    main()
