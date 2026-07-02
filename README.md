# CO2 Impact Predictor

A full-stack web app that visualizes historical CO₂ emissions by fuel source and forecasts the next decade using a PyTorch model.

**Stack:** FastAPI · SQLite · PyTorch · Next.js · Recharts

![CO2 Impact Predictor dashboard](screenshot.png)

---

## What it does

- **Visualizes** 70+ years (1950–2023) of CO₂ emissions for 8 major emitters + the World, broken down by source (coal, oil, gas, and "other" = cement + flaring).
- **Forecasts** emissions up to 10 years ahead with a neural network trained on the historical time series.
- **Interactive dashboard**: pick a country and category to see history + forecast on a line chart, and a category breakdown pie chart for any year.

Data source: [Our World in Data CO₂ dataset](https://github.com/owid/co2-data) (public).

---

## Architecture

```
┌─────────────────┐     HTTP/JSON     ┌──────────────────┐     SQL      ┌──────────┐
│  Next.js + Recharts │  ◄──────────► │  FastAPI backend │  ◄────────► │  SQLite  │
│  (dashboard UI)     │               │  (3 REST routes) │             │  co2.db  │
└─────────────────┘                   └────────┬─────────┘             └──────────┘
                                               │ loads at startup
                                               ▼
                                      ┌──────────────────┐
                                      │  PyTorch model    │
                                      │  (co2_model.pt)   │
                                      └──────────────────┘
```

- The **frontend is stateless** — it only fetches and renders; all data logic lives in the API.
- The **model is trained offline** as a standalone script and loaded once at startup (never retrained per request).

---

## Project structure

| File | Purpose |
|---|---|
| `load_data.py` | ETL: downloads the OWID CSV, cleans/reshapes it, loads SQLite (`co2.db`). |
| `main.py` | FastAPI app: `/countries`, `/emissions`, `/predict`. |
| `train_model.py` | Trains the PyTorch forecaster, saves weights + a backtest plot. |
| `co2_model.pt`, `model_meta.json` | Trained weights + per-series normalization stats. |
| `sanity_check.png` | Predicted-vs-actual backtest plot. |
| `frontend/` | Next.js + Recharts dashboard (single page). |

---

## The model

A small **feed-forward neural network** (2 layers) that reads the last 5 years of a series and predicts the next year, rolled forward autoregressively to forecast multiple years. One model is trained across all country/category series, with per-series normalization so different scales don't fight each other.

**Key design decision:** the model forecasts *year-over-year change* (the differenced series), not absolute values. An earlier version that predicted absolute values reverted toward each series' mean and got the trend *direction* wrong. Differencing makes the series stationary so the model learns momentum — this cut backtest error from **34% → 20% MAPE**.

**Evaluation:** honest out-of-sample backtest — trained on data through 2013, forecast the held-out 2014–2023, measured against actuals (see `sanity_check.png`).

**Known limitation:** the model captures trend direction well but underestimates one-off shocks (e.g. it does not fully reproduce the 2020 COVID dip). It forecasts the underlying trend, not anomalies.

---

## API

| Endpoint | Description |
|---|---|
| `GET /countries` | Available countries + categories (drives the dropdowns). |
| `GET /emissions?country=X&category=Y` | Historical time series. `category` optional; `total` sums all sources. |
| `GET /predict?country=X&category=Y&horizon=N` | Forecast N years ahead using the PyTorch model. |

Interactive docs at `http://127.0.0.1:8000/docs` when the server is running.

---

## Running locally

**Prerequisites:** Python 3.10+ and Node.js 18+.

### 1. Backend + data + model

```bash
# from the project root
pip install -r requirements.txt

python load_data.py       # download data + build co2.db
python train_model.py     # train the model (saves co2_model.pt)
python -m uvicorn main:app --reload   # serve the API on :8000
```

### 2. Frontend (in a second terminal)

```bash
cd frontend
npm install
npm run dev               # serve the dashboard on :3000
```

Open **http://localhost:3000**.

---

## Built in phases

1. **Data + SQL** — ETL loader into a normalized SQLite schema.
2. **Backend API** — FastAPI endpoints (shipped with a placeholder forecast first, so the API contract was stable before the model existed).
3. **ML model** — PyTorch forecaster, trained and backtested offline.
4. **Frontend** — Next.js + Recharts dashboard.
