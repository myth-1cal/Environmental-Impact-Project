"""
main.py — Phase 2: FastAPI backend over the SQLite CO2 database.

Endpoints:
  GET /countries                       -> lists countries + categories (for dropdowns)
  GET /emissions?country=X&category=Y  -> historical time series
  GET /predict?country=X&category=Y    -> forecast for the next N years

Run it with:  uvicorn main:app --reload
Then open:    http://127.0.0.1:8000/docs   (interactive API docs)

NOTE: /predict currently uses a simple linear-trend placeholder. In Phase 3
we swap its internals for the trained PyTorch model — the response shape
stays the same, so the frontend won't need to change.
"""

import json
import os
import sqlite3

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

# Reuse the model definition + rollout logic from the training script so the
# API and training stay in sync (no duplicated forecasting code).
from train_model import Forecaster, forecast as run_forecast

DB_PATH = os.path.join(os.path.dirname(__file__), "co2.db")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "co2_model.pt")
META_PATH = os.path.join(os.path.dirname(__file__), "model_meta.json")
# Raw categories as stored in the database.
CATEGORIES = ["coal", "oil", "gas", "cement", "flaring"]

# What the UI shows. "other" lumps the two small process sources together.
# Each display category maps to the raw DB categories it sums over.
CATEGORY_GROUPS = {
    "coal": ["coal"],
    "oil": ["oil"],
    "gas": ["gas"],
    "other": ["cement", "flaring"],
}
DISPLAY_CATEGORIES = list(CATEGORY_GROUPS.keys())

# Reverse lookup: raw DB category -> the display category it rolls up into.
RAW_TO_DISPLAY = {raw: disp for disp, raws in CATEGORY_GROUPS.items() for raw in raws}


def load_model():
    """Load trained weights + metadata once at startup. Returns (None, None) if
    the model hasn't been trained yet, so the API still boots."""
    if not (os.path.exists(MODEL_PATH) and os.path.exists(META_PATH)):
        return None, None
    with open(META_PATH) as f:
        meta = json.load(f)
    model = Forecaster(window=meta["window"], hidden=meta["hidden"])
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()
    return model, meta


MODEL, META = load_model()

app = FastAPI(title="CO2 Impact Predictor API")

# Allow the Next.js dev server (Phase 4) to call this API from the browser.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_methods=["GET"],
    allow_headers=["*"],
)


def get_conn():
    """Open a SQLite connection with dict-like row access."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def resolve_country_id(conn, country):
    """Look up a country's id, or raise 404 if we don't have it."""
    row = conn.execute(
        "SELECT id FROM countries WHERE name = ?", (country,)
    ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail=f"Unknown country: {country!r}")
    return row["id"]


def validate_category(category, allow_total=False):
    """Reject categories we don't have (returns None means 'all categories')."""
    allowed = DISPLAY_CATEGORIES + (["total"] if allow_total else [])
    if category is not None and category not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown category: {category!r}. Valid: {allowed}",
        )


@app.get("/")
def health():
    """Simple health check."""
    return {"status": "ok", "message": "CO2 Impact Predictor API"}


@app.get("/countries")
def list_countries():
    """Return the available countries and categories — feeds the UI dropdowns."""
    conn = get_conn()
    try:
        names = [r["name"] for r in conn.execute(
            "SELECT name FROM countries ORDER BY name"
        )]
    finally:
        conn.close()
    return {"countries": names, "categories": DISPLAY_CATEGORIES}


@app.get("/emissions")
def get_emissions(
    country: str = Query(..., description="Country name, e.g. 'United States'"),
    category: str | None = Query(None, description="coal/oil/gas/cement/flaring, 'total' for the sum, or omit for all"),
):
    """Historical emissions time series for a country (optionally one category)."""
    validate_category(category, allow_total=True)
    conn = get_conn()
    try:
        country_id = resolve_country_id(conn, country)
        if category == "total":
            # Sum all categories per year -> the country's total fossil CO2.
            rows = conn.execute(
                "SELECT year, SUM(value) AS value FROM emissions_by_category "
                "WHERE country_id = ? GROUP BY year ORDER BY year",
                (country_id,),
            ).fetchall()
            data = [{"year": r["year"], "value": r["value"]} for r in rows]
        elif category:
            # Sum over the raw categories this display category covers
            # (one for coal/oil/gas, two for "other").
            members = CATEGORY_GROUPS[category]
            placeholders = ",".join("?" * len(members))
            rows = conn.execute(
                f"SELECT year, SUM(value) AS value FROM emissions_by_category "
                f"WHERE country_id = ? AND category IN ({placeholders}) "
                f"GROUP BY year ORDER BY year",
                (country_id, *members),
            ).fetchall()
            data = [{"year": r["year"], "value": r["value"]} for r in rows]
        else:
            # No category -> return the display-category breakdown (for the pie).
            rows = conn.execute(
                "SELECT year, category, value FROM emissions_by_category "
                "WHERE country_id = ? ORDER BY year",
                (country_id,),
            ).fetchall()
            # Roll raw categories up into display categories, summing per year.
            agg: dict[tuple[int, str], float] = {}
            for r in rows:
                key = (r["year"], RAW_TO_DISPLAY[r["category"]])
                agg[key] = agg.get(key, 0.0) + r["value"]
            data = [
                {"year": year, "category": disp, "value": value}
                for (year, disp), value in sorted(agg.items())
            ]
    finally:
        conn.close()
    return {"country": country, "category": category, "data": data}


def forecast_one(conn, country_id, country, category, horizon):
    """
    Forecast one country+category. Returns {year: value} for the future years,
    or None if we can't (no trained scaler / too little history).
    """
    scaler = META["scalers"].get(f"{country}||{category}")
    if scaler is None:
        return None
    rows = conn.execute(
        "SELECT year, value FROM emissions_by_category "
        "WHERE country_id = ? AND category = ? ORDER BY year",
        (country_id, category),
    ).fetchall()
    # Need WINDOW+1 recent points to form the first window of changes.
    if len(rows) < META["window"] + 1:
        return None

    years = [r["year"] for r in rows]
    values = np.array([r["value"] for r in rows], dtype=float)
    preds = run_forecast(MODEL, values, scaler["mean"], scaler["std"], horizon)

    last_year = int(years[-1])
    return {last_year + 1 + i: float(p) for i, p in enumerate(preds)}


@app.get("/predict")
def predict(
    country: str = Query(..., description="Country name, e.g. 'United States'"),
    category: str = Query(..., description="coal/oil/gas/cement/flaring, or 'total' for the sum"),
    horizon: int = Query(10, ge=1, le=30, description="Years to forecast ahead"),
):
    """
    Forecast the next `horizon` years for one country+category using the
    trained PyTorch model (loaded once at startup). category='total' forecasts
    each fuel source and sums them year-by-year.
    """
    validate_category(category, allow_total=True)
    if MODEL is None:
        raise HTTPException(
            status_code=503,
            detail="Model not trained yet. Run: python train_model.py",
        )

    # Which raw categories to forecast and sum: all of them for "total",
    # otherwise the raw members of the chosen display category.
    members = CATEGORIES if category == "total" else CATEGORY_GROUPS[category]

    conn = get_conn()
    try:
        country_id = resolve_country_id(conn, country)
        # Forecast each raw member and sum them, aligned by year.
        forecast: dict[int, float] = {}
        for cat in members:
            cat_pred = forecast_one(conn, country_id, country, cat, horizon)
            if cat_pred is None:
                continue
            for year, value in cat_pred.items():
                forecast[year] = forecast.get(year, 0.0) + value
    finally:
        conn.close()

    if not forecast:
        raise HTTPException(
            status_code=404,
            detail=f"Not enough data to forecast {country}/{category}",
        )

    predictions = [
        {"year": year, "value": round(forecast[year], 2)}
        for year in sorted(forecast)
    ]
    return {
        "country": country,
        "category": category,
        "horizon": horizon,
        "method": "pytorch",
        "predictions": predictions,
    }
