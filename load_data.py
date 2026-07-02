"""
load_data.py — Phase 1: download + clean OWID CO2 data, load into SQLite.

What this script does, end to end:
  1. Downloads the Our World in Data CO2 CSV (once; caches it in ./data).
  2. Filters it down to our subset: a handful of countries + "World",
     years 1950-present, and the 5 fuel-source emission columns.
  3. Reshapes the data from "wide" (one column per fuel) to "long"
     (one row per country/year/category) — the shape our schema wants.
  4. Creates two tables (countries, emissions_by_category) and inserts.

Run it with:  python load_data.py
Re-running is safe: it rebuilds the tables from scratch each time.
"""

import os
import sqlite3

import pandas as pd
import requests

# --- Configuration -----------------------------------------------------------

# OWID publishes this CSV publicly and keeps it updated. We cache it locally.
CSV_URL = "https://nyc3.digitaloceanspaces.com/owid-public/data/co2/owid-co2-data.csv"

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
CSV_PATH = os.path.join(DATA_DIR, "owid-co2-data.csv")
DB_PATH = os.path.join(os.path.dirname(__file__), "co2.db")

# The countries we care about. Names must match OWID's spelling exactly.
COUNTRIES = [
    "United States",
    "China",
    "India",
    "Germany",
    "United Kingdom",
    "Brazil",
    "Russia",
    "World",
]

START_YEAR = 1950

# Map OWID's wide column names -> our short category labels.
CATEGORY_COLUMNS = {
    "coal_co2": "coal",
    "oil_co2": "oil",
    "gas_co2": "gas",
    "cement_co2": "cement",
    "flaring_co2": "flaring",
}


# --- Step 1: get the raw CSV -------------------------------------------------

def download_csv():
    """Download the OWID CSV to ./data if we don't already have it."""
    os.makedirs(DATA_DIR, exist_ok=True)
    if os.path.exists(CSV_PATH):
        print(f"[cache] Using existing CSV at {CSV_PATH}")
        return
    print(f"[download] Fetching CO2 dataset from OWID...")
    resp = requests.get(CSV_URL, timeout=120)
    resp.raise_for_status()
    with open(CSV_PATH, "wb") as f:
        f.write(resp.content)
    print(f"[download] Saved to {CSV_PATH} ({len(resp.content) / 1e6:.1f} MB)")


# --- Step 2 & 3: clean + reshape ---------------------------------------------

def build_long_dataframe():
    """Return a tidy DataFrame: one row per (country, iso_code, year, category, value)."""
    # We only read the columns we need — keeps memory low on a big file.
    cols = ["country", "iso_code", "year"] + list(CATEGORY_COLUMNS.keys())
    df = pd.read_csv(CSV_PATH, usecols=cols)

    # Filter to our countries and year range.
    df = df[df["country"].isin(COUNTRIES)]
    df = df[df["year"] >= START_YEAR]

    # Wide -> long: turn the 5 fuel columns into (category, value) rows.
    long_df = df.melt(
        id_vars=["country", "iso_code", "year"],
        value_vars=list(CATEGORY_COLUMNS.keys()),
        var_name="category",
        value_name="value",
    )

    # Rename the raw column names to our short labels (coal_co2 -> coal, etc.).
    long_df["category"] = long_df["category"].map(CATEGORY_COLUMNS)

    # Drop rows with no measurement (OWID leaves gaps as NaN).
    long_df = long_df.dropna(subset=["value"])

    print(f"[clean] {len(long_df):,} category rows across "
          f"{long_df['country'].nunique()} countries, "
          f"years {long_df['year'].min()}-{long_df['year'].max()}")
    return long_df


# --- Step 4: load into SQLite ------------------------------------------------

def create_schema(conn):
    """Create the two tables from scratch (drops existing ones first)."""
    conn.executescript(
        """
        DROP TABLE IF EXISTS emissions_by_category;
        DROP TABLE IF EXISTS countries;

        CREATE TABLE countries (
            id       INTEGER PRIMARY KEY AUTOINCREMENT,
            name     TEXT UNIQUE NOT NULL,
            iso_code TEXT
        );

        CREATE TABLE emissions_by_category (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            country_id INTEGER NOT NULL REFERENCES countries(id),
            year       INTEGER NOT NULL,
            category   TEXT NOT NULL,
            value      REAL,
            UNIQUE (country_id, year, category)
        );

        -- The exact filter the API will query by.
        CREATE INDEX idx_emissions_lookup
            ON emissions_by_category (country_id, category, year);
        """
    )


def load(conn, long_df):
    """Insert countries, then emissions rows keyed to their country_id."""
    # Insert countries (one row each) and remember the assigned ids.
    countries = (
        long_df[["country", "iso_code"]]
        .drop_duplicates()
        .sort_values("country")
    )
    name_to_id = {}
    for _, row in countries.iterrows():
        iso = row["iso_code"] if pd.notna(row["iso_code"]) else None
        cur = conn.execute(
            "INSERT INTO countries (name, iso_code) VALUES (?, ?)",
            (row["country"], iso),
        )
        name_to_id[row["country"]] = cur.lastrowid

    # Insert emissions rows, mapping country name -> country_id.
    rows = [
        (name_to_id[r["country"]], int(r["year"]), r["category"], float(r["value"]))
        for _, r in long_df.iterrows()
    ]
    conn.executemany(
        "INSERT INTO emissions_by_category (country_id, year, category, value) "
        "VALUES (?, ?, ?, ?)",
        rows,
    )
    conn.commit()
    print(f"[load] Inserted {len(name_to_id)} countries and {len(rows):,} emission rows")


# --- Sanity check ------------------------------------------------------------

def sanity_check(conn):
    """Print a quick query so you can confirm the data looks right."""
    print("\n--- Sanity check: US emissions by category, 2020 ---")
    q = """
        SELECT c.name, e.year, e.category, ROUND(e.value, 1) AS mt_co2
        FROM emissions_by_category e
        JOIN countries c ON c.id = e.country_id
        WHERE c.name = 'United States' AND e.year = 2020
        ORDER BY mt_co2 DESC;
    """
    for row in conn.execute(q):
        print(f"  {row[0]:<15} {row[1]}  {row[2]:<8} {row[3]:>8} Mt CO2")


def main():
    download_csv()
    long_df = build_long_dataframe()
    conn = sqlite3.connect(DB_PATH)
    try:
        create_schema(conn)
        load(conn, long_df)
        sanity_check(conn)
    finally:
        conn.close()
    print(f"\n[done] Database written to {DB_PATH}")


if __name__ == "__main__":
    main()
