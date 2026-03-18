#!/usr/bin/env python3
"""
etl_clean_store.py

ETL / Cleaning + Time-series registry for amazon_price_history.csv

Outputs:
- amazon_cleaned.csv       (cleaned latest full CSV snapshot)
- rejected_rows.csv        (rows dropped because of missing key fields)
- price_series.db          (sqlite DB with table `prices`)
- etl_report.json          (summary report)
"""

import pandas as pd
import numpy as np
import sqlite3
import re
import os
import json
from datetime import datetime

RAW_CSV = "amazon_price_history.csv"
CLEAN_CSV = "amazon_cleaned.csv"
REJECTED_CSV = "rejected_rows.csv"
SQLITE_DB = "price_series.db"
TABLE_NAME = "prices"

# --------------------------------------------------
# URL FIX
# --------------------------------------------------
def fix_url(u: str) -> str:
    if pd.isna(u):
        return u
    s = str(u).strip()
    # fix truncated https://ww
    s = re.sub(r"^https?://ww(?=[^w])", "https://www", s)
    # ensure scheme exists
    if s.startswith("www."):
        s = "https://" + s
    # drop query params
    s = s.split("?")[0].split("#")[0]
    return s

# --------------------------------------------------
# CLEAN PRICE
# --------------------------------------------------
def clean_price(p):
    if pd.isna(p):
        return np.nan
    s = str(p)
    s = s.replace("\u20B9", "").replace("â‚¹", "").replace("₹", "")
    s = re.sub(r"[^\d\.]", "", s)
    if s == "" or s == ".":
        return np.nan
    try:
        return float(s)
    except:
        return np.nan

# --------------------------------------------------
# CLEAN RATING
# --------------------------------------------------
def clean_rating(r):
    if pd.isna(r):
        return np.nan
    s = str(r)
    m = re.search(r"(\d+(\.\d+)?)", s)
    if m:
        try:
            return float(m.group(1))
        except:
            return np.nan
    return np.nan

# --------------------------------------------------
# CLEAN REVIEWS
# --------------------------------------------------
def clean_reviews(rv):
    if pd.isna(rv):
        return np.nan
    s = str(rv)
    s = re.sub(r"[^\d]", "", s)
    return int(s) if s.isdigit() else np.nan

# --------------------------------------------------
def load_raw(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Raw CSV not found: {path}")
    return pd.read_csv(path, dtype=str)

# --------------------------------------------------
def main():
    print("▶ ETL start:", datetime.now().isoformat())
    df = load_raw(RAW_CSV)

    df.columns = [c.strip() for c in df.columns]

    # expected columns check (soft)
    expected = {"date","url","title","price_raw","price","rating_raw","reviews_raw"}
    missing = expected - set(df.columns)
    if missing:
        print("⚠ Missing columns but continuing:", missing)

    df_orig = df.copy()

    # date parsing
    df["date_parsed"] = pd.to_datetime(df.get("date"), errors="coerce")

    # URL + title cleaning
    df["url_clean"] = df.get("url").apply(fix_url)
    df["title_clean"] = df.get("title").fillna("").astype(str).str.strip()

    # Price cleanup
    df["price_num"] = pd.to_numeric(df.get("price"), errors="coerce")
    mask_np = df["price_num"].isna()
    if "price_raw" in df.columns:
        df.loc[mask_np, "price_num"] = df["price_raw"].apply(clean_price)

    # Rating + review cleaning
    df["rating_num"] = df.get("rating_raw").apply(clean_rating) if "rating_raw" in df.columns else np.nan
    df["reviews_num"] = df.get("reviews_raw").apply(clean_reviews) if "reviews_raw" in df.columns else np.nan

    # Build cleaned DataFrame
    cleaned = pd.DataFrame({
        "date": df["date_parsed"],
        "url": df["url_clean"],
        "title": df["title_clean"],
        "price_raw": df.get("price_raw"),
        "price": df["price_num"],
        "rating": df["rating_num"],
        "reviews": df["reviews_num"],
        "etl_ts": datetime.now().isoformat()   # FIXED: ensure string, NOT Timestamp
    })

    # Reject rows missing core fields
    rejected = cleaned[
        cleaned["date"].isna() |
        cleaned["url"].isna() |
        cleaned["price"].isna()
    ].copy()

    accepted = cleaned.drop(rejected.index).copy()

    # Deduplicate by url+date
    accepted = accepted.sort_values(["url","date"])
    accepted = accepted.drop_duplicates(subset=["url","date"], keep="last")

    # Save rejected
    if not rejected.empty:
        rejected.to_csv(REJECTED_CSV, index=False)
        print(f"⚠ Rejected rows saved: {REJECTED_CSV} (count: {len(rejected)})")

    # Save cleaned CSV
    accepted.to_csv(CLEAN_CSV, index=False)
    print(f"✅ Cleaned CSV saved: {CLEAN_CSV}, rows: {len(accepted)}")

    # Insert into SQLite DB
    conn = sqlite3.connect(SQLITE_DB)
    cur = conn.cursor()

    cur.execute(f"""
    CREATE TABLE IF NOT EXISTS {TABLE_NAME} (
        date TEXT,
        url TEXT,
        title TEXT,
        price_raw TEXT,
        price REAL,
        rating REAL,
        reviews INTEGER,
        etl_ts TEXT,
        PRIMARY KEY (url, date)
    )
    """)

    # Prepare data for DB
    rows_df = accepted.copy()
    rows_df["date"] = rows_df["date"].dt.strftime("%Y-%m-%d")
    rows_df["etl_ts"] = rows_df["etl_ts"].astype(str)

    rows = [tuple(x) for x in rows_df[["date","url","title","price_raw","price","rating","reviews","etl_ts"]].to_numpy()]

    insert_sql = f"""
    INSERT INTO {TABLE_NAME} (date,url,title,price_raw,price,rating,reviews,etl_ts)
    VALUES (?,?,?,?,?,?,?,?)
    ON CONFLICT(url,date) DO UPDATE SET
        title=excluded.title,
        price_raw=excluded.price_raw,
        price=excluded.price,
        rating=excluded.rating,
        reviews=excluded.reviews,
        etl_ts=excluded.etl_ts
    """

    cur.executemany(insert_sql, rows)
    conn.commit()

    cur.execute(f"SELECT COUNT(*) FROM {TABLE_NAME}")
    total_rows_db = cur.fetchone()[0]

    # Create ETL Report
    report = {
        "run_ts": datetime.now().isoformat(),
        "accepted_rows": len(accepted),
        "rejected_rows": len(rejected),
        "unique_products_today": int(accepted["url"].nunique()),
        "db_total_rows": int(total_rows_db),
        "min_date": str(accepted["date"].min()) if not accepted.empty else None,
        "max_date": str(accepted["date"].max()) if not accepted.empty else None
    }

    with open("etl_report.json", "w") as fh:
        json.dump(report, fh, indent=2)

    print("✅ ETL report saved: etl_report.json")
    print("DB total rows:", total_rows_db)

    conn.close()
    print("▶ ETL finished:", datetime.now().isoformat())


if __name__ == "__main__":
    main()
