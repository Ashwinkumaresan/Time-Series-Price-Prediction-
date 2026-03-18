#!/usr/bin/env python3
"""
pattern_classification.py

Step 3 — Pattern Classification Engine

Inputs:
- price_series.db (SQLite table `prices`)
- cpd_results.csv (optional, output from change_point_engine.py)

Outputs:
- pattern_labels.csv    (one row per product, label + score)
- pattern_metrics.csv   (detailed numeric metrics per product)
- prints top-level summary

Run:
python pattern_classification.py
"""

import sqlite3
import pandas as pd
import numpy as np
from datetime import datetime
import ast
import os

# -----------------------------
# Config / thresholds / weights
# -----------------------------
DB_FILE = "price_series.db"
TABLE = "prices"
CPD_FILE = "cpd_results.csv"   # optional
OUT_LABELS = "pattern_labels.csv"
OUT_METRICS = "pattern_metrics.csv"

# Volatility thresholds (these are heuristics; tune later)
VOL_LOW = 10.0
VOL_HIGH = 40.0

# Slope significance threshold (absolute change per day to be considered meaningful)
SLOPE_SMALL = 1e-6   # near zero
SLOPE_MED = 0.5      # currency units/day
SLOPE_HIGH = 5.0     # currency units/day

# Pattern score weights (tunable)
W_TREND = 0.4
W_VOL = 0.3
W_DISCOUNT = 0.2
W_SLOPE = 0.1

# -----------------------------
# Helpers
# -----------------------------
def load_prices_from_db(db_file=DB_FILE, table=TABLE):
    conn = sqlite3.connect(db_file)
    df = pd.read_sql(f"SELECT url, date, price FROM {table}", conn, parse_dates=["date"])
    conn.close()
    return df

def load_cpd(cpd_file=CPD_FILE):
    if not os.path.exists(cpd_file):
        return None
    df = pd.read_csv(cpd_file)
    # ensure cp_indices and discount_change_points are parsed as lists
    def safe_parse(x):
        try:
            return ast.literal_eval(x) if pd.notna(x) and x != "nan" else []
        except Exception:
            return []
    if "cp_indices" in df.columns:
        df["cp_indices_parsed"] = df["cp_indices"].apply(safe_parse)
    else:
        df["cp_indices_parsed"] = [[] for _ in range(len(df))]
    if "discount_change_points" in df.columns:
        df["discount_cp_parsed"] = df["discount_change_points"].apply(safe_parse)
    else:
        df["discount_cp_parsed"] = [[] for _ in range(len(df))]
    return df.set_index("url")

def volatility_bucket(v):
    if pd.isna(v):
        return "UNKNOWN"
    if v <= VOL_LOW:
        return "LOW"
    if v <= VOL_HIGH:
        return "MEDIUM"
    return "HIGH"

def slope_category(s):
    if s is None or pd.isna(s):
        return "UNKNOWN"
    a = abs(s)
    if a < SLOPE_MED:
        return "SMALL"
    if a < SLOPE_HIGH:
        return "MEDIUM"
    return "LARGE"

# -----------------------------
# Main processing
# -----------------------------
def main():
    print("▶ Pattern Classification start:", datetime.now().isoformat())

    # load price series
    df = load_prices_from_db()
    if df.empty:
        print("❌ No price records found in DB. Run ETL first.")
        return

    # load CPD if available
    cpd = load_cpd()

    rows_metrics = []
    rows_labels = []

    grouped = df.sort_values(["url","date"]).groupby("url")

    for url, g in grouped:
        g = g.sort_values("date").reset_index(drop=True)
        n_days = len(g)
        first_date = g.loc[0, "date"]
        last_date = g.loc[g.index[-1], "date"]
        first_price = float(g.loc[0, "price"])
        last_price = float(g.loc[g.index[-1], "price"])

        # basic metrics
        price_min = float(g["price"].min())
        price_max = float(g["price"].max())
        price_avg = float(g["price"].mean())
        price_range = float(price_max - price_min)
        unique_points = int(g["price"].nunique())

        # volatility (std dev)
        vol = float(g["price"].std(ddof=0)) if n_days >= 2 else np.nan

        # slope (currency units per day)
        if n_days >= 2:
            slope = float((last_price - first_price) / (n_days - 1))
        else:
            slope = np.nan

        # trend (UP / DOWN / STABLE)
        if n_days >= 2:
            if last_price > first_price:
                trend = "UP"
            elif last_price < first_price:
                trend = "DOWN"
            else:
                trend = "STABLE"
        else:
            trend = "WAIT"

        # volatility bucket
        vol_bucket = volatility_bucket(vol)

        # slope category
        slope_cat = slope_category(slope)

        # cp info (discount windows etc) from CPD file if available
        has_discount_window = False
        discount_points = []
        cp_indices = []
        if cpd is not None and url in cpd.index:
            try:
                cp_indices = cpd.at[url, "cp_indices_parsed"]
            except Exception:
                cp_indices = []
            try:
                discount_points = cpd.at[url, "discount_cp_parsed"]
                if isinstance(discount_points, (list, tuple)) and len(discount_points) > 0:
                    has_discount_window = True
            except Exception:
                discount_points = []
        else:
            cp_indices = []
            discount_points = []
            has_discount_window = False

        # suspicious oscillation detection:
        # If unique price points >=3 and vol is high, mark suspicious
        suspicious = False
        if (unique_points >= 3) and (not pd.isna(vol)) and (vol > VOL_HIGH*2):
            suspicious = True

        # Compose pattern score (normalized-ish)
        # trend_score: UP=+1, STABLE=0, DOWN=-1
        trend_val = 0
        if trend == "UP":
            trend_val = 1
        elif trend == "DOWN":
            trend_val = -1
        else:
            trend_val = 0

        # normalize vol to [0,1] using heuristic divisor (VOL_HIGH)
        vol_norm = 0.0 if pd.isna(vol) else min(1.0, vol / (VOL_HIGH*2))

        # slope_strength normalized by an arbitrary scale (SLOPE_HIGH)
        slope_strength = 0.0 if pd.isna(slope) else min(1.0, abs(slope) / (SLOPE_HIGH*2))

        discount_flag_val = 1.0 if has_discount_window else 0.0

        # pattern score range roughly [-1, +1] (trend part can push negative)
        raw_score = (W_TREND * trend_val) + (W_VOL * vol_norm) + (W_DISCOUNT * discount_flag_val) + (W_SLOPE * slope_strength)
        # normalize to 0..100 for readability
        pattern_score = (raw_score + 1.0) / 2.0 * 100.0  # map [-1,1] -> [0,100]

        # Final pattern label decision rules (priority order)
        label = "UNKNOWN"
        if has_discount_window:
            label = "DISCOUNT_WINDOW"
        elif suspicious:
            label = "SUSPICIOUS_VOLATILE"
        elif vol_bucket == "HIGH":
            label = "VOLATILE"
        elif trend == "UP" and slope_cat in ("MEDIUM","LARGE"):
            label = "UP_TREND"
        elif trend == "DOWN" and slope_cat in ("MEDIUM","LARGE"):
            label = "DOWN_TREND"
        elif trend == "STABLE" and vol_bucket == "LOW":
            label = "STABLE"
        elif trend == "WAIT":
            label = "WAIT"
        else:
            # fallback classification
            if vol_bucket == "LOW":
                label = "STABLE"
            elif vol_bucket == "MEDIUM":
                label = "FLATTENING"
            else:
                label = "VOLATILE"

        # append metric row
        rows_metrics.append({
            "url": url,
            "total_days": n_days,
            "first_date": first_date,
            "last_date": last_date,
            "first_price": first_price,
            "last_price": last_price,
            "price_min": price_min,
            "price_max": price_max,
            "price_avg": price_avg,
            "price_range": price_range,
            "unique_price_points": unique_points,
            "volatility": vol,
            "volatility_bucket": vol_bucket,
            "slope": slope,
            "slope_category": slope_cat,
            "cp_indices": cp_indices,
            "discount_points": discount_points,
            "has_discount_window": has_discount_window,
            "suspicious": suspicious,
            "pattern_score": round(pattern_score, 3)
        })

        # append label row
        rows_labels.append({
            "url": url,
            "label": label,
            "pattern_score": round(pattern_score, 3),
            "trend": trend,
            "volatility_bucket": vol_bucket,
            "slope_category": slope_cat,
            "has_discount_window": has_discount_window,
            "suspicious": suspicious,
            "last_price": last_price,
            "total_days": n_days
        })

    # Save outputs
    pd.DataFrame(rows_metrics).to_csv(OUT_METRICS, index=False)
    pd.DataFrame(rows_labels).to_csv(OUT_LABELS, index=False)

    # Print summary
    labels_df = pd.DataFrame(rows_labels)
    print("====================================")
    print("✅ Pattern Classification Completed")
    print("Summary (top labels count):")
    print(labels_df["label"].value_counts().head(10))
    print(f"Saved: {OUT_LABELS}")
    print(f"Saved: {OUT_METRICS}")
    print("====================================")

if __name__ == "__main__":
    main()
