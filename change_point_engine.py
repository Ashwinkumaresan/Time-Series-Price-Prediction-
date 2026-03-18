import pandas as pd
import numpy as np
import sqlite3
import ruptures as rpt
from datetime import datetime

DB = "price_series.db"
TABLE = "prices"

OUTPUT_FILE = "cpd_results.csv"

# ---------------------------------------
# Load from SQLite
# ---------------------------------------
conn = sqlite3.connect(DB)

df = pd.read_sql(f"SELECT * FROM {TABLE}", conn)
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values(["url", "date"])

conn.close()

# ---------------------------------------
# Function to detect CPD for one product
# ---------------------------------------
def detect_change_points(series, penalty=10):
    """
    series → price array
    Returns list of indices representing change-points
    """
    if len(series) < 4:
        return []  # cannot detect CP with small data

    algo = rpt.Pelt(model="rbf").fit(series.values)
    try:
        result = algo.predict(pen=penalty)
    except Exception:
        return []
    return result[:-1]  # remove final boundary


# ---------------------------------------
# Process each product
# ---------------------------------------
rows = []

print("\n🔍 Running CPD on all products...\n")

for url, g in df.groupby("url"):
    g = g.sort_values("date").reset_index(drop=True)

    prices = g["price"]

    # Detect change-points
    change_points = detect_change_points(prices)

    # Compute summary metrics
    num_cps = len(change_points)

    # Detect discount windows (significant drops)
    discount_flags = []
    for cp in change_points:
        if cp == 0: 
            continue
        prev_price = prices.iloc[cp - 1]
        new_price = prices.iloc[cp]
        if new_price < prev_price:   # price drop
            discount_flags.append(cp)

    # Store results
    rows.append({
        "url": url,
        "total_days": len(g),
        "cp_indices": change_points,
        "num_change_points": num_cps,
        "discount_change_points": discount_flags,
        "has_discount_window": len(discount_flags) > 0,
        "first_date": g["date"].iloc[0],
        "last_date": g["date"].iloc[-1],
        "last_price": g["price"].iloc[-1]
    })

# ---------------------------------------
# Save final results
# ---------------------------------------
out_df = pd.DataFrame(rows)
out_df.to_csv(OUTPUT_FILE, index=False)

print("====================================")
print("✅ CPD Analysis Completed")
print("📁 Saved:", OUTPUT_FILE)
print("====================================")
