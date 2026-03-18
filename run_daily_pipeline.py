#!/usr/bin/env python3
"""
run_daily_pipeline.py
-----------------------------------------
MASTER PIPELINE FOR DAILY DYNAMIC PRICING

This script automatically runs:

1. Scraper (Selenium/Requests)
2. ETL Cleaner + SQLite Loader
3. Change-Point Detection (CPD)
4. Pattern Classification + Metrics
5. ML Price Prediction Model (CatBoost)
6. Elasticity Engine (simulate mode)
7. Bandit Pricing Simulation (optional)

Outputs updated CSVs and models.

Run:
    python run_daily_pipeline.py
-----------------------------------------
"""

import os
import subprocess
from datetime import datetime
import time


# --------------------------------------
# Helper: run any python script safely
# --------------------------------------
def run_step(name, command):
    print("\n" + "="*60)
    print(f"▶ STEP: {name}")
    print("="*60)
    print(f"Running: {command}\n")

    start = time.time()
    result = subprocess.run(command, shell=True)

    end = time.time()
    duration = round(end - start, 2)

    if result.returncode == 0:
        print(f"✅ {name} completed successfully in {duration} sec\n")
    else:
        print(f"❌ ERROR in {name} (exit code {result.returncode})\n")
        raise SystemExit(f"Pipeline stopped due to failure in: {name}")


# --------------------------------------
# Main Pipeline Execution
# --------------------------------------
def main():

    print("\n" + "="*80)
    print("🚀 DAILY DYNAMIC PRICING PIPELINE STARTED")
    print("📅 Date:", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    print("="*80 + "\n")

    # ensure working directory is correct
    cwd = os.getcwd()
    print("Working Directory:", cwd)

    # 1. SCRAPER (selenium or requests)
    if os.path.exists("amazon_scraper_selenium.py"):
        run_step("Daily Scraper (Selenium)", "python amazon_scraper_selenium.py")
    elif os.path.exists("amazon_scraper_list.py"):
        run_step("Daily Scraper (Requests)", "python amazon_scraper_list.py daily")
    else:
        print("⚠ No scraper file found! Skipping scraping step.")

    # 2. ETL CLEAN + DB LOAD
    run_step("ETL Clean + Store", "python etl_clean_store.py")

    # 3. CHANGE-POINT DETECTION
    run_step("Change Point Detection", "python change_point_engine.py")

    # 4. PATTERN MINING + CLASSIFICATION
    run_step("Pattern Classification", "python pattern_classification.py")

    # 5. ML PRICE PREDICTION MODEL
    run_step("Train ML Price Prediction Model", "python train_price_model.py")

    # 6. ELASTICITY ESTIMATION (simulate mode)
    run_step(
        "Elasticity Estimation (Simulated)",
        "python elasticity_engine.py --mode simulate --input amazon_cleaned.csv"
    )

    # 7. BANDIT PRICING (optional but recommended)
    if os.path.exists("predictions.csv") and os.path.exists("models/simulated_elasticity_summary.csv"):
        run_step(
            "Bandit Pricing Simulation",
            "python bandit_pricing_agent.py --mode simulate_from_preds --predictions predictions.csv "
            "--elasticity models/simulated_elasticity_summary.csv --n_rounds 500"
        )
    else:
        print("⚠ Skipping bandit simulation — required files missing.")

    print("\n" + "="*80)
    print("🎉 DAILY DYNAMIC PRICING PIPELINE COMPLETED SUCCESSFULLY")
    print("📁 All outputs updated (CSV, models, metrics)")
    print("📊 Ready for dashboard visualization")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
