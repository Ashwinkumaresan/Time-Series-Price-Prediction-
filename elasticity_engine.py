#!/usr/bin/env python3
"""
elasticity_engine.py

Two modes:
- observational : requires 'sales' (units sold) column in input CSV (panel data)
- simulate      : no sales available; produces simulated elasticity distributions
                 and safe price bands for A/B testing

Input CSV expected columns:
    date, url, category (optional), price, sales (optional), price_clipped (optional)

Outputs:
 - models/elasticity_by_product.csv
 - models/elasticity_by_category.csv
 - models/revenue_optimal_prices.csv
 - models/simulated_elasticity_samples.csv (simulate mode)
"""

import os
import argparse
from datetime import datetime
import math
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from tqdm import tqdm
import statsmodels.api as sm
from scipy.optimize import minimize_scalar
from scipy import stats

os.makedirs("models", exist_ok=True)

# ---------------------------
# Helpers
# ---------------------------
def safe_read(path):
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return pd.read_csv(path, parse_dates=["date"] if "date" in pd.read_csv(path, nrows=0).columns else None)

def log_safe(x):
    x = np.asarray(x)
    x = np.where(x <= 0, np.nan, x)
    return np.log(x)

def fit_log_log(y, x, add_const=True):
    """
    Fit log(y) = a + b * log(x)  -> elasticity = b
    Uses OLS on valid non-null log pairs.
    Returns (b, stderr, pvalue, nobs, model)
    """
    lx = log_safe(x)
    ly = log_safe(y)
    valid = (~np.isnan(lx)) & (~np.isnan(ly))
    if valid.sum() < 5:  # need at least 5 observations
        return None
    X = lx[valid]
    Y = ly[valid]
    if add_const:
        Xc = sm.add_constant(X)
    else:
        Xc = X
    model = sm.OLS(Y, Xc).fit()
    if add_const:
        b = model.params[1]
        se = model.bse[1]
        pval = model.pvalues[1]
    else:
        b = model.params[0]
        se = model.bse[0]
        pval = model.pvalues[0]
    return {
        "elasticity": float(b),
        "stderr": float(se),
        "pvalue": float(pval),
        "n": int(valid.sum()),
        "model": model
    }

def revenue_from_elasticity(current_price, current_demand, elasticity, price):
    """
    Simple constant-elasticity demand: D(p) = D0 * (p / p0)^elasticity
    Revenue R(p) = p * D(p)
    """
    # avoid zeros
    if current_price <= 0 or current_demand <= 0:
        return 0.0
    return price * current_demand * (price / current_price) ** elasticity

def find_revenue_optimal_price(current_price, current_demand, elasticity, bounds=(0.2, 3.0)):
    """
    maximize revenue wrt price multiplier m where price = m * current_price
    bounds given as multiplicative factors relative to current price.
    Returns optimal (opt_price, opt_revenue, multiplier)
    """
    def neg_revenue(m):
        p = current_price * m
        return -revenue_from_elasticity(current_price, current_demand, elasticity, p)
    # scalar minimization over multiplier
    res = minimize_scalar(neg_revenue, bounds=bounds, method="bounded")
    if not res.success:
        return None
    m = float(res.x)
    p_opt = current_price * m
    r_opt = -res.fun
    return {"opt_price": float(p_opt), "opt_revenue": float(r_opt), "multiplier": float(m)}

# ---------------------------
# Observational mode: estimate elasticity per product and pooled by category
# ---------------------------
def observational_mode(df):
    # require columns: url, date, price, sales
    if "sales" not in df.columns:
        raise ValueError("observational mode requires a 'sales' column with units sold per day")

    results = []
    # per-product elasticity fits
    for url, g in tqdm(df.groupby("url"), desc="Fitting per-product"):
        # drop 0/negative sales and price rows
        g2 = g[(g["sales"] > 0) & (g["price"] > 0)].sort_values("date")
        if len(g2) < 5:
            continue
        fit = fit_log_log(g2["sales"].values, g2["price"].values)
        if fit is None:
            continue
        cur_price = float(g2["price"].iloc[-1])
        cur_d = float(g2["sales"].iloc[-1])
        opt = find_revenue_optimal_price(cur_price, cur_d, fit["elasticity"], bounds=(0.5, 1.5))
        results.append({
            "url": url,
            "n_obs": fit["n"],
            "elasticity": fit["elasticity"],
            "stderr": fit["stderr"],
            "pvalue": fit["pvalue"],
            "current_price": cur_price,
            "current_demand": cur_d,
            "opt_price": opt["opt_price"] if opt else np.nan,
            "opt_revenue": opt["opt_revenue"] if opt else np.nan,
            "opt_multiplier": opt["multiplier"] if opt else np.nan
        })
    res_df = pd.DataFrame(results)
    res_df.to_csv("models/elasticity_by_product.csv", index=False)
    print("Saved: models/elasticity_by_product.csv")

    # pooled category regressions to regularize per-product estimates
    if "category" in df.columns:
        cat_results = []
        for cat, g in tqdm(df.groupby("category"), desc="Fitting per-category"):
            g2 = g[(g["sales"] > 0) & (g["price"] > 0)].sort_values("date")
            if len(g2) < 20:
                continue
            fit = fit_log_log(g2["sales"].values, g2["price"].values)
            if fit is None:
                continue
            cur_price = float(g2["price"].iloc[-1])
            cur_d = float(g2["sales"].iloc[-1])
            opt = find_revenue_optimal_price(cur_price, cur_d, fit["elasticity"], bounds=(0.5,1.5))
            cat_results.append({
                "category": cat,
                "n_obs": fit["n"],
                "elasticity": fit["elasticity"],
                "stderr": fit["stderr"],
                "pvalue": fit["pvalue"],
                "current_price": cur_price,
                "current_demand": cur_d,
                "opt_price": opt["opt_price"] if opt else np.nan,
                "opt_revenue": opt["opt_revenue"] if opt else np.nan,
                "opt_multiplier": opt["multiplier"] if opt else np.nan
            })
        pd.DataFrame(cat_results).to_csv("models/elasticity_by_category.csv", index=False)
        print("Saved: models/elasticity_by_category.csv")
    else:
        print("No 'category' column found; skipped per-category pooled regression.")

    # Join per-product with category elasticities as fallback
    if os.path.exists("models/elasticity_by_product.csv"):
        ep = pd.read_csv("models/elasticity_by_product.csv")
        if "category" in df.columns:
            # attach category to products
            url_to_cat = df.groupby("url")["category"].last().to_dict()
            ep["category"] = ep["url"].map(url_to_cat)
        ep.to_csv("models/elasticity_by_product_with_cat.csv", index=False)
    return res_df

# ---------------------------
# Simulate mode: no sales available
# ---------------------------
def simulate_mode(df, n_samples=1000):
    """
    When 'sales' not available, we infer plausible elasticity by:
      - using pattern_metrics volatility to set prior variance
      - using price_range and slope to pick median elasticity by category
      - drawing samples from a prior distribution (normal) per product
    Output: simulated elasticity samples and recommended safe price bands.
    """

    # Create base signals
    # If pattern_metrics available, merge it to get pm_volatility, pm_price_range etc
    pm = None
    if os.path.exists("pattern_metrics.csv"):
        pm = pd.read_csv("pattern_metrics.csv")
        pm = pm.set_index("url")

    rows = []
    for url, g in tqdm(df.groupby("url"), desc="Simulating per-product"):
        g = g.sort_values("date")
        cur_price = float(g["price"].iloc[-1])
        # heuristics for prior elasticity:
        # - stable / low volatility -> near 0 (inelastic)
        # - volatile / large range -> more elastic negative
        if pm is not None and url in pm.index:
            pmeta = pm.loc[url]
            vol = float(pmeta.get("volatility", 0.0) or 0.0)
            price_range = float(pmeta.get("price_range", 0.0) or 0.0)
        else:
            # fallback heuristics from g price series
            vol = float(g["price"].std() or 0.0)
            price_range = float(g["price"].max() - g["price"].min())

        # build prior mean:
        # - default: -1 (unitary elasticity) for moderate volatility
        # - more volatile and larger ranges -> mean more negative (e.g., -1.2..-1.6)
        if price_range <= 0:
            mean_e = -0.1
            sd_e = 0.2
        else:
            # scale mean between -0.2 (very stable) to -1.6 (very volatile)
            mean_e = -0.2 - min(1.8, price_range / (cur_price + 1e-9)) * 1.0
            sd_e = 0.3 + vol / (cur_price + 1e-9)

        # clamp sensible bounds
        mean_e = max(-3.0, min(-0.05, mean_e))
        sd_e = max(0.05, min(1.0, sd_e))

        # draw samples
        samples = np.random.normal(loc=mean_e, scale=sd_e, size=n_samples)

        # recommended safe multiplier band:
        # compute revenue for multipliers from 0.7->1.3 using mean elasticity
        ms = np.linspace(0.7, 1.3, 61)
        rev = [revenue_from_elasticity(cur_price, 1.0, float(np.median(samples)), cur_price * m) for m in ms]
        opt_m = ms[int(np.argmax(rev))]
        opt_price = cur_price * opt_m

        rows.append({
            "url": url,
            "n_obs": len(g),
            "cur_price": cur_price,
            "mean_prior_elasticity": float(np.mean(samples)),
            "sd_prior_elasticity": float(np.std(samples)),
            "opt_multiplier_prior": float(opt_m),
            "opt_price_prior": float(opt_price),
            "samples_mean": float(np.mean(samples))
        })

        # Save samples per product optionally (store aggregated)
        # (Here we'll store a few sample values to disk later)
        if len(rows) % 200 == 0:
            pass

    sim_df = pd.DataFrame(rows)
    sim_df.to_csv("models/simulated_elasticity_summary.csv", index=False)
    print("Saved: models/simulated_elasticity_summary.csv")

    # Also export some sample draws for further analysis (small footprint)
    sample_records = []
    for url, g in tqdm(df.groupby("url"), desc="Sampling export"):
        cur_price = float(g.sort_values("date")["price"].iloc[-1])
        # sample few draws from normal using heuristics again
        # reuse same heuristics as above (quick)
        vol = float(g["price"].std() or 0.0)
        price_range = float(g["price"].max() - g["price"].min())
        if price_range <= 0:
            mean_e = -0.1; sd_e = 0.2
        else:
            mean_e = -0.2 - min(1.8, price_range / (cur_price + 1e-9)) * 1.0
            sd_e = 0.3 + vol / (cur_price + 1e-9)
        mean_e = max(-3.0, min(-0.05, mean_e))
        sd_e = max(0.05, min(1.0, sd_e))
        draws = list(np.random.normal(loc=mean_e, scale=sd_e, size=50))
        sample_records.append({"url": url, "cur_price": cur_price, "draws": str(draws)})
    pd.DataFrame(sample_records).to_csv("models/simulated_elasticity_samples.csv", index=False)
    print("Saved: models/simulated_elasticity_samples.csv")
    return sim_df

# ---------------------------
# Utility: produce revenue table for a product given an elasticity
# ---------------------------
def revenue_table_for_product(cur_price, cur_demand, elasticity, multipliers=np.linspace(0.7, 1.3, 31)):
    rows = []
    for m in multipliers:
        p = cur_price * m
        rev = revenue_from_elasticity(cur_price, cur_demand, elasticity, p)
        rows.append({"multiplier": m, "price": p, "pred_revenue": rev})
    return pd.DataFrame(rows)

# ---------------------------
# CLI entry
# ---------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["observational", "simulate"], required=True, help="observational (needs sales) | simulate (no sales)")
    parser.add_argument("--input", required=True, help="price history CSV path (date,url,price[,sales])")
    args = parser.parse_args()

    df = safe_read(args.input)
    print("Loaded rows:", len(df), "columns:", df.columns.tolist())

    if args.mode == "observational":
        out = observational_mode(df)
        print("Observational elasticity estimation complete. Top 5:")
        print(out.sort_values("n_obs", ascending=False).head()[["url","n_obs","elasticity","stderr","pvalue","opt_price"]])
    else:
        out = simulate_mode(df)
        print(out.head())

if __name__ == "__main__":
    main()
