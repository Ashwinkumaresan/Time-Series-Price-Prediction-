#!/usr/bin/env python3
"""
train_price_model.py

Full-upgrade ML training pipeline (Option G)
- Category-wise models (fallback to global)
- Momentum & acceleration features
- Outlier clipping
- Log-price option
- CatBoost preferred, LightGBM fallback, sklearn fallback
- Optional Optuna hyperparam tuning per category
- Time-aware test split (last day) with fallback
Outputs:
 - models/<category>_model.pkl  (joblib)
 - metrics_by_category.csv
 - predictions_by_category.csv
 - feature_importance_<category>.png
"""

import os, math, json
from datetime import datetime
import numpy as np
import pandas as pd
from joblib import dump
import matplotlib.pyplot as plt
import seaborn as sns

# ML imports
USE_CATBOOST = True
USE_LIGHTGBM = True
try:
    from catboost import CatBoostRegressor, Pool as CatPool
except Exception:
    USE_CATBOOST = False
try:
    import lightgbm as lgb
except Exception:
    USE_LIGHTGBM = False

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error
import optuna

# -------------------------
# Config
# -------------------------
DB_FILE = "price_series.db"
CSV_FALLBACK = "amazon_cleaned.csv"

OUT_DIR = "models"
os.makedirs(OUT_DIR, exist_ok=True)
FI_DIR = "feature_importance"
os.makedirs(FI_DIR, exist_ok=True)

# Hyperparams
RANDOM_STATE = 42
LOG_PRICE = True            # train on log(price) to stabilize variance
CLIP_PCT_LOW = 0.005        # drop 0.5% lowest and highest prices when clipping
MIN_ROWS_PER_CATEGORY = 200 # if category has fewer rows, we fallback to global model
OPTUNA_TUNE = False         # set True to run optuna tuning (longer)

# Time split params
USE_LAST_DAY_AS_TEST = True

# Feature windows
LAGS = [1,2,3,7]
MA_WINDOWS = [3,7]
STD_WINDOWS = [3,7]

# Category mapping rules (simple keywords -> category)
CATEGORY_RULES = {
    "jackets": ["jacket", "winter", "puffer", "bomber"],
    "shoes": ["shoe", "sneaker", "boots", "running"],
    "shirts": ["shirt", "t-shirt", "tee"],
    "dresses": ["dress", "kurta", "gown"],
    "backpacks": ["backpack", "bag", "laptop bag", "rucksack"],
    "electronics": ["laptop", "charger", "headphone", "watch", "smartphone"],
    "others": []
}

# -------------------------
# Helpers
# -------------------------
def load_price_series():
    try:
        import sqlite3
        conn = sqlite3.connect(DB_FILE)
        df = pd.read_sql("SELECT url, date, title, price FROM prices", conn, parse_dates=["date"])
        conn.close()
        return df
    except Exception:
        print("⚠ SQLite failed, falling back to CSV", CSV_FALLBACK)
        return pd.read_csv(CSV_FALLBACK, parse_dates=["date"])

def assign_category(title):
    if pd.isna(title):
        return "others"
    t = title.lower()
    for cat, kws in CATEGORY_RULES.items():
        for kw in kws:
            if kw in t:
                return cat
    return "others"

def create_basic_features(g):
    g = g.sort_values("date").reset_index(drop=True)
    g["price"] = pd.to_numeric(g["price"], errors="coerce")
    for l in LAGS:
        g[f"lag_{l}"] = g["price"].shift(l)
    for w in MA_WINDOWS:
        g[f"ma_{w}"] = g["price"].rolling(window=w, min_periods=1).mean()
    for w in STD_WINDOWS:
        g[f"std_{w}"] = g["price"].rolling(window=w, min_periods=1).std(ddof=0).fillna(0)
    g["pct_change_1"] = g["price"].pct_change().fillna(0)
    # momentum & acceleration
    g["momentum_1"] = g["price"] - g["lag_1"]
    g["momentum_3"] = g["price"] - g["lag_3"]
    g["acceleration"] = (g["lag_1"] - g["lag_2"]) - (g["lag_2"] - g["lag_3"])
    # normalized price position relative to history per product (rolling min/max)
    g["hist_min"] = g["price"].expanding().min()
    g["hist_max"] = g["price"].expanding().max()
    g["price_pos"] = (g["price"] - g["hist_min"]) / (g["hist_max"] - g["hist_min"] + 1e-9)
    # time features
    g["dayofweek"] = g["date"].dt.dayofweek
    g["month"] = g["date"].dt.month
    return g

def clip_outliers(df):
    low = df["price"].quantile(CLIP_PCT_LOW)
    high = df["price"].quantile(1-CLIP_PCT_LOW)
    df["price_clipped"] = df["price"].clip(low, high)
    return df

def prepare_features(df):
    rows = []
    for url, g in df.groupby("url"):
        rows.append(create_basic_features(g.copy()))
    feat = pd.concat(rows, ignore_index=True)
    feat = feat.sort_values(["url","date"]).reset_index(drop=True)
    # create next-day target
    feat["target_next_price"] = feat.groupby("url")["price_clipped"].shift(-1)
    return feat

def numeric_feature_list(df):
    # pick sensible feature names (exclude date/url/title/targets)
    exclude = {"url","date","title","price","price_clipped","target_next_price"}
    return [c for c in df.columns if c not in exclude and df[c].dtype in [np.float64, np.int64, np.float32, np.int32]]

def time_split_train_test(df):
    # prefer last day per product as test
    if USE_LAST_DAY_AS_TEST:
        df["is_last"] = df.groupby("url")["date"].transform(lambda x: x==x.max())
        test = df[df["is_last"]].copy()
        train = df[~df["is_last"]].copy()
        if train.shape[0] < 50:
            # fallback to random split to avoid tiny train
            train, test = train_test_split(df, test_size=0.2, random_state=RANDOM_STATE)
        return train, test
    else:
        # Alternative: time-based block split (last 20% date)
        cutoff = df["date"].quantile(0.8)
        train = df[df["date"] <= cutoff].copy()
        test = df[df["date"] > cutoff].copy()
        if train.shape[0] < 50:
            train, test = train_test_split(df, test_size=0.2, random_state=RANDOM_STATE)
        return train, test

# -------------------------
# Model helpers
# -------------------------
def get_model_and_train(X_train, y_train, X_val=None, y_val=None, category="global", tune=False):
    # Prefers CatBoost -> LightGBM -> sklearn
    if tune and OPTUNA_TUNE:
        # We will use a small Optuna search (per category)
        # objective to minimize MAE on validation
        def objective_lgb(trial):
            params = {
                "objective":"regression",
                "metric":"l1",
                "learning_rate":trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "num_leaves":trial.suggest_int("num_leaves", 16, 128),
                "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 5, 100),
                "feature_fraction": trial.suggest_float("feature_fraction", 0.6, 1.0),
                "bagging_fraction": trial.suggest_float("bagging_fraction", 0.6, 1.0),
                "bagging_freq": trial.suggest_int("bagging_freq", 0, 10),
                "verbosity": -1,
                "seed": RANDOM_STATE
            }
            dtrain = lgb.Dataset(X_train, label=y_train)
            dval = lgb.Dataset(X_val, label=y_val, reference=dtrain)
            bst = lgb.train(params, dtrain, num_boost_round=500, valid_sets=[dval], early_stopping_rounds=30, verbose_eval=False)
            ypred = bst.predict(X_val)
            return mean_absolute_error(y_val, ypred)

        study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
        study.optimize(objective_lgb, n_trials=25, show_progress_bar=True)
        best = study.best_params
        print("Optuna best:", best)
        params = best
        # build model
        model = lgb.train({**params, "objective":"regression", "metric":"l1", "verbosity":-1}, lgb.Dataset(X_train, label=y_train), num_boost_round=500)
        return model, "lgb_optuna"

    if USE_CATBOOST:
        model = CatBoostRegressor(
            iterations=1000,
            learning_rate=0.05,
            depth=6,
            random_seed=RANDOM_STATE,
            verbose=False,
            early_stopping_rounds=50
        )
        pool = CatPool(X_train, y_train)
        if X_val is not None and y_val is not None:
            model.fit(pool, eval_set=CatPool(X_val, y_val))
        else:
            model.fit(pool)
        return model, "catboost"

    if USE_LIGHTGBM:
        train_data = lgb.Dataset(X_train, label=y_train)
        valid_data = lgb.Dataset(X_val, label=y_val) if X_val is not None else None
        params = {
            "objective":"regression",
            "metric":["l1","rmse"],
            "learning_rate":0.05,
            "verbosity":-1,
            "num_leaves":31,
            "feature_fraction":0.9,
            "bagging_fraction":0.9,
            "bagging_freq":5,
            "seed":RANDOM_STATE
        }
        model = lgb.train(params, train_data, num_boost_round=1000,
                          valid_sets=[valid_data] if valid_data is not None else None,
                          callbacks=[lgb.early_stopping(stopping_rounds=50)] if valid_data is not None else None)
        return model, "lightgbm"

    # sklearn fallback
    model = GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=5, random_state=RANDOM_STATE)
    model.fit(X_train, y_train)
    return model, "sklearn"

def predict_from_model(model, model_type, X):
    if model_type == "catboost":
        return model.predict(X)
    if model_type == "lightgbm" or model_type == "lgb_optuna":
        return model.predict(X)
    # sklearn
    return model.predict(X)

# -------------------------
# Main pipeline
# -------------------------
def main():
    print("▶ Full training pipeline start:", datetime.now().isoformat())
    df = load_price_series()
    print("Loaded rows:", len(df), "unique products:", df["url"].nunique())

    # assign category using title
    df["category"] = df["title"].apply(assign_category)
    df = clip_outliers(df)    # create price_clipped
    feat = prepare_features(df)

    # If using log-price, transform both price_clipped and target
    if LOG_PRICE:
        feat["price_clipped"] = feat["price_clipped"].clip(lower=1e-3)
        feat["log_price"] = np.log(feat["price_clipped"])
        feat["target_next_price"] = feat["target_next_price"].clip(lower=1e-3)
        feat["log_target"] = np.log(feat["target_next_price"])

    # Evaluate per-category
    results = []
    preds_all = []

    # We'll also create a global pooled dataset for fallback
    numeric_cols_global = numeric_feature_list(feat)
    if LOG_PRICE:
        # replace price column in feature list with log_price where relevant
        if "price_clipped" in numeric_cols_global:
            # keep both but prefer log in model features
            pass

    categories = feat["category"].unique().tolist()
    print("Categories found:", categories)

    # Build per-category datasets and train
    for cat in categories:
        df_cat = feat[feat["category"] == cat].dropna(subset=["target_next_price"])
        if df_cat.shape[0] < 100:
            print(f"→ Category '{cat}' too small ({df_cat.shape[0]} rows). Will use global model later.")
            continue

        # decide feature columns
        # prefer log price as main price feature if enabled
        features_base = numeric_feature_list(df_cat)
        # remove target columns
        features_base = [c for c in features_base if c not in {"target_next_price","log_target"}]
        # prefer log_price if present
        if LOG_PRICE and "log_price" in df_cat.columns:
            # drop raw price-related columns to avoid duplication if desired
            if "price_clipped" in features_base:
                features_base.remove("price_clipped")
            # ensure log_price present
            if "log_price" in df_cat.columns and "log_price" not in features_base:
                features_base.append("log_price")

        # time split
        train_df, test_df = time_split_train_test(df_cat)
        # choose X/y depending on log
        if LOG_PRICE:
            y_train = train_df["log_target"]
            y_test = test_df["log_target"]
            X_train = train_df[features_base].fillna(0)
            X_test = test_df[features_base].fillna(0)
        else:
            y_train = train_df["target_next_price"]
            y_test = test_df["target_next_price"]
            X_train = train_df[features_base].fillna(0)
            X_test = test_df[features_base].fillna(0)

        # Optional optuna tuning (disabled by default)
        model_obj, model_type = get_model_and_train(X_train, y_train, X_test, y_test, category=cat, tune=False)

        # Save model
        model_path = os.path.join(OUT_DIR, f"{cat}_model.pkl")
        dump(model_obj, model_path)
        print(f"Saved model for {cat} -> {model_path}")

        # predictions (convert back from log if needed)
        ypred = predict_from_model(model_obj, model_type, X_test)
        if LOG_PRICE:
            ypred_price = np.exp(ypred)
            ytrue_price = np.exp(y_test)
        else:
            ypred_price = ypred
            ytrue_price = y_test

        mae = mean_absolute_error(ytrue_price, ypred_price)
        rmse = math.sqrt(mean_squared_error(ytrue_price, ypred_price))
        mape = (np.abs((ytrue_price - ypred_price) / ytrue_price).replace([np.inf, -np.inf], np.nan).dropna().mean())*100

        # save preds
        preds = test_df[["url","date","title"]].copy()
        preds["category"] = cat
        preds["target_price"] = list(ytrue_price)
        preds["pred_price"] = list(ypred_price)
        preds["abs_error"] = abs(preds["target_price"] - preds["pred_price"])
        preds_all.append(preds)

        # feature importance (if available)
        try:
            if model_type == "catboost":
                fi = pd.DataFrame({
                    "feature": features_base,
                    "importance": model_obj.get_feature_importance()
                }).sort_values("importance", ascending=False)
            elif model_type.startswith("lgb"):
                fi = pd.DataFrame({
                    "feature": model_obj.feature_name(),
                    "importance": model_obj.feature_importance(importance_type="gain")
                }).sort_values("importance", ascending=False)
            else:
                fi = pd.DataFrame({
                    "feature": features_base,
                    "importance": model_obj.feature_importances_
                }).sort_values("importance", ascending=False)
            fi_path = os.path.join(FI_DIR, f"fi_{cat}.png")
            plt.figure(figsize=(8,6))
            sns.barplot(data=fi.head(20), x="importance", y="feature")
            plt.title(f"Feature importance - {cat}")
            plt.tight_layout()
            plt.savefig(fi_path)
            plt.close()
        except Exception as e:
            print("Feature importance failed:", e)

        results.append({
            "category": cat,
            "rows": len(df_cat),
            "mae": float(mae),
            "rmse": float(rmse),
            "mape": float(mape),
            "model_type": model_type,
            "model_path": model_path
        })

    # If any small categories left, train a global pooled model on remaining data
    # Build global dataset (all categories), excluding those successfully modeled
    trained_cats = [r["category"] for r in results]
    remaining = feat[~feat["category"].isin(trained_cats)].dropna(subset=["target_next_price"])
    if remaining.shape[0] >= 200:
        print("Training global pooled model for remaining categories ...")
        features_base = numeric_feature_list(remaining)
        if LOG_PRICE and "log_price" in remaining.columns:
            if "price_clipped" in features_base: features_base.remove("price_clipped")
            if "log_price" not in features_base: features_base.append("log_price")

        train_df, test_df = time_split_train_test(remaining)
        if LOG_PRICE:
            y_train = train_df["log_target"]; y_test = test_df["log_target"]
        else:
            y_train = train_df["target_next_price"]; y_test = test_df["target_next_price"]
        X_train = train_df[features_base].fillna(0)
        X_test = test_df[features_base].fillna(0)

        model_obj, model_type = get_model_and_train(X_train, y_train, X_test, y_test, category="global", tune=False)
        model_path = os.path.join(OUT_DIR, f"global_model.pkl")
        dump(model_obj, model_path)
        # preds
        ypred = predict_from_model(model_obj, model_type, X_test)
        if LOG_PRICE:
            ypred_price = np.exp(ypred); ytrue_price = np.exp(y_test)
        else:
            ypred_price = ypred; ytrue_price = y_test
        mae = mean_absolute_error(ytrue_price, ypred_price)
        rmse = math.sqrt(mean_squared_error(ytrue_price, ypred_price))
        mape = (np.abs((ytrue_price - ypred_price) / ytrue_price).replace([np.inf, -np.inf], np.nan).dropna().mean())*100
        preds = test_df[["url","date","title"]].copy()
        preds["category"] = "global"
        preds["target_price"] = list(ytrue_price)
        preds["pred_price"] = list(ypred_price)
        preds["abs_error"] = abs(preds["target_price"] - preds["pred_price"])
        preds_all.append(preds)
        results.append({
            "category": "global",
            "rows": len(remaining),
            "mae": float(mae),
            "rmse": float(rmse),
            "mape": float(mape),
            "model_type": model_type,
            "model_path": model_path
        })
        print("Global model trained.")

    # Save results + preds
    if results:
        pd.DataFrame(results).to_csv(os.path.join(OUT_DIR, "metrics_by_category.csv"), index=False)
        print("Saved metrics_by_category.csv")
    if preds_all:
        all_preds_df = pd.concat(preds_all, ignore_index=True)
        all_preds_df.to_csv(os.path.join(OUT_DIR, "predictions_by_category.csv"), index=False)
        print("Saved predictions_by_category.csv")

    print("▶ FULL pipeline finished:", datetime.now().isoformat())

if __name__ == "__main__":
    main()
