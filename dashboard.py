# dashboard.py
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import os
import ast

st.set_page_config(layout="wide", page_title="Dynamic Pricing Dashboard")

# -------------------------
# CONFIG (update paths if needed)
# -------------------------
PRICE_HISTORY = "amazon_cleaned.csv"
PREDICTIONS = "predictions.csv"
CPD_RESULTS = "cpd_results.csv"
PATTERN_LABELS = "pattern_labels.csv"
PATTERN_METRICS = "pattern_metrics.csv"
MODEL_METRICS = "models/metrics_by_category.csv"
ALL_PREDS = "models/predictions_by_category.csv"
FEATURE_IMPORTANCE_IMG = "feature_importance.png"


# -------------------------
# HELPERS
# -------------------------
@st.cache_data
def safe_read_csv(path):
    """Read CSV robustly: detect whether 'date' column exists, parse dates only if present."""
    if not os.path.exists(path):
        return None
    try:
        # peek header to see if 'date' exists
        header = pd.read_csv(path, nrows=0)
        if "date" in header.columns:
            return pd.read_csv(path, parse_dates=["date"], low_memory=False)
        else:
            return pd.read_csv(path, low_memory=False)
    except Exception as e:
        st.warning(f"Failed reading {path}: {e}")
        try:
            return pd.read_csv(path, low_memory=False, encoding="utf-8", errors="ignore")
        except Exception:
            return None


def safe_eval_list(s):
    """Safely parse a string representation of a list to Python list. Returns [] on failure."""
    if pd.isna(s):
        return []
    if isinstance(s, (list, tuple)):
        return list(s)
    try:
        val = ast.literal_eval(s)
        if isinstance(val, (list, tuple)):
            return list(val)
        return []
    except Exception:
        # last fallback: try to parse simple bracket-free sequences "1,2,3"
        try:
            parts = str(s).strip()
            if parts.startswith("[") and parts.endswith("]"):
                parts = parts[1:-1]
            nums = [int(x.strip()) for x in parts.split(",") if x.strip().isdigit()]
            return nums
        except Exception:
            return []


# -------------------------
# LOAD DATA
# -------------------------
df_prices = safe_read_csv(PRICE_HISTORY)
preds = safe_read_csv(PREDICTIONS)
cpd = safe_read_csv(CPD_RESULTS)
p_labels = safe_read_csv(PATTERN_LABELS)
p_metrics = safe_read_csv(PATTERN_METRICS)
cat_metrics = safe_read_csv(MODEL_METRICS)
all_preds = safe_read_csv(ALL_PREDS)

# -------------------------
# HEADER (top-level KPIs)
# -------------------------
st.title("📊 Dynamic Pricing — Analysis & Monitoring Dashboard")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Price History Rows", int(df_prices.shape[0]) if df_prices is not None else 0)
col2.metric("Products", int(df_prices["url"].nunique()) if df_prices is not None and "url" in df_prices.columns else 0)
col3.metric("Prediction Rows", int(preds.shape[0]) if preds is not None else 0)
col4.metric("Pattern Labels", int(p_labels.shape[0]) if p_labels is not None else 0)

st.markdown("---")

# -------------------------
# SIDEBAR FILTERS
# -------------------------
st.sidebar.header("Filters")
selected_cat = "all"
if df_prices is not None and "category" in df_prices.columns:
    categories = ["all"] + sorted(df_prices["category"].fillna("others").unique().tolist())
    selected_cat = st.sidebar.selectbox("Select Category", categories)
else:
    selected_cat = st.sidebar.selectbox("Select Category", ["all"])

url_filter = st.sidebar.text_input("Search product URL (substring)")
min_rows = st.sidebar.number_input("Minimum rows per product", min_value=1, value=1)

# -------------------------
# PRODUCT SELECTION
# -------------------------
selected_url = ""
if df_prices is not None and "url" in df_prices.columns:
    df_tmp = df_prices.copy()
    if selected_cat != "all" and "category" in df_tmp.columns:
        df_tmp = df_tmp[df_tmp["category"] == selected_cat]
    if url_filter:
        df_tmp = df_tmp[df_tmp["url"].str.contains(url_filter, na=False)]
    counts = df_tmp.groupby("url").size().reset_index(name="rows")
    counts = counts[counts["rows"] >= min_rows].sort_values("rows", ascending=False)
    url_list = counts["url"].tolist()
    selected_url = st.sidebar.selectbox("Select product by URL", [""] + url_list)
else:
    selected_url = st.sidebar.text_input("Or paste a product URL")

st.markdown("---")

# -------------------------
# PRODUCT TIME-SERIES VIEW
# -------------------------
st.header("📈 Product Price Time-Series")

if selected_url:
    if df_prices is None or "url" not in df_prices.columns:
        st.warning("Price history not loaded or missing 'url' column.")
    else:
        prod_hist = df_prices[df_prices["url"] == selected_url].sort_values("date") if "date" in df_prices.columns else df_prices[df_prices["url"] == selected_url]
        if prod_hist.empty:
            st.warning("No historical rows for the selected URL.")
        else:
            title = prod_hist["title"].iloc[0] if "title" in prod_hist.columns and not prod_hist["title"].isna().all() else selected_url
            st.subheader(title)

            fig = go.Figure()
            if "date" in prod_hist.columns:
                fig.add_trace(go.Scatter(x=prod_hist["date"], y=prod_hist["price"], mode="lines+markers", name="Actual Price"))
            else:
                # fallback: use index as x
                fig.add_trace(go.Scatter(x=prod_hist.index, y=prod_hist["price"], mode="lines+markers", name="Actual Price"))

            # overlay predictions if available
            if preds is not None and "url" in preds.columns:
                p = preds[preds["url"] == selected_url].sort_values("date") if "date" in preds.columns else preds[preds["url"] == selected_url]
                if not p.empty:
                    ypred_col = "pred_next_price" if "pred_next_price" in p.columns else ("pred_price" if "pred_price" in p.columns else None)
                    if ypred_col:
                        xcol = "date" if "date" in p.columns else p.index
                        fig.add_trace(go.Scatter(x=p[xcol], y=p[ypred_col], mode="markers", marker=dict(color="orange", size=9, symbol="x"), name="Prediction"))

            # overlay CPD change-points if available
            if cpd is not None and "url" in cpd.columns and selected_url in cpd["url"].values and "date" in prod_hist.columns:
                cp_row = cpd[cpd["url"] == selected_url].iloc[0]
                cp_indices = safe_eval_list(cp_row.get("cp_indices", []))
                # ensure indices map within prod_hist length
                for cp in cp_indices:
                    try:
                        cp = int(cp)
                        if 0 <= cp < len(prod_hist):
                            dt = prod_hist.iloc[cp]["date"]
                            val = prod_hist.iloc[cp]["price"]
                            fig.add_trace(go.Scatter(x=[dt], y=[val], mode="markers", marker=dict(color="red", size=12), name="CPD"))
                    except Exception:
                        continue

            fig.update_layout(height=420, xaxis_title="Date" if "date" in prod_hist.columns else "Index", yaxis_title="Price")
            st.plotly_chart(fig, use_container_width=True)

            # show recent predictions table if exists
            st.subheader("Recent Predictions (up to 10 rows)")
            if preds is not None and "url" in preds.columns:
                table_p = preds[preds["url"] == selected_url].sort_values("date", ascending=False) if "date" in preds.columns else preds[preds["url"] == selected_url]
                if not table_p.empty:
                    st.dataframe(table_p.head(10))
                else:
                    st.info("No predictions for this product.")
            else:
                st.info("predictions.csv not found.")

else:
    st.info("Choose a product from the sidebar (or paste a product URL).")

st.markdown("---")

# -------------------------
# PATTERN LABEL SUMMARY
# -------------------------
st.header("🧠 Pattern Label Summary")
if p_labels is not None and "label" in p_labels.columns:
    lbl_counts = p_labels["label"].value_counts().reset_index()
    lbl_counts.columns = ["label", "count"]
    st.subheader("Counts by label")
    st.dataframe(lbl_counts)
    st.bar_chart(lbl_counts.set_index("label"))
else:
    st.warning("pattern_labels.csv not found or missing 'label' column.")

st.markdown("---")

# -------------------------
# MODEL METRICS (per-category)
# -------------------------
st.header("📉 Model Performance (per-category)")
if cat_metrics is not None:
    st.dataframe(cat_metrics)
else:
    st.warning("models/metrics_by_category.csv not found.")

st.markdown("---")

# -------------------------
# GLOBAL ERROR DISTRIBUTION
# -------------------------
st.header("📊 Global Prediction Error Distribution")
if all_preds is not None and {"target_price", "pred_price"}.issubset(all_preds.columns):
    all_preds = all_preds.dropna(subset=["target_price", "pred_price"])
    all_preds["error"] = all_preds["target_price"] - all_preds["pred_price"]

    st.subheader("Global error stats")
    st.write(all_preds["error"].describe())

    fig, ax = plt.subplots(figsize=(8,4))
    sns.histplot(all_preds["error"], bins=50, ax=ax)
    ax.set_title("Error distribution (target - predicted)")
    st.pyplot(fig)

    # MAE by category (robust, avoids the deprecated groupby.apply)
    if "category" in all_preds.columns:
        mae_by_cat = all_preds.assign(abs_err=all_preds["error"].abs()).groupby("category", dropna=False)["abs_err"].mean().reset_index()
        mae_by_cat.columns = ["category", "mae"]
        st.subheader("MAE by category")
        st.dataframe(mae_by_cat.sort_values("mae"))
        st.bar_chart(mae_by_cat.set_index("category"))
else:
    st.warning("models/predictions_by_category.csv not found or missing required columns ('target_price','pred_price').")

st.markdown("---")

# -------------------------
# FEATURE IMPORTANCE
# -------------------------
st.header("🏆 Feature Importance")
if os.path.exists(FEATURE_IMPORTANCE_IMG):
    # use width instead of deprecated use_column_width
    st.image(FEATURE_IMPORTANCE_IMG, width=800)
else:
    st.info("feature_importance.png not found. Per-category feature importance images (feature_importance/*.png) may exist.")

st.markdown("---")
st.caption("Dynamic Pricing Dashboard — SnapCart REP Project")
