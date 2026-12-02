"""SneakerScope - Sneaker Resale Price Predictor (Streamlit front end).

Run from the repo root:
    python -m streamlit run app/streamlit_app.py
"""
import json
import os
import time

import joblib
import numpy as np
import pandas as pd
import streamlit as st

DATA_PATH = "data/clean.parquet"
RAW_CSV_PATH = "data/StockX-Data-Contest-2019-3.csv"
MODEL_PATH = "models/model.joblib"
METRICS_PATH = "models/model_metrics.json"

st.set_page_config(page_title="SneakerScope", page_icon="👟", layout="wide")


@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_parquet(DATA_PATH)
    df["order_date"] = pd.to_datetime(df["order_date"])
    df["release_date"] = pd.to_datetime(df["release_date"])
    df["brand"] = df["brand"].str.strip()
    return df


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def predict_with_range(model, row: pd.DataFrame):
    """Price from the whole forest, plus a likely range from the individual trees."""
    price = float(model.predict(row)[0])
    features = model.named_steps["prep"].transform(row)
    tree_prices = np.array([t.predict(features)[0] for t in model.named_steps["model"].estimators_])
    low, high = np.percentile(tree_prices, [10, 90])
    return price, float(low), float(high)


df = load_data()
model = load_model()

st.title("👟 SneakerScope")
st.caption("AI that tells you what a sneaker is really worth, before you buy or sell.")
tab_price, tab_market, tab_model, tab_how = st.tabs(
    ["Price Check", "Market Insights", "Model Performance", "How It Works"]
)

# -------------------------------------------------------------- Price Check
with tab_price:
    left, right = st.columns([1, 2])

    min_date = df["order_date"].min().date()
    max_date = df["order_date"].max().date()

    with left:
        sneaker = st.selectbox("Sneaker", sorted(df["sneaker_name"].unique()))
        sub = df[df["sneaker_name"] == sneaker]
        sizes = sorted(sub["shoe_size"].unique())
        size = st.selectbox("Size", sizes, index=sizes.index(10.0) if 10.0 in sizes else 0)
        region = st.selectbox("Buyer state", sorted(df["buyer_region"].unique()))
        sale_date = st.date_input(
            "Sale date",
            value=max_date,
            min_value=min_date,
            max_value=max_date,
            help="The data covers Sep 2017 - Feb 2019, so dates are limited to that range.",
        )
        asking = st.number_input("Seller's asking price ($)", min_value=0.0, value=0.0, step=10.0)

    retail = float(sub["retail_price"].iloc[0])
    release = sub["release_date"].iloc[0].date()
    row = pd.DataFrame(
        [{
            "sneaker_name": sneaker,
            "buyer_region": region,
            "shoe_size": float(size),
            "retail_price": retail,
            "days_since_release": (sale_date - release).days,
        }]
    )
    predicted, low, high = predict_with_range(model, row)

    with right:
        c1, c2, c3 = st.columns(3)
        c1.metric("Fair resale price", f"${predicted:,.0f}")
        c2.metric("Likely range", f"${low:,.0f} - ${high:,.0f}")
        c3.metric("Retail price / expected profit", f"${retail:,.0f} / ${predicted - retail:,.0f}")

        if asking > 0:
            ratio = asking / predicted
            if ratio <= 0.90:
                st.success(f"GOOD DEAL: the asking price is {1 - ratio:.0%} below the fair price.")
            elif ratio <= 1.10:
                st.info("FAIR: the asking price is within 10% of the fair price.")
            else:
                st.error(f"OVERPRICED: the asking price is {ratio - 1:.0%} above the fair price.")

        st.subheader("Price history")
        hist = sub.groupby(sub["order_date"].dt.to_period("M").dt.to_timestamp())["sale_price"].mean()
        st.line_chart(hist)

# ----------------------------------------------------------- Market Insights
with tab_market:
    st.subheader("Top-selling sneakers (number of sales)")
    st.bar_chart(df["sneaker_name"].value_counts().head(10))

    st.subheader("Brand premium: median resale price over retail (%)")
    st.bar_chart((df.groupby("brand")["price_ratio"].median() - 1) * 100)

    st.subheader("Average sale price by shoe size")
    st.bar_chart(df.groupby("shoe_size")["sale_price"].mean())

    st.subheader("Average sale price by buyer state")
    st.bar_chart(df.groupby("buyer_region")["sale_price"].mean().sort_values(ascending=False))

    st.subheader("Premium over retail by days since release (30-day buckets)")
    bucket = (df["days_since_release"] // 30 * 30).rename("days_since_release")
    st.line_chart((df.groupby(bucket)["price_ratio"].mean() - 1) * 100)

# --------------------------------------------------------- Model Performance
with tab_model:
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH) as f:
            m = json.load(f)

        names = {"baseline": "Baseline (sneaker median)",
                 "decision_tree": "Decision Tree",
                 "random_forest": "Random Forest"}
        table = pd.DataFrame(
            {
                "Average error ($)": [m[k]["mae"] for k in names],
                "R²": [m[k]["r2"] for k in names],
                "Within 10% of real price": [m[k]["within_10_pct"] for k in names],
            },
            index=list(names.values()),
        )
        st.subheader(f"Three models, same {m['test_rows']:,} test sales (lower error is better)")
        st.dataframe(
            table.style.format({"Average error ($)": "${:,.2f}", "R²": "{:.3f}",
                                "Within 10% of real price": "{:.1%}"}),
            use_container_width=True,
        )
        st.bar_chart(table["Average error ($)"])

        st.subheader("What drives the price (Random Forest feature importance)")
        st.bar_chart(pd.Series(m["feature_importance"]))
        st.caption(f"Trained on {m['train_rows']:,} sales, tested on {m['test_rows']:,} (random 80/20 split).")
    else:
        st.warning("Run src/train_model.py first to create models/model_metrics.json.")

# -------------------------------------------------------------- How It Works
with tab_how:
    st.markdown(
        """
**1. Big data pipeline.** Polars cleans the raw StockX sales and saves compressed Parquet.
**2. Machine learning.** scikit-learn trains a Baseline, a Decision Tree and a Random Forest and keeps the best.
**3. Web app.** This Streamlit app runs the model; the browser shows the charts.
"""
    )

    if os.path.exists(RAW_CSV_PATH) and os.path.exists(DATA_PATH):
        csv_mb = os.path.getsize(RAW_CSV_PATH) / 1e6
        pq_mb = os.path.getsize(DATA_PATH) / 1e6
        s1, s2, s3 = st.columns(3)
        s1.metric("Raw CSV", f"{csv_mb:,.1f} MB")
        s2.metric("Cleaned Parquet", f"{pq_mb:,.1f} MB")
        s3.metric("Smaller by", f"{csv_mb / pq_mb:,.1f}x")

    st.subheader("Scale test")
    st.write("Stack the dataset many times, then clean and aggregate it with Polars and time it.")
    copies = st.slider("Copies of the dataset (100 copies is about 10 million rows)", 1, 100, 10)
    if st.button("Run scale test"):
        import polars as pl

        base = pl.read_parquet(DATA_PATH)
        start = time.perf_counter()
        big = pl.concat([base] * copies)
        out = (
            big.lazy()
            .with_columns((pl.col("sale_price") / pl.col("retail_price")).alias("ratio"))
            .group_by(["sneaker_name", "shoe_size"])
            .agg(
                pl.col("sale_price").mean().alias("avg_price"),
                pl.col("ratio").median().alias("median_ratio"),
                pl.len().alias("sales"),
            )
            .collect()
        )
        seconds = time.perf_counter() - start
        r1, r2, r3 = st.columns(3)
        r1.metric("Rows processed", f"{big.height:,}")
        r2.metric("Time", f"{seconds:,.2f} s")
        r3.metric("Rows per second", f"{big.height / seconds:,.0f}")
        st.caption(f"Produced {out.height:,} summary rows.")
