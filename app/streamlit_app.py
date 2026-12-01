"""Sneaker Resale Price Predictor - Streamlit front end.

Run from the repo root:
    streamlit run app/streamlit_app.py
"""
from datetime import date

import joblib
import pandas as pd
import streamlit as st

DATA_PATH = "data/clean.parquet"
MODEL_PATH = "models/model.joblib"

st.set_page_config(page_title="Sneaker Resale Price Predictor", page_icon="👟", layout="wide")


@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_parquet(DATA_PATH)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


df = load_data()
model = load_model()

st.title("👟 Sneaker Resale Price Predictor")
tab_predict, tab_insights = st.tabs(["Predict", "Market insights"])

# ------------------------------------------------------------------ Predict
with tab_predict:
    left, right = st.columns([1, 2])

    with left:
        sneaker = st.selectbox("Sneaker", sorted(df["sneaker_name"].unique()))
        sub = df[df["sneaker_name"] == sneaker]
        size = st.selectbox("Size", sorted(sub["shoe_size"].unique()), index=0)
        region = st.selectbox("Buyer region", sorted(df["buyer_region"].unique()))
        sale_date = st.date_input("Sale date", value=date.today())
        asking = st.number_input("Asking price ($)", min_value=0.0, value=0.0, step=10.0)

    retail = float(sub["retail_price"].iloc[0])
    release = pd.to_datetime(sub["release_date"].iloc[0]).date()
    days = (sale_date - release).days

    row = pd.DataFrame(
        [{
            "sneaker_name": sneaker,
            "buyer_region": region,
            "shoe_size": float(size),
            "retail_price": retail,
            "days_since_release": days,
        }]
    )
    predicted = float(model.predict(row)[0])

    with right:
        c1, c2, c3 = st.columns(3)
        c1.metric("Predicted resale price", f"${predicted:,.0f}")
        c2.metric("Retail price", f"${retail:,.0f}")
        c3.metric("Expected profit", f"${predicted - retail:,.0f}")

        if asking > 0:
            ratio = asking / predicted
            if ratio <= 0.90:
                st.success(f"Good deal: asking is {1 - ratio:.0%} below the predicted price.")
            elif ratio <= 1.10:
                st.info("Fair: asking is within 10% of the predicted price.")
            else:
                st.error(f"Overpriced: asking is {ratio - 1:.0%} above the predicted price.")

        st.subheader("Price history")
        hist = (
            sub.assign(month=pd.to_datetime(sub["order_date"]).dt.to_period("M").dt.to_timestamp())
            .groupby("month")["sale_price"]
            .mean()
        )
        st.line_chart(hist)

# ----------------------------------------------------------- Market insights
with tab_insights:
    st.subheader("Average sale price by shoe size")
    st.bar_chart(df.groupby("shoe_size")["sale_price"].mean())

    st.subheader("Average sale price by buyer region")
    st.bar_chart(df.groupby("buyer_region")["sale_price"].mean().sort_values(ascending=False))

    st.subheader("Average price ratio (sale / retail) by days since release")
    bucket = (df["days_since_release"] // 30 * 30).rename("days_since_release_bucket")
    st.line_chart(df.groupby(bucket)["price_ratio"].mean())
