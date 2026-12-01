# Sneaker Resale Price Predictor: Project Documentation

**GitHub repository:** https://github.com/FHoulton/sneaker-resale-price-predictor

CINF 401 | Team: _add names_

---

## 1. Introduction

Sneaker resale is a large market where buyers and resellers often don't know what a fair price is. This project predicts the resale price of a sneaker from its model, size, buyer region and time since release, then helps users judge whether an asking price is a good deal.

## 2. Background

- **Problem:** resale prices vary widely by shoe, size, region and release hype. A buyer or reseller has no quick way to tell a fair price from an overpriced one.
- **Data:** the StockX Data Contest 2019 dataset (Kaggle), about 100k real sales with order date, brand, sneaker name, sale price, retail price, release date, shoe size and buyer region.
- **Big data angle:** the data is processed with Polars, a tool designed for datasets much larger than memory. The concept is proven on the 100k-row sample and scales to larger data.
- **Model:** a Random Forest regressor, an ensemble of decision trees, applied to price prediction (regression) instead of classification.

## 3. Proposed Framework

A four-stage pipeline:

1. **Ingest:** load the raw StockX CSV.
2. **Clean and engineer features (Polars):** parse prices and dates, compute `days_since_release` and `price_ratio`, drop invalid rows, save Parquet.
3. **Train (scikit-learn):** one-hot encode categorical features, train a Random Forest, evaluate on a held-out 20% test set.
4. **Serve (Streamlit):** the app loads the cleaned data and trained model and answers user queries.

## 4. Step-by-Step Architecture

```mermaid
flowchart LR
    A[StockX CSV<br/>Kaggle] --> B[clean_data.py<br/>Polars]
    B --> C[(clean.parquet)]
    C --> D[train_model.py<br/>Random Forest]
    D --> E[(model.joblib<br/>+ metrics)]
    C --> F[streamlit_app.py]
    E --> F
    F --> G[User in browser]
```

**Step by step**

1. `clean_data.py` reads the CSV as text, converts `$1,097`-style prices to numbers and `m/d/yy` strings to dates.
2. It adds `days_since_release` and `price_ratio` (sale price / retail price) and removes bad rows.
3. `train_model.py` builds a pipeline (one-hot encoding + Random Forest), trains on 80% of the data and reports MAE, RMSE and R² on the other 20%.
4. The trained pipeline is saved with joblib.
5. `streamlit_app.py` loads the model and data. When the user picks a sneaker, size, region and date, it builds one feature row, predicts the price, and renders the metrics, labels and charts.

## 5. Backend and Frontend

**Backend (Python):**
- `src/clean_data.py`: data processing with Polars.
- `src/train_model.py`: model training and evaluation with scikit-learn.
- Artifacts: `data/clean.parquet`, `models/model.joblib`, `models/model_metrics.json`.

**Frontend (Streamlit):**
- **Predict tab:** sneaker, size, region and date selectors; predicted price, retail price and expected profit; Good deal / Fair / Overpriced label from an entered asking price; price-history line chart.
- **Market insights tab:** average price by size, by region, and price ratio by days since release.

**Deal label rule:** asking ≤ 90% of predicted price is a Good deal; within ±10% is Fair; above 110% is Overpriced.

## 6. Important Parts of the Code

_Add short snippets with descriptions. Suggested:_

- **Price cleaning** (`clean_data.py`, `money()`): strips `$` and `,` and casts to float.
- **Feature engineering** (`clean_data.py`): `days_since_release` and `price_ratio`.
- **Model pipeline** (`train_model.py`, `build_pipeline()`): one-hot encoding plus Random Forest in a single sklearn `Pipeline`, so the app can pass raw columns.
- **Deal label** (`streamlit_app.py`): compares asking price to the prediction.

## 7. Model Results

_Paste MAE, RMSE and R² from `models/model_metrics.json` here._

## 8. Screenshots of the Application

_Save screenshots in `docs/images/` and embed them, for example:_

```markdown
![Predict tab](images/predict.png)
![Market insights tab](images/insights.png)
```

## 9. Conclusion and Future Work

_Add after testing. Ideas: more recent data, more features (colorway, collaboration), time-series forecasting, deployment._
