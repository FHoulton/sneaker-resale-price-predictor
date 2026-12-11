# 👟 Sneaker Resale Price Predictor

**CINF 401 group project.** Pick a sneaker, a size and a date, and the app predicts its resale price, compares it to retail, and tells you whether an asking price is a good deal.

Repository: https://github.com/FHoulton/sneaker-resale-price-predictor

## What the app does

1. Pick a sneaker, a size and a date.
2. See the predicted resale price next to the retail price and the expected profit.
3. See a price-history chart for that shoe.
4. Enter an asking price and get a label: **Good deal**, **Fair**, or **Overpriced**.
5. A "Market insights" tab shows which sizes and regions sell highest, and how prices change after release.

## Tech stack

| Layer | Tool |
|---|---|
| Data | StockX Data Contest 2019 (Kaggle), about 100k real sneaker sales in one CSV |
| Data processing | Polars (built for datasets larger than memory; proven here on the 100k sample) |
| Model | scikit-learn Random Forest regressor |
| Front end | Streamlit |

## Project structure

```
.
├── app/streamlit_app.py     # Streamlit web app
├── src/clean_data.py        # Polars cleaning: raw CSV -> clean.parquet
├── src/train_model.py       # Trains Random Forest, saves model + metrics
├── data/                    # raw CSV and cleaned data (not committed)
├── models/                  # trained model (not committed)
├── docs/                    # project documentation and screenshots
└── requirements.txt
```

## How to run

```bash
# 1. Install
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Get the data: download the StockX Data Contest 2019 CSV from Kaggle
#    and place it in data/ (e.g. data/StockX-Data-Contest-2019-3.csv)

# 3. Clean the data
python src/clean_data.py data/StockX-Data-Contest-2019-3.csv data/clean.parquet

# 4. Train the model (prints MAE, RMSE, R²)
python src/train_model.py data/clean.parquet models/model.joblib

# 5. Launch the app
streamlit run app/streamlit_app.py
```

<img width="1747" height="767" alt="image" src="https://github.com/user-attachments/assets/d93437a6-6235-4fcd-9c0f-292609d35667" />

## Team

- Immanuel: data cleaning, model training, GitHub repo and README
- Foster: Streamlit app screens and charts, slides, video

## Documentation

See [docs/DOCUMENTATION.md](docs/DOCUMENTATION.md).
