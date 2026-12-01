"""Clean the StockX sales CSV with Polars and save a model-ready Parquet file.

Usage:
    python src/clean_data.py data/StockX-Data-Contest-2019-3.csv data/clean.parquet

Expected raw columns (StockX Data Contest 2019, Kaggle):
    Order Date, Brand, Sneaker Name, Sale Price, Retail Price,
    Release Date, Shoe Size, Buyer Region
"""
import sys

import polars as pl


def money(col: str) -> pl.Expr:
    """Turn strings like "$1,097" into floats."""
    return (
        pl.col(col)
        .str.replace_all(r"[$,]", "")
        .cast(pl.Float64)
        .alias(col)
    )


def clean(raw_path: str) -> pl.DataFrame:
    df = pl.read_csv(raw_path, infer_schema_length=0)  # read everything as text first
    df = df.rename({c: c.strip().lstrip("\ufeff") for c in df.columns})  # strip spaces and BOM

    df = df.with_columns(
        money("Sale Price"),
        money("Retail Price"),
        pl.col("Shoe Size").cast(pl.Float64),
        pl.col("Order Date").str.strptime(pl.Date, "%m/%d/%y"),
        pl.col("Release Date").str.strptime(pl.Date, "%m/%d/%y"),
    )

    df = df.with_columns(
        (pl.col("Order Date") - pl.col("Release Date")).dt.total_days().alias("days_since_release"),
        (pl.col("Sale Price") / pl.col("Retail Price")).alias("price_ratio"),
    )

    # Drop rows with missing values and obviously bad records.
    df = df.drop_nulls().filter(
        (pl.col("Sale Price") > 0)
        & (pl.col("Retail Price") > 0)
        & (pl.col("days_since_release") >= -30)
    )

    return df.rename(
        {
            "Order Date": "order_date",
            "Brand": "brand",
            "Sneaker Name": "sneaker_name",
            "Sale Price": "sale_price",
            "Retail Price": "retail_price",
            "Release Date": "release_date",
            "Shoe Size": "shoe_size",
            "Buyer Region": "buyer_region",
        }
    )


if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    out = clean(src)
    out.write_parquet(dst)
    print(f"Cleaned {out.height:,} rows -> {dst}")
