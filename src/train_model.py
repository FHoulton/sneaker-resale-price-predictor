"""Train and compare three models that predict sneaker resale price.

Models (same 80/20 split, random_state=42):
    1. Baseline: median sale price of each sneaker
    2. Decision Tree
    3. Random Forest (100 trees)  <- saved as the app's model

Usage:
    python src/train_model.py data/clean.parquet models/model.joblib

Also writes models/model_metrics.json (used by the app's Model Performance tab).
"""
import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor

CATEGORICAL = ["sneaker_name", "buyer_region"]
NUMERIC = ["shoe_size", "retail_price", "days_since_release"]
TARGET = "sale_price"


def build_pipeline(model) -> Pipeline:
    pre = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
            ("num", "passthrough", NUMERIC),
        ]
    )
    return Pipeline([("prep", pre), ("model", model)])


def score(y_true, pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    pred = np.asarray(pred, dtype=float)
    return {
        "mae": float(mean_absolute_error(y_true, pred)),
        "rmse": float(np.sqrt(np.mean((y_true - pred) ** 2))),
        "r2": float(r2_score(y_true, pred)),
        "within_10_pct": float(np.mean(np.abs(pred - y_true) / y_true <= 0.10)),
    }


def feature_importance(pipe: Pipeline) -> dict:
    """Add up one-hot columns so each original feature gets one importance value."""
    names = pipe.named_steps["prep"].get_feature_names_out()
    values = pipe.named_steps["model"].feature_importances_
    groups = {"sneaker_name": 0.0, "buyer_region": 0.0, "shoe_size": 0.0,
              "retail_price": 0.0, "days_since_release": 0.0}
    for name, value in zip(names, values):
        for key in groups:
            if name.startswith(f"cat__{key}_") or name == f"num__{key}":
                groups[key] += float(value)
                break
    return dict(sorted(groups.items(), key=lambda kv: kv[1], reverse=True))


def train(df: pd.DataFrame):
    X, y = df[CATEGORICAL + NUMERIC], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 1. Baseline: median price per sneaker (global median for unseen sneakers)
    medians = y_train.groupby(X_train["sneaker_name"]).median()
    baseline_pred = X_test["sneaker_name"].map(medians).fillna(y_train.median())

    # 2. Decision tree and 3. random forest
    tree = build_pipeline(DecisionTreeRegressor(random_state=42)).fit(X_train, y_train)
    forest = build_pipeline(
        RandomForestRegressor(n_estimators=100, n_jobs=-1, random_state=42)
    ).fit(X_train, y_train)

    metrics = {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "baseline": score(y_test, baseline_pred),
        "decision_tree": score(y_test, tree.predict(X_test)),
        "random_forest": score(y_test, forest.predict(X_test)),
        "feature_importance": feature_importance(forest),
    }
    return forest, metrics


def main(clean_path: str, model_path: str) -> None:
    df = pd.read_parquet(clean_path)
    forest, metrics = train(df)
    print(json.dumps(metrics, indent=2))

    joblib.dump(forest, model_path, compress=3)
    with open(model_path.replace(".joblib", "_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
