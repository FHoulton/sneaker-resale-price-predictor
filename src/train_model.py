"""Train a Random Forest that predicts sneaker resale price.

Usage:
    python src/train_model.py data/clean.parquet models/model.joblib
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

CATEGORICAL = ["sneaker_name", "buyer_region"]
NUMERIC = ["shoe_size", "retail_price", "days_since_release"]
TARGET = "sale_price"


def build_pipeline() -> Pipeline:
    pre = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
            ("num", "passthrough", NUMERIC),
        ]
    )
    model = RandomForestRegressor(n_estimators=150, max_depth=20, n_jobs=-1, random_state=42)
    return Pipeline([("prep", pre), ("rf", model)])


def main(clean_path: str, model_path: str) -> None:
    df = pd.read_parquet(clean_path)
    X, y = df[CATEGORICAL + NUMERIC], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    pipe = build_pipeline().fit(X_train, y_train)
    pred = pipe.predict(X_test)

    metrics = {
        "mae": float(mean_absolute_error(y_test, pred)),
        "rmse": float(np.sqrt(np.mean((y_test - pred) ** 2))),
        "r2": float(r2_score(y_test, pred)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
    }
    print(json.dumps(metrics, indent=2))

    joblib.dump(pipe, model_path)
    with open(model_path.replace(".joblib", "_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
