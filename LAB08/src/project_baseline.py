"""Individual project milestone: Lab 4 data pipeline + trained baseline + metrics.json.

Pipeline (Lab 4): load OpenML Adult v2 -> validate ranges -> remove duplicates -> derived features
(capital_net, hours_per_age) -> label-encode categoricals -> 80/20 split (seed 42) -> median-impute
numeric columns -> logistic regression baseline.
Outputs: metrics.json (repo root), models/project_baseline.joblib, models/preprocessor.joblib
"""
import hashlib
import json
import platform
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.datasets import fetch_openml
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from common import MODELS, ROOT

SEED = 42


def validate(df):
    return {
        "age_violations": int(((df["age"] < 17) | (df["age"] > 90)).sum()),
        "hours_violations": int(((df["hours-per-week"] < 1) | (df["hours-per-week"] > 99)).sum()),
        "capital_gain_violations": int(((df["capital-gain"] < 0) | (df["capital-gain"] > 99999)).sum()),
        "capital_loss_violations": int(((df["capital-loss"] < 0) | (df["capital-loss"] > 4356)).sum()),
        "question_mark_cells": int(sum((df[c].astype(str) == "?").sum() for c in df.columns)),
        "nan_cells_per_column": {c: int(n) for c, n in df.isna().sum().items() if n > 0},
    }


def main():
    t_start = time.perf_counter()
    df = fetch_openml(name="adult", version=2, as_frame=True).frame
    print("Rows:", df.shape[0], "Columns:", df.shape[1])

    checks = validate(df)
    print("Validation:", checks)
    num_cols = list(df.select_dtypes(include=["int64", "float64"]).columns)  # the 6 original numeric columns

    # cleaning
    n_dupes = int(df.duplicated().sum())
    df_clean = df.drop_duplicates().copy()
    print(f"Duplicates removed: {n_dupes} (rows {len(df)} -> {len(df_clean)})")

    # derived features
    df_clean["capital_net"] = df_clean["capital-gain"] - df_clean["capital-loss"]
    df_clean["hours_per_age"] = df_clean["hours-per-week"] / (df_clean["age"] - 16)

    dataset_hash = hashlib.sha256(df_clean.to_csv(index=False).encode()).hexdigest()
    print("Dataset SHA256:", dataset_hash)

    # encoding
    df_model = df_clean.copy()
    for col in df_model.select_dtypes(include=["category"]).columns:
        df_model[col] = LabelEncoder().fit_transform(df_model[col])
    X = df_model.drop("class", axis=1)
    y = df_model["class"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)
    print("Train:", X_train.shape, "Test:", X_test.shape)

    # imputation: fit on train only
    imputer = SimpleImputer(strategy="median")
    X_train = X_train.copy()
    X_test = X_test.copy()
    X_train[num_cols] = imputer.fit_transform(X_train[num_cols])
    X_test[num_cols] = imputer.transform(X_test[num_cols])

    # baseline model
    model = LogisticRegression(max_iter=1000)
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    train_s = time.perf_counter() - t0
    pred = model.predict(X_test)
    acc, f1 = accuracy_score(y_test, pred), f1_score(y_test, pred)
    print(f"Accuracy: {acc:.4f}  F1: {f1:.4f}  (Lab 4 reported 0.8204 / 0.5253)")

    joblib.dump(model, MODELS / "project_baseline.joblib")
    joblib.dump(imputer, MODELS / "preprocessor.joblib")

    # single-row inference latency
    row = X_test.iloc[[0]]
    for _ in range(20):
        model.predict(row)
    ts = []
    for _ in range(200):
        t = time.perf_counter()
        model.predict(row)
        ts.append((time.perf_counter() - t) * 1000)

    metrics = {
        "project": "Adult income classification (OpenML adult v2)",
        "model": "LogisticRegression(max_iter=1000)",
        "seed": SEED,
        "rows_raw": int(len(df)),
        "rows_after_dedup": int(len(df_clean)),
        "duplicates_removed": n_dupes,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "n_features": int(X_train.shape[1]),
        "positive_class_rate_test": float(np.mean(y_test)),
        "accuracy": float(acc),
        "f1_score": float(f1),
        "train_seconds": float(train_s),
        "inference_latency_ms_median_1row": float(np.median(ts)),
        "model_size_kb": (MODELS / "project_baseline.joblib").stat().st_size / 1024,
        "dataset_sha256": dataset_hash,
        "validation": checks,
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                     "pandas": pd.__version__, "numpy": np.__version__},
        "total_runtime_seconds": float(time.perf_counter() - t_start),
    }
    with open(ROOT / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("saved metrics.json and models/project_baseline.joblib")


if __name__ == "__main__":
    main()