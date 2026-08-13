"""
AURA :: Candidate Model Training & Comparison
Trains several candidate models appropriate to the detected problem
type, scores them on a held-out test set, and selects the best one.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score, precision_score, recall_score,
    r2_score, mean_absolute_error, mean_squared_error,
)

try:
    from xgboost import XGBClassifier, XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False


def train_and_compare(X: pd.DataFrame, y: pd.Series, problem_type: str, random_state: int = 42) -> dict:
    is_classification = "classification" in problem_type
    stratify = y if is_classification else None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=stratify
    )

    candidates = {}
    if is_classification:
        candidates["Logistic Regression"] = LogisticRegression(max_iter=1000, random_state=random_state)
        candidates["Random Forest"] = RandomForestClassifier(n_estimators=300, random_state=random_state, n_jobs=-1)
        if HAS_XGB:
            candidates["XGBoost"] = XGBClassifier(
                n_estimators=300, max_depth=5, learning_rate=0.08,
                subsample=0.9, colsample_bytree=0.9,
                random_state=random_state, eval_metric="logloss", n_jobs=-1,
            )
    else:
        candidates["Linear Regression"] = LinearRegression()
        candidates["Random Forest"] = RandomForestRegressor(n_estimators=300, random_state=random_state, n_jobs=-1)
        if HAS_XGB:
            candidates["XGBoost"] = XGBRegressor(
                n_estimators=300, max_depth=5, learning_rate=0.08,
                subsample=0.9, colsample_bytree=0.9,
                random_state=random_state, n_jobs=-1,
            )

    results = []
    fitted_models = {}

    for name, model in candidates.items():
        model.fit(X_train, y_train)
        fitted_models[name] = model
        preds = model.predict(X_test)

        if is_classification:
            avg = "binary" if y.nunique() == 2 else "weighted"
            metrics = {
                "accuracy": round(float(accuracy_score(y_test, preds)) * 100, 2),
                "f1": round(float(f1_score(y_test, preds, average=avg, zero_division=0)) * 100, 2),
                "precision": round(float(precision_score(y_test, preds, average=avg, zero_division=0)) * 100, 2),
                "recall": round(float(recall_score(y_test, preds, average=avg, zero_division=0)) * 100, 2),
            }
            try:
                if y.nunique() == 2:
                    proba = model.predict_proba(X_test)[:, 1]
                    metrics["roc_auc"] = round(float(roc_auc_score(y_test, proba)) * 100, 2)
                else:
                    proba = model.predict_proba(X_test)
                    metrics["roc_auc"] = round(float(roc_auc_score(y_test, proba, multi_class="ovr")) * 100, 2)
            except Exception:
                metrics["roc_auc"] = None
            primary_metric = metrics["f1"]
        else:
            metrics = {
                "r2": round(float(r2_score(y_test, preds)), 4),
                "mae": round(float(mean_absolute_error(y_test, preds)), 4),
                "rmse": round(float(np.sqrt(mean_squared_error(y_test, preds))), 4),
            }
            primary_metric = metrics["r2"]

        results.append({"model": name, "metrics": metrics, "primary_metric": primary_metric})

    results.sort(key=lambda r: r["primary_metric"], reverse=True)
    best_name = results[0]["model"]
    best_model = fitted_models[best_name]

    return {
        "problem_type": problem_type,
        "results": results,
        "best_model_name": best_name,
        "best_model": best_model,
        "X_train": X_train, "X_test": X_test,
        "y_train": y_train, "y_test": y_test,
        "fitted_models": fitted_models,
    }
