"""
AURA :: Feature Engineering
Builds a model-ready feature matrix: encodes categoricals, extracts
date parts, scales numerics, and drops obvious identifier columns.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder


ID_LIKE_HINTS = ["id", "uuid", "guid", "index", "customerid", "customer_id", "rownumber"]


def _looks_like_identifier(col: str, s: pd.Series) -> bool:
    name = col.lower().replace(" ", "")
    if any(h in name for h in ID_LIKE_HINTS):
        return True
    if s.nunique(dropna=True) == len(s) and not pd.api.types.is_numeric_dtype(s):
        return True
    return False


def engineer_features(df: pd.DataFrame, target: str) -> tuple[pd.DataFrame, pd.Series, list[str], dict]:
    df = df.copy()
    log = {"dropped_identifiers": [], "encoded_categorical": [], "date_features": []}

    y_raw = df[target]
    X = df.drop(columns=[target])

    # Drop identifier-like columns
    for col in list(X.columns):
        if _looks_like_identifier(col, X[col]):
            X = X.drop(columns=[col])
            log["dropped_identifiers"].append(col)

    # Explode columns that are already proper datetime64 dtype
    for col in list(X.select_dtypes(include=["datetime64[ns]", "datetimetz"]).columns):
        X[f"{col}_year"] = X[col].dt.year
        X[f"{col}_month"] = X[col].dt.month
        X[f"{col}_dayofweek"] = X[col].dt.dayofweek
        X = X.drop(columns=[col])
        log["date_features"].append(col)

    # Try parsing object columns that look like dates
    for col in list(X.select_dtypes(include=["object"]).columns):
        try:
            parsed = pd.to_datetime(X[col], errors="coerce")
            if parsed.notna().mean() > 0.9:
                X[f"{col}_year"] = parsed.dt.year
                X[f"{col}_month"] = parsed.dt.month
                X[f"{col}_dayofweek"] = parsed.dt.dayofweek
                X = X.drop(columns=[col])
                log["date_features"].append(col)
        except Exception:
            continue

    # Encode remaining categoricals
    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    for col in cat_cols:
        n_unique = X[col].nunique(dropna=True)
        if n_unique <= 15:
            dummies = pd.get_dummies(X[col], prefix=col, dummy_na=False)
            X = pd.concat([X.drop(columns=[col]), dummies], axis=1)
        else:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
        log["encoded_categorical"].append(col)

    # Safety net: force any still-non-numeric column (unexpected dtypes, e.g. leftover
    # datetime/object) into a usable numeric form rather than letting the pipeline crash.
    for col in list(X.columns):
        if pd.api.types.is_bool_dtype(X[col]):
            X[col] = X[col].astype(int)
        elif pd.api.types.is_datetime64_any_dtype(X[col]):
            X[f"{col}_year"] = X[col].dt.year
            X[f"{col}_month"] = X[col].dt.month
            X = X.drop(columns=[col])
            log["date_features"].append(col)
        elif not pd.api.types.is_numeric_dtype(X[col]):
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            log["encoded_categorical"].append(col)

    # Fill any residual NaNs (e.g. from date parsing edge cases)
    X = X.fillna(X.median(numeric_only=True)).fillna(0)

    feature_names = X.columns.tolist()

    # Encode target if classification with string labels
    y = y_raw
    if not pd.api.types.is_numeric_dtype(y_raw):
        le_target = LabelEncoder()
        y = pd.Series(le_target.fit_transform(y_raw.astype(str)), index=y_raw.index, name=target)
        log["target_label_mapping"] = {int(i): str(c) for i, c in enumerate(le_target.classes_)}

    return X, y, feature_names, log
