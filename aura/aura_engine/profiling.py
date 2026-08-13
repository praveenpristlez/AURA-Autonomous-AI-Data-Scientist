"""
AURA :: Data Understanding & Profiling
Inspects a raw dataframe and produces a structured profile describing
shape, types, missingness, cardinality, and correlations.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def profile_dataset(df: pd.DataFrame) -> dict:
    n_rows, n_cols = df.shape

    col_profiles = []
    for col in df.columns:
        s = df[col]
        missing = int(s.isna().sum())
        missing_pct = round(100 * missing / max(n_rows, 1), 2)
        n_unique = int(s.nunique(dropna=True))
        dtype = str(s.dtype)

        if pd.api.types.is_numeric_dtype(s):
            kind = "numeric"
            stats = {
                "mean": _safe(s.mean()),
                "std": _safe(s.std()),
                "min": _safe(s.min()),
                "max": _safe(s.max()),
                "median": _safe(s.median()),
            }
        elif pd.api.types.is_datetime64_any_dtype(s):
            kind = "datetime"
            stats = {"min": str(s.min()), "max": str(s.max())}
        else:
            # try to detect if it's actually a date stored as string
            kind = "categorical" if n_unique <= max(50, int(0.05 * n_rows)) else "text/high-cardinality"
            top = s.value_counts(dropna=True).head(5).to_dict()
            stats = {"top_values": {str(k): int(v) for k, v in top.items()}}

        col_profiles.append({
            "column": col,
            "dtype": dtype,
            "kind": kind,
            "missing": missing,
            "missing_pct": missing_pct,
            "n_unique": n_unique,
            "stats": stats,
        })

    duplicates = int(df.duplicated().sum())

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    corr = {}
    if len(numeric_cols) >= 2:
        corr_matrix = df[numeric_cols].corr(numeric_only=True).round(3)
        corr = corr_matrix.to_dict()

    overall_missing_pct = round(100 * df.isna().sum().sum() / (n_rows * n_cols), 2) if n_rows and n_cols else 0

    return {
        "n_rows": n_rows,
        "n_cols": n_cols,
        "duplicates": duplicates,
        "overall_missing_pct": overall_missing_pct,
        "columns": col_profiles,
        "correlations": corr,
        "numeric_columns": numeric_cols,
        "categorical_columns": [c["column"] for c in col_profiles if c["kind"] == "categorical"],
    }


def _safe(v):
    if v is None:
        return None
    try:
        if np.isnan(v):
            return None
    except TypeError:
        pass
    return round(float(v), 4) if isinstance(v, (int, float, np.floating, np.integer)) else v
