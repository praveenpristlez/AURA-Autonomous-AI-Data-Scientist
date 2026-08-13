"""
AURA :: Problem Type Detection
Given a target column, decides whether this is binary classification,
multiclass classification, or regression, and reports class balance.
"""
from __future__ import annotations
import pandas as pd


def guess_target_column(df: pd.DataFrame) -> str | None:
    """Heuristic guess when the user doesn't specify a target."""
    candidates = ["churn", "target", "label", "y", "outcome", "class", "default", "fraud", "converted", "purchase"]
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        for lc, orig in lower_map.items():
            if cand == lc or cand in lc:
                return orig
    # fallback: last column, if it looks like a reasonable target
    last_col = df.columns[-1]
    return last_col


def detect_problem(df: pd.DataFrame, target: str) -> dict:
    s = df[target]
    n_unique = s.nunique(dropna=True)
    is_numeric = pd.api.types.is_numeric_dtype(s)

    if not is_numeric:
        problem_type = "binary_classification" if n_unique == 2 else "multiclass_classification"
    else:
        # numeric but low cardinality -> likely classification (e.g. 0/1 flags)
        if n_unique <= 10 and set(s.dropna().unique()).issubset(set(range(-1, 11))):
            problem_type = "binary_classification" if n_unique == 2 else "multiclass_classification"
        else:
            problem_type = "regression"

    result = {
        "target": target,
        "problem_type": problem_type,
        "n_classes": int(n_unique) if "classification" in problem_type else None,
    }

    if "classification" in problem_type:
        counts = s.value_counts(dropna=True)
        proportions = (counts / counts.sum()).round(4)
        result["class_distribution"] = {str(k): int(v) for k, v in counts.items()}
        result["class_proportions"] = {str(k): float(v) for k, v in proportions.items()}
        minority_pct = float(proportions.min()) * 100
        result["minority_class_pct"] = round(minority_pct, 2)
        result["is_imbalanced"] = minority_pct < 20.0
    else:
        result["target_mean"] = float(s.mean())
        result["target_std"] = float(s.std())
        result["target_min"] = float(s.min())
        result["target_max"] = float(s.max())

    return result
