"""
AURA :: Data Cleaning
Handles missing values, duplicates, and obvious data quality issues.
Returns the cleaned dataframe plus a log of every action taken so
the pipeline stays explainable.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def clean_dataset(df: pd.DataFrame, target: str | None = None) -> tuple[pd.DataFrame, list[str]]:
    log = []
    df = df.copy()

    # 1. Drop exact duplicate rows
    n_dupes = int(df.duplicated().sum())
    if n_dupes:
        df = df.drop_duplicates()
        log.append(f"Removed {n_dupes} exact duplicate row(s).")

    # 2. Drop rows where target is missing (can't train/evaluate on those)
    if target and target in df.columns:
        before = len(df)
        df = df.dropna(subset=[target])
        dropped = before - len(df)
        if dropped:
            log.append(f"Dropped {dropped} row(s) with missing target '{target}'.")

    # 3. Drop columns that are entirely empty or constant (zero signal)
    for col in list(df.columns):
        if col == target:
            continue
        if df[col].nunique(dropna=True) <= 1:
            df = df.drop(columns=[col])
            log.append(f"Dropped column '{col}' (constant / no variance).")

    # 4. Impute missing values
    for col in df.columns:
        if col == target:
            continue
        missing = df[col].isna().sum()
        if missing == 0:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            log.append(f"Imputed {missing} missing value(s) in numeric column '{col}' with median ({round(median_val, 3)}).")
        else:
            mode_val = df[col].mode(dropna=True)
            fill_val = mode_val.iloc[0] if len(mode_val) else "Unknown"
            df[col] = df[col].fillna(fill_val)
            log.append(f"Imputed {missing} missing value(s) in column '{col}' with mode ('{fill_val}').")

    # 5. Strip whitespace on string/object columns
    obj_cols = df.select_dtypes(include=["object"]).columns
    for col in obj_cols:
        df[col] = df[col].astype(str).str.strip()

    if not log:
        log.append("Dataset was already clean — no missing values, duplicates, or constant columns found.")

    return df, log
