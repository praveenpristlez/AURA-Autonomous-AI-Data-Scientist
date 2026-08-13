"""
AURA :: Explainability
Uses SHAP to explain the best model's predictions, falling back to
built-in feature_importances_ / coefficients if SHAP can't handle
the model type or the dataset is too large for a fast explanation.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def explain_model(model, X_train: pd.DataFrame, X_test: pd.DataFrame, feature_names: list[str], max_rows: int = 200) -> dict:
    sample = X_test.sample(min(len(X_test), max_rows), random_state=42) if len(X_test) > 0 else X_test

    try:
        import shap
        model_type = type(model).__name__

        if "XGB" in model_type or "RandomForest" in model_type:
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(sample)
        else:
            background = X_train.sample(min(len(X_train), 100), random_state=42)
            explainer = shap.LinearExplainer(model, background) if "Linear" in model_type or "Logistic" in model_type \
                else shap.Explainer(model, background)
            shap_values = explainer(sample)
            shap_values = shap_values.values if hasattr(shap_values, "values") else shap_values

        # Handle multiclass/binary outputs in whichever shape this SHAP version returns
        if isinstance(shap_values, list):
            # list of (rows, features) arrays, one per class
            abs_vals = np.mean([np.abs(sv) for sv in shap_values], axis=0)  # -> (rows, features)
            mean_abs_shap = abs_vals.mean(axis=0)
        else:
            arr = np.array(shap_values)
            if arr.ndim == 3:
                n_rows_dim = sample.shape[0]
                n_feat_dim = len(feature_names)
                # figure out which axis is rows/features/classes by matching known sizes
                if arr.shape[0] == n_rows_dim and arr.shape[1] == n_feat_dim:
                    # (rows, features, classes)
                    abs_vals = np.abs(arr).mean(axis=2)  # -> (rows, features)
                elif arr.shape[1] == n_rows_dim and arr.shape[2] == n_feat_dim:
                    # (classes, rows, features)
                    abs_vals = np.abs(arr).mean(axis=0)  # -> (rows, features)
                else:
                    abs_vals = np.abs(arr).reshape(-1, n_feat_dim)
                mean_abs_shap = abs_vals.mean(axis=0)
            else:
                mean_abs_shap = np.abs(arr).mean(axis=0)
        importance = sorted(
            zip(feature_names, mean_abs_shap.tolist()),
            key=lambda t: t[1], reverse=True
        )
        return {
            "method": "SHAP",
            "feature_importance": [{"feature": f, "importance": round(v, 5)} for f, v in importance[:20]],
        }
    except Exception as e:
        return _fallback_importance(model, feature_names, error=str(e))


def _fallback_importance(model, feature_names: list[str], error: str | None = None) -> dict:
    importance_vals = None
    if hasattr(model, "feature_importances_"):
        importance_vals = model.feature_importances_
    elif hasattr(model, "coef_"):
        coef = model.coef_
        importance_vals = np.abs(coef[0]) if coef.ndim > 1 else np.abs(coef)

    if importance_vals is None:
        return {"method": "none", "feature_importance": [], "note": f"Could not compute importance ({error})"}

    pairs = sorted(zip(feature_names, importance_vals.tolist()), key=lambda t: t[1], reverse=True)
    return {
        "method": "model_native_importance",
        "feature_importance": [{"feature": f, "importance": round(v, 5)} for f, v in pairs[:20]],
        "note": f"SHAP unavailable, used native importances ({error})" if error else None,
    }
