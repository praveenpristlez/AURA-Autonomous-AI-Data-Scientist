"""
AURA :: Pipeline Orchestrator
Runs the full autonomous data-science workflow end to end:

UPLOAD -> UNDERSTAND -> PROFILE -> CLEAN -> DETECT PROBLEM ->
FEATURE ENGINEER -> TRAIN CANDIDATES -> COMPARE -> SELECT BEST ->
EXPLAIN -> GENERATE INSIGHTS -> REPORT
"""
from __future__ import annotations
import time
import pandas as pd

from . import profiling, cleaning, problem_detection, features, modeling, explainability, insights


def run_pipeline(df: pd.DataFrame, target: str | None = None, progress_cb=None) -> dict:
    """
    progress_cb: optional callable(stage: str, pct: int) for UI progress bars.
    """
    def emit(stage, pct):
        if progress_cb:
            progress_cb(stage, pct)

    t0 = time.time()

    emit("Understanding data", 5)
    raw_shape = df.shape

    emit("Profiling data", 15)
    profile = profiling.profile_dataset(df)

    if target is None:
        target = problem_detection.guess_target_column(df)
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found in dataset.")

    emit("Cleaning data", 30)
    clean_df, cleaning_log = cleaning.clean_dataset(df, target=target)

    emit("Detecting problem type", 40)
    problem = problem_detection.detect_problem(clean_df, target)

    emit("Generating features", 50)
    X, y, feature_names, feature_log = features.engineer_features(clean_df, target)

    emit("Training candidate models", 65)
    model_results = modeling.train_and_compare(X, y, problem["problem_type"])

    emit("Explaining best model", 85)
    explanation = explainability.explain_model(
        model_results["best_model"], model_results["X_train"], model_results["X_test"], feature_names
    )

    emit("Generating insights", 95)
    narrative = insights.generate_insights(profile, problem, model_results, explanation)

    emit("Report ready", 100)

    elapsed = round(time.time() - t0, 2)

    # Strip non-serializable model objects for the report payload
    slim_results = [{"model": r["model"], "metrics": r["metrics"]} for r in model_results["results"]]

    report = {
        "raw_shape": {"rows": raw_shape[0], "cols": raw_shape[1]},
        "profile": profile,
        "cleaning_log": cleaning_log,
        "problem": problem,
        "feature_log": feature_log,
        "feature_count": len(feature_names),
        "model_comparison": slim_results,
        "best_model_name": model_results["best_model_name"],
        "explanation": explanation,
        "insights": narrative,
        "elapsed_seconds": elapsed,
    }

    # Keep heavy objects available for downstream use (predictions tab, etc.)
    report["_runtime"] = {
        "model": model_results["best_model"],
        "fitted_models": model_results["fitted_models"],
        "feature_names": feature_names,
        "X_test": model_results["X_test"],
        "y_test": model_results["y_test"],
        "target_label_mapping": feature_log.get("target_label_mapping"),
    }

    return report
