"""
AURA :: Insight Generation
Converts the technical pipeline output into plain-English, business-facing
insights. Uses the Claude API for richer narrative generation if an
ANTHROPIC_API_KEY is available in the environment; otherwise falls back
to a solid template-based summary so the app always works out of the box.
"""
from __future__ import annotations
import os
import json


def generate_insights(profile: dict, problem: dict, model_results: dict, explanation: dict) -> dict:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if api_key:
        try:
            return _generate_with_llm(profile, problem, model_results, explanation, api_key)
        except Exception as e:
            fallback = _generate_template(profile, problem, model_results, explanation)
            fallback["note"] = f"LLM narrative unavailable ({e}); showing rule-based summary instead."
            return fallback
    return _generate_template(profile, problem, model_results, explanation)


def _generate_template(profile: dict, problem: dict, model_results: dict, explanation: dict) -> dict:
    best = model_results["results"][0]
    problem_type = problem["problem_type"]
    target = problem["target"]

    top_features = [f["feature"] for f in explanation.get("feature_importance", [])[:5]]
    top_feat_str = ", ".join(top_features) if top_features else "the available features"

    summary_lines = []
    summary_lines.append(
        f"AURA analyzed {profile['n_rows']:,} records across {profile['n_cols']} columns "
        f"and identified this as a {problem_type.replace('_', ' ')} problem predicting '{target}'."
    )

    if "classification" in problem_type:
        summary_lines.append(
            f"The best-performing model was {best['model']}, reaching "
            f"{best['metrics'].get('accuracy', 'N/A')}% accuracy and an F1 score of "
            f"{best['metrics'].get('f1', 'N/A')}% on held-out data."
        )
        if problem.get("is_imbalanced"):
            summary_lines.append(
                f"Note: the target classes are imbalanced (minority class is only "
                f"{problem.get('minority_class_pct')}% of the data), so precision/recall matter "
                f"more here than raw accuracy."
            )
    else:
        summary_lines.append(
            f"The best-performing model was {best['model']}, achieving an R² of "
            f"{best['metrics'].get('r2', 'N/A')} with an average error (MAE) of "
            f"{best['metrics'].get('mae', 'N/A')} on held-out data."
        )

    summary_lines.append(f"The strongest drivers of the outcome were: {top_feat_str}.")

    if profile.get("overall_missing_pct", 0) > 5:
        summary_lines.append(
            f"Data quality note: about {profile['overall_missing_pct']}% of all cells were missing "
            f"before cleaning and were imputed automatically."
        )

    recommendations = _template_recommendations(problem_type, top_features, problem)

    return {
        "source": "template",
        "executive_summary": " ".join(summary_lines),
        "recommendations": recommendations,
    }


def _template_recommendations(problem_type: str, top_features: list[str], problem: dict) -> list[str]:
    recs = []
    if "classification" in problem_type:
        recs.append(f"Prioritize monitoring '{top_features[0]}'" if top_features else "Monitor top drivers closely")
        recs.append("Set up alerts for records where the model predicts the positive class with high confidence, and route them to the relevant team for action.")
        if problem.get("is_imbalanced"):
            recs.append("Because of class imbalance, consider optimizing for recall or using a custom decision threshold rather than the default 0.5 cutoff.")
    else:
        recs.append(f"Focus improvement efforts on '{top_features[0]}', the strongest predictor of the outcome." if top_features else "Investigate the top numeric drivers of the target.")
        recs.append("Track model error (MAE/RMSE) over time to catch drift as new data comes in.")
    recs.append("Retrain the model periodically as new data accumulates to keep predictions accurate.")
    return recs


def _generate_with_llm(profile: dict, problem: dict, model_results: dict, explanation: dict, api_key: str) -> dict:
    import anthropic

    client = anthropic.Anthropic(api_key=api_key)

    payload = {
        "dataset_shape": {"rows": profile["n_rows"], "cols": profile["n_cols"]},
        "problem": problem,
        "best_model": model_results["results"][0],
        "all_models": model_results["results"],
        "top_features": explanation.get("feature_importance", [])[:8],
    }

    prompt = (
        "You are AURA, an autonomous AI data scientist. Given this JSON summary of a completed "
        "machine learning analysis, write a business-facing report. Respond ONLY with JSON in this "
        "exact shape, no markdown fences, no preamble:\n"
        '{"executive_summary": "2-4 sentences in plain English explaining what was found and how good the model is", '
        '"recommendations": ["3-5 short, concrete, actionable business recommendations"]}\n\n'
        f"Analysis JSON:\n{json.dumps(payload, default=str)}"
    )

    resp = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=800,
        messages=[{"role": "user", "content": prompt}],
    )
    text = "".join(block.text for block in resp.content if hasattr(block, "text"))
    text = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    parsed = json.loads(text)
    parsed["source"] = "claude"
    return parsed
