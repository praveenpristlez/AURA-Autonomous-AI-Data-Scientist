# AURA — Autonomous AI Data Scientist

AURA takes a raw CSV, and on its own:

```
UPLOAD DATASET → UNDERSTAND DATA → PROFILE DATA → CLEAN DATA →
DETECT PROBLEM TYPE → GENERATE FEATURES → TRAIN CANDIDATE MODELS →
COMPARE MODELS → SELECT BEST MODEL → EXPLAIN MODEL (SHAP) →
GENERATE INSIGHTS → CREATE REPORT
```

...and shows the whole thing in a live dashboard.

## 1. Install

Requires Python 3.10+.

```bash
cd aura
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Run

```bash
streamlit run app.py
```

This opens the dashboard in your browser (usually `http://localhost:8501`).

## 3. Use it

1. In the sidebar, upload a CSV — or pick one of the two built-in sample datasets
   (customer churn / housing prices) to try it instantly with no file needed.
2. Pick the target column you want AURA to predict (it auto-guesses one).
3. Optional: paste an Anthropic API key in the sidebar. If provided, AURA uses
   Claude to write a richer, more specific business narrative in the "AI Insights"
   tab. Without a key, AURA still works fully — it falls back to a solid
   rule-based summary.
4. Click **🚀 Run AURA**.

You'll get:
- **Overview** — KPIs, model leaderboard, top predictive drivers, class balance
- **Data Profile** — column-by-column stats, missingness, cleaning actions taken, correlation heatmap
- **Model Comparison** — every candidate model trained (Logistic/Linear Regression,
  Random Forest, XGBoost) with full metrics, best one highlighted
- **Explainability** — SHAP-based feature importance for the winning model
- **AI Insights** — plain-English executive summary + recommended actions,
  downloadable as JSON
- **Predictions** — the winning model's predictions on held-out test data

## Project structure

```
aura/
├── app.py                     # Streamlit dashboard (the UI)
├── aura_engine/
│   ├── profiling.py           # Understand + profile raw data
│   ├── cleaning.py            # Missing values, duplicates, constant columns
│   ├── problem_detection.py   # Classification vs regression, class balance
│   ├── features.py            # Encoding, date extraction, feature matrix
│   ├── modeling.py            # Trains & compares candidate models
│   ├── explainability.py      # SHAP explanations (+ fallback importances)
│   ├── insights.py            # Business-language summary (Claude or template)
│   └── pipeline.py            # Orchestrates all of the above end to end
├── requirements.txt
├── sample_churn.csv           # Example dataset (binary classification)
└── sample_multiclass.csv      # Example dataset (multiclass classification)
```

## Using the engine without the UI

The pipeline is fully decoupled from Streamlit, so you can call it directly:

```python
import pandas as pd
from aura_engine.pipeline import run_pipeline

df = pd.read_csv("your_data.csv")
report = run_pipeline(df, target="your_target_column")

print(report["best_model_name"])
print(report["model_comparison"])
print(report["insights"]["executive_summary"])
```

## Notes on how AURA makes decisions

- **Target column**: if you don't specify one, AURA guesses based on common
  names (churn, target, label, outcome, etc.), falling back to the last column.
- **Problem type**: numeric target with many unique values → regression;
  otherwise → binary or multiclass classification.
- **Identifier columns** (IDs, UUIDs, fully-unique text columns) are dropped
  automatically — they'd otherwise leak into the model as noise.
- **Dates** are auto-detected and split into year/month/day-of-week features.
- **Categoricals** with ≤15 categories are one-hot encoded; higher-cardinality
  ones are label-encoded.
- **Model selection** is based on F1 score for classification, R² for regression.
