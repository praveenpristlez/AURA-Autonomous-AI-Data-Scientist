"""
AURA — Autonomous AI Data Scientist
Streamlit dashboard front-end for the aura_engine pipeline.

Run with:  streamlit run app.py
"""
import io
import time
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

from aura_engine.pipeline import run_pipeline
from aura_engine.problem_detection import guess_target_column

st.set_page_config(
    page_title="AURA | Autonomous AI Data Scientist",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# THEME / STYLING
# ---------------------------------------------------------------------------
PLOTLY_TEMPLATE = "plotly_dark"
ACCENT = "#3EA6FF"
ACCENT2 = "#39D6C9"
ACCENT3 = "#A78BFA"
BG_CARD = "#141B29"
BG_APP = "#0B1120"

st.markdown(f"""
<style>
    .stApp {{ background-color: {BG_APP}; }}
    section[data-testid="stSidebar"] {{ background-color: #0E1524; border-right: 1px solid #1F2937; }}
    div[data-testid="stMetric"] {{
        background-color: {BG_CARD};
        border: 1px solid #1F2937;
        border-radius: 12px;
        padding: 16px 18px 10px 18px;
    }}
    div[data-testid="stMetric"] label {{ color: #94A3B8 !important; }}
    .aura-card {{
        background-color: {BG_CARD};
        border: 1px solid #1F2937;
        border-radius: 14px;
        padding: 20px 22px;
        margin-bottom: 16px;
    }}
    .aura-title {{
        font-size: 15px; font-weight: 600; color: #E2E8F0;
        letter-spacing: 0.02em; margin-bottom: 12px; text-transform: uppercase;
    }}
    .aura-badge {{
        display:inline-block; padding: 3px 10px; border-radius: 999px;
        font-size: 12px; font-weight: 600; margin-right: 6px;
    }}
    .badge-blue {{ background: rgba(62,166,255,0.15); color: {ACCENT}; }}
    .badge-green {{ background: rgba(57,214,201,0.15); color: {ACCENT2}; }}
    .badge-purple {{ background: rgba(167,139,250,0.15); color: {ACCENT3}; }}
    h1, h2, h3 {{ color: #F1F5F9 !important; }}
    .stTabs [data-baseweb="tab"] {{ color: #94A3B8; }}
    .stTabs [aria-selected="true"] {{ color: {ACCENT} !important; }}
    .aura-log-line {{ font-size: 13px; color: #94A3B8; padding: 3px 0; border-bottom: 1px solid #1a2333; }}
    footer {{visibility: hidden;}}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# HEADER
# ---------------------------------------------------------------------------
h_col1, h_col2 = st.columns([0.75, 0.25])
with h_col1:
    st.markdown("""
    <div style="display:flex; align-items:center; gap:12px; margin-bottom:4px;">
        <div style="width:34px; height:34px; border-radius:8px; background:linear-gradient(135deg,#3EA6FF,#39D6C9);
                    display:flex; align-items:center; justify-content:center; font-weight:700; color:#0B1120; font-size:15px;">
            A
        </div>
        <div style="font-size:22px; font-weight:600; color:#F1F5F9; letter-spacing:0.01em;">
            AURA <span style="color:#64748B; font-weight:400;">— Autonomous AI Data Scientist</span>
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.caption("Upload raw data. AURA profiles it, cleans it, trains and compares models, explains the winner, and writes the report automatically.")
with h_col2:
    st.write("")

if "report" not in st.session_state:
    st.session_state.report = None
if "df" not in st.session_state:
    st.session_state.df = None


def _demo_churn_df():
    np.random.seed(0)
    n = 2000
    tenure = np.random.randint(0, 72, n)
    monthly = np.round(np.random.uniform(20, 120, n), 2)
    contract = np.random.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.25, 0.20])
    support_calls = np.random.poisson(2, n)
    internet = np.random.choice(["DSL", "Fiber optic", "No"], n, p=[0.35, 0.45, 0.20])
    signup_date = pd.to_datetime("2020-01-01") + pd.to_timedelta(np.random.randint(0, 1500, n), unit="D")
    customer_id = [f"CUST-{i:05d}" for i in range(n)]
    churn_prob = 0.5 - tenure / 144 + (contract == "Month-to-month") * 0.25 + support_calls * 0.03 + (monthly > 90) * 0.1
    churn_prob = np.clip(churn_prob, 0.02, 0.95)
    churn = (np.random.rand(n) < churn_prob).astype(int)
    out = pd.DataFrame({
        "CustomerID": customer_id, "Tenure": tenure, "MonthlyCharges": monthly,
        "Contract": contract, "SupportCalls": support_calls, "InternetService": internet,
        "SignupDate": signup_date, "Churn": np.where(churn == 1, "Yes", "No"),
    })
    for col in ["MonthlyCharges", "InternetService"]:
        idx = np.random.choice(n, size=int(0.03 * n), replace=False)
        out.loc[idx, col] = np.nan
    return out


def _demo_housing_df():
    np.random.seed(1)
    n = 1000
    sqft = np.random.randint(500, 4000, n)
    bedrooms = np.random.randint(1, 6, n)
    age = np.random.randint(0, 50, n)
    loc = np.random.choice(["Downtown", "Suburb", "Rural"], n)
    price = sqft * 150 + bedrooms * 10000 - age * 500 + (loc == "Downtown") * 50000 + np.random.normal(0, 20000, n)
    return pd.DataFrame({"SqFt": sqft, "Bedrooms": bedrooms, "Age": age, "Location": loc, "Price": price.round(2)})


# ---------------------------------------------------------------------------
# SIDEBAR — UPLOAD & CONFIG
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Dataset")
    uploaded = st.file_uploader("Upload a CSV file", type=["csv"])

    demo = st.selectbox(
        "...or try a sample dataset",
        ["— none —", "Customer Churn (classification)", "Housing Prices (regression)"],
    )

    df = None
    if uploaded is not None:
        df = pd.read_csv(uploaded)
        st.session_state.source_name = uploaded.name
    elif demo != "— none —":
        if demo.startswith("Customer"):
            df = _demo_churn_df()
        elif demo.startswith("Housing"):
            df = _demo_housing_df()
        st.session_state.source_name = demo

    if df is not None:
        st.session_state.df = df

    st.markdown("---")
    st.markdown("### Target Column")
    target = None
    if df is not None:
        guessed = guess_target_column(df)
        target = st.selectbox("What should AURA predict?", df.columns.tolist(),
                               index=df.columns.get_loc(guessed) if guessed in df.columns else len(df.columns) - 1)
    else:
        st.caption("Upload a dataset (or pick a sample) to choose a target.")

    st.markdown("---")
    api_key = st.text_input("Anthropic API key (optional)", type="password",
                             help="If provided, AURA uses Claude to write richer business narratives. Otherwise it uses a solid built-in template.")
    if api_key:
        import os
        os.environ["ANTHROPIC_API_KEY"] = api_key

    run_clicked = st.button("Run AURA", type="primary", width='stretch', disabled=(df is None or target is None))


# ---------------------------------------------------------------------------
# RUN PIPELINE
# ---------------------------------------------------------------------------
if run_clicked and st.session_state.df is not None and target:
    progress_bar = st.progress(0, text="Starting AURA pipeline...")
    stage_placeholder = st.empty()

    def cb(stage, pct):
        progress_bar.progress(pct / 100, text=f"{stage}...")

    with st.spinner("Running pipeline..."):
        try:
            report = run_pipeline(st.session_state.df, target=target, progress_cb=cb)
            st.session_state.report = report
            st.session_state.target = target
            progress_bar.progress(100, text="Done!")
            time.sleep(0.3)
            progress_bar.empty()
        except Exception as e:
            progress_bar.empty()
            st.error(f"Pipeline error: {e}")
            st.session_state.report = None


# ---------------------------------------------------------------------------
# EMPTY STATE
# ---------------------------------------------------------------------------
if st.session_state.report is None:
    st.markdown("""
    <div class="aura-card" style="text-align:center; padding: 60px 30px;">
        <h3>Welcome to AURA</h3>
        <p style="color:#94A3B8; max-width:640px; margin:0 auto;">
            Upload a CSV in the sidebar (or pick a sample dataset), choose the column you want to predict,
            and hit <b>Run AURA</b>. It will understand your data, clean it, detect whether it's a
            classification or regression problem, train and compare multiple models, explain the winner
            with SHAP, and generate a business-ready report — all on its own.
        </p>
    </div>
    """, unsafe_allow_html=True)
    if st.session_state.df is not None:
        st.markdown('<div class="aura-title">Preview of loaded data</div>', unsafe_allow_html=True)
        st.dataframe(st.session_state.df.head(20), width='stretch')
    st.stop()


# ---------------------------------------------------------------------------
# RESULTS DASHBOARD
# ---------------------------------------------------------------------------
report = st.session_state.report
best = report["model_comparison"][0]
problem = report["problem"]
is_clf = "classification" in problem["problem_type"]

# --- KPI ROW ---------------------------------------------------------------
k1, k2, k3, k4 = st.columns(4)
k1.metric("Rows Analyzed", f"{report['raw_shape']['rows']:,}")
k2.metric("Problem Type", problem["problem_type"].replace("_", " ").title())
if is_clf:
    k3.metric("Best Model Accuracy", f"{best['metrics'].get('accuracy', 0)}%")
    k4.metric("Best Model F1", f"{best['metrics'].get('f1', 0)}%")
else:
    k3.metric("Best Model R²", f"{best['metrics'].get('r2', 0)}")
    k4.metric("Best Model MAE", f"{best['metrics'].get('mae', 0)}")

st.caption(f"Pipeline completed in {report['elapsed_seconds']}s · Best model: **{report['best_model_name']}** · "
           f"Target: **{problem['target']}** · Features engineered: **{report['feature_count']}**")

st.markdown("")

tabs = st.tabs(["Overview", "Data Profile", "Model Comparison", "Explainability", "AI Insights", "Predictions"])

# --- OVERVIEW ----------------------------------------------------------------
with tabs[0]:
    c1, c2 = st.columns([0.55, 0.45])
    with c1:
        st.markdown('<div class="aura-card">', unsafe_allow_html=True)
        st.markdown('<div class="aura-title">Model Leaderboard</div>', unsafe_allow_html=True)
        metric_key = "f1" if is_clf else "r2"
        names = [r["model"] for r in report["model_comparison"]]
        vals = [r["metrics"].get(metric_key, 0) for r in report["model_comparison"]]
        fig = go.Figure(go.Bar(
            x=vals, y=names, orientation="h",
            marker=dict(color=[ACCENT if n == report["best_model_name"] else "#334155" for n in names]),
            text=[f"{v}" for v in vals], textposition="outside",
        ))
        fig.update_layout(template=PLOTLY_TEMPLATE, height=280, margin=dict(l=10, r=10, t=10, b=10),
                           paper_bgcolor=BG_CARD, plot_bgcolor=BG_CARD,
                           xaxis_title=("F1 Score (%)" if is_clf else "R²"))
        st.plotly_chart(fig, width='stretch', config={"displayModeBar": False})
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="aura-card">', unsafe_allow_html=True)
        st.markdown('<div class="aura-title">Pipeline Stages Completed</div>', unsafe_allow_html=True)
        stages = ["Understand Data", "Profile Data", "Clean Data", "Detect Problem Type",
                  "Generate Features", "Train Candidates", "Compare Models", "Select Best Model",
                  "Explain Model (SHAP)", "Generate Insights", "Create Report"]
        cols = st.columns(4)
        for i, s in enumerate(stages):
            with cols[i % 4]:
                st.markdown(f"<div class='aura-log-line'>{s}</div>", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with c2:
        st.markdown('<div class="aura-card">', unsafe_allow_html=True)
        st.markdown('<div class="aura-title">Top Predictive Drivers</div>', unsafe_allow_html=True)
        fi = report["explanation"].get("feature_importance", [])[:8]
        if fi:
            fig2 = go.Figure(go.Bar(
                x=[f["importance"] for f in fi][::-1],
                y=[f["feature"] for f in fi][::-1],
                orientation="h",
                marker=dict(color=ACCENT2),
            ))
            fig2.update_layout(template=PLOTLY_TEMPLATE, height=320, margin=dict(l=10, r=10, t=10, b=10),
                                paper_bgcolor=BG_CARD, plot_bgcolor=BG_CARD)
            st.plotly_chart(fig2, width='stretch', config={"displayModeBar": False})
        else:
            st.caption("No feature importance available.")
        st.markdown('</div>', unsafe_allow_html=True)

        if is_clf:
            st.markdown('<div class="aura-card">', unsafe_allow_html=True)
            st.markdown('<div class="aura-title">Target Class Distribution</div>', unsafe_allow_html=True)
            dist = problem.get("class_distribution", {})
            fig3 = go.Figure(go.Pie(labels=list(dist.keys()), values=list(dist.values()), hole=0.55,
                                     marker=dict(colors=[ACCENT, ACCENT2, ACCENT3, "#F472B6"])))
            fig3.update_layout(template=PLOTLY_TEMPLATE, height=260, margin=dict(l=10, r=10, t=10, b=10),
                                paper_bgcolor=BG_CARD, plot_bgcolor=BG_CARD, showlegend=True)
            st.plotly_chart(fig3, width='stretch', config={"displayModeBar": False})
            if problem.get("is_imbalanced"):
                st.warning(f"Classes are imbalanced — minority class is only {problem['minority_class_pct']}% of the data.")
            st.markdown('</div>', unsafe_allow_html=True)

# --- DATA PROFILE --------------------------------------------------------
with tabs[1]:
    profile = report["profile"]
    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Columns", profile["n_cols"])
    p2.metric("Duplicate Rows Found", profile["duplicates"])
    p3.metric("Overall Missing %", f"{profile['overall_missing_pct']}%")
    p4.metric("Features After Engineering", report["feature_count"])

    st.markdown('<div class="aura-card">', unsafe_allow_html=True)
    st.markdown('<div class="aura-title">Column-by-Column Profile</div>', unsafe_allow_html=True)
    prof_df = pd.DataFrame(profile["columns"])[["column", "dtype", "kind", "missing_pct", "n_unique"]]
    st.dataframe(prof_df, width='stretch', height=320)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="aura-card">', unsafe_allow_html=True)
    st.markdown('<div class="aura-title">Cleaning Actions AURA Took</div>', unsafe_allow_html=True)
    for line in report["cleaning_log"]:
        st.markdown(f"<div class='aura-log-line'>{line}</div>", unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    numeric_cols = profile.get("numeric_columns", [])
    if len(numeric_cols) >= 2:
        st.markdown('<div class="aura-card">', unsafe_allow_html=True)
        st.markdown('<div class="aura-title">Correlation Heatmap (numeric columns)</div>', unsafe_allow_html=True)
        corr_df = pd.DataFrame(profile["correlations"])
        fig4 = px.imshow(corr_df, color_continuous_scale="Tealgrn", zmin=-1, zmax=1, text_auto=".2f")
        fig4.update_layout(template=PLOTLY_TEMPLATE, height=380, margin=dict(l=10, r=10, t=10, b=10),
                            paper_bgcolor=BG_CARD, plot_bgcolor=BG_CARD)
        st.plotly_chart(fig4, width='stretch', config={"displayModeBar": False})
        st.markdown('</div>', unsafe_allow_html=True)

# --- MODEL COMPARISON -----------------------------------------------------
with tabs[2]:
    st.markdown('<div class="aura-card">', unsafe_allow_html=True)
    st.markdown('<div class="aura-title">Candidate Models Trained by AURA</div>', unsafe_allow_html=True)
    comp_rows = []
    for r in report["model_comparison"]:
        row = {"Model": r["model"]}
        row.update(r["metrics"])
        comp_rows.append(row)
    comp_df = pd.DataFrame(comp_rows)
    st.dataframe(comp_df.style.highlight_max(
        subset=[c for c in comp_df.columns if c != "Model" and c not in ("mae", "rmse")],
        color="#134e3a"
    ), width='stretch')
    st.success(f"AURA selected **{report['best_model_name']}** as the best model.")
    st.markdown('</div>', unsafe_allow_html=True)

    metric_options = list(report["model_comparison"][0]["metrics"].keys())
    chosen_metric = st.selectbox("Compare models on:", metric_options)
    fig5 = go.Figure(go.Bar(
        x=[r["model"] for r in report["model_comparison"]],
        y=[r["metrics"].get(chosen_metric, 0) for r in report["model_comparison"]],
        marker=dict(color=[ACCENT, ACCENT2, ACCENT3][:len(report["model_comparison"])]),
        text=[r["metrics"].get(chosen_metric, 0) for r in report["model_comparison"]],
        textposition="outside",
    ))
    fig5.update_layout(template=PLOTLY_TEMPLATE, height=350, margin=dict(l=10, r=10, t=10, b=10),
                        paper_bgcolor=BG_CARD, plot_bgcolor=BG_CARD, yaxis_title=chosen_metric)
    st.plotly_chart(fig5, width='stretch', config={"displayModeBar": False})

# --- EXPLAINABILITY --------------------------------------------------------
with tabs[3]:
    exp = report["explanation"]
    st.markdown('<div class="aura-card">', unsafe_allow_html=True)
    st.markdown(f'<div class="aura-title">Feature Importance — method: {exp.get("method")}</div>', unsafe_allow_html=True)
    fi_df = pd.DataFrame(exp.get("feature_importance", []))
    if not fi_df.empty:
        fig6 = go.Figure(go.Bar(
            x=fi_df["importance"][::-1], y=fi_df["feature"][::-1], orientation="h",
            marker=dict(color=ACCENT),
        ))
        fig6.update_layout(template=PLOTLY_TEMPLATE, height=max(320, 24 * len(fi_df)),
                            margin=dict(l=10, r=10, t=10, b=10),
                            paper_bgcolor=BG_CARD, plot_bgcolor=BG_CARD)
        st.plotly_chart(fig6, width='stretch', config={"displayModeBar": False})
    else:
        st.info("No feature importance could be computed for this model.")
    if exp.get("note"):
        st.caption(exp["note"])
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="aura-card">', unsafe_allow_html=True)
    st.markdown('<div class="aura-title">How to read this</div>', unsafe_allow_html=True)
    st.write(
        "Each bar shows how much a feature moves the model's prediction, on average, across the "
        "evaluation set (mean |SHAP value|). Longer bars mean the feature has more influence on "
        "the outcome the model is predicting."
    )
    st.markdown('</div>', unsafe_allow_html=True)

# --- AI INSIGHTS ------------------------------------------------------------
with tabs[4]:
    ins = report["insights"]
    badge = "Claude-generated" if ins.get("source") == "claude" else "Rule-based (template)"
    st.markdown(f'<span class="aura-badge badge-purple">{badge}</span>', unsafe_allow_html=True)
    st.markdown('<div class="aura-card" style="margin-top:14px;">', unsafe_allow_html=True)
    st.markdown('<div class="aura-title">Executive Summary</div>', unsafe_allow_html=True)
    st.write(ins.get("executive_summary", ""))
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="aura-card">', unsafe_allow_html=True)
    st.markdown('<div class="aura-title">Recommended Actions</div>', unsafe_allow_html=True)
    for rec in ins.get("recommendations", []):
        st.markdown(f"- {rec}")
    st.markdown('</div>', unsafe_allow_html=True)

    if ins.get("note"):
        st.caption(ins["note"])

    import json as _json
    report_json = _json.dumps({k: v for k, v in report.items() if not k.startswith("_")}, indent=2, default=str)
    st.download_button(
        "Download Full Report (JSON)",
        data=report_json,
        file_name="aura_report.json",
        mime="application/json",
    )

# --- PREDICTIONS / LIVE INFERENCE -------------------------------------------
with tabs[5]:
    rt = report["_runtime"]
    st.markdown('<div class="aura-card">', unsafe_allow_html=True)
    st.markdown('<div class="aura-title">Predictions on Held-Out Test Data</div>', unsafe_allow_html=True)
    X_test = rt["X_test"]
    y_test = rt["y_test"]
    model = rt["model"]
    preds = model.predict(X_test)

    display_df = X_test.copy().reset_index(drop=True)
    display_df["Actual"] = y_test.reset_index(drop=True)
    display_df["Predicted"] = preds

    label_map = rt.get("target_label_mapping")
    if label_map and is_clf:
        display_df["Actual"] = display_df["Actual"].map(label_map)
        display_df["Predicted"] = display_df["Predicted"].map(label_map)
        try:
            proba = model.predict_proba(X_test)
            display_df["Confidence"] = proba.max(axis=1).round(3)
        except Exception:
            pass

    st.dataframe(display_df.head(50), width='stretch', height=380)
    st.markdown('</div>', unsafe_allow_html=True)

    if is_clf:
        correct = (display_df["Actual"] == display_df["Predicted"]).mean() * 100
        st.caption(f"Sample accuracy on this preview: {correct:.1f}%")
