"""
Streamlit web application for the Smart Energy Analytics ML System.

Modern, executive-ready dashboard integrating trained pipelines, E01-E09
controlled experiments, building clustering + new-building assignment,
Notebook 02 diagnostic figures, and all 3 bonus challenges (Exact TreeSHAP,
Robustness Testing, Dynamic Decision Threshold).

Does NOT retrain any models on startup.
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import confusion_matrix

# Allow importing shared modules from src/ regardless of launch working directory
APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.bonus import explain_single_prediction
from src.preprocessing import (
    CLUSTERING_CATEGORICAL,
    CLUSTERING_NUMERIC,
    prepare_inference_df,
)
from src.utils import (
    AUDIT_FILE,
    DATA_FILE,
    MODELS_DIR,
    classification_metrics,
    load_processed_data,
)

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------

METRICS_FILE = MODELS_DIR / "metrics_summary.json"
PROBS_FILE = MODELS_DIR / "test_eval_probs.json"
EXPERIMENTS_FILE = MODELS_DIR / "experiments_e01_e09.csv"
CLUSTERS_FILE = MODELS_DIR / "building_clusters.csv"
SHAP_GLOBAL_FILE = MODELS_DIR / "bonus_shap_importance.csv"
SHAP_LOCAL_FILE = MODELS_DIR / "bonus_shap_local.json"
ROBUSTNESS_FILE = MODELS_DIR / "bonus_robustness.csv"
THRESHOLD_CURVE_FILE = MODELS_DIR / "bonus_threshold_curve.csv"
BONUS_SUMMARY_FILE = MODELS_DIR / "bonus_summary.json"
FIGURES_DIR = MODELS_DIR / "figures"
SAMPLES_DIR = PROJECT_ROOT / "samples"

BRAND_PRIMARY = "#0b4f6c"
BRAND_TEAL = "#0ea5a4"
BRAND_NAVY = "#0b2545"
BRAND_AMBER = "#d97706"
BRAND_RED = "#dc2626"
BRAND_GREEN = "#059669"
PLOT_PALETTE = ["#0b4f6c", "#0ea5a4", "#f59e0b", "#6366f1", "#dc2626", "#059669"]

REG_MODELS = {
    "XGBoost Regressor": "xgboost_reg",
    "Decision Tree Regressor": "decision_tree_reg",
    "AdaBoost Regressor": "adaboost_reg",
    "Linear Regression": "linear_regression",
}

CLF_MODELS = {
    "XGBoost Classifier": "xgboost_clf",
    "Decision Tree Classifier": "decision_tree_clf",
    "AdaBoost Classifier": "adaboost_clf",
    "Logistic Regression": "logistic_regression",
}

BUILDING_TYPES = [
    "Education",
    "Office",
    "Entertainment/public assembly",
    "Lodging/residential",
    "Healthcare",
    "Public services",
    "Retail",
    "Warehouse/storage",
    "Parking",
    "Religious worship",
    "Utility",
    "Other",
    "Unknown",
]


# ---------------------------------------------------------------------------
# Design System & UI Helpers
# ---------------------------------------------------------------------------

def inject_styles():
    """Apply a clean, modern Smart Energy design theme (no external CDNs)."""
    st.markdown(
        f"""
        <style>
          /* Page canvas */
          .stApp {{
            background-color: #f4f7fb;
          }}
          .block-container {{
            padding-top: 1.4rem;
            padding-bottom: 2.5rem;
            max-width: 1280px;
          }}

          /* Dark executive sidebar */
          [data-testid="stSidebar"] {{
            background: linear-gradient(180deg, {BRAND_NAVY} 0%, #10325a 100%);
          }}
          [data-testid="stSidebar"] * {{
            color: #e8f1f8;
          }}
          [data-testid="stSidebar"] hr {{
            border-color: rgba(255,255,255,0.14);
          }}
          [data-testid="stSidebar"] [data-baseweb="radio"] label {{
            padding: 6px 10px;
            border-radius: 8px;
            margin-bottom: 2px;
            transition: background 0.15s ease;
          }}
          [data-testid="stSidebar"] [data-baseweb="radio"] label:hover {{
            background: rgba(14, 165, 164, 0.22);
          }}

          /* Hero banner */
          .se-hero {{
            background: linear-gradient(125deg, {BRAND_NAVY} 0%, {BRAND_PRIMARY} 58%, {BRAND_TEAL} 100%);
            color: #ffffff;
            padding: 1.7rem 2rem;
            border-radius: 16px;
            margin-bottom: 1.25rem;
            box-shadow: 0 10px 28px rgba(11, 37, 69, 0.16);
          }}
          .se-hero-kicker {{
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 1.3px;
            text-transform: uppercase;
            color: #a7f3d0;
            margin-bottom: 0.35rem;
          }}
          .se-hero h1 {{
            color: #ffffff !important;
            font-size: 2rem !important;
            font-weight: 800 !important;
            margin: 0 0 0.45rem 0 !important;
            padding: 0 !important;
            line-height: 1.15;
          }}
          .se-hero p {{
            color: #e2eff8;
            font-size: 0.96rem;
            margin: 0 0 0.9rem 0;
            max-width: 820px;
          }}
          .se-chip-row {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
          }}
          .se-chip {{
            background: rgba(255,255,255,0.16);
            border: 1px solid rgba(255,255,255,0.24);
            color: #ffffff;
            font-size: 0.75rem;
            font-weight: 600;
            padding: 0.22rem 0.68rem;
            border-radius: 999px;
          }}

          /* Page header */
          .se-page-header {{
            margin-bottom: 1rem;
            padding-bottom: 0.6rem;
            border-bottom: 2px solid #dbe6f0;
          }}
          .se-kicker {{
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 1.2px;
            text-transform: uppercase;
            color: {BRAND_TEAL};
          }}
          .se-page-title {{
            font-size: 1.65rem;
            font-weight: 800;
            color: {BRAND_NAVY};
            margin: 0.1rem 0 0.2rem 0;
          }}
          .se-page-desc {{
            font-size: 0.92rem;
            color: #4f6275;
            margin: 0;
          }}

          /* KPI cards */
          .se-card {{
            background: #ffffff;
            border: 1px solid #e1e9f2;
            border-left: 4px solid {BRAND_PRIMARY};
            border-radius: 12px;
            padding: 0.95rem 1.05rem;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
            margin-bottom: 0.65rem;
            height: 100%;
          }}
          .se-card-label {{
            font-size: 0.76rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            color: #607387;
            margin-bottom: 0.22rem;
          }}
          .se-card-val {{
            font-size: 1.48rem;
            font-weight: 800;
            color: {BRAND_NAVY};
            line-height: 1.2;
          }}
          .se-card-sub {{
            font-size: 0.78rem;
            color: #5b7083;
            margin-top: 0.2rem;
          }}

          /* Highlight callout panel */
          .se-panel {{
            background: #ffffff;
            border: 1px solid #e1e9f2;
            border-radius: 12px;
            padding: 1rem 1.2rem;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
            margin: 0.6rem 0 1rem 0;
          }}
          .se-result-banner {{
            border-radius: 14px;
            padding: 1.15rem 1.35rem;
            margin: 0.8rem 0;
            border: 1px solid transparent;
          }}
          .se-result-peak {{
            background: #fff7ed;
            border-color: #fdba74;
            color: #9a3412;
          }}
          .se-result-normal {{
            background: #ecfdf5;
            border-color: #6ee7b7;
            color: #065f46;
          }}
          .se-result-info {{
            background: #eff6ff;
            border-color: #93c5fd;
            color: #1e3a8a;
          }}
          .se-sidebar-brand {{
            background: rgba(255,255,255,0.08);
            border: 1px solid rgba(255,255,255,0.14);
            border-radius: 12px;
            padding: 0.85rem 0.95rem;
            margin-bottom: 0.85rem;
          }}
          .se-sidebar-status {{
            background: rgba(14,165,164,0.14);
            border: 1px solid rgba(14,165,164,0.35);
            border-radius: 10px;
            padding: 0.65rem 0.8rem;
            font-size: 0.78rem;
            line-height: 1.45;
          }}

          /* Primary button polish */
          .stButton > button, .stFormSubmitButton > button, .stDownloadButton > button {{
            border-radius: 10px !important;
            font-weight: 600 !important;
          }}
          .stFormSubmitButton > button {{
            background: linear-gradient(90deg, {BRAND_PRIMARY}, {BRAND_TEAL}) !important;
            color: #ffffff !important;
            border: none !important;
            padding: 0.52rem 1.2rem !important;
          }}
          div[data-testid="stForm"] {{
            background: #ffffff;
            border: 1px solid #e1e9f2;
            border-radius: 14px;
            padding: 1.15rem 1.2rem 0.75rem 1.2rem;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
          }}
          /* Tabs styling */
          button[data-baseweb="tab"] {{
            font-weight: 600 !important;
            font-size: 0.92rem !important;
          }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def page_header(kicker: str, title: str, desc: str):
    st.markdown(
        f"""
        <div class="se-page-header">
          <div class="se-kicker">{kicker}</div>
          <div class="se-page-title">{title}</div>
          <p class="se-page-desc">{desc}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def kpi_card(label: str, value: str, sub: str = "", accent: str = BRAND_PRIMARY):
    sub_html = f'<div class="se-card-sub">{sub}</div>' if sub else ""
    st.markdown(
        f"""
        <div class="se-card" style="border-left-color:{accent};">
          <div class="se-card-label">{label}</div>
          <div class="se-card-val">{value}</div>
          {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_fig(fig: go.Figure, height: int = 380) -> go.Figure:
    """Apply consistent crisp dashboard styling to every Plotly figure."""
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=16, r=16, t=48, b=16),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#ffffff",
        title_font=dict(size=14, color=BRAND_NAVY),
        font=dict(color="#2c3e50", size=12),
        legend=dict(orientation="h", yanchor="bottom", y=-0.24, xanchor="center", x=0.5),
    )
    fig.update_xaxes(gridcolor="#edf2f7", zerolinecolor="#cbd5e1")
    fig.update_yaxes(gridcolor="#edf2f7", zerolinecolor="#cbd5e1")
    return fig


# ---------------------------------------------------------------------------
# Cached Loaders (No Retraining at Startup)
# ---------------------------------------------------------------------------

@st.cache_resource
def load_model(model_key: str):
    path = MODELS_DIR / f"{model_key}.joblib"
    if not path.exists():
        return None
    try:
        return joblib.load(path)
    except Exception:
        return None


@st.cache_data
def load_json(path: Path):
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


@st.cache_data
def load_csv(path: Path):
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


@st.cache_data
def load_energy_data():
    if not DATA_FILE.exists():
        return None
    try:
        return load_processed_data(DATA_FILE)
    except Exception:
        return None


def _render_local_shap(explanation: dict, unit_label: str = ""):
    contrib_df = pd.DataFrame(explanation["top_contributions"]).iloc[::-1]
    contrib_df["impact"] = np.where(contrib_df["shap_value"] >= 0, "Increases prediction", "Decreases prediction")
    fig = px.bar(
        contrib_df,
        x="shap_value",
        y="feature",
        color="impact",
        orientation="h",
        color_discrete_map={"Increases prediction": BRAND_RED, "Decreases prediction": BRAND_PRIMARY},
        title=f"Top Feature Contributions ({explanation['method']})",
        labels={"shap_value": f"SHAP Contribution {unit_label}".strip(), "feature": ""},
    )
    st.plotly_chart(style_fig(fig, height=310), width="stretch")


def _building_input_form(form_key: str, default_temp: float = 22.0, default_dew: float = 14.0, button_label: str = "Predict"):
    with st.form(form_key):
        st.caption("Enter building profile, weather conditions, and forecast timestamp:")
        c1, c2, c3 = st.columns(3)
        site_id = c1.selectbox("Site ID", ["0", "1", "2", "3", "Unknown"])
        primary_use = c2.selectbox("Primary Building Use", BUILDING_TYPES)
        square_feet = c3.number_input("Floor Area (sq ft)", min_value=100.0, value=60000.0, step=1000.0)

        building_age = c1.number_input("Building Age (years)", min_value=0.0, max_value=200.0, value=25.0)
        air_temp = c2.number_input("Air Temperature (°C)", value=default_temp)
        dew_temp = c3.number_input("Dew Temperature (°C)", value=default_dew)

        wind_speed = c1.number_input("Wind Speed (m/s)", min_value=0.0, value=2.5)
        hour = c2.slider("Hour of Day", 0, 23, 14)
        day_of_week = c3.slider("Day of Week (0=Mon, 6=Sun)", 0, 6, 2)
        month = st.slider("Month", 1, 12, 7)

        submitted = st.form_submit_button(button_label)

    raw_row = pd.DataFrame([{
        "site_id": site_id,
        "primary_use": primary_use,
        "square_feet": square_feet,
        "building_age": building_age,
        "air_temperature": air_temp,
        "dew_temperature": dew_temp,
        "wind_speed": wind_speed,
        "hour": hour,
        "day_of_week": day_of_week,
        "month": month,
    }])
    return submitted, raw_row


# ---------------------------------------------------------------------------
# 1. Overview
# ---------------------------------------------------------------------------

def render_overview(metrics, audit, bonus_summary):
    st.markdown(
        """
        <div class="se-hero">
          <div class="se-hero-kicker">Benha National University · Advanced Machine Learning</div>
          <h1>⚡ Smart Energy Analytics</h1>
          <p>
            End-to-end decision-support platform for forecasting hourly building electricity demand,
            detecting peak-load hours early, and segmenting building portfolios — powered by
            reproducible, leak-free pipelines trained on the <b>ASHRAE Great Energy Predictor III</b> dataset.
          </p>
          <div class="se-chip-row">
            <span class="se-chip">4 Sites · 565 Buildings</span>
            <span class="se-chip">Chronological 80/20 Split</span>
            <span class="se-chip">5-Fold TimeSeriesSplit CV</span>
            <span class="se-chip">E01–E09 Experiments</span>
            <span class="se-chip">3/3 Bonus Challenges</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if audit:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            kpi_card("Cleaned Readings", f"{audit['rows_after']:,}", "Electricity (meter == 0)", BRAND_PRIMARY)
        with c2:
            kpi_card("Modeled Sample", f"{audit['sampled_rows']:,}", f"{audit['sampled_buildings']} stratified buildings", BRAND_TEAL)
        with c3:
            kpi_card("Clustering Portfolio", f"{audit['building_profiles_count']:,}", "Full valid buildings (no labels)", "#6366f1")
        with c4:
            kpi_card("Outage Zeros Cleaned", f"{audit['site0_outage_zeros_removed']:,}", "Site 0 pre-2016-05-21 + kBTU→kWh", BRAND_AMBER)
    else:
        st.info("Preprocessing audit (`prep_audit.json`) not found. Run `python -m src.data_prep`.")

    if metrics:
        st.markdown("### Model Performance Highlights (Independent Test Set)")
        reg_df = pd.DataFrame(metrics["regression"]).T
        clf_df = pd.DataFrame(metrics["classification"]).T
        best_reg = reg_df["RMSE"].idxmin()
        best_clf = clf_df["ROC_AUC"].idxmax()

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            kpi_card("Top Regressor", best_reg.replace("_", " ").title(), "Selected by CV RMSE", BRAND_GREEN)
        with k2:
            kpi_card("Best Test RMSE", f"{reg_df.loc[best_reg, 'RMSE']:.2f} kWh", f"R² = {reg_df.loc[best_reg, 'R2']:.4f}", BRAND_PRIMARY)
        with k3:
            kpi_card("Top Classifier", best_clf.replace("_", " ").title(), "Selected by CV ROC-AUC", BRAND_GREEN)
        with k4:
            kpi_card("Best Test ROC-AUC", f"{clf_df.loc[best_clf, 'ROC_AUC']:.4f}", f"F1 = {clf_df.loc[best_clf, 'F1']:.4f} @ thr 0.50", BRAND_TEAL)

        col_l, col_r = st.columns(2)
        reg_plot = reg_df.reset_index().rename(columns={"index": "Model"})
        reg_plot["Model"] = reg_plot["Model"].str.replace("_", " ").str.title()
        fig_r = px.bar(
            reg_plot, x="Model", y="R2", text="R2",
            title="Regression Test R² (Higher is Better)",
            color="R2", color_continuous_scale=["#bae6fd", BRAND_PRIMARY],
        )
        fig_r.update_traces(texttemplate="%{text:.3f}", textposition="outside")
        fig_r.update_yaxes(range=[0, 1.05])
        fig_r.update_coloraxes(showscale=False)
        col_l.plotly_chart(style_fig(fig_r, 340), width="stretch")

        clf_plot = clf_df.reset_index().rename(columns={"index": "Model"})
        clf_plot["Model"] = clf_plot["Model"].str.replace("_", " ").str.title()
        fig_c = px.bar(
            clf_plot, x="Model", y="ROC_AUC", text="ROC_AUC",
            title="Classification Test ROC-AUC (Higher is Better)",
            color="ROC_AUC", color_continuous_scale=["#99f6e4", BRAND_TEAL],
        )
        fig_c.update_traces(texttemplate="%{text:.3f}", textposition="outside")
        fig_c.update_yaxes(range=[0.8, 1.03])
        fig_c.update_coloraxes(showscale=False)
        col_r.plotly_chart(style_fig(fig_c, 340), width="stretch")

        st.caption(
            f"Evaluation protocol: **{metrics['train_rows']:,}** dev rows (5-fold TimeSeriesSplit CV) · "
            f"**{metrics['test_rows']:,}** untouched test rows · "
            f"Peak threshold (train 75th pct): **{metrics['peak_threshold_train_q75']:.2f} kWh**"
        )

    if bonus_summary:
        lr_thr = bonus_summary["dynamic_threshold"]["logistic_regression"]
        st.markdown(
            f"""
            <div class="se-panel">
              <div style="font-weight:700;color:{BRAND_NAVY};margin-bottom:0.4rem;">Key Takeaways</div>
              <ul style="margin:0;padding-left:1.15rem;color:#334155;font-size:0.9rem;">
                <li><b>Feature Scaling (E03):</b> <code>StandardScaler</code> cut Logistic Regression runtime from ~32s to ~2s and raised CV ROC-AUC from <code>0.8078</code> to <code>0.8712</code>.</li>
                <li><b>Top Consumption Driver (SHAP):</b> <code>{bonus_summary['shap']['reg_top_feature']}</code> dominates both consumption forecasting and peak-hour risk.</li>
                <li><b>Threshold Optimization (Bonus 3):</b> Tuning Logistic Regression on dev-validation (<code>{lr_thr['selected_threshold_dev_val']:.2f}</code>) boosted independent test F1 from <code>{lr_thr['test_at_0.50']['F1']:.4f}</code> to <b>{lr_thr['test_at_selected']['F1']:.4f}</b>.</li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# 2. EDA & Data Insights
# ---------------------------------------------------------------------------

def render_eda(audit):
    page_header(
        "Section 2 · Exploratory Analysis",
        "EDA & Data Quality Insights",
        "Interactive exploration of electricity usage cycles, building types, correlations, and pre/post-cleaning audit.",
    )
    df = load_energy_data()
    if df is None:
        st.info("Processed dataset (`data/processed/energy_sample.csv`) is not available yet.")
        return

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card("Sample Rows", f"{len(df):,}", "12 months · 80 buildings", BRAND_PRIMARY)
    with c2:
        kpi_card("Mean Load", f"{df['meter_reading'].mean():.1f} kWh", "Hourly average", BRAND_TEAL)
    with c3:
        kpi_card("Median Load", f"{df['meter_reading'].median():.1f} kWh", "Right-skewed distribution", "#6366f1")
    with c4:
        kpi_card("Max Peak Load", f"{df['meter_reading'].max():,.0f} kWh", "Extreme large facilities", BRAND_AMBER)

    tab_trends, tab_corr = st.tabs(["Trends & Distributions", "Correlations & Cleaning Audit"])

    with tab_trends:
        col1, col2 = st.columns(2)
        hourly = df.groupby("hour", as_index=False)["meter_reading"].mean()
        col1.plotly_chart(
            style_fig(px.line(hourly, x="hour", y="meter_reading", markers=True, color_discrete_sequence=[BRAND_PRIMARY], title="Average Load by Hour of Day (kWh)"), 340),
            width="stretch",
        )
        monthly = df.groupby("month", as_index=False)["meter_reading"].sum()
        col2.plotly_chart(
            style_fig(px.area(monthly, x="month", y="meter_reading", color_discrete_sequence=[BRAND_TEAL], title="Total Consumption by Month (kWh)"), 340),
            width="stretch",
        )

        col3, col4 = st.columns(2)
        col3.plotly_chart(
            style_fig(px.histogram(df, x="meter_reading", nbins=60, color_discrete_sequence=[BRAND_PRIMARY], title="Hourly Electricity Distribution (kWh)"), 340),
            width="stretch",
        )
        by_use = df.groupby("primary_use", as_index=False)["meter_reading"].mean().sort_values("meter_reading", ascending=True)
        col4.plotly_chart(
            style_fig(px.bar(by_use, x="meter_reading", y="primary_use", orientation="h", color_discrete_sequence=[BRAND_TEAL], title="Mean Load by Building Type (kWh)"), 340),
            width="stretch",
        )

    with tab_corr:
        miss_pct = (df.isna().mean() * 100).sort_values(ascending=False)
        miss_pct = miss_pct[miss_pct > 0].reset_index()
        miss_pct.columns = ["Column", "Missing (%)"]

        cc1, cc2 = st.columns([1, 1.3])
        cc1.plotly_chart(
            style_fig(px.bar(miss_pct, x="Missing (%)", y="Column", orientation="h", color_discrete_sequence=[BRAND_AMBER], title="Missing Value Percentage by Column"), 360),
            width="stretch",
        )
        corr_cols = [
            c for c in ["meter_reading", "square_feet", "building_age", "air_temperature", "dew_temperature", "cloud_coverage", "wind_speed", "hour", "is_business_hour"]
            if c in df.columns
        ]
        corr = df[corr_cols].corr(numeric_only=True).round(2)
        cc2.plotly_chart(
            style_fig(px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title="Numeric Feature Correlation Matrix"), 390),
            width="stretch",
        )

        if audit:
            st.markdown("#### Before vs. After Cleaning Audit")
            st.dataframe(
                pd.DataFrame([
                    {"Metric": "Rows (sites 0–3, electricity)", "Before": f"{audit['rows_before']:,}", "After": f"{audit['rows_after']:,}"},
                    {"Metric": "Buildings", "Before": str(audit["buildings_before"]), "After": str(audit["buildings_after"])},
                    {"Metric": "Duplicates Removed", "Before": "—", "After": f"{audit['duplicates_removed']:,}"},
                    {"Metric": "Invalid / Negative Targets Removed", "Before": "—", "After": f"{audit['invalid_target_removed']:,}"},
                    {"Metric": f"Site 0 Outage Zeros Removed (< {audit['site0_outage_cutoff']})", "Before": "—", "After": f"{audit['site0_outage_zeros_removed']:,}"},
                    {"Metric": "Site 0 Unit Conversion", "Before": "kBTU", "After": f"kWh (×{audit['site0_kbtu_to_kwh_factor']})"},
                ]),
                width="stretch",
                hide_index=True,
            )


# ---------------------------------------------------------------------------
# 3. Energy Prediction — Regression
# ---------------------------------------------------------------------------

def render_regression(metrics):
    page_header(
        "Section 3 · Live Regression Inference",
        "Energy Consumption Prediction (kWh)",
        "Forecast hourly electricity demand for any building profile using saved, leak-free pipelines — no retraining.",
    )
    peak_thr = float(metrics["peak_threshold_train_q75"]) if metrics else 134.06

    model_label = st.selectbox("Select Regression Model", list(REG_MODELS.keys()))
    model_key = REG_MODELS[model_label]

    submitted, raw_row = _building_input_form("reg_form", 22.0, 14.0, "Predict Consumption (kWh)")
    if not submitted:
        return

    model = load_model(model_key)
    if model is None:
        st.error("Selected regression model file is missing or incompatible with your scikit-learn version. Check `README.md` setup notes.")
        return

    try:
        X_in, report = prepare_inference_df(raw_row)
        pred_kwh = max(0.0, float(model.predict(X_in)[0]))
    except Exception:
        st.error("Prediction failed due to an invalid input configuration. Please review your values.")
        return

    is_above_peak = pred_kwh >= peak_thr
    banner_cls = "se-result-peak" if is_above_peak else "se-result-info"
    status_txt = f"Above peak threshold ({peak_thr:.1f} kWh)" if is_above_peak else f"Within normal range (< {peak_thr:.1f} kWh)"
    st.markdown(
        f"""
        <div class="se-result-banner {banner_cls}">
          <div style="font-size:0.78rem;font-weight:700;text-transform:uppercase;letter-spacing:0.8px;">{model_label}</div>
          <div style="font-size:2.1rem;font-weight:800;margin:0.1rem 0;">{pred_kwh:,.2f} kWh</div>
          <div style="font-size:0.9rem;">{status_txt}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if report["missing_columns_added"]:
        st.caption(f"Optional weather fields imputed with training medians: `{', '.join(report['missing_columns_added'])}`")

    if model_key == "xgboost_reg":
        try:
            exp = explain_single_prediction(model, X_in, top_k=6)
            st.caption(f"Baseline average prediction: **{exp['base_value']:.2f} kWh** → Final: **{exp['predicted_value']:.2f} kWh**")
            _render_local_shap(exp, unit_label="(kWh)")
        except Exception:
            st.info("Local TreeSHAP explanation is unavailable for this input.")
    else:
        st.info("Switch to **XGBoost Regressor** to inspect live per-prediction TreeSHAP feature contributions.")


# ---------------------------------------------------------------------------
# 4. High Demand Prediction — Classification
# ---------------------------------------------------------------------------

def render_classification(metrics, bonus_summary):
    peak_thr = metrics["peak_threshold_train_q75"] if metrics else 134.06
    page_header(
        "Section 4 · Peak-Hour Alerting",
        "High Demand Classification",
        f"Classify whether an hour is High Demand (≥ {peak_thr:.2f} kWh, learned on dev data only) with adjustable decision threshold.",
    )

    c_top1, c_top2 = st.columns([1.2, 1])
    model_label = c_top1.selectbox("Select Classification Model", list(CLF_MODELS.keys()))
    model_key = CLF_MODELS[model_label]

    default_thr = 0.50
    if bonus_summary and model_key in bonus_summary.get("dynamic_threshold", {}):
        default_thr = float(bonus_summary["dynamic_threshold"][model_key]["selected_threshold_dev_val"])
    threshold = c_top2.slider("Decision Threshold (dev-optimized default)", 0.10, 0.90, default_thr, 0.05)

    submitted, raw_row = _building_input_form("clf_form", 26.0, 16.0, "Predict Peak Demand Status")
    if not submitted:
        return

    model = load_model(model_key)
    if model is None:
        st.error("Selected classification model file is missing or incompatible with your scikit-learn version.")
        return

    try:
        X_in, _ = prepare_inference_df(raw_row)
        prob = float(model.predict_proba(X_in)[0, 1])
    except Exception:
        st.error("Classification failed due to an invalid input. Please review your values.")
        return

    is_peak = prob >= threshold
    pred_class = "High Demand (Peak Alert)" if is_peak else "Normal Demand"
    default_class = "High Demand (Peak)" if prob >= 0.50 else "Normal Demand"
    b_cls = "se-result-peak" if is_peak else "se-result-normal"

    st.markdown(
        f"""
        <div class="se-result-banner {b_cls}">
          <div style="font-size:0.78rem;font-weight:700;text-transform:uppercase;letter-spacing:0.8px;">{model_label} · Threshold {threshold:.2f}</div>
          <div style="font-size:1.85rem;font-weight:800;margin:0.15rem 0;">{pred_class}</div>
          <div style="font-size:0.92rem;">Estimated Peak Probability: <b>{prob:.1%}</b> · At default 0.50: <b>{default_class}</b></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.progress(min(max(prob, 0.0), 1.0), text=f"Peak Risk Meter: {prob:.1%} (Alert fires at ≥ {threshold:.0%})")

    if (prob >= threshold) != (prob >= 0.50):
        st.warning(f"Threshold changed the decision compared with the default `0.50` cutoff.")

    if model_key == "xgboost_clf":
        try:
            exp = explain_single_prediction(model, X_in, top_k=6)
            _render_local_shap(exp, unit_label="(log-odds)")
        except Exception:
            pass


# ---------------------------------------------------------------------------
# 5. Batch CSV Prediction
# ---------------------------------------------------------------------------

def render_batch():
    page_header(
        "Section 5 · Bulk Processing & Validation",
        "Batch CSV Prediction",
        "Upload any building CSV — reordered columns, missing optional fields, invalid numeric text, and unknown categories are handled automatically.",
    )

    c1, c2, c3 = st.columns(3)
    reg_label = c1.selectbox("Regression Model", list(REG_MODELS.keys()), key="batch_reg")
    clf_label = c2.selectbox("Classification Model", list(CLF_MODELS.keys()), key="batch_clf")
    threshold = c3.slider("Peak Threshold", 0.10, 0.90, 0.50, 0.05, key="batch_thr")

    # Quick downloadable sample CSVs for effortless live demo
    sample_valid = SAMPLES_DIR / "valid_sample.csv"
    sample_messy = SAMPLES_DIR / "reordered_missing_unknown_invalid.csv"
    if sample_valid.exists() or sample_messy.exists():
        sc1, sc2, _ = st.columns([1, 1.3, 2])
        if sample_valid.exists():
            sc1.download_button("Download Clean Sample", sample_valid.read_bytes(), "valid_sample.csv", "text/csv")
        if sample_messy.exists():
            sc2.download_button("Download Stress-Test CSV", sample_messy.read_bytes(), "reordered_missing_unknown_invalid.csv", "text/csv")

    uploaded = st.file_uploader("Upload CSV file", type=["csv"])
    if uploaded is None:
        st.info("Supported inputs: `site_id`, `primary_use`, `square_feet`, `building_age` (or `year_built` + `timestamp`), weather fields, and calendar columns.")
        return

    try:
        raw_df = pd.read_csv(uploaded)
    except Exception:
        st.error("Could not read the uploaded file. Please upload a valid UTF-8 CSV.")
        return

    if raw_df.empty:
        st.warning("The uploaded CSV contains headers but zero data rows.")
        return

    reg_model = load_model(REG_MODELS[reg_label])
    clf_model = load_model(CLF_MODELS[clf_label])
    if reg_model is None or clf_model is None:
        st.error("Trained models are missing or incompatible with your scikit-learn version.")
        return

    try:
        X_batch, report = prepare_inference_df(raw_df)
        out_df = raw_df.copy()
        out_df["predicted_consumption_kwh"] = np.clip(reg_model.predict(X_batch), 0, None).round(3)
        out_df["peak_probability"] = np.round(clf_model.predict_proba(X_batch)[:, 1], 4)
        out_df["predicted_peak_class"] = (out_df["peak_probability"] >= threshold).astype(int)
    except Exception:
        st.error("Batch prediction failed. Please verify the CSV structure.")
        return

    st.success(f"Processed **{report['rows']:,}** rows successfully through the saved preprocessing pipeline.")
    r1, r2, r3, r4 = st.columns(4)
    with r1:
        kpi_card("Rows Scored", f"{report['rows']:,}", "No errors", BRAND_GREEN)
    with r2:
        kpi_card("Missing Cols Added", str(len(report["missing_columns_added"])), "Imputed automatically", BRAND_PRIMARY)
    with r3:
        kpi_card("Invalid Numbers Fixed", str(report["invalid_numeric_coerced"]), "Coerced → NaN → imputed", BRAND_AMBER)
    with r4:
        kpi_card("Cells Imputed", str(report["missing_values_total"]), "Train-fitted medians/modes", BRAND_TEAL)

    if report["missing_columns_added"]:
        st.caption(f"Added & imputed columns: `{', '.join(report['missing_columns_added'])}`")

    st.dataframe(out_df.head(100), width="stretch")
    st.download_button(
        label="⬇ Download Predictions CSV",
        data=out_df.to_csv(index=False).encode("utf-8"),
        file_name="smart_energy_predictions.csv",
        mime="text/csv",
    )


# ---------------------------------------------------------------------------
# 6. Model Comparison & E01-E09 Experiments
# ---------------------------------------------------------------------------

def render_comparison(metrics):
    page_header(
        "Section 6 · Benchmarking & Rigor",
        "Model Comparison & Experiments (E01–E09)",
        "Fair side-by-side comparison across identical chronological splits, 5-fold TimeSeriesSplit CV, disk sizes, and controlled experiments.",
    )

    tab_models, tab_exp, tab_diag = st.tabs(["Supervised Models", "E01–E09 Experiments", "Diagnostic Plots"])

    with tab_models:
        if metrics:
            st.markdown("#### Regression Models")
            reg_df = pd.DataFrame(metrics["regression"]).T
            st.dataframe(reg_df, width="stretch")
            reg_plot = reg_df.reset_index().rename(columns={"index": "Model"})
            st.plotly_chart(
                style_fig(px.bar(reg_plot, x="Model", y=["RMSE", "MAE"], barmode="group", color_discrete_sequence=[BRAND_PRIMARY, BRAND_TEAL], title="Regression Test Error (kWh — Lower is Better)"), 350),
                width="stretch",
            )

            st.markdown("#### Classification Models (Threshold = 0.50)")
            clf_df = pd.DataFrame(metrics["classification"]).T
            st.dataframe(clf_df, width="stretch")
            clf_plot = clf_df.reset_index().rename(columns={"index": "Model"})
            st.plotly_chart(
                style_fig(px.bar(clf_plot, x="Model", y=["Accuracy", "Precision", "Recall", "F1", "Specificity", "ROC_AUC"], barmode="group", color_discrete_sequence=PLOT_PALETTE, title="Classification Test Metrics (Higher is Better)"), 380),
                width="stretch",
            )
        else:
            st.warning("Model summary (`metrics_summary.json`) not found. Run `python -m src.train`.")

    with tab_exp:
        exp_df = load_csv(EXPERIMENTS_FILE)
        if exp_df is not None:
            exp_filter = st.selectbox("Filter by Experiment", ["All"] + sorted(exp_df["exp"].unique().tolist()))
            view_df = exp_df if exp_filter == "All" else exp_df[exp_df["exp"] == exp_filter]
            st.dataframe(view_df, width="stretch", hide_index=True)
        else:
            st.info("Experiment results (`experiments_e01_e09.csv`) not found. Run `python -m src.experiments`.")

    with tab_diag:
        diag_figs = [
            ("Linear Regression Diagnostics (Predicted vs Actual, Residuals, Q-Q)", "regression_diagnostics.png"),
            ("All-Classifier ROC & Precision–Recall Curves", "classification_roc_pr.png"),
            ("Logistic Regression Confusion Matrices (0.50 vs 0.35)", "logreg_confusion_thresholds.png"),
            ("Decision Tree Depth, Pruning & Overfitting Curves", "decision_tree_depth_pruning.png"),
            ("Representative Decision Tree (max_depth=3)", "decision_tree_representative.png"),
            ("AdaBoost n_estimators & learning_rate Study", "adaboost_hyperparam_study.png"),
            ("Feature Selection (SelectKBest & Lasso)", "feature_selection.png"),
            ("E01–E09 Highlights Summary", "experiments_e01_e09_summary.png"),
        ]
        found = [(title, FIGURES_DIR / fn) for title, fn in diag_figs if (FIGURES_DIR / fn).exists()]
        if found:
            for title, fpath in found:
                st.markdown(f"**{title}**")
                st.image(str(fpath), width="stretch")
        else:
            st.info("Diagnostic figures not found in `models/figures/`. Run Notebook 02 to generate them.")


# ---------------------------------------------------------------------------
# 7. Building Clusters
# ---------------------------------------------------------------------------

def render_clusters(metrics):
    page_header(
        "Section 7 · Unsupervised Segmentation",
        "Building Energy Clusters",
        "565 buildings grouped strictly without target labels using K-Means++ and Hierarchical (Ward) clustering.",
    )
    cdf = load_csv(CLUSTERS_FILE)

    tab_explore, tab_assign, tab_tree = st.tabs(["Explore & Profiles", "Assign New Building", "Dendrogram & PCA"])

    with tab_explore:
        if metrics and metrics.get("clustering"):
            st.markdown("#### Clustering Method Comparison (k = 4)")
            st.dataframe(pd.DataFrame(metrics["clustering"]).T, width="stretch")

        if metrics and metrics.get("clustering_k_sweep"):
            sweep_df = pd.DataFrame(metrics["clustering_k_sweep"])
            c1, c2 = st.columns(2)
            c1.plotly_chart(style_fig(px.line(sweep_df, x="k", y="Silhouette", markers=True, color_discrete_sequence=[BRAND_TEAL], title="K-Means++ Silhouette Score by k"), 320), width="stretch")
            c2.plotly_chart(style_fig(px.line(sweep_df, x="k", y="inertia", markers=True, color_discrete_sequence=[BRAND_PRIMARY], title="K-Means++ Elbow Curve (Inertia)"), 320), width="stretch")

        if cdf is None:
            st.info("Cluster assignments (`building_clusters.csv`) not found. Run `python -m src.train`.")
            return

        algo_choice = st.radio("Color scatter plot by:", ["K-Means++ (k=4)", "Hierarchical Ward (k=4)"], horizontal=True)
        col_name = "cluster_kmeans" if "K-Means" in algo_choice else "cluster_hierarchical"
        cdf_view = cdf.copy()
        cdf_view[col_name] = cdf_view[col_name].astype(str)

        fig = px.scatter(
            cdf_view, x="square_feet", y="mean_consumption", size="max_consumption",
            color=col_name, color_discrete_sequence=PLOT_PALETTE,
            hover_data=["building_id", "primary_use", "weekend_ratio", "energy_intensity"],
            title=f"Building Profiles — {algo_choice} (Bubble = Max Load kWh)",
            labels={"square_feet": "Floor Area (sq ft)", "mean_consumption": "Mean Consumption (kWh)"},
        )
        st.plotly_chart(style_fig(fig, 420), width="stretch")

        summary_tbl = (
            cdf_view.groupby(col_name)
            .agg(
                buildings=("building_id", "count"),
                avg_sqft=("square_feet", "mean"),
                avg_mean_kwh=("mean_consumption", "mean"),
                avg_max_kwh=("max_consumption", "mean"),
                avg_weekend_ratio=("weekend_ratio", "mean"),
                avg_intensity=("energy_intensity", "mean"),
                top_use=("primary_use", lambda s: s.mode().iloc[0] if not s.mode().empty else "N/A"),
            )
            .round(3)
        )
        st.markdown("#### Cluster Profile Summary")
        st.dataframe(summary_tbl, width="stretch")
        st.caption("`k=2` achieves higher Silhouette separation by isolating mega high-load outliers; `k=4` delivers richer operational segments.")

    with tab_assign:
        km_model = load_model("kmeans_plus_plus")
        if km_model is None:
            st.info("Saved `kmeans_plus_plus.joblib` not found or incompatible with your scikit-learn version.")
        else:
            with st.form("cluster_assign_form"):
                b1, b2, b3 = st.columns(3)
                b_use = b1.selectbox("Primary Building Use", BUILDING_TYPES, key="cl_use")
                b_sqft = b2.number_input("Floor Area (sq ft)", min_value=100.0, value=65000.0, step=1000.0, key="cl_sqft")
                b_age = b3.number_input("Building Age (years)", min_value=0.0, max_value=200.0, value=25.0, key="cl_age")

                b_mean = b1.number_input("Mean Consumption (kWh)", min_value=0.0, value=100.0, step=5.0, key="cl_mean")
                b_std = b2.number_input("Consumption Std Dev (kWh)", min_value=0.0, value=30.0, step=5.0, key="cl_std")
                b_max = b3.number_input("Peak/Max Consumption (kWh)", min_value=0.1, value=220.0, step=10.0, key="cl_max")

                b_wk = b1.number_input("Weekend / Weekday Ratio", min_value=0.0, max_value=5.0, value=0.85, step=0.05, key="cl_wk")
                b_temp = b2.number_input("Avg Air Temperature (°C)", value=20.0, key="cl_temp")
                b_submit = st.form_submit_button("Assign Building to Cluster")

            if b_submit:
                new_b = pd.DataFrame([{
                    "square_feet": b_sqft,
                    "building_age": b_age,
                    "mean_consumption": b_mean,
                    "std_consumption": b_std,
                    "max_consumption": b_max,
                    "weekend_ratio": b_wk,
                    "energy_intensity": b_mean / (b_sqft + 1e-6),
                    "avg_air_temp": b_temp,
                    "primary_use": b_use,
                }])[CLUSTERING_NUMERIC + CLUSTERING_CATEGORICAL]
                try:
                    assigned = int(km_model.predict(new_b)[0])
                    st.markdown(
                        f"""
                        <div class="se-result-banner se-result-info">
                          <div style="font-size:0.78rem;font-weight:700;text-transform:uppercase;">K-Means++ Assignment</div>
                          <div style="font-size:1.9rem;font-weight:800;">Cluster {assigned}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    if cdf is not None:
                        peer = cdf[cdf["cluster_kmeans"] == assigned]
                        if not peer.empty:
                            p1, p2, p3 = st.columns(3)
                            with p1:
                                kpi_card("Peers in Cluster", f"{len(peer)}", f"Top use: {peer['primary_use'].mode().iloc[0]}", BRAND_PRIMARY)
                            with p2:
                                kpi_card("Cluster Avg Mean Load", f"{peer['mean_consumption'].mean():.1f} kWh", f"Avg peak: {peer['max_consumption'].mean():.1f} kWh", BRAND_TEAL)
                            with p3:
                                kpi_card("Avg Weekend Ratio", f"{peer['weekend_ratio'].mean():.2f}", f"Avg area: {peer['square_feet'].mean():,.0f} sq ft", "#6366f1")
                except Exception:
                    st.error("Could not assign cluster for the provided building inputs.")

    with tab_tree:
        clust_figs = [
            ("Hierarchical Clustering Dendrogram (Ward Linkage)", "hierarchical_dendrogram.png"),
            ("Hierarchical Linkage Methods Comparison (ward, complete, average, single)", "hierarchical_linkage_comparison.png"),
            ("K-Means++ Diagnostics & 2D PCA Projection", "clustering_diagnostics.png"),
        ]
        avail = [(t, FIGURES_DIR / fn) for t, fn in clust_figs if (FIGURES_DIR / fn).exists()]
        if avail:
            for t, fp in avail:
                st.markdown(f"**{t}**")
                st.image(str(fp), width="stretch")
        else:
            st.info("Clustering diagnostic figures not found in `models/figures/`. Run Notebook 02.")


# ---------------------------------------------------------------------------
# 8. Explainable AI — SHAP
# ---------------------------------------------------------------------------

def render_shap(bonus_summary):
    page_header(
        "Section 8 · Bonus Challenge 1",
        "Explainable AI — TreeSHAP (XGBoost)",
        "Understand global feature drivers and inspect signed feature contributions for individual predictions.",
    )
    shap_df = load_csv(SHAP_GLOBAL_FILE)
    local_shap = load_json(SHAP_LOCAL_FILE)
    if shap_df is None or local_shap is None:
        st.info("SHAP outputs not found. Run `python -m src.bonus` first.")
        return

    method_label = bonus_summary["shap"]["clf_method"] if bonus_summary else shap_df["method"].iloc[0]
    st.caption(f"Computed with `{method_label}` (exact native TreeSHAP — zero external `shap` dependency required).")

    tab_g, tab_l = st.tabs(["Global Importance", "Individual Examples"])
    with tab_g:
        top_n = st.slider("Top N features to display", 5, 20, 10)
        c1, c2 = st.columns(2)
        for col, task, color in [(c1, "classification", BRAND_PRIMARY), (c2, "regression", BRAND_TEAL)]:
            sub = shap_df[shap_df["task"] == task].head(top_n).iloc[::-1]
            fig = px.bar(
                sub, x="mean_abs_shap", y="feature", orientation="h",
                title=f"XGBoost {task.title()} — Global SHAP",
                labels={"mean_abs_shap": "Mean |SHAP value|", "feature": ""},
                color_discrete_sequence=[color],
            )
            col.plotly_chart(style_fig(fig, 380), width="stretch")

    with tab_l:
        task_sel = st.radio("Select task:", ["classification", "regression"], horizontal=True)
        unit = "(log-odds)" if task_sel == "classification" else "(kWh)"
        lc1, lc2 = st.columns(2)
        with lc1:
            ex = local_shap[task_sel]["high_example"]
            st.markdown(f"**High-Prediction Example** · Base `{ex['base_value']}` → Pred **`{ex['predicted_value']}`**")
            _render_local_shap(ex, unit_label=unit)
        with lc2:
            ex = local_shap[task_sel]["low_example"]
            st.markdown(f"**Low-Prediction Example** · Base `{ex['base_value']}` → Pred **`{ex['predicted_value']}`**")
            _render_local_shap(ex, unit_label=unit)


# ---------------------------------------------------------------------------
# 9. Robustness Testing
# ---------------------------------------------------------------------------

def render_robustness():
    page_header(
        "Section 9 · Bonus Challenge 2",
        "Robustness & Stress Testing",
        "Measure degradation under controlled missing values, Gaussian sensor noise, and extreme additive outliers.",
    )
    rob_df = load_csv(ROBUSTNESS_FILE)
    if rob_df is None:
        st.info("Robustness results (`bonus_robustness.csv`) not found. Run `python -m src.bonus`.")
        return

    task = st.radio("Select Task", ["regression", "classification"], horizontal=True)
    ylabel = "RMSE (kWh — Lower is Better)" if task == "regression" else "ROC-AUC (Higher is Better)"
    conditions = ["missing_values", "gaussian_noise", "extreme_outliers"]

    cols = st.columns(3)
    for col, cond in zip(cols, conditions):
        sub = rob_df[(rob_df["task"] == task) & (rob_df["condition"].isin(["clean_baseline", cond]))].copy()
        sub["level"] = np.where(sub["condition"] == "clean_baseline", "clean", sub["severity"])
        fig = px.line(
            sub, x="level", y="primary_value", color="model", markers=True,
            color_discrete_sequence=[BRAND_PRIMARY, BRAND_AMBER],
            title=cond.replace("_", " ").title(),
            labels={"level": "Severity", "primary_value": ylabel},
        )
        col.plotly_chart(style_fig(fig, 320), width="stretch")

    st.markdown("#### Detailed Degradation Table")
    st.dataframe(rob_df[rob_df["task"] == task], width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# 10. Dynamic Decision Threshold
# ---------------------------------------------------------------------------

def render_threshold(bonus_summary):
    page_header(
        "Section 10 · Bonus Challenge 3",
        "Dynamic Decision Threshold",
        "Tune peak-alert sensitivity without retraining. Optimal F1 thresholds are chosen strictly on dev-validation data (never test-peeking).",
    )
    curve_df = load_csv(THRESHOLD_CURVE_FILE)
    eval_probs = load_json(PROBS_FILE)

    tab_sum, tab_exp = st.tabs(["Dev-Selected Summary & Curves", "Interactive Threshold Explorer"])

    with tab_sum:
        if bonus_summary and "dynamic_threshold" in bonus_summary:
            rows = []
            for m_name, info in bonus_summary["dynamic_threshold"].items():
                rows.append({
                    "Model": m_name,
                    "Selected Thr (Dev Val)": info["selected_threshold_dev_val"],
                    "Dev-Val F1": info["val_f1_at_selected"],
                    "Test F1 @ 0.50": info["test_at_0.50"]["F1"],
                    "Test F1 @ Selected": info["test_at_selected"]["F1"],
                    "Test Recall @ 0.50": info["test_at_0.50"]["Recall"],
                    "Test Recall @ Selected": info["test_at_selected"]["Recall"],
                })
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

        if curve_df is not None:
            c1, c2 = st.columns(2)
            m_choice = c1.selectbox("Model Curve", sorted(curve_df["model"].unique().tolist()))
            split_choice = c2.radio("Split", ["dev_val", "test"], horizontal=True)
            sub = curve_df[(curve_df["model"] == m_choice) & (curve_df["split"] == split_choice)]

            fig = go.Figure()
            for metric, col_hex in zip(("Accuracy", "Precision", "Recall", "F1", "Specificity"), PLOT_PALETTE):
                fig.add_trace(go.Scatter(x=sub["threshold"], y=sub[metric], mode="lines+markers", name=metric, line=dict(color=col_hex, width=2.2)))

            if bonus_summary and m_choice in bonus_summary.get("dynamic_threshold", {}):
                sel_thr = bonus_summary["dynamic_threshold"][m_choice]["selected_threshold_dev_val"]
                fig.add_vline(x=sel_thr, line_dash="dash", line_color=BRAND_NAVY, annotation_text=f"Dev-selected: {sel_thr:.2f}")

            fig.update_layout(
                title=f"{m_choice} Threshold Curve ({split_choice})",
                xaxis_title="Decision Threshold",
                yaxis_title="Score",
                yaxis=dict(range=[0, 1.05]),
            )
            st.plotly_chart(style_fig(fig, 390), width="stretch")

    with tab_exp:
        if eval_probs is None:
            st.info("Test probability file (`test_eval_probs.json`) not found. Run `python -m src.train`.")
            return

        c1, c2 = st.columns([1.1, 1.3])
        model_key = c1.selectbox("Select Model", list(CLF_MODELS.values()), key="thr_explorer_model")
        thr = c2.slider("Explore Threshold (Display Only)", 0.10, 0.90, 0.50, 0.01, key="thr_explorer_slider")

        y_true = np.asarray(eval_probs["y_true"])
        y_prob = np.asarray(eval_probs[model_key])
        m = classification_metrics(y_true, y_prob, threshold=thr)

        k1, k2, k3, k4, k5 = st.columns(5)
        with k1:
            kpi_card("Accuracy", f"{m['Accuracy']:.3f}", "", BRAND_PRIMARY)
        with k2:
            kpi_card("Precision", f"{m['Precision']:.3f}", "", BRAND_TEAL)
        with k3:
            kpi_card("Recall", f"{m['Recall']:.3f}", "", BRAND_AMBER)
        with k4:
            kpi_card("F1 Score", f"{m['F1']:.3f}", "", BRAND_GREEN)
        with k5:
            kpi_card("Specificity", f"{m['Specificity']:.3f}", "", "#6366f1")

        y_pred = (y_prob >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        cm_fig = px.imshow(
            [[tn, fp], [fn, tp]],
            text_auto=True,
            x=["Pred Normal (0)", "Pred Peak (1)"],
            y=["Actual Normal (0)", "Actual Peak (1)"],
            color_continuous_scale=["#e0f2fe", BRAND_PRIMARY],
            title=f"Confusion Matrix — {model_key} @ threshold = {thr:.2f}",
        )
        cm_fig.update_coloraxes(showscale=False)
        st.plotly_chart(style_fig(cm_fig, 320), width="stretch")


# ---------------------------------------------------------------------------
# Main App Shell & Navigation
# ---------------------------------------------------------------------------

def main():
    st.set_page_config(page_title="Smart Energy Analytics", page_icon="⚡", layout="wide")
    inject_styles()

    metrics = load_json(METRICS_FILE)
    audit = load_json(AUDIT_FILE)
    bonus_summary = load_json(BONUS_SUMMARY_FILE)

    with st.sidebar:
        st.markdown(
            """
            <div class="se-sidebar-brand">
              <div style="font-size:1.15rem;font-weight:800;">⚡ Smart Energy</div>
              <div style="font-size:0.78rem;opacity:0.8;">ASHRAE Electricity ML Suite</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        page = st.radio(
            "Navigation",
            [
                "1. Overview",
                "2. EDA & Data Insights",
                "3. Energy Prediction (Regression)",
                "4. High Demand (Classification)",
                "5. Batch Prediction",
                "6. Model Comparison & E01–E09",
                "7. Building Clusters",
                "8. Explainable AI (SHAP)",
                "9. Robustness Testing",
                "10. Dynamic Decision Threshold",
            ],
            label_visibility="collapsed",
        )

        st.markdown("---")
        n_models = len(list(MODELS_DIR.glob("*.joblib")))
        n_figs = len(list(FIGURES_DIR.glob("*.png"))) if FIGURES_DIR.exists() else 0
        st.markdown(
            f"""
            <div class="se-sidebar-status">
              <b>Artifacts Loaded</b><br>
              • Pipelines: <b>{n_models}</b> (.joblib)<br>
              • Diagnostics: <b>{n_figs}</b> figures<br>
              • Startup mode: <b>No retraining</b>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if page.startswith("1."):
        render_overview(metrics, audit, bonus_summary)
    elif page.startswith("2."):
        render_eda(audit)
    elif page.startswith("3."):
        render_regression(metrics)
    elif page.startswith("4."):
        render_classification(metrics, bonus_summary)
    elif page.startswith("5."):
        render_batch()
    elif page.startswith("6."):
        render_comparison(metrics)
    elif page.startswith("7."):
        render_clusters(metrics)
    elif page.startswith("8."):
        render_shap(bonus_summary)
    elif page.startswith("9."):
        render_robustness()
    elif page.startswith("10."):
        render_threshold(bonus_summary)


if __name__ == "__main__":
    main()
