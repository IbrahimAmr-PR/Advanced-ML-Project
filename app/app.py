"""
Streamlit web application for the Smart Energy Analytics ML System.

Clean, high-contrast, light-locked theme (works identically regardless of OS/browser
dark mode) with 5 intuitive pages:
  1. Home & Overview       - Snapshot KPIs and 3-step quick start
  2. Predict Energy        - Unified form (presets + 5 simple fields -> kWh + Peak Alert + SHAP + Size Curve)
  3. Batch CSV Upload      - Guided 3-step CSV scoring with peak filter and download
  4. Insights & Clusters   - Interactive filtered EDA + Building Groups (+ new building star)
  5. Models & Bonus Lab    - Comparison tables, E01-E09, diagnostic plots, SHAP, Robustness, Threshold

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
# Paths & Palette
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

NAVY = "#0f172a"
SLATE = "#334155"
MUTED = "#475569"
PRIMARY = "#0b5c80"
PRIMARY_DARK = "#084460"
TEAL = "#0d9488"
TEAL_DARK = "#0f766e"
AMBER = "#d97706"
RED = "#dc2626"
GREEN = "#059669"
PLOT_PALETTE = [PRIMARY, TEAL, "#d97706", "#6366f1", RED, GREEN]

REG_MODELS = {
    "XGBoost (Best)": "xgboost_reg",
    "Decision Tree": "decision_tree_reg",
    "AdaBoost": "adaboost_reg",
    "Linear Regression": "linear_regression",
}

CLF_MODELS = {
    "XGBoost (Best)": "xgboost_clf",
    "Decision Tree": "decision_tree_clf",
    "AdaBoost": "adaboost_clf",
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

DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTH_NAMES = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]

SCENARIO_PRESETS = {
    "Campus Building": {
        "site_id": "0", "primary_use": "Education", "square_feet": 75000.0,
        "air_temperature": 24.0, "hour": 11, "day": "Wednesday", "month": "October",
        "building_age": 25.0, "dew_temperature": 15.0, "wind_speed": 2.5,
    },
    "Peak Summer Office": {
        "site_id": "2", "primary_use": "Office", "square_feet": 180000.0,
        "air_temperature": 33.0, "hour": 14, "day": "Tuesday", "month": "August",
        "building_age": 12.0, "dew_temperature": 21.0, "wind_speed": 2.0,
    },
    "Quiet Winter Night": {
        "site_id": "3", "primary_use": "Public services", "square_feet": 22000.0,
        "air_temperature": 6.0, "hour": 2, "day": "Sunday", "month": "December",
        "building_age": 45.0, "dew_temperature": 1.0, "wind_speed": 4.0,
    },
}


# ---------------------------------------------------------------------------
# High-Contrast, Bulletproof Design System (No Dark-Mode Clashes!)
# ---------------------------------------------------------------------------

def inject_styles():
    """Explicit foreground + background rules on every element and button state."""
    st.markdown(
        f"""
        <style>
          /* Base canvas & guaranteed dark readable text */
          html, body, .stApp {{
            background-color: #f5f7fb !important;
            color: {NAVY} !important;
          }}
          .block-container {{
            padding-top: 2.8rem;
            padding-bottom: 2.5rem;
            max-width: 1220px;
          }}
          .stApp h1, .stApp h2, .stApp h3, .stApp h4 {{
            color: {NAVY} !important;
          }}
          .stApp label, .stApp [data-testid="stWidgetLabel"] p {{
            color: #1e293b !important;
            font-weight: 600 !important;
          }}
          .stApp [data-testid="stCaptionContainer"],
          .stApp [data-testid="stCaptionContainer"] p {{
            color: {MUTED} !important;
          }}

          /* Clean dark navy sidebar — scoped strictly (NO '*' wildcard!) */
          [data-testid="stSidebar"] {{
            background-color: {NAVY} !important;
            border-right: 1px solid #1e293b;
          }}
          [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
          [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {{
            color: #cbd5e1 !important;
          }}
          [data-testid="stSidebar"] hr {{
            border-color: #1e293b !important;
          }}
          [data-testid="stSidebar"] div[role="radiogroup"] label {{
            background-color: transparent !important;
            border: 1px solid transparent !important;
            border-radius: 10px !important;
            padding: 9px 12px !important;
            margin-bottom: 5px !important;
            transition: all 0.15s ease !important;
          }}
          [data-testid="stSidebar"] div[role="radiogroup"] label p {{
            color: #e2e8f0 !important;
            font-size: 0.95rem !important;
            font-weight: 600 !important;
          }}
          [data-testid="stSidebar"] div[role="radiogroup"] label:hover {{
            background-color: #1e293b !important;
            border-color: #334155 !important;
          }}
          [data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {{
            background-color: {PRIMARY} !important;
            border-color: #38bdf8 !important;
          }}
          [data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {{
            color: #ffffff !important;
            font-weight: 700 !important;
          }}

          /* Secondary buttons (presets & regular buttons) — rock-solid contrast */
          .stApp .stButton > button {{
            background-color: #ffffff !important;
            color: {NAVY} !important;
            border: 1.5px solid #cbd5e1 !important;
            border-radius: 10px !important;
            padding: 0.5rem 1rem !important;
            font-weight: 600 !important;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06) !important;
            transition: all 0.15s ease !important;
          }}
          .stApp .stButton > button p,
          .stApp .stButton > button span {{
            color: {NAVY} !important;
          }}
          .stApp .stButton > button:hover {{
            background-color: #e0f2fe !important;
            border-color: {PRIMARY} !important;
          }}
          .stApp .stButton > button:hover p,
          .stApp .stButton > button:hover span {{
            color: {PRIMARY_DARK} !important;
          }}
          .stApp .stButton > button:active,
          .stApp .stButton > button:focus {{
            background-color: #bae6fd !important;
            border-color: {PRIMARY_DARK} !important;
            outline: none !important;
          }}

          /* Primary form submit button */
          .stApp .stFormSubmitButton > button {{
            background-color: {PRIMARY} !important;
            color: #ffffff !important;
            border: 1.5px solid {PRIMARY} !important;
            border-radius: 10px !important;
            padding: 0.58rem 1.35rem !important;
            font-weight: 700 !important;
            box-shadow: 0 3px 10px rgba(11, 92, 128, 0.25) !important;
            transition: all 0.15s ease !important;
          }}
          .stApp .stFormSubmitButton > button p,
          .stApp .stFormSubmitButton > button span {{
            color: #ffffff !important;
          }}
          .stApp .stFormSubmitButton > button:hover {{
            background-color: {PRIMARY_DARK} !important;
            border-color: {PRIMARY_DARK} !important;
          }}
          .stApp .stFormSubmitButton > button:active {{
            background-color: #063147 !important;
          }}

          /* Download buttons */
          .stApp .stDownloadButton > button {{
            background-color: {TEAL} !important;
            color: #ffffff !important;
            border: 1.5px solid {TEAL} !important;
            border-radius: 10px !important;
            padding: 0.52rem 1.15rem !important;
            font-weight: 700 !important;
            transition: all 0.15s ease !important;
          }}
          .stApp .stDownloadButton > button p,
          .stApp .stDownloadButton > button span {{
            color: #ffffff !important;
          }}
          .stApp .stDownloadButton > button:hover {{
            background-color: {TEAL_DARK} !important;
            border-color: {TEAL_DARK} !important;
          }}

          /* Cards, Forms & Expanders — crisp white surfaces */
          div[data-testid="stForm"] {{
            background-color: #ffffff !important;
            border: 1px solid #cbd5e1 !important;
            border-radius: 14px !important;
            padding: 1.2rem 1.25rem 0.85rem 1.25rem !important;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.05) !important;
          }}
          div[data-testid="stExpander"] {{
            background-color: #ffffff !important;
            border: 1px solid #cbd5e1 !important;
            border-radius: 12px !important;
          }}
          div[data-testid="stExpander"] summary p {{
            color: {NAVY} !important;
            font-weight: 600 !important;
          }}

          /* Tabs — clear selected underline & readable inactive tabs */
          button[data-baseweb="tab"] {{
            background-color: transparent !important;
            color: {MUTED} !important;
            font-weight: 600 !important;
            font-size: 0.94rem !important;
          }}
          button[data-baseweb="tab"] p {{
            color: inherit !important;
          }}
          button[data-baseweb="tab"][aria-selected="true"] {{
            color: {PRIMARY} !important;
            border-bottom: 3px solid {PRIMARY} !important;
          }}

          /* Hero banner */
          .se-hero {{
            background: linear-gradient(125deg, #0f172a 0%, #0b5c80 60%, #0d9488 100%);
            color: #ffffff;
            padding: 1.85rem 2.1rem;
            border-radius: 16px;
            margin-bottom: 1.25rem;
            box-shadow: 0 10px 26px rgba(15, 23, 42, 0.14);
          }}
          .se-hero h1 {{
            color: #ffffff !important;
            font-size: 2rem !important;
            font-weight: 800 !important;
            margin: 0 0 0.45rem 0 !important;
            padding: 0 !important;
          }}
          .se-hero p {{
            color: #e2e8f0 !important;
            font-size: 0.98rem;
            margin: 0;
            max-width: 760px;
            line-height: 1.5;
          }}

          /* Page header */
          .se-page-header {{
            margin-bottom: 1rem;
            padding-bottom: 0.6rem;
            border-bottom: 2px solid #cbd5e1;
          }}
          .se-page-title {{
            font-size: 1.65rem;
            font-weight: 800;
            color: {NAVY};
            margin: 0;
          }}
          .se-page-desc {{
            font-size: 0.94rem;
            color: {SLATE};
            margin: 0.2rem 0 0 0;
          }}

          /* KPI cards */
          .se-card {{
            background-color: #ffffff;
            border: 1px solid #d7e0ea;
            border-left: 5px solid {PRIMARY};
            border-radius: 12px;
            padding: 0.95rem 1.1rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
            margin-bottom: 0.65rem;
          }}
          .se-card-label {{
            font-size: 0.74rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            color: {MUTED};
          }}
          .se-card-val {{
            font-size: 1.52rem;
            font-weight: 800;
            color: {NAVY};
            margin: 0.2rem 0;
            line-height: 1.2;
          }}
          .se-card-sub {{
            font-size: 0.8rem;
            color: {SLATE};
          }}

          /* Step guide cards */
          .se-step {{
            background-color: #ffffff;
            border: 1px solid #d7e0ea;
            border-radius: 12px;
            padding: 1rem 1.15rem;
            margin-bottom: 0.6rem;
            font-size: 0.92rem;
            color: {SLATE};
            line-height: 1.5;
            box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
          }}
          .se-step b {{ color: {NAVY}; }}

          /* Result banners */
          .se-result-banner {{
            border-radius: 14px;
            padding: 1.2rem 1.4rem;
            margin: 0.65rem 0;
            border: 1.5px solid transparent;
          }}
          .se-result-peak {{
            background-color: #fff7ed;
            border-color: #fb923c;
            color: #7c2d12;
          }}
          .se-result-normal {{
            background-color: #ecfdf5;
            border-color: #34d399;
            color: #064e3b;
          }}
          .se-result-info {{
            background-color: #eff6ff;
            border-color: #60a5fa;
            color: #1e3a8a;
          }}

          /* Sidebar brand */
          .se-sidebar-brand {{
            background-color: rgba(255, 255, 255, 0.08);
            border: 1px solid rgba(255, 255, 255, 0.16);
            border-radius: 12px;
            padding: 0.95rem 1rem;
            margin-bottom: 1rem;
          }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def page_header(title: str, desc: str):
    st.markdown(
        f'<div class="se-page-header"><div class="se-page-title">{title}</div>'
        f'<p class="se-page-desc">{desc}</p></div>',
        unsafe_allow_html=True,
    )


def kpi_card(label: str, value: str, sub: str = "", accent: str = PRIMARY):
    sub_html = f'<div class="se-card-sub">{sub}</div>' if sub else ""
    st.markdown(
        f'<div class="se-card" style="border-left-color:{accent};">'
        f'<div class="se-card-label">{label}</div>'
        f'<div class="se-card-val">{value}</div>{sub_html}</div>',
        unsafe_allow_html=True,
    )


def style_fig(fig: go.Figure, height: int = 350) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=16, r=16, t=46, b=16),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        title_font=dict(size=14, color=NAVY),
        font=dict(color=SLATE, size=12),
        legend=dict(orientation="h", yanchor="bottom", y=-0.28, xanchor="center", x=0.5, font=dict(color=SLATE)),
    )
    fig.update_xaxes(gridcolor="#e2e8f0", zerolinecolor="#cbd5e1", tickfont=dict(color=SLATE), title_font=dict(color=NAVY))
    fig.update_yaxes(gridcolor="#e2e8f0", zerolinecolor="#cbd5e1", tickfont=dict(color=SLATE), title_font=dict(color=NAVY))
    return fig


# ---------------------------------------------------------------------------
# Cached Loaders (No Retraining at Startup)
# ---------------------------------------------------------------------------

@st.cache_resource
def _load_model_cached(path_str: str, mtime_ns: int):
    return joblib.load(path_str)


def load_model(model_key: str):
    path = MODELS_DIR / f"{model_key}.joblib"
    if not path.exists():
        return None
    try:
        return _load_model_cached(str(path), path.stat().st_mtime_ns)
    except Exception:
        return None


@st.cache_data
def _load_json_cached(path_str: str, mtime_ns: int):
    with open(path_str, "r", encoding="utf-8") as f:
        return json.load(f)


def load_json(path: Path):
    if not path.exists():
        return None
    try:
        return _load_json_cached(str(path), path.stat().st_mtime_ns)
    except Exception:
        return None


@st.cache_data
def _load_csv_cached(path_str: str, mtime_ns: int):
    return pd.read_csv(path_str)


def load_csv(path: Path):
    if not path.exists():
        return None
    try:
        return _load_csv_cached(str(path), path.stat().st_mtime_ns)
    except Exception:
        return None


@st.cache_data
def _load_energy_data_cached(path_str: str, mtime_ns: int):
    return load_processed_data(Path(path_str))


def load_energy_data():
    if not DATA_FILE.exists():
        return None
    try:
        return _load_energy_data_cached(str(DATA_FILE), DATA_FILE.stat().st_mtime_ns)
    except Exception:
        return None


def _render_local_shap(explanation: dict, unit_label: str = ""):
    contrib_df = pd.DataFrame(explanation["top_contributions"]).iloc[::-1]
    contrib_df["feature"] = (
        contrib_df["feature"]
        .str.replace("num__", "", regex=False)
        .str.replace("cat__", "", regex=False)
    )
    contrib_df["impact"] = np.where(contrib_df["shap_value"] >= 0, "Pushes higher", "Pushes lower")
    fig = px.bar(
        contrib_df, x="shap_value", y="feature", color="impact", orientation="h",
        color_discrete_map={"Pushes higher": RED, "Pushes lower": PRIMARY},
        title="Why did the model predict this?",
        labels={"shap_value": f"Impact {unit_label}".strip(), "feature": ""},
    )
    st.plotly_chart(style_fig(fig, height=290), width="stretch")


# ---------------------------------------------------------------------------
# Page 1: Home & Overview
# ---------------------------------------------------------------------------

def render_home(metrics, audit):
    st.markdown(
        """
        <div class="se-hero">
          <h1>⚡ Smart Energy Analytics</h1>
          <p>
            Predict hourly electricity consumption, detect peak-demand hours early, and group
            similar buildings in seconds — designed for clarity and zero coding required.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if audit and metrics:
        reg_df = pd.DataFrame(metrics["regression"]).T
        clf_df = pd.DataFrame(metrics["classification"]).T
        best_r = reg_df["RMSE"].idxmin()
        best_c = clf_df["ROC_AUC"].idxmax()

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            kpi_card("Cleaned Readings", f"{audit['rows_after']:,}", f"{audit['building_profiles_count']} buildings analyzed", PRIMARY)
        with c2:
            kpi_card("Best Forecast Error", f"{reg_df.loc[best_r, 'RMSE']:.1f} kWh", f"{best_r.replace('_',' ').title()} (R² {reg_df.loc[best_r, 'R2']:.3f})", GREEN)
        with c3:
            kpi_card("Best Peak Detector", f"{clf_df.loc[best_c, 'ROC_AUC']:.3f} AUC", f"F1 {clf_df.loc[best_c, 'F1']:.3f} @ 0.50", TEAL)
        with c4:
            kpi_card("Peak Cutoff", f"{metrics['peak_threshold_train_q75']:.1f} kWh", "Learned on dev data only", AMBER)

    st.markdown("### How to use this app in 3 simple steps")
    g1, g2, g3 = st.columns(3)
    with g1:
        st.markdown('<div class="se-step"><b>1. Predict Energy</b><br>Pick a ready preset or enter 5 details to get <b>kWh usage + Peak Alert</b> in one click.</div>', unsafe_allow_html=True)
    with g2:
        st.markdown('<div class="se-step"><b>2. Batch CSV Upload</b><br>Upload any CSV (even messy files) and download scored predictions instantly.</div>', unsafe_allow_html=True)
    with g3:
        st.markdown('<div class="se-step"><b>3. Insights & Lab</b><br>Explore building clusters, E01–E09 experiments, SHAP, robustness, and threshold tuning.</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Page 2: Unified Single Prediction (+ Smooth vs Tree Size Sensitivity Curve)
# ---------------------------------------------------------------------------

def render_predict(metrics, bonus_summary):
    peak_thr = float(metrics["peak_threshold_train_q75"]) if metrics else 134.06
    page_header(
        "⚡ Predict Building Energy",
        "Pick a preset example or enter 5 simple details to get both electricity usage (kWh) and peak-hour risk at once.",
    )

    if "pred_vals" not in st.session_state:
        st.session_state["pred_vals"] = dict(SCENARIO_PRESETS["Campus Building"])

    st.caption("Quick examples (click to fill automatically):")
    pcols = st.columns(len(SCENARIO_PRESETS))
    for col, (label, preset) in zip(pcols, SCENARIO_PRESETS.items()):
        if col.button(label, key=f"preset_{label}", width="stretch"):
            st.session_state["pred_vals"] = dict(preset)
            st.rerun()

    v = st.session_state["pred_vals"]

    with st.form("unified_predict_form"):
        c1, c2, c3 = st.columns(3)
        primary_use = c1.selectbox(
            "Building Type",
            BUILDING_TYPES,
            index=BUILDING_TYPES.index(v["primary_use"]) if v["primary_use"] in BUILDING_TYPES else 0,
        )
        square_feet = c2.number_input("Floor Area (sq ft)", min_value=100.0, value=float(v["square_feet"]), step=5000.0)
        air_temp = c3.number_input("Outside Temperature (°C)", value=float(v["air_temperature"]), step=1.0)

        d1, d2, d3 = st.columns(3)
        month_name = d1.selectbox("Month", MONTH_NAMES, index=MONTH_NAMES.index(v["month"]))
        day_name = d2.selectbox("Day of Week", DAY_NAMES, index=DAY_NAMES.index(v["day"]))
        hour = d3.slider("Hour of Day (0 = midnight, 12 = noon)", 0, 23, int(v["hour"]))

        with st.expander("Advanced options (optional — smart defaults already set)"):
            a1, a2, a3, a4 = st.columns(4)
            site_opts = ["0", "1", "2", "3", "Unknown"]
            site_id = a1.selectbox("Site ID", site_opts, index=site_opts.index(v["site_id"]))
            building_age = a2.number_input("Building Age (years)", min_value=0.0, max_value=200.0, value=float(v["building_age"]))
            dew_temp = a3.number_input("Dew Point (°C)", value=float(v["dew_temperature"]))
            wind_speed = a4.number_input("Wind Speed (m/s)", min_value=0.0, value=float(v["wind_speed"]))

            m1, m2, m3 = st.columns(3)
            reg_label = m1.selectbox("Forecast Model", list(REG_MODELS.keys()))
            clf_label = m2.selectbox("Peak Alert Model", list(CLF_MODELS.keys()))
            threshold = m3.slider("Alert Sensitivity (Threshold)", 0.10, 0.90, 0.50, 0.05)

        submitted = st.form_submit_button("Get Prediction Now")

    if not submitted:
        return

    base_input = {
        "site_id": site_id,
        "primary_use": primary_use,
        "square_feet": square_feet,
        "building_age": building_age,
        "air_temperature": air_temp,
        "dew_temperature": dew_temp,
        "wind_speed": wind_speed,
        "hour": hour,
        "day_of_week": DAY_NAMES.index(day_name),
        "month": MONTH_NAMES.index(month_name) + 1,
    }
    raw_row = pd.DataFrame([base_input])

    reg_key, clf_key = REG_MODELS[reg_label], CLF_MODELS[clf_label]
    reg_model, clf_model = load_model(reg_key), load_model(clf_key)
    if reg_model is None or clf_model is None:
        st.error("Saved model files are missing or incompatible with your scikit-learn version. Check `README.md`.")
        return

    try:
        X_in, _ = prepare_inference_df(raw_row)
        pred_kwh = max(0.0, float(reg_model.predict(X_in)[0]))
        prob = float(clf_model.predict_proba(X_in)[0, 1])
    except Exception:
        st.error("Prediction failed due to an unexpected input value. Please review your entries.")
        return

    is_peak = prob >= threshold
    r_col, p_col = st.columns(2)
    with r_col:
        st.markdown(
            f'<div class="se-result-banner se-result-info">'
            f'<div style="font-size:0.78rem;font-weight:700;text-transform:uppercase;">Predicted Electricity Usage</div>'
            f'<div style="font-size:2.2rem;font-weight:800;margin:0.15rem 0;">{pred_kwh:,.1f} kWh</div>'
            f'<div style="font-size:0.88rem;">Model: <b>{reg_label}</b> · Peak cutoff: {peak_thr:.1f} kWh</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with p_col:
        cls_p = "se-result-peak" if is_peak else "se-result-normal"
        title_p = "High Demand (Peak Alert)" if is_peak else "Normal Demand"
        st.markdown(
            f'<div class="se-result-banner {cls_p}">'
            f'<div style="font-size:0.78rem;font-weight:700;text-transform:uppercase;">Peak-Hour Status</div>'
            f'<div style="font-size:1.75rem;font-weight:800;margin:0.25rem 0;">{title_p}</div>'
            f'<div style="font-size:0.88rem;">Peak chance: <b>{prob:.1%}</b> (alert at ≥ {threshold:.0%})</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    st.progress(min(max(prob, 0.0), 1.0), text=f"Peak Risk Meter: {prob:.1%}")

    reg_above = pred_kwh >= peak_thr
    if reg_above != is_peak:
        st.info(
            f"Note: The regression model predicts **{pred_kwh:,.1f} kWh** (vs. {peak_thr:.1f} kWh cutoff) "
            f"while the separate classification model estimates **{prob:.1%}** peak probability "
            f"(alert threshold: {threshold:.0%}). If you haven't re-run `python -m src.train --monotone` "
            "after the latest update, run it once to align both XGBoost models monotonically with floor area."
        )

    # Transparent floor-area sensitivity view (explains tree steps vs smooth linear trend)
    with st.expander("How does floor area affect this forecast? (Tree Steps vs. Smooth Trend)"):
        lin_model = load_model("linear_regression")
        if lin_model is not None:
            sizes = [10000, 25000, 40000, 60000, 75000, 100000, 150000, 200000, 300000, 400000]
            sweep_df = pd.DataFrame([{**base_input, "square_feet": float(s)} for s in sizes])
            Xs, _ = prepare_inference_df(sweep_df)
            plot_df = pd.DataFrame({
                "Floor Area (sq ft)": sizes,
                reg_label: np.clip(reg_model.predict(Xs), 0, None).round(1),
                "Linear Trend (Smooth)": np.clip(lin_model.predict(Xs), 0, None).round(1),
            }).melt(id_vars="Floor Area (sq ft)", var_name="Model", value_name="Predicted kWh")
            fig_sw = px.line(
                plot_df, x="Floor Area (sq ft)", y="Predicted kWh", color="Model", markers=True,
                color_discrete_sequence=[PRIMARY, TEAL],
                title="Forecast Across Floor Areas (Same Building Type & Weather)",
            )
            st.plotly_chart(style_fig(fig_sw, 310), width="stretch")
        st.caption(
            "Note: Tree models (XGBoost / Decision Tree / AdaBoost) step up or down locally because training buildings "
            "of similar size have different real-world efficiencies (e.g., an older quiet 83k sq ft building vs. a dense "
            "65k sq ft building). Linear Regression always follows the smooth overall upward trend. "
            "Retraining XGBoost Regressor & Classifier with `python -m src.train --monotone` enforces strict upward monotonicity on floor area."
        )

    if reg_key == "xgboost_reg":
        with st.expander("See why the model gave this estimate (SHAP explanation)"):
            try:
                exp = explain_single_prediction(reg_model, X_in, top_k=6)
                st.caption(f"Average baseline: **{exp['base_value']:.1f} kWh** → Final estimate: **{exp['predicted_value']:.1f} kWh**")
                _render_local_shap(exp, "(kWh)")
            except Exception:
                st.info("Explanation unavailable for this input.")

    with st.expander("Compare all 4 regression models on this building"):
        cmp_rows = []
        for lbl, key in REG_MODELS.items():
            mdl = load_model(key)
            if mdl is not None:
                try:
                    cmp_rows.append({"Model": lbl, "Predicted (kWh)": round(max(0.0, float(mdl.predict(X_in)[0])), 2)})
                except Exception:
                    pass
        if cmp_rows:
            cmp_df = pd.DataFrame(cmp_rows)
            st.plotly_chart(
                style_fig(px.bar(cmp_df, x="Model", y="Predicted (kWh)", text="Predicted (kWh)", color="Model", color_discrete_sequence=PLOT_PALETTE, title="Same Building — Forecast Across All Models"), 300),
                width="stretch",
            )


# ---------------------------------------------------------------------------
# Page 3: Guided 3-Step Batch CSV Upload
# ---------------------------------------------------------------------------

def render_batch():
    page_header(
        "📁 Batch CSV Upload",
        "Score many buildings at once in 3 easy steps. Messy CSVs (reordered columns, blanks, unknown types, bad text) are cleaned automatically.",
    )

    st.markdown("#### Step 1 — Download a ready sample (or use your own CSV)")
    s1, s2, _ = st.columns([1.15, 1.4, 2])
    sample_valid = SAMPLES_DIR / "valid_sample.csv"
    sample_messy = SAMPLES_DIR / "reordered_missing_unknown_invalid.csv"
    if sample_valid.exists():
        s1.download_button("Download Clean Sample", sample_valid.read_bytes(), "valid_sample.csv", "text/csv", width="stretch")
    if sample_messy.exists():
        s2.download_button("Download Stress-Test CSV", sample_messy.read_bytes(), "reordered_missing_unknown_invalid.csv", "text/csv", width="stretch")

    st.markdown("#### Step 2 — Upload your CSV file")
    with st.expander("Settings (optional — defaults to best XGBoost models & 0.50 threshold)"):
        c1, c2, c3 = st.columns(3)
        reg_label = c1.selectbox("Regression Model", list(REG_MODELS.keys()), key="batch_reg")
        clf_label = c2.selectbox("Classification Model", list(CLF_MODELS.keys()), key="batch_clf")
        threshold = c3.slider("Peak Alert Threshold", 0.10, 0.90, 0.50, 0.05, key="batch_thr")

    uploaded = st.file_uploader("Drop a CSV file here", type=["csv"], label_visibility="collapsed")
    if uploaded is None:
        st.info("Don't upload the raw Kaggle `train.csv` (679 MB). Upload a small CSV containing columns like `site_id`, `primary_use`, `square_feet`, `air_temperature`, `hour`, `day_of_week`, `month` (or `timestamp`).")
        return

    try:
        raw_df = pd.read_csv(uploaded)
    except Exception:
        st.error("Could not read this file. Please upload a valid UTF-8 CSV.")
        return

    if raw_df.empty:
        st.warning("This CSV has headers only and zero rows to predict.")
        return

    reg_model = load_model(REG_MODELS[reg_label])
    clf_model = load_model(CLF_MODELS[clf_label])
    if reg_model is None or clf_model is None:
        st.error("Trained models are missing or incompatible with your scikit-learn version.")
        return

    try:
        X_batch, report = prepare_inference_df(raw_df)
        out_df = raw_df.copy()
        out_df["predicted_kwh"] = np.clip(reg_model.predict(X_batch), 0, None).round(2)
        out_df["peak_probability"] = np.round(clf_model.predict_proba(X_batch)[:, 1], 4)
        out_df["peak_alert"] = np.where(out_df["peak_probability"] >= threshold, "Peak", "Normal")
    except Exception:
        st.error("Batch prediction failed. Please verify the CSV structure.")
        return

    st.markdown("#### Step 3 — Review & download results")
    n_peaks = int((out_df["peak_alert"] == "Peak").sum())
    r1, r2, r3, r4 = st.columns(4)
    with r1:
        kpi_card("Rows Scored", f"{report['rows']:,}", "Completed cleanly", GREEN)
    with r2:
        kpi_card("Peak Alerts Found", f"{n_peaks:,}", f"{n_peaks/max(len(out_df),1):.0%} of rows", AMBER)
    with r3:
        kpi_card("Issues Auto-Fixed", str(report["invalid_numeric_coerced"] + len(report["missing_columns_added"])), f"{report['invalid_numeric_coerced']} bad nums · {len(report['missing_columns_added'])} missing cols", PRIMARY)
    with r4:
        kpi_card("Avg Forecast", f"{out_df['predicted_kwh'].mean():,.1f} kWh", "Across uploaded rows", TEAL)

    only_peaks = st.checkbox("Show Peak Alerts only")
    view_df = out_df[out_df["peak_alert"] == "Peak"] if only_peaks else out_df
    st.dataframe(view_df.head(100), width="stretch")

    st.download_button(
        label="Download Predictions CSV",
        data=out_df.to_csv(index=False).encode("utf-8"),
        file_name="smart_energy_predictions.csv",
        mime="text/csv",
    )


# ---------------------------------------------------------------------------
# Page 4: Insights & Clusters
# ---------------------------------------------------------------------------

def render_insights_and_clusters(metrics, audit):
    page_header(
        "📊 Insights & Building Groups",
        "Explore when electricity peaks and see which buildings share similar energy profiles (zero target labels used).",
    )
    tab_eda, tab_cl = st.tabs(["Data Insights (EDA)", "Building Groups (Clusters)"])

    with tab_eda:
        df = load_energy_data()
        if df is None:
            st.info("Processed dataset (`data/processed/energy_sample.csv`) not found.")
        else:
            f1, f2, f3 = st.columns(3)
            sites = sorted(df["site_id"].astype(str).unique().tolist())
            sel_sites = f1.multiselect("Filter by Site", sites, default=sites)
            uses = sorted(df["primary_use"].astype(str).unique().tolist())
            sel_uses = f2.multiselect("Filter by Building Type", uses, default=[])
            m_range = f3.slider("Month Range", 1, 12, (1, 12))

            fdf = df[df["site_id"].astype(str).isin(sel_sites) & df["month"].between(m_range[0], m_range[1])]
            if sel_uses:
                fdf = fdf[fdf["primary_use"].astype(str).isin(sel_uses)]

            if fdf.empty:
                st.warning("No rows match those filters. Please widen your selection.")
            else:
                c1, c2, c3, c4 = st.columns(4)
                with c1:
                    kpi_card("Matching Rows", f"{len(fdf):,}", f"{fdf['building_id'].nunique()} buildings", PRIMARY)
                with c2:
                    kpi_card("Average Load", f"{fdf['meter_reading'].mean():.1f} kWh", "Filtered view", TEAL)
                with c3:
                    kpi_card("Median Load", f"{fdf['meter_reading'].median():.1f} kWh", "Typical hour", "#6366f1")
                with c4:
                    kpi_card("Max Load", f"{fdf['meter_reading'].max():,.0f} kWh", "Highest reading", AMBER)

                col1, col2 = st.columns(2)
                hourly = fdf.groupby("hour", as_index=False)["meter_reading"].mean()
                col1.plotly_chart(style_fig(px.line(hourly, x="hour", y="meter_reading", markers=True, color_discrete_sequence=[PRIMARY], title="Average Load by Hour (kWh)"), 320), width="stretch")
                monthly = fdf.groupby("month", as_index=False)["meter_reading"].sum()
                col2.plotly_chart(style_fig(px.area(monthly, x="month", y="meter_reading", color_discrete_sequence=[TEAL], title="Total Usage by Month (kWh)"), 320), width="stretch")

                col3, col4 = st.columns(2)
                col3.plotly_chart(style_fig(px.histogram(fdf, x="meter_reading", nbins=50, color_discrete_sequence=[PRIMARY], title="Usage Distribution (kWh)"), 320), width="stretch")
                by_use = fdf.groupby("primary_use", as_index=False)["meter_reading"].mean().sort_values("meter_reading", ascending=True)
                col4.plotly_chart(style_fig(px.bar(by_use, x="meter_reading", y="primary_use", orientation="h", color_discrete_sequence=[TEAL], title="Average Load by Building Type"), 320), width="stretch")

                with st.expander("Cleaning Audit & Correlation Matrix"):
                    corr_cols = [c for c in ["meter_reading", "square_feet", "building_age", "air_temperature", "dew_temperature", "hour", "is_business_hour"] if c in fdf.columns]
                    st.plotly_chart(style_fig(px.imshow(fdf[corr_cols].corr(numeric_only=True).round(2), text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title="Feature Correlations"), 370), width="stretch")
                    if audit:
                        st.caption(f"Cleaned `{audit['rows_before']:,}` → `{audit['rows_after']:,}` rows · Removed `{audit['site0_outage_zeros_removed']:,}` Site 0 outage zeros · Converted Site 0 kBTU → kWh (`×{audit['site0_kbtu_to_kwh_factor']}`).")

    with tab_cl:
        cdf = load_csv(CLUSTERS_FILE)
        if cdf is None:
            st.info("Cluster assignments (`building_clusters.csv`) not found. Run `python -m src.train`.")
            return

        new_point = None
        km_model = load_model("kmeans_plus_plus")

        with st.expander("Find which group a NEW building belongs to"):
            if km_model is None:
                st.info("Saved `kmeans_plus_plus.joblib` not found or incompatible with your scikit-learn version.")
            else:
                with st.form("cl_simple_form"):
                    b1, b2, b3, b4 = st.columns(4)
                    b_use = b1.selectbox("Building Type", BUILDING_TYPES, key="cl_use")
                    b_sqft = b2.number_input("Floor Area (sq ft)", min_value=100.0, value=65000.0, step=5000.0, key="cl_sqft")
                    b_mean = b3.number_input("Avg Usage (kWh)", min_value=0.0, value=120.0, step=10.0, key="cl_mean")
                    b_max = b4.number_input("Peak Usage (kWh)", min_value=1.0, value=260.0, step=20.0, key="cl_max")
                    b_sub = st.form_submit_button("Find Building Group")
                if b_sub:
                    new_b = pd.DataFrame([{
                        "square_feet": b_sqft, "building_age": 25.0,
                        "mean_consumption": b_mean, "std_consumption": max(1.0, (b_max - b_mean) / 3.0),
                        "max_consumption": b_max, "weekend_ratio": 0.85,
                        "energy_intensity": b_mean / (b_sqft + 1e-6), "avg_air_temp": 20.0,
                        "primary_use": b_use,
                    }])[CLUSTERING_NUMERIC + CLUSTERING_CATEGORICAL]
                    try:
                        assigned_cluster = int(km_model.predict(new_b)[0])
                        new_point = (b_sqft, b_mean, assigned_cluster)
                        st.success(f"This building belongs to **Group {assigned_cluster}** (shown as a red ★ on the chart below).")
                    except Exception:
                        st.error("Could not assign group for these inputs.")

        algo = st.radio("Grouping Method:", ["K-Means++ (4 groups)", "Hierarchical Ward (4 groups)"], horizontal=True)
        col_name = "cluster_kmeans" if "K-Means" in algo else "cluster_hierarchical"
        cdf_view = cdf.copy()
        cdf_view[col_name] = cdf_view[col_name].astype(str)

        fig = px.scatter(
            cdf_view, x="square_feet", y="mean_consumption", size="max_consumption",
            color=col_name, color_discrete_sequence=PLOT_PALETTE,
            hover_data=["building_id", "primary_use", "weekend_ratio"],
            title=f"565 Buildings — {algo} (Larger bubble = higher peak)",
            labels={"square_feet": "Floor Area (sq ft)", "mean_consumption": "Average Usage (kWh)"},
        )
        if new_point is not None:
            fig.add_trace(go.Scatter(
                x=[new_point[0]], y=[new_point[1]], mode="markers+text",
                marker=dict(symbol="star", size=19, color=RED, line=dict(color="white", width=1.5)),
                text=[f"Your Building (G{new_point[2]})"], textposition="top center", name="Your Building",
            ))
        st.plotly_chart(style_fig(fig, 420), width="stretch")

        st.dataframe(
            cdf_view.groupby(col_name).agg(
                buildings=("building_id", "count"),
                avg_sqft=("square_feet", "mean"),
                avg_kwh=("mean_consumption", "mean"),
                peak_kwh=("max_consumption", "mean"),
                weekend_ratio=("weekend_ratio", "mean"),
                top_type=("primary_use", lambda s: s.mode().iloc[0] if not s.mode().empty else "N/A"),
            ).round(2),
            width="stretch",
        )


# ---------------------------------------------------------------------------
# Page 5: Models & Bonus Lab
# ---------------------------------------------------------------------------

def render_lab(metrics, bonus_summary):
    page_header(
        "🧪 Models & Bonus Lab",
        "Complete technical evidence for grading and defense: benchmarks, E01–E09 experiments, diagnostics, SHAP, robustness, and threshold tuning.",
    )
    tab_cmp, tab_exp, tab_diag, tab_shap, tab_rob, tab_thr = st.tabs([
        "Models", "E01–E09", "Diagnostics", "SHAP (Bonus 1)", "Robustness (Bonus 2)", "Threshold (Bonus 3)"
    ])

    with tab_cmp:
        if not metrics:
            st.warning("`metrics_summary.json` not found.")
        else:
            st.markdown("#### Regression Models")
            st.dataframe(pd.DataFrame(metrics["regression"]).T, width="stretch")
            st.markdown("#### Classification Models (Threshold = 0.50)")
            st.dataframe(pd.DataFrame(metrics["classification"]).T, width="stretch")
            st.markdown("#### Clustering Models (`k = 4`, 565 Buildings)")
            st.dataframe(pd.DataFrame(metrics["clustering"]).T, width="stretch")

    with tab_exp:
        exp_df = load_csv(EXPERIMENTS_FILE)
        if exp_df is not None:
            exp_filter = st.selectbox("Filter Experiment", ["All"] + sorted(exp_df["exp"].unique().tolist()))
            st.dataframe(exp_df if exp_filter == "All" else exp_df[exp_df["exp"] == exp_filter], width="stretch", hide_index=True)
        else:
            st.info("`experiments_e01_e09.csv` not found.")

    with tab_diag:
        figs = [
            ("Linear Regression Diagnostics", "regression_diagnostics.png"),
            ("ROC & Precision–Recall Curves (All 4 Classifiers)", "classification_roc_pr.png"),
            ("LogReg Confusion Matrices (0.50 vs Dev-Selected)", "logreg_confusion_thresholds.png"),
            ("Decision Tree Depth & Pruning", "decision_tree_depth_pruning.png"),
            ("Representative Decision Tree (depth=3)", "decision_tree_representative.png"),
            ("AdaBoost Hyperparameter Study", "adaboost_hyperparam_study.png"),
            ("Hierarchical Ward Dendrogram", "hierarchical_dendrogram.png"),
            ("Linkage Comparison", "hierarchical_linkage_comparison.png"),
            ("Feature Selection (SelectKBest & Lasso)", "feature_selection.png"),
            ("E01–E09 Summary", "experiments_e01_e09_summary.png"),
        ]
        avail = [(t, FIGURES_DIR / fn) for t, fn in figs if (FIGURES_DIR / fn).exists()]
        if avail:
            choice = st.selectbox("Pick a diagnostic plot", [t for t, _ in avail])
            st.image(str(dict(avail)[choice]), width="stretch")
        else:
            st.info("Run Notebook 02 to generate diagnostic plots under `models/figures/`.")

    with tab_shap:
        shap_df = load_csv(SHAP_GLOBAL_FILE)
        local_shap = load_json(SHAP_LOCAL_FILE)
        if shap_df is None or local_shap is None:
            st.info("SHAP outputs not found.")
        else:
            top_n = st.slider("Top features", 5, 20, 10)
            c1, c2 = st.columns(2)
            for col, task, color in [(c1, "classification", PRIMARY), (c2, "regression", TEAL)]:
                sub = shap_df[shap_df["task"] == task].head(top_n).iloc[::-1]
                col.plotly_chart(style_fig(px.bar(sub, x="mean_abs_shap", y="feature", orientation="h", color_discrete_sequence=[color], title=f"XGBoost {task.title()} SHAP"), 350), width="stretch")
            task_sel = st.radio("Example task:", ["classification", "regression"], horizontal=True)
            unit = "(log-odds)" if task_sel == "classification" else "(kWh)"
            l1, l2 = st.columns(2)
            with l1:
                st.caption(f"High Example · pred `{local_shap[task_sel]['high_example']['predicted_value']}`")
                _render_local_shap(local_shap[task_sel]["high_example"], unit)
            with l2:
                st.caption(f"Low Example · pred `{local_shap[task_sel]['low_example']['predicted_value']}`")
                _render_local_shap(local_shap[task_sel]["low_example"], unit)

    with tab_rob:
        rob_df = load_csv(ROBUSTNESS_FILE)
        if rob_df is None:
            st.info("`bonus_robustness.csv` not found.")
        else:
            task = st.radio("Stress-test task:", ["regression", "classification"], horizontal=True)
            ylabel = "RMSE (kWh — lower better)" if task == "regression" else "ROC-AUC (higher better)"
            cols = st.columns(3)
            for col, cond in zip(cols, ["missing_values", "gaussian_noise", "extreme_outliers"]):
                sub = rob_df[(rob_df["task"] == task) & (rob_df["condition"].isin(["clean_baseline", cond]))].copy()
                sub["level"] = np.where(sub["condition"] == "clean_baseline", "clean", sub["severity"])
                col.plotly_chart(style_fig(px.line(sub, x="level", y="primary_value", color="model", markers=True, color_discrete_sequence=[PRIMARY, AMBER], title=cond.replace("_", " ").title(), labels={"level": "Severity", "primary_value": ylabel}), 300), width="stretch")
            st.dataframe(rob_df[rob_df["task"] == task], width="stretch", hide_index=True)

    with tab_thr:
        eval_probs = load_json(PROBS_FILE)
        if bonus_summary and "dynamic_threshold" in bonus_summary:
            rows = [{
                "Model": m_name,
                "Dev-Selected Thr": info["selected_threshold_dev_val"],
                "Test F1 @ 0.50": info["test_at_0.50"]["F1"],
                "Test F1 @ Selected": info["test_at_selected"]["F1"],
                "Test Recall @ 0.50": info["test_at_0.50"]["Recall"],
                "Test Recall @ Selected": info["test_at_selected"]["Recall"],
            } for m_name, info in bonus_summary["dynamic_threshold"].items()]
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        if eval_probs is not None:
            c1, c2 = st.columns([1.1, 1.4])
            model_key = c1.selectbox("Classifier", list(CLF_MODELS.values()), key="thr_model")
            thr = c2.slider("Explore Threshold", 0.10, 0.90, 0.50, 0.01, key="thr_slider")
            y_true = np.asarray(eval_probs["y_true"])
            y_prob = np.asarray(eval_probs[model_key])
            m = classification_metrics(y_true, y_prob, threshold=thr)
            k1, k2, k3, k4 = st.columns(4)
            with k1:
                kpi_card("Precision", f"{m['Precision']:.3f}", "", TEAL)
            with k2:
                kpi_card("Recall", f"{m['Recall']:.3f}", "", AMBER)
            with k3:
                kpi_card("F1 Score", f"{m['F1']:.3f}", "", GREEN)
            with k4:
                kpi_card("Specificity", f"{m['Specificity']:.3f}", "", PRIMARY)
            tn, fp, fn, tp = confusion_matrix(y_true, (y_prob >= thr).astype(int), labels=[0, 1]).ravel()
            cm_fig = px.imshow([[tn, fp], [fn, tp]], text_auto=True, x=["Pred Normal", "Pred Peak"], y=["Actual Normal", "Actual Peak"], color_continuous_scale=["#e0f2fe", PRIMARY], title=f"Confusion Matrix @ {thr:.2f}")
            cm_fig.update_coloraxes(showscale=False)
            st.plotly_chart(style_fig(cm_fig, 300), width="stretch")


# ---------------------------------------------------------------------------
# App Shell
# ---------------------------------------------------------------------------

def main():
    st.set_page_config(page_title="Smart Energy Analytics", page_icon="⚡", layout="wide")
    inject_styles()

    metrics = load_json(METRICS_FILE)
    audit = load_json(AUDIT_FILE)
    bonus_summary = load_json(BONUS_SUMMARY_FILE)

    with st.sidebar:
        st.markdown(
            '<div class="se-sidebar-brand">'
            '<div style="font-size:1.18rem;font-weight:800;color:#ffffff;">⚡ Smart Energy</div>'
            '<div style="font-size:0.78rem;color:#cbd5e1;margin-top:2px;">Simple Energy Assistant</div></div>',
            unsafe_allow_html=True,
        )
        page = st.radio(
            "Menu",
            [
                "Home & Overview",
                "Predict Energy",
                "Batch CSV Upload",
                "Insights & Clusters",
                "Models & Bonus Lab",
            ],
            label_visibility="collapsed",
        )
        st.markdown("---")
        n_models = len(list(MODELS_DIR.glob("*.joblib")))
        st.caption(f"Ready: {n_models} trained models loaded (no retraining).")

    if page == "Home & Overview":
        render_home(metrics, audit)
    elif page == "Predict Energy":
        render_predict(metrics, bonus_summary)
    elif page == "Batch CSV Upload":
        render_batch()
    elif page == "Insights & Clusters":
        render_insights_and_clusters(metrics, audit)
    elif page == "Models & Bonus Lab":
        render_lab(metrics, bonus_summary)


if __name__ == "__main__":
    main()
