"""
Streamlit web application for the Smart Energy Analytics ML System.

Integrates the existing trained models, preprocessing/inference pipeline,
E01-E09 experiment outputs, building clustering results, and Phase 5 bonus
features (SHAP Explainable AI, Robustness Testing, Dynamic Decision Threshold).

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
from src.preprocessing import CLUSTERING_CATEGORICAL, CLUSTERING_NUMERIC, prepare_inference_df
from src.utils import (
    AUDIT_FILE,
    DATA_FILE,
    MODELS_DIR,
    classification_metrics,
    load_processed_data,
)

# Artifact paths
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
    """Display a clean horizontal bar chart for a single prediction explanation."""
    contrib_df = pd.DataFrame(explanation["top_contributions"]).iloc[::-1]
    contrib_df["impact"] = np.where(contrib_df["shap_value"] >= 0, "Increases", "Decreases")
    fig = px.bar(
        contrib_df,
        x="shap_value",
        y="feature",
        color="impact",
        orientation="h",
        color_discrete_map={"Increases": "#d9534f", "Decreases": "#2e86ab"},
        title=f"Top Feature Contributions ({explanation['method']})",
        labels={"shap_value": f"Contribution {unit_label}".strip(), "feature": "Feature"},
    )
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, width="stretch")


# ---------------------------------------------------------------------------
# 1. Overview
# ---------------------------------------------------------------------------

def render_overview(metrics, audit, bonus_summary):
    st.header("Smart Energy Analytics — Overview")
    st.write(
        "End-to-end machine learning system built on the **ASHRAE Great Energy Predictor III** "
        "dataset (electricity `meter == 0`, sites 0–3). The app combines hourly consumption "
        "forecasting (**Regression**), peak-hour detection (**Classification**), and building "
        "profile segmentation (**Clustering**) using reproducible, leak-free pipelines."
    )

    if audit:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Cleaned Readings", f"{audit['rows_after']:,}")
        c2.metric("Modeled Sample", f"{audit['sampled_rows']:,} rows")
        c3.metric("Buildings (Sample / Total)", f"{audit['sampled_buildings']} / {audit['building_profiles_count']}")
        c4.metric("Site 0 Outage Zeros Removed", f"{audit['site0_outage_zeros_removed']:,}")
    else:
        st.info("Preprocessing audit (`prep_audit.json`) not found. Run `python -m src.data_prep`.")

    if metrics:
        st.subheader("Model Performance Highlights (Independent Test Set)")
        reg_df = pd.DataFrame(metrics["regression"]).T
        clf_df = pd.DataFrame(metrics["classification"]).T
        best_reg_name = reg_df["RMSE"].idxmin()
        best_clf_name = clf_df["ROC_AUC"].idxmax()

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Best Regression Model", best_reg_name.replace("_", " ").title())
        k2.metric("Best Test RMSE / R²", f"{reg_df.loc[best_reg_name, 'RMSE']:.2f} kWh", f"R² = {reg_df.loc[best_reg_name, 'R2']:.4f}")
        k3.metric("Best Classification Model", best_clf_name.replace("_", " ").title())
        k4.metric("Best Test ROC-AUC / F1", f"{clf_df.loc[best_clf_name, 'ROC_AUC']:.4f}", f"F1 = {clf_df.loc[best_clf_name, 'F1']:.4f}")

        st.caption(
            f"Chronological split: **{metrics['train_rows']:,}** dev rows (5-fold TimeSeriesSplit CV) | "
            f"**{metrics['test_rows']:,}** independent test rows | "
            f"Peak threshold (train 75th pct): **{metrics['peak_threshold_train_q75']:.2f} kWh**"
        )

        col_l, col_r = st.columns(2)
        reg_plot = reg_df.reset_index().rename(columns={"index": "Model"})
        fig_r = px.bar(
            reg_plot,
            x="Model",
            y="R2",
            text="R2",
            title="Regression Test R² (Higher is Better)",
            color="R2",
            color_continuous_scale="Blues",
        )
        fig_r.update_traces(texttemplate="%{text:.3f}", textposition="outside")
        col_l.plotly_chart(fig_r, width="stretch")

        clf_plot = clf_df.reset_index().rename(columns={"index": "Model"})
        fig_c = px.bar(
            clf_plot,
            x="Model",
            y="ROC_AUC",
            text="ROC_AUC",
            title="Classification Test ROC-AUC (Higher is Better)",
            color="ROC_AUC",
            color_continuous_scale="Teal",
        )
        fig_c.update_traces(texttemplate="%{text:.3f}", textposition="outside")
        fig_c.update_yaxes(range=[0, 1.08])
        col_r.plotly_chart(fig_c, width="stretch")
    else:
        st.warning("Trained model metrics not found. Run `python -m src.train` first.")

    if bonus_summary:
        st.subheader("Key Project Findings")
        lr_thr = bonus_summary["dynamic_threshold"]["logistic_regression"]
        st.markdown(
            f"- **Feature Scaling Matters (E03):** StandardScaler cut Logistic Regression runtime from ~32s to ~2s and raised CV ROC-AUC from `0.8078` to `0.8712`.\n"
            f"- **Top Consumption Driver (SHAP):** `{bonus_summary['shap']['reg_top_feature']}` is the dominant feature for both energy consumption and peak demand.\n"
            f"- **Threshold Optimization:** Tuning Logistic Regression's threshold on dev-validation (`{lr_thr['selected_threshold_dev_val']:.2f}`) raised independent test F1 from `{lr_thr['test_at_0.50']['F1']:.4f}` to **`{lr_thr['test_at_selected']['F1']:.4f}`**."
        )


# ---------------------------------------------------------------------------
# 2. EDA & Data Insights
# ---------------------------------------------------------------------------

def render_eda(audit):
    st.header("EDA & Data Insights")
    df = load_energy_data()
    if df is None:
        st.info("Processed dataset (`data/processed/energy_sample.csv`) is not available yet.")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{len(df):,}")
    c2.metric("Mean Load", f"{df['meter_reading'].mean():.2f} kWh")
    c3.metric("Median Load", f"{df['meter_reading'].median():.2f} kWh")
    c4.metric("Max Load", f"{df['meter_reading'].max():.2f} kWh")

    if audit:
        with st.expander("Before vs. After Cleaning Audit"):
            st.dataframe(
                pd.DataFrame([
                    {"Metric": "Rows (sites 0–3, electricity)", "Before": f"{audit['rows_before']:,}", "After": f"{audit['rows_after']:,}"},
                    {"Metric": "Buildings", "Before": str(audit["buildings_before"]), "After": str(audit["buildings_after"])},
                    {"Metric": "Duplicates Removed", "Before": "—", "After": f"{audit['duplicates_removed']:,}"},
                    {"Metric": "Invalid / Negative Readings Removed", "Before": "—", "After": f"{audit['invalid_target_removed']:,}"},
                    {"Metric": f"Site 0 Outage Zeros Removed (< {audit['site0_outage_cutoff']})", "Before": "—", "After": f"{audit['site0_outage_zeros_removed']:,}"},
                    {"Metric": "Site 0 kBTU → kWh Factor", "Before": "kBTU", "After": f"×{audit['site0_kbtu_to_kwh_factor']}"},
                ]),
                width="stretch",
                hide_index=True,
            )

    col1, col2 = st.columns(2)
    miss_pct = (df.isna().mean() * 100).sort_values(ascending=False)
    miss_pct = miss_pct[miss_pct > 0].reset_index()
    miss_pct.columns = ["Column", "Missing (%)"]
    col1.plotly_chart(
        px.bar(miss_pct, x="Column", y="Missing (%)", title="Missing Value Percentage by Column"),
        width="stretch",
    )

    col2.plotly_chart(
        px.histogram(df, x="meter_reading", nbins=60, title="Electricity Consumption Distribution (kWh)"),
        width="stretch",
    )

    col3, col4 = st.columns(2)
    hourly = df.groupby("hour", as_index=False)["meter_reading"].mean()
    col3.plotly_chart(
        px.line(hourly, x="hour", y="meter_reading", markers=True, title="Average Consumption by Hour (kWh)"),
        width="stretch",
    )

    monthly = df.groupby("month", as_index=False)["meter_reading"].sum()
    col4.plotly_chart(
        px.area(monthly, x="month", y="meter_reading", title="Total Consumption by Month (kWh)"),
        width="stretch",
    )

    by_use = df.groupby("primary_use", as_index=False)["meter_reading"].mean().sort_values("meter_reading", ascending=False)
    st.plotly_chart(
        px.bar(by_use, x="primary_use", y="meter_reading", title="Mean Electricity Consumption by Building Type (kWh)"),
        width="stretch",
    )

    corr_cols = [
        c for c in ["meter_reading", "square_feet", "building_age", "air_temperature", "dew_temperature", "cloud_coverage", "wind_speed", "hour", "is_business_hour"]
        if c in df.columns
    ]
    corr = df[corr_cols].corr(numeric_only=True).round(2)
    st.plotly_chart(
        px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title="Numeric Feature Correlation Matrix"),
        width="stretch",
    )


# ---------------------------------------------------------------------------
# 3. Energy Prediction — Regression
# ---------------------------------------------------------------------------

def render_regression():
    st.header("Energy Prediction — Regression")
    st.write("Predict hourly electricity consumption in **kWh** using any trained regression model.")

    model_label = st.selectbox("Select Regression Model", list(REG_MODELS.keys()))
    model_key = REG_MODELS[model_label]

    with st.form("reg_form"):
        c1, c2, c3 = st.columns(3)
        site_id = c1.selectbox("Site ID", ["0", "1", "2", "3", "Unknown"])
        primary_use = c2.selectbox("Primary Building Use", BUILDING_TYPES)
        square_feet = c3.number_input("Floor Area (sq ft)", min_value=100.0, value=60000.0, step=1000.0)

        building_age = c1.number_input("Building Age (years)", min_value=0.0, max_value=200.0, value=25.0)
        air_temp = c2.number_input("Air Temperature (°C)", value=22.0)
        dew_temp = c3.number_input("Dew Temperature (°C)", value=14.0)

        wind_speed = c1.number_input("Wind Speed (m/s)", min_value=0.0, value=2.5)
        hour = c2.slider("Hour of Day", 0, 23, 14)
        day_of_week = c3.slider("Day of Week (0=Mon, 6=Sun)", 0, 6, 2)
        month = st.slider("Month", 1, 12, 7)

        submitted = st.form_submit_button("Predict Consumption (kWh)")

    if not submitted:
        return

    model = load_model(model_key)
    if model is None:
        st.error("Selected regression model file is missing. Run `python -m src.train` first.")
        return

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

    try:
        X_in, report = prepare_inference_df(raw_row)
        pred_kwh = max(0.0, float(model.predict(X_in)[0]))
    except Exception:
        st.error("Prediction failed due to an invalid input configuration. Please check your values.")
        return

    m1, m2 = st.columns(2)
    m1.metric("Predicted Consumption", f"{pred_kwh:,.2f} kWh")
    m2.metric("Model Used", model_label)

    if report["missing_columns_added"]:
        st.caption(
            f"Optional weather fields imputed with training medians: {', '.join(report['missing_columns_added'])}"
        )

    if model_key == "xgboost_reg":
        try:
            exp = explain_single_prediction(model, X_in, top_k=6)
            st.caption(f"Baseline average prediction: **{exp['base_value']:.2f} kWh** → Final: **{exp['predicted_value']:.2f} kWh**")
            _render_local_shap(exp, unit_label="(kWh)")
        except Exception:
            st.info("Local feature explanation is unavailable for this input.")
    else:
        st.info("Select **XGBoost Regressor** to view a live per-prediction TreeSHAP contribution chart.")


# ---------------------------------------------------------------------------
# 4. High Demand Prediction — Classification
# ---------------------------------------------------------------------------

def render_classification(metrics, bonus_summary):
    st.header("High Demand Prediction — Classification")
    peak_thr = metrics["peak_threshold_train_q75"] if metrics else 134.06
    st.write(
        f"Classify whether an hour is **High Demand (Peak)** (≥ `{peak_thr:.2f}` kWh, learned on training data only)."
    )

    c_top1, c_top2 = st.columns(2)
    model_label = c_top1.selectbox("Select Classification Model", list(CLF_MODELS.keys()))
    model_key = CLF_MODELS[model_label]

    default_thr = 0.50
    if bonus_summary and model_key in bonus_summary.get("dynamic_threshold", {}):
        default_thr = float(bonus_summary["dynamic_threshold"][model_key]["selected_threshold_dev_val"])

    threshold = c_top2.slider("Decision Threshold", 0.10, 0.90, default_thr, 0.05)

    with st.form("clf_form"):
        c1, c2, c3 = st.columns(3)
        site_id = c1.selectbox("Site ID", ["0", "1", "2", "3", "Unknown"])
        primary_use = c2.selectbox("Primary Building Use", BUILDING_TYPES)
        square_feet = c3.number_input("Floor Area (sq ft)", min_value=100.0, value=60000.0, step=1000.0)

        building_age = c1.number_input("Building Age (years)", min_value=0.0, max_value=200.0, value=25.0)
        air_temp = c2.number_input("Air Temperature (°C)", value=26.0)
        dew_temp = c3.number_input("Dew Temperature (°C)", value=16.0)

        wind_speed = c1.number_input("Wind Speed (m/s)", min_value=0.0, value=2.5)
        hour = c2.slider("Hour of Day", 0, 23, 14)
        day_of_week = c3.slider("Day of Week (0=Mon, 6=Sun)", 0, 6, 2)
        month = st.slider("Month", 1, 12, 7)

        submitted = st.form_submit_button("Predict Demand Class")

    if not submitted:
        return

    model = load_model(model_key)
    if model is None:
        st.error("Selected classification model file is missing. Run `python -m src.train` first.")
        return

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

    try:
        X_in, _ = prepare_inference_df(raw_row)
        prob = float(model.predict_proba(X_in)[0, 1])
    except Exception:
        st.error("Classification failed due to an invalid input. Please review your values.")
        return

    pred_class = "High Demand (Peak)" if prob >= threshold else "Normal Demand"
    default_class = "High Demand (Peak)" if prob >= 0.50 else "Normal Demand"

    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted Class", pred_class)
    m2.metric("Peak Probability", f"{prob:.1%}")
    m3.metric("Class at Default 0.50", default_class)

    if pred_class != default_class:
        st.warning(
            f"Threshold impact: using **{threshold:.2f}** changed the decision from **{default_class}** to **{pred_class}**."
        )
    else:
        st.success(f"Decision is consistent at both threshold **{threshold:.2f}** and default **0.50**.")

    if model_key == "xgboost_clf":
        try:
            exp = explain_single_prediction(model, X_in, top_k=6)
            _render_local_shap(exp, unit_label="(log-odds)")
        except Exception:
            pass


# ---------------------------------------------------------------------------
# 5. Batch Prediction
# ---------------------------------------------------------------------------

def render_batch():
    st.header("Batch CSV Prediction")
    st.write(
        "Upload a CSV file to run predictions across many rows. Reordered columns, missing "
        "optional columns, invalid numeric text, and unknown categories are handled gracefully."
    )

    c1, c2, c3 = st.columns(3)
    reg_label = c1.selectbox("Regression Model", list(REG_MODELS.keys()), key="batch_reg")
    clf_label = c2.selectbox("Classification Model", list(CLF_MODELS.keys()), key="batch_clf")
    threshold = c3.slider("Peak Threshold", 0.10, 0.90, 0.50, 0.05, key="batch_thr")

    uploaded = st.file_uploader("Upload CSV file", type=["csv"])
    if uploaded is None:
        st.info("Example columns: `site_id`, `primary_use`, `square_feet`, `building_age`, `air_temperature`, `hour`, `day_of_week`, `month` (or `timestamp`).")
        return

    try:
        raw_df = pd.read_csv(uploaded)
    except Exception:
        st.error("Could not read the uploaded file. Please upload a valid UTF-8 CSV.")
        return

    if raw_df.empty:
        st.warning("The uploaded CSV file contains no rows.")
        return

    reg_model = load_model(REG_MODELS[reg_label])
    clf_model = load_model(CLF_MODELS[clf_label])
    if reg_model is None or clf_model is None:
        st.error("Trained models are missing. Run `python -m src.train` first.")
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

    st.success(f"Processed **{report['rows']:,}** rows successfully.")
    r1, r2, r3 = st.columns(3)
    r1.metric("Missing Columns Added (Imputed)", len(report["missing_columns_added"]))
    r2.metric("Invalid Numeric Entries Coerced", report["invalid_numeric_coerced"])
    r3.metric("Total Missing Cells Imputed", report["missing_values_total"])

    if report["missing_columns_added"]:
        st.caption(f"Added & imputed columns: `{', '.join(report['missing_columns_added'])}`")

    st.dataframe(out_df.head(100), width="stretch")
    st.download_button(
        label="Download Predictions CSV",
        data=out_df.to_csv(index=False).encode("utf-8"),
        file_name="smart_energy_predictions.csv",
        mime="text/csv",
    )


# ---------------------------------------------------------------------------
# 6. Model Comparison & E01-E09 Experiments
# ---------------------------------------------------------------------------

def render_comparison(metrics):
    st.header("Model Comparison & Controlled Experiments (E01–E09)")

    if metrics:
        st.subheader("Regression Models (5-fold TimeSeriesSplit CV + Independent Test)")
        reg_df = pd.DataFrame(metrics["regression"]).T
        st.dataframe(reg_df, width="stretch")

        reg_plot = reg_df.reset_index().rename(columns={"index": "Model"})
        st.plotly_chart(
            px.bar(reg_plot, x="Model", y=["RMSE", "MAE"], barmode="group", title="Regression Test Error (kWh — Lower is Better)"),
            width="stretch",
        )

        st.subheader("Classification Models (Threshold = 0.50)")
        clf_df = pd.DataFrame(metrics["classification"]).T
        st.dataframe(clf_df, width="stretch")

        clf_plot = clf_df.reset_index().rename(columns={"index": "Model"})
        st.plotly_chart(
            px.bar(clf_plot, x="Model", y=["Accuracy", "Precision", "Recall", "F1", "Specificity", "ROC_AUC"], barmode="group", title="Classification Test Metrics (Higher is Better)"),
            width="stretch",
        )
    else:
        st.warning("Model summary (`metrics_summary.json`) not found. Run `python -m src.train`.")

    st.subheader("Controlled Experiments (E01–E09)")
    exp_df = load_csv(EXPERIMENTS_FILE)
    if exp_df is not None:
        exp_filter = st.selectbox("Filter by Experiment", ["All"] + sorted(exp_df["exp"].unique().tolist()))
        view_df = exp_df if exp_filter == "All" else exp_df[exp_df["exp"] == exp_filter]
        st.dataframe(view_df, width="stretch", hide_index=True)
    else:
        st.info("Experiment results (`experiments_e01_e09.csv`) not found. Run `python -m src.experiments`.")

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
    available_figs = [(title, FIGURES_DIR / fname) for title, fname in diag_figs if (FIGURES_DIR / fname).exists()]
    if available_figs:
        with st.expander("Diagnostic Plots (from Notebook 02)"):
            for title, fpath in available_figs:
                st.markdown(f"**{title}**")
                st.image(str(fpath), width="stretch")


# ---------------------------------------------------------------------------
# 7. Building Clusters
# ---------------------------------------------------------------------------

def render_clusters(metrics):
    st.header("Building Clusters (Unsupervised Segmentation)")
    st.write("Buildings grouped by aggregated energy profiles with **no target labels**.")

    if metrics and metrics.get("clustering"):
        st.subheader("Clustering Method Comparison (k = 4)")
        clust_m = pd.DataFrame(metrics["clustering"]).T
        st.dataframe(clust_m, width="stretch")

    if metrics and metrics.get("clustering_k_sweep"):
        sweep_df = pd.DataFrame(metrics["clustering_k_sweep"])
        c1, c2 = st.columns(2)
        c1.plotly_chart(
            px.line(sweep_df, x="k", y="Silhouette", markers=True, title="K-Means++ Silhouette Score by k (Higher is Better)"),
            width="stretch",
        )
        c2.plotly_chart(
            px.line(sweep_df, x="k", y="inertia", markers=True, title="K-Means++ Elbow Curve (Inertia by k)"),
            width="stretch",
        )

    cdf = load_csv(CLUSTERS_FILE)
    if cdf is None:
        st.info("Cluster assignments (`building_clusters.csv`) not found. Run `python -m src.train`.")
        return

    algo_choice = st.radio("Color scatter plot by:", ["K-Means++ (k=4)", "Hierarchical Ward (k=4)"], horizontal=True)
    col_name = "cluster_kmeans" if "K-Means" in algo_choice else "cluster_hierarchical"
    cdf[col_name] = cdf[col_name].astype(str)

    fig = px.scatter(
        cdf,
        x="square_feet",
        y="mean_consumption",
        size="max_consumption",
        color=col_name,
        hover_data=["building_id", "primary_use", "weekend_ratio", "energy_intensity"],
        title=f"Building Profiles — {algo_choice} (Bubble = Max Load kWh)",
        labels={"square_feet": "Floor Area (sq ft)", "mean_consumption": "Mean Consumption (kWh)"},
    )
    st.plotly_chart(fig, width="stretch")

    summary_tbl = (
        cdf.groupby(col_name)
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
    st.subheader("Cluster Profile Summary")
    st.dataframe(summary_tbl, width="stretch")

    st.caption(
        "**Note on `k=2` vs `k=4`:** `k=2` achieves higher Silhouette separation by isolating a small group of extreme high-load buildings; "
        "`k=4` yields finer, more actionable building segments for energy management."
    )

    # Hierarchical dendrogram & linkage diagnostics if generated by Notebook 02
    clust_figs = [
        ("Hierarchical Clustering Dendrogram (Ward Linkage)", "hierarchical_dendrogram.png"),
        ("Hierarchical Linkage Methods Comparison", "hierarchical_linkage_comparison.png"),
        ("K-Means++ Diagnostics & 2D PCA Projection", "clustering_diagnostics.png"),
    ]
    avail_cfigs = [(t, FIGURES_DIR / fn) for t, fn in clust_figs if (FIGURES_DIR / fn).exists()]
    if avail_cfigs:
        with st.expander("Dendrogram, Linkage Comparison & PCA View"):
            for t, fp in avail_cfigs:
                st.markdown(f"**{t}**")
                st.image(str(fp), width="stretch")

    # Optional new-building cluster assignment using the saved K-Means++ pipeline
    st.subheader("Assign a New Building to a Cluster (K-Means++, k = 4)")
    km_model = load_model("kmeans_plus_plus")
    if km_model is None:
        st.info("Saved `kmeans_plus_plus.joblib` not found.")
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
            b_submit = st.form_submit_button("Assign Cluster")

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
                st.success(f"Assigned to **K-Means++ Cluster {assigned}** (based on saved building-profile pipeline).")
            except Exception:
                st.error("Could not assign cluster for the provided building inputs.")


# ---------------------------------------------------------------------------
# 8. Explainable AI — SHAP
# ---------------------------------------------------------------------------

def render_shap(bonus_summary):
    st.header("Explainable AI — SHAP (XGBoost)")
    shap_df = load_csv(SHAP_GLOBAL_FILE)
    local_shap = load_json(SHAP_LOCAL_FILE)

    if shap_df is None or local_shap is None:
        st.info("SHAP outputs not found. Run `python -m src.bonus` first.")
        return

    method_label = bonus_summary["shap"]["clf_method"] if bonus_summary else shap_df["method"].iloc[0]
    st.caption(f"Computed using `{method_label}` (exact native TreeSHAP — no external `shap` install required).")

    top_n = st.slider("Top N features to display", 5, 20, 10)
    c1, c2 = st.columns(2)
    for col, task, color in [(c1, "classification", "#1f77b4"), (c2, "regression", "#ff7f0e")]:
        sub = shap_df[shap_df["task"] == task].head(top_n).iloc[::-1]
        fig = px.bar(
            sub,
            x="mean_abs_shap",
            y="feature",
            orientation="h",
            title=f"XGBoost {task.title()} — Global SHAP Importance",
            labels={"mean_abs_shap": "Mean |SHAP value|", "feature": "Feature"},
            color_discrete_sequence=[color],
        )
        col.plotly_chart(fig, width="stretch")

    st.subheader("Individual Prediction Explanations (Test Examples)")
    task_sel = st.radio("Select task:", ["classification", "regression"], horizontal=True)
    unit = "(log-odds)" if task_sel == "classification" else "(kWh)"
    lc1, lc2 = st.columns(2)
    with lc1:
        st.markdown("**High-Prediction Example**")
        ex = local_shap[task_sel]["high_example"]
        st.caption(f"Base value: `{ex['base_value']}` → Prediction: `{ex['predicted_value']}`")
        _render_local_shap(ex, unit_label=unit)
    with lc2:
        st.markdown("**Low-Prediction Example**")
        ex = local_shap[task_sel]["low_example"]
        st.caption(f"Base value: `{ex['base_value']}` → Prediction: `{ex['predicted_value']}`")
        _render_local_shap(ex, unit_label=unit)


# ---------------------------------------------------------------------------
# 9. Robustness Testing
# ---------------------------------------------------------------------------

def render_robustness():
    st.header("Robustness Testing (Clean vs. Corrupted Data)")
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
            sub,
            x="level",
            y="primary_value",
            color="model",
            markers=True,
            title=cond.replace("_", " ").title(),
            labels={"level": "Severity", "primary_value": ylabel},
        )
        col.plotly_chart(fig, width="stretch")

    st.subheader("Detailed Degradation Results")
    st.dataframe(rob_df[rob_df["task"] == task], width="stretch", hide_index=True)

    st.markdown(
        "- **Missing values:** Imputation keeps both models usable even at 40% missingness, though accuracy degrades noticeably.\n"
        "- **Gaussian noise:** Both XGBoost and Linear/Logistic models are highly resilient to sensor noise up to `1.0× std`.\n"
        "- **Extreme outliers:** Tree-based XGBoost contains extreme spikes much better than Linear Regression."
    )


# ---------------------------------------------------------------------------
# 10. Dynamic Decision Threshold
# ---------------------------------------------------------------------------

def render_threshold(bonus_summary):
    st.header("Dynamic Decision Threshold")
    st.write(
        "Thresholds are selected by maximizing **F1 on the development-validation split ONLY** "
        "(never using test labels). The independent test set is shown purely for final evaluation."
    )

    curve_df = load_csv(THRESHOLD_CURVE_FILE)
    eval_probs = load_json(PROBS_FILE)

    if bonus_summary and "dynamic_threshold" in bonus_summary:
        st.subheader("Dev-Selected Thresholds vs. Default 0.50 (Independent Test Evaluation)")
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
        for metric in ("Accuracy", "Precision", "Recall", "F1", "Specificity"):
            fig.add_trace(go.Scatter(x=sub["threshold"], y=sub[metric], mode="lines+markers", name=metric))

        if bonus_summary and m_choice in bonus_summary.get("dynamic_threshold", {}):
            sel_thr = bonus_summary["dynamic_threshold"][m_choice]["selected_threshold_dev_val"]
            fig.add_vline(x=sel_thr, line_dash="dash", line_color="black", annotation_text=f"Dev-selected: {sel_thr:.2f}")

        fig.update_layout(
            title=f"{m_choice} Threshold Curve ({split_choice})",
            xaxis_title="Decision Threshold",
            yaxis_title="Score",
            yaxis=dict(range=[0, 1.05]),
        )
        st.plotly_chart(fig, width="stretch")

    if eval_probs is not None:
        st.subheader("Interactive Threshold Explorer (Independent Test Set — Display Only)")
        model_key = st.selectbox("Select Model", list(CLF_MODELS.values()), key="thr_explorer_model")
        thr = st.slider("Explore Threshold", 0.10, 0.90, 0.50, 0.01, key="thr_explorer_slider")

        y_true = np.asarray(eval_probs["y_true"])
        y_prob = np.asarray(eval_probs[model_key])
        m = classification_metrics(y_true, y_prob, threshold=thr)

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Accuracy", f"{m['Accuracy']:.3f}")
        k2.metric("Precision", f"{m['Precision']:.3f}")
        k3.metric("Recall", f"{m['Recall']:.3f}")
        k4.metric("F1", f"{m['F1']:.3f}")
        k5.metric("Specificity", f"{m['Specificity']:.3f}")

        y_pred = (y_prob >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        cm_df = pd.DataFrame(
            [[tn, fp], [fn, tp]],
            index=["Actual Normal (0)", "Actual Peak (1)"],
            columns=["Pred Normal (0)", "Pred Peak (1)"],
        )
        st.dataframe(cm_df, width="stretch")
    else:
        st.info("Test probability file (`test_eval_probs.json`) not found. Run `python -m src.train`.")


# ---------------------------------------------------------------------------
# Main App Navigation
# ---------------------------------------------------------------------------

def main():
    st.set_page_config(page_title="Smart Energy Analytics", page_icon="⚡", layout="wide")

    metrics = load_json(METRICS_FILE)
    audit = load_json(AUDIT_FILE)
    bonus_summary = load_json(BONUS_SUMMARY_FILE)

    st.sidebar.title("⚡ Smart Energy Analytics")
    st.sidebar.caption("ASHRAE Great Energy Predictor III")

    page = st.sidebar.radio(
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
    )

    if page.startswith("1."):
        render_overview(metrics, audit, bonus_summary)
    elif page.startswith("2."):
        render_eda(audit)
    elif page.startswith("3."):
        render_regression()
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
