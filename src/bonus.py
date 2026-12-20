"""
Bonus challenges module for the Smart Energy Analytics project.

Implements all 3 bonus challenges using plain functions and existing models:
1. SHAP Explainable AI: Global feature importance + individual prediction
   explanations for XGBoost classification and regression models.
   Includes an automatic fallback to XGBoost's native exact TreeSHAP
   (`pred_contribs=True`) if shap.TreeExplainer hits a version mismatch.
2. Robustness Testing: Evaluates clean vs corrupted test performance under
   missing values, Gaussian noise, and extreme outliers (XGBoost vs Linear).
3. Dynamic Decision Threshold: Evaluates thresholds from 0.10 to 0.90,
   selects the best F1 threshold using development/validation data ONLY
   (no test-set peeking), and compares default 0.50 vs tuned threshold on
   the untouched independent test set.

Outputs (saved in models/):
- bonus_shap_importance.csv
- bonus_shap_local.json
- bonus_shap_summary.png
- bonus_robustness.csv
- bonus_robustness_curves.png
- bonus_threshold_curve.csv
- bonus_threshold_curve.png
- bonus_summary.json
"""

import json
from pathlib import Path

import sys
import joblib
import matplotlib
# Only force headless Agg when running as a standalone script (never hijack Jupyter inline plots)
if "ipykernel" not in sys.modules and "matplotlib_inline" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
try:
    import xgboost as xgb
except ImportError:
    xgb = None
from sklearn.base import clone
from sklearn.metrics import f1_score

try:
    import shap
except ImportError:
    shap = None

try:
    from src.preprocessing import ALL_MODEL_FEATURES
    from src.utils import (
        DATA_FILE,
        MODELS_DIR,
        RANDOM_SEED,
        classification_metrics,
        load_processed_data,
        make_targets,
        regression_metrics,
        time_split,
    )
except ModuleNotFoundError:
    from preprocessing import ALL_MODEL_FEATURES
    from utils import (
        DATA_FILE,
        MODELS_DIR,
        RANDOM_SEED,
        classification_metrics,
        load_processed_data,
        make_targets,
        regression_metrics,
        time_split,
    )


# ---------------------------------------------------------------------------
# Bonus 1: SHAP Explainable AI
# ---------------------------------------------------------------------------

def _compute_shap_matrix(model, Xt: np.ndarray) -> tuple[np.ndarray, np.ndarray, str]:
    """
    Compute exact TreeSHAP values for an XGBoost model.

    Tries `shap.TreeExplainer` first; falls back to XGBoost's built-in exact
    TreeSHAP (`pred_contribs=True`) if shap is unavailable or incompatible
    with the installed XGBoost/NumPy version.
    """
    if shap is not None:
        try:
            explainer = shap.TreeExplainer(model)
            sv = explainer.shap_values(Xt)
            if isinstance(sv, list):
                sv = sv[1]
            sv = np.asarray(sv, dtype=float)
            ev = np.asarray(explainer.expected_value, dtype=float)
            base_val = float(ev.ravel()[-1])
            base_vals = np.full(len(Xt), base_val, dtype=float)
            return sv, base_vals, "shap.TreeExplainer"
        except Exception as exc:
            print(f"  [SHAP fallback] TreeExplainer failed ({exc}); using XGBoost pred_contribs=True.")

    if xgb is None:
        raise ImportError("xgboost is required to compute TreeSHAP via pred_contribs=True.")
    booster = model.get_booster()
    dmat = xgb.DMatrix(Xt)
    contribs = booster.predict(dmat, pred_contribs=True)
    shap_values = np.asarray(contribs[:, :-1], dtype=float)
    base_values = np.asarray(contribs[:, -1], dtype=float)
    return shap_values, base_values, "xgboost.pred_contribs"


def explain_single_prediction(pipe, X_row: pd.DataFrame, top_k: int = 5) -> dict:
    """
    Explain a single-row prediction from a fitted XGBoost pipeline.
    Returns base value, prediction, method, and top-k signed feature contributions.
    """
    pre = pipe.named_steps["preprocessor"]
    model = pipe.named_steps["model"]
    Xt = pre.transform(X_row.iloc[[0]])
    feature_names = pre.get_feature_names_out()

    sv, base_vals, method = _compute_shap_matrix(model, Xt)
    row_sv = sv[0]

    # Sort by absolute impact so the most influential features appear first
    order = np.argsort(np.abs(row_sv))[::-1][:top_k]
    top_features = [
        {
            "feature": str(feature_names[idx]),
            "shap_value": round(float(row_sv[idx]), 4),
            "direction": "increases prediction" if row_sv[idx] >= 0 else "decreases prediction",
        }
        for idx in order
    ]

    if hasattr(pipe, "predict_proba"):
        pred_val = float(pipe.predict_proba(X_row.iloc[[0]])[0, 1])
    else:
        pred_val = max(0.0, float(pipe.predict(X_row.iloc[[0]])[0]))

    return {
        "method": method,
        "base_value": round(float(base_vals[0]), 4),
        "predicted_value": round(pred_val, 4),
        "top_contributions": top_features,
    }


def run_shap_analysis(
    reg_pipe,
    clf_pipe,
    X_test: pd.DataFrame,
    sample_size: int = 500,
) -> tuple[pd.DataFrame, dict]:
    """
    Compute global SHAP importance and two individual prediction explanations
    for both XGBoost classification and XGBoost regression on a random sample.
    """
    n = min(sample_size, len(X_test))
    X_sample = X_test.sample(n=n, random_state=RANDOM_SEED).reset_index(drop=True)

    global_rows = []
    local_explanations = {}

    for task, pipe in [("classification", clf_pipe), ("regression", reg_pipe)]:
        pre = pipe.named_steps["preprocessor"]
        model = pipe.named_steps["model"]
        Xt = pre.transform(X_sample)
        feature_names = pre.get_feature_names_out()

        sv, base_vals, method = _compute_shap_matrix(model, Xt)
        mean_abs = np.abs(sv).mean(axis=0)

        imp_df = (
            pd.DataFrame({
                "task": task,
                "method": method,
                "feature": feature_names,
                "mean_abs_shap": np.round(mean_abs, 5),
            })
            .sort_values("mean_abs_shap", ascending=False)
            .reset_index(drop=True)
        )
        global_rows.append(imp_df)

        # Pick one high-prediction row and one low-prediction row for local examples
        preds = pipe.predict_proba(X_sample)[:, 1] if task == "classification" else np.clip(pipe.predict(X_sample), 0, None)
        high_idx = int(np.argmax(preds))
        low_idx = int(np.argmin(preds))

        local_explanations[task] = {
            "method": method,
            "sample_size": n,
            "high_example": explain_single_prediction(pipe, X_sample.iloc[[high_idx]], top_k=5),
            "low_example": explain_single_prediction(pipe, X_sample.iloc[[low_idx]], top_k=5),
        }

    return pd.concat(global_rows, ignore_index=True), local_explanations


def save_shap_plot(shap_df: pd.DataFrame, out_path: Path, top_n: int = 10):
    """Save side-by-side top-N SHAP global importance bar charts."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, task, color in zip(
        axes,
        ("classification", "regression"),
        ("#1f77b4", "#ff7f0e"),
    ):
        sub = shap_df[shap_df["task"] == task].head(top_n).iloc[::-1]
        ax.barh(sub["feature"], sub["mean_abs_shap"], color=color)
        ax.set_title(f"XGBoost {task.title()} — Top {top_n} SHAP Features")
        ax.set_xlabel("Mean |SHAP value|")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Bonus 2: Robustness Testing
# ---------------------------------------------------------------------------

def run_robustness_testing(
    reg_models: dict,
    clf_models: dict,
    X_test: pd.DataFrame,
    y_reg: np.ndarray,
    y_clf: np.ndarray,
) -> pd.DataFrame:
    """
    Evaluate existing trained models on clean vs corrupted test data:
    - Random missing values (10%, 25%, 40%)
    - Gaussian numerical noise (0.25x, 0.5x, 1.0x std)
    - Extreme outlier spikes (+3x, +5x, +10x std on 5% of rows)
    """
    rng = np.random.default_rng(RANDOM_SEED)
    results = []

    def evaluate_variant(condition: str, severity: str, X_mod: pd.DataFrame):
        for name, pipe in reg_models.items():
            preds = np.clip(pipe.predict(X_mod), 0, None)
            m = regression_metrics(y_reg, preds)
            results.append({
                "task": "regression",
                "model": name,
                "condition": condition,
                "severity": severity,
                "primary_metric": "RMSE",
                "primary_value": m["RMSE"],
                "secondary_metric": "R2",
                "secondary_value": m["R2"],
            })

        for name, pipe in clf_models.items():
            probs = pipe.predict_proba(X_mod)[:, 1]
            m = classification_metrics(y_clf, probs, threshold=0.5)
            results.append({
                "task": "classification",
                "model": name,
                "condition": condition,
                "severity": severity,
                "primary_metric": "ROC_AUC",
                "primary_value": m["ROC_AUC"],
                "secondary_metric": "F1",
                "secondary_value": m["F1"],
            })

    # Clean baseline
    evaluate_variant("clean_baseline", "0%", X_test)

    # 1. Missing values injection
    miss_cols = ["air_temperature", "dew_temperature", "wind_speed", "square_feet"]
    for frac in (0.10, 0.25, 0.40):
        Xm = X_test.copy()
        for col in miss_cols:
            mask = rng.random(len(Xm)) < frac
            Xm.loc[mask, col] = np.nan
        evaluate_variant("missing_values", f"{int(frac * 100)}%", Xm)

    # 2. Gaussian numerical noise
    noise_cols = ["air_temperature", "dew_temperature", "wind_speed"]
    for scale in (0.25, 0.5, 1.0):
        Xn = X_test.copy()
        for col in noise_cols:
            std = float(X_test[col].std()) if pd.notna(X_test[col].std()) and X_test[col].std() > 0 else 1.0
            Xn[col] = Xn[col] + rng.normal(0.0, scale * std, size=len(Xn))
        evaluate_variant("gaussian_noise", f"{scale}x_std", Xn)

    # 3. Additive outlier spikes (avoids the 0°C * multiplier bug)
    outlier_cols = ["air_temperature", "square_feet"]
    for mult in (3, 5, 10):
        Xo = X_test.copy()
        mask = rng.random(len(Xo)) < 0.05
        for col in outlier_cols:
            Xo[col] = Xo[col].astype(float)
            std = float(X_test[col].std()) if pd.notna(X_test[col].std()) and X_test[col].std() > 0 else 1.0
            Xo.loc[mask, col] = Xo.loc[mask, col].fillna(Xo[col].median()) + (mult * std)
        evaluate_variant("extreme_outliers", f"5pct_+{mult}std", Xo)

    df_res = pd.DataFrame(results)

    # Add delta vs clean baseline so degradation is easy to read
    clean_map = (
        df_res[df_res["condition"] == "clean_baseline"]
        .set_index(["task", "model"])["primary_value"]
        .to_dict()
    )
    df_res["delta_vs_clean"] = [
        round(float(row["primary_value"] - clean_map[(row["task"], row["model"])]), 4)
        for _, row in df_res.iterrows()
    ]
    return df_res


def save_robustness_plot(rob_df: pd.DataFrame, out_path: Path):
    """Save clean degradation comparison plots for XGBoost vs Linear/Logistic."""
    conditions = ["missing_values", "gaussian_noise", "extreme_outliers"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))

    for row_idx, (task, ylabel) in enumerate([("regression", "RMSE (lower is better)"), ("classification", "ROC-AUC (higher is better)")]):
        for col_idx, cond in enumerate(conditions):
            ax = axes[row_idx, col_idx]
            sub = rob_df[(rob_df["task"] == task) & (rob_df["condition"].isin(["clean_baseline", cond]))]
            for model_name, grp in sub.groupby("model"):
                labels = ["clean"] + grp[grp["condition"] == cond]["severity"].tolist()
                vals = (
                    grp[grp["condition"] == "clean_baseline"]["primary_value"].tolist()
                    + grp[grp["condition"] == cond]["primary_value"].tolist()
                )
                ax.plot(labels, vals, marker="o", label=model_name)
            ax.set_title(f"{task.title()} — {cond.replace('_', ' ').title()}")
            ax.set_ylabel(ylabel if col_idx == 0 else "")
            ax.grid(alpha=0.3)
            if row_idx == 0 and col_idx == 2:
                ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Bonus 3: Dynamic Decision Threshold
# ---------------------------------------------------------------------------

def _evaluate_thresholds(y_true: np.ndarray, y_prob: np.ndarray, thresholds: np.ndarray, model: str, split: str) -> list[dict]:
    rows = []
    for thr in thresholds:
        m = classification_metrics(y_true, y_prob, threshold=float(thr))
        rows.append({
            "model": model,
            "split": split,
            "threshold": round(float(thr), 2),
            "Accuracy": m["Accuracy"],
            "Precision": m["Precision"],
            "Recall": m["Recall"],
            "F1": m["F1"],
            "Specificity": m["Specificity"],
        })
    return rows


def run_threshold_analysis(
    clf_models: dict,
    X_train: pd.DataFrame,
    y_clf_train: np.ndarray,
    X_test: pd.DataFrame,
    y_clf_test: np.ndarray,
) -> tuple[pd.DataFrame, dict]:
    """
    Evaluate classification thresholds from 0.10 to 0.90.

    Selects the best F1 threshold ONLY on a chronological validation split
    inside the development data (X_train), never peeking at test labels.
    Then compares default 0.50 vs selected threshold on the independent test set.
    """
    thresholds = np.round(np.arange(0.10, 0.91, 0.05), 2)

    # Chronological 80/20 split inside development data ONLY for threshold selection
    val_split_idx = int(len(X_train) * 0.8)
    X_sub_tr, X_val = X_train.iloc[:val_split_idx], X_train.iloc[val_split_idx:]
    y_sub_tr, y_val = y_clf_train[:val_split_idx], y_clf_train[val_split_idx:]

    curve_rows = []
    summary = {}

    for name, trained_pipe in clf_models.items():
        # 1. Fit clone on sub-train and select best F1 threshold on validation split
        val_pipe = clone(trained_pipe).fit(X_sub_tr, y_sub_tr)
        val_probs = val_pipe.predict_proba(X_val)[:, 1]
        val_rows = _evaluate_thresholds(y_val, val_probs, thresholds, model=name, split="dev_val")
        curve_rows.extend(val_rows)

        best_val_row = max(val_rows, key=lambda r: r["F1"])
        best_thr = float(best_val_row["threshold"])

        # 2. Evaluate the ALREADY-TRAINED full model on the untouched independent test set
        test_probs = trained_pipe.predict_proba(X_test)[:, 1]
        curve_rows.extend(_evaluate_thresholds(y_clf_test, test_probs, thresholds, model=name, split="test"))

        default_test = classification_metrics(y_clf_test, test_probs, threshold=0.50)
        tuned_test = classification_metrics(y_clf_test, test_probs, threshold=best_thr)

        summary[name] = {
            "selected_threshold_dev_val": best_thr,
            "val_f1_at_selected": best_val_row["F1"],
            "test_at_0.50": default_test,
            "test_at_selected": tuned_test,
        }

    return pd.DataFrame(curve_rows), summary


def save_threshold_plot(curve_df: pd.DataFrame, threshold_summary: dict, out_path: Path):
    """Plot Precision, Recall, F1, Specificity, and Accuracy across thresholds (dev_val)."""
    models = list(threshold_summary.keys())
    fig, axes = plt.subplots(1, len(models), figsize=(6.5 * len(models), 4.8), sharey=True)
    if len(models) == 1:
        axes = [axes]

    for ax, model_name in zip(axes, models):
        sub = curve_df[(curve_df["model"] == model_name) & (curve_df["split"] == "dev_val")]
        for metric in ("Accuracy", "Precision", "Recall", "F1", "Specificity"):
            ax.plot(sub["threshold"], sub[metric], marker="o", markersize=3, label=metric)
        best_thr = threshold_summary[model_name]["selected_threshold_dev_val"]
        ax.axvline(best_thr, color="black", linestyle="--", label=f"Best F1 thr={best_thr:.2f}")
        ax.set_title(f"{model_name} (Dev Validation Curve)")
        ax.set_xlabel("Decision Threshold")
        ax.set_ylabel("Score")
        ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------

def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_processed_data(DATA_FILE)
    train_df, test_df = time_split(df, train_frac=0.8)
    targets = make_targets(train_df, test_df, quantile=0.75)

    X_train = train_df[ALL_MODEL_FEATURES].copy()
    X_test = test_df[ALL_MODEL_FEATURES].copy()
    y_reg_test = targets["y_reg_test"]
    y_clf_train = targets["y_clf_train"]
    y_clf_test = targets["y_clf_test"]

    # Load existing trained models (no unnecessary retraining)
    xgb_reg = joblib.load(MODELS_DIR / "xgboost_reg.joblib")
    lin_reg = joblib.load(MODELS_DIR / "linear_regression.joblib")
    xgb_clf = joblib.load(MODELS_DIR / "xgboost_clf.joblib")
    log_reg = joblib.load(MODELS_DIR / "logistic_regression.joblib")

    # 1. SHAP Explainable AI
    print("1/3 Running SHAP Explainable AI (XGBoost clf + reg, n=500 sample)...")
    shap_df, local_shap = run_shap_analysis(xgb_reg, xgb_clf, X_test, sample_size=500)
    shap_df.to_csv(MODELS_DIR / "bonus_shap_importance.csv", index=False)
    with open(MODELS_DIR / "bonus_shap_local.json", "w", encoding="utf-8") as f:
        json.dump(local_shap, f, indent=2)
    save_shap_plot(shap_df, MODELS_DIR / "bonus_shap_summary.png", top_n=10)
    print("Top 5 XGBoost Classification SHAP features:")
    print(shap_df[shap_df["task"] == "classification"].head(5).to_string(index=False))
    print("Top 5 XGBoost Regression SHAP features:")
    print(shap_df[shap_df["task"] == "regression"].head(5).to_string(index=False))

    # 2. Robustness Testing
    print("\n2/3 Running Robustness Testing (clean vs missing/noise/outliers)...")
    rob_df = run_robustness_testing(
        reg_models={"xgboost_reg": xgb_reg, "linear_regression": lin_reg},
        clf_models={"xgboost_clf": xgb_clf, "logistic_regression": log_reg},
        X_test=X_test,
        y_reg=y_reg_test,
        y_clf=y_clf_test,
    )
    rob_df.to_csv(MODELS_DIR / "bonus_robustness.csv", index=False)
    save_robustness_plot(rob_df, MODELS_DIR / "bonus_robustness_curves.png")
    print(rob_df.to_string(index=False))

    # 3. Dynamic Decision Threshold (dev-only selection -> final test evaluation)
    print("\n3/3 Running Dynamic Decision Threshold analysis (0.10 to 0.90)...")
    curve_df, thr_summary = run_threshold_analysis(
        clf_models={"xgboost_clf": xgb_clf, "logistic_regression": log_reg},
        X_train=X_train,
        y_clf_train=y_clf_train,
        X_test=X_test,
        y_clf_test=y_clf_test,
    )
    curve_df.to_csv(MODELS_DIR / "bonus_threshold_curve.csv", index=False)
    save_threshold_plot(curve_df, thr_summary, MODELS_DIR / "bonus_threshold_curve.png")
    for m_name, info in thr_summary.items():
        print(
            f"  {m_name}: best_thr(dev_val)={info['selected_threshold_dev_val']:.2f} "
            f"(val_F1={info['val_f1_at_selected']:.4f}) | "
            f"Test F1@0.50={info['test_at_0.50']['F1']:.4f} -> "
            f"Test F1@{info['selected_threshold_dev_val']:.2f}={info['test_at_selected']['F1']:.4f} "
            f"(Recall {info['test_at_0.50']['Recall']:.4f} -> {info['test_at_selected']['Recall']:.4f})"
        )

    # Save unified bonus summary
    top_clf = shap_df[shap_df["task"] == "classification"].iloc[0]
    top_reg = shap_df[shap_df["task"] == "regression"].iloc[0]
    summary = {
        "shap": {
            "clf_method": str(top_clf["method"]),
            "clf_top_feature": str(top_clf["feature"]),
            "reg_method": str(top_reg["method"]),
            "reg_top_feature": str(top_reg["feature"]),
            "sample_size": 500,
        },
        "robustness": {
            "total_rows": int(len(rob_df)),
            "conditions": ["clean_baseline", "missing_values", "gaussian_noise", "extreme_outliers"],
        },
        "dynamic_threshold": thr_summary,
    }
    with open(MODELS_DIR / "bonus_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved all Phase 5 bonus outputs to {MODELS_DIR}/")


if __name__ == "__main__":
    main()
