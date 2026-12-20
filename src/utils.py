"""
Shared paths, constants, data-splitting helpers, and evaluation utilities
for the Smart Energy Analytics project.

Kept intentionally simple (plain functions, no classes) so every team member
can read, trace, and explain how splits, metrics, and cross-validation work.
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    calinski_harabasz_score,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import TimeSeriesSplit


# Resolve paths from this file so scripts work from any working directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

DATA_FILE = PROCESSED_DIR / "energy_sample.csv"
BUILDING_FILE = PROCESSED_DIR / "building_profiles.csv"
AUDIT_FILE = PROCESSED_DIR / "prep_audit.json"

RANDOM_SEED = 42


def load_processed_data(path: Path = DATA_FILE) -> pd.DataFrame:
    """
    Load the processed hourly dataset while keeping site_id as a string
    and preserving real missing values (NaN) instead of converting them to "nan".
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Missing processed dataset: {path}. Run `python -m src.data_prep` first."
        )

    return pd.read_csv(
        path,
        parse_dates=["timestamp"],
        dtype={"site_id": str},
    )


def time_split(df: pd.DataFrame, train_frac: float = 0.8) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split data chronologically (oldest -> train/dev, newest -> test).
    This prevents future readings from leaking into training.
    """
    ordered = df.sort_values("timestamp").reset_index(drop=True)
    split_idx = int(len(ordered) * train_frac)
    train_df = ordered.iloc[:split_idx].copy()
    test_df = ordered.iloc[split_idx:].copy()
    return train_df, test_df


def make_targets(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    quantile: float = 0.75,
) -> dict:
    """
    Build regression and classification targets without data leakage.

    The high-demand threshold (default: 75th percentile) is learned ONLY from
    the training set, then applied to both training and test sets.
    """
    peak_threshold = float(train_df["meter_reading"].quantile(quantile))

    return {
        "peak_threshold": peak_threshold,
        "y_reg_train": train_df["meter_reading"].to_numpy(),
        "y_reg_test": test_df["meter_reading"].to_numpy(),
        "y_clf_train": (train_df["meter_reading"] >= peak_threshold).astype(int).to_numpy(),
        "y_clf_test": (test_df["meter_reading"] >= peak_threshold).astype(int).to_numpy(),
    }


def regression_metrics(y_true, y_pred) -> dict:
    """Compute standard regression metrics: MAE, MSE, RMSE, and R2."""
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 3),
        "MSE": round(mse, 3),
        "RMSE": round(float(np.sqrt(mse)), 3),
        "R2": round(float(r2_score(y_true, y_pred)), 4),
    }


def classification_metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    """
    Compute standard binary classification metrics.
    Returns ROC_AUC as None if y_true contains only a single class.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    roc_auc = (
        round(float(roc_auc_score(y_true, y_prob)), 4)
        if len(np.unique(y_true)) >= 2
        else None
    )

    return {
        "Accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "Precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "F1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "Specificity": round(float(specificity), 4),
        "ROC_AUC": roc_auc,
    }


def clustering_metrics(X, labels) -> dict:
    """
    Compute internal clustering quality metrics (no target labels needed).
    Returns None for scores when cluster count is invalid for those metrics.
    """
    labels = np.asarray(labels)
    n_samples = len(labels)
    n_clusters = int(len(np.unique(labels)))

    if n_clusters < 2 or n_clusters >= n_samples:
        return {
            "Silhouette": None,
            "Davies_Bouldin": None,
            "Calinski_Harabasz": None,
            "n_clusters": n_clusters,
        }

    return {
        "Silhouette": round(float(silhouette_score(X, labels)), 4),
        "Davies_Bouldin": round(float(davies_bouldin_score(X, labels)), 4),
        "Calinski_Harabasz": round(float(calinski_harabasz_score(X, labels)), 2),
        "n_clusters": n_clusters,
    }


def cross_validate_model(
    pipeline,
    X_dev: pd.DataFrame,
    y_dev: np.ndarray,
    task: str,
    n_splits: int = 5,
    threshold: float = 0.5,
) -> dict:
    """
    Evaluate an unfitted pipeline on development data using TimeSeriesSplit CV.

    Each fold clones the pipeline so preprocessing (imputation, scaling, encoding)
    is refitted strictly on that fold's training slice — preventing data leakage.
    """
    if task not in ("regression", "classification"):
        raise ValueError(f"Unsupported task '{task}'. Expected 'regression' or 'classification'.")

    y_dev = np.asarray(y_dev)
    tscv = TimeSeriesSplit(n_splits=n_splits)
    fold_results = []
    t0 = time.perf_counter()

    for train_idx, val_idx in tscv.split(X_dev):
        X_tr, X_val = X_dev.iloc[train_idx], X_dev.iloc[val_idx]
        y_tr, y_val = y_dev[train_idx], y_dev[val_idx]

        # Skip degenerate classification folds that have only one class in training
        if task == "classification" and len(np.unique(y_tr)) < 2:
            continue

        model_pipe = clone(pipeline)
        model_pipe.fit(X_tr, y_tr)

        if task == "regression":
            # Electricity readings cannot be negative
            y_pred = np.clip(model_pipe.predict(X_val), 0, None)
            fold_results.append(regression_metrics(y_val, y_pred))
        else:
            y_prob = model_pipe.predict_proba(X_val)[:, 1]
            fold_results.append(classification_metrics(y_val, y_prob, threshold=threshold))

    cv_time_s = round(time.perf_counter() - t0, 3)

    summary = {
        "cv_folds_evaluated": len(fold_results),
        "cv_time_s": cv_time_s,
    }

    if not fold_results:
        return summary

    # Aggregate mean and std for every numeric metric (ignoring None values)
    for key in fold_results[0].keys():
        values = [r[key] for r in fold_results if r[key] is not None]
        if values:
            summary[f"CV_{key}_mean"] = round(float(np.mean(values)), 4)
            summary[f"CV_{key}_std"] = round(float(np.std(values)), 4)
        else:
            summary[f"CV_{key}_mean"] = None
            summary[f"CV_{key}_std"] = None

    return summary
