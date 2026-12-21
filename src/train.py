"""
Train, cross-validate, evaluate, and save all required models plus the
mandatory XGBoost extension for the Smart Energy Analytics project.

Models trained:
- Regression: Linear Regression, Decision Tree, AdaBoost, XGBoost
- Classification: Logistic Regression, Decision Tree, AdaBoost, XGBoost
- Clustering: K-Means (random vs k-means++), Hierarchical (Agglomerative Ward)

Evaluation protocol (leak-free):
1. Chronological split: oldest 80% = development data, newest 20% = independent test set.
2. High-demand classification threshold (75th percentile) learned on development data only.
3. 5-fold TimeSeriesSplit cross-validation runs ONLY on development data.
4. Each model is refitted on full development data and evaluated ONCE on the test set.
"""

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.ensemble import AdaBoostClassifier, AdaBoostRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from xgboost import XGBClassifier, XGBRegressor

try:
    from src.preprocessing import (
        ALL_MODEL_FEATURES,
        CATEGORICAL_FEATURES,
        CLUSTERING_CATEGORICAL,
        CLUSTERING_NUMERIC,
        NUMERIC_FEATURES,
        build_preprocessor,
    )
    from src.utils import (
        BUILDING_FILE,
        DATA_FILE,
        MODELS_DIR,
        RANDOM_SEED,
        classification_metrics,
        clustering_metrics,
        cross_validate_model,
        load_processed_data,
        make_targets,
        regression_metrics,
        time_split,
    )
except ModuleNotFoundError:
    from preprocessing import (
        ALL_MODEL_FEATURES,
        CATEGORICAL_FEATURES,
        CLUSTERING_CATEGORICAL,
        CLUSTERING_NUMERIC,
        NUMERIC_FEATURES,
        build_preprocessor,
    )
    from utils import (
        BUILDING_FILE,
        DATA_FILE,
        MODELS_DIR,
        RANDOM_SEED,
        classification_metrics,
        clustering_metrics,
        cross_validate_model,
        load_processed_data,
        make_targets,
        regression_metrics,
        time_split,
    )


def get_regression_models(monotone_sqft: bool = True, n_features: int | None = None) -> dict:
    """Return regression model configurations as {name: (scaler_type, estimator)}."""
    xgb_kwargs = dict(
        n_estimators=600,
        max_depth=6,
        learning_rate=0.05,
        min_child_weight=45,
        reg_lambda=15.0,
        subsample=0.75,
        colsample_bynode=0.35,
        max_bin=512,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    if monotone_sqft:
        if n_features is None or n_features < 1:
            raise ValueError("n_features must be provided when monotone_sqft=True")
        # Enforce non-decreasing consumption with square_feet (index 0 in transformed matrix)
        xgb_kwargs["monotone_constraints"] = (1,) + (0,) * (n_features - 1)

    return {
        "linear_regression": (
            "standard",
            LinearRegression(),
        ),
        "decision_tree_reg": (
            "none",
            DecisionTreeRegressor(
                max_depth=10,
                min_samples_leaf=10,
                random_state=RANDOM_SEED,
            ),
        ),
        "adaboost_reg": (
            "none",
            AdaBoostRegressor(
                estimator=DecisionTreeRegressor(max_depth=4, random_state=RANDOM_SEED),
                n_estimators=50,
                learning_rate=0.5,
                random_state=RANDOM_SEED,
            ),
        ),
        "xgboost_reg": (
            "none",
            XGBRegressor(**xgb_kwargs),
        ),
    }


def get_classification_models(monotone_sqft: bool = True, n_features: int | None = None) -> dict:
    """Return classification model configurations as {name: (scaler_type, estimator)}."""
    xgb_kwargs = dict(
        n_estimators=600,
        max_depth=6,
        learning_rate=0.05,
        min_child_weight=45,
        reg_lambda=15.0,
        subsample=0.75,
        colsample_bynode=0.35,
        max_bin=512,
        eval_metric="logloss",
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    if monotone_sqft:
        if n_features is None or n_features < 1:
            raise ValueError("n_features must be provided when monotone_sqft=True")
        # Enforce non-decreasing peak probability with square_feet (index 0 in transformed matrix)
        xgb_kwargs["monotone_constraints"] = (1,) + (0,) * (n_features - 1)

    return {
        "logistic_regression": (
            "standard",
            LogisticRegression(max_iter=1000, random_state=RANDOM_SEED),
        ),
        "decision_tree_clf": (
            "none",
            DecisionTreeClassifier(
                max_depth=8,
                min_samples_leaf=10,
                random_state=RANDOM_SEED,
            ),
        ),
        "adaboost_clf": (
            "none",
            AdaBoostClassifier(
                estimator=DecisionTreeClassifier(max_depth=2, random_state=RANDOM_SEED),
                n_estimators=60,
                learning_rate=0.5,
                random_state=RANDOM_SEED,
            ),
        ),
        "xgboost_clf": (
            "none",
            XGBClassifier(**xgb_kwargs),
        ),
    }


def _select_cv_summary(cv_res: dict, task: str) -> dict:
    """Keep the most informative CV metrics in metrics_summary.json for clarity."""
    keep_keys = ["cv_folds_evaluated", "cv_time_s"]
    if task == "regression":
        keep_keys.extend(["CV_RMSE_mean", "CV_RMSE_std", "CV_R2_mean", "CV_R2_std"])
    else:
        keep_keys.extend(["CV_ROC_AUC_mean", "CV_ROC_AUC_std", "CV_F1_mean", "CV_F1_std"])
    return {k: cv_res.get(k) for k in keep_keys}


def train_supervised_group(
    models: dict,
    task: str,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    models_dir: Path = MODELS_DIR,
) -> tuple[dict, dict]:
    """
    Cross-validate on development data (5-fold TimeSeriesSplit), refit on full
    development data, evaluate once on the test set, and save each pipeline.
    """
    results = {}
    test_probs = {"y_true": y_test.tolist()} if task == "classification" else {}
    tag = "REG" if task == "regression" else "CLF"

    for name, (scaler, estimator) in models.items():
        pipe = Pipeline([
            (
                "preprocessor",
                build_preprocessor(
                    NUMERIC_FEATURES,
                    CATEGORICAL_FEATURES,
                    scaler_type=scaler,
                ),
            ),
            ("model", estimator),
        ])

        # Step 1: 5-fold TimeSeriesSplit CV on development data only (no test peeking)
        cv_res = cross_validate_model(pipe, X_train, y_train, task=task, n_splits=5)

        # Step 2: Fit on full development set and time training
        t0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        train_time_s = round(time.perf_counter() - t0, 3)

        # Step 3: Evaluate once on the untouched independent test set
        t1 = time.perf_counter()
        if task == "regression":
            preds = np.clip(pipe.predict(X_test), 0, None)
            infer_time_s = round(time.perf_counter() - t1, 4)
            test_metrics = regression_metrics(y_test, preds)
        else:
            probs = pipe.predict_proba(X_test)[:, 1]
            infer_time_s = round(time.perf_counter() - t1, 4)
            test_metrics = classification_metrics(y_test, probs, threshold=0.5)
            test_probs[name] = np.round(probs, 5).tolist()

        entry = dict(test_metrics)
        entry["train_time_s"] = train_time_s
        entry["infer_time_s"] = infer_time_s
        entry.update(_select_cv_summary(cv_res, task))

        model_path = models_dir / f"{name}.joblib"
        joblib.dump(pipe, model_path)
        entry["model_size_kb"] = round(model_path.stat().st_size / 1024, 2)
        results[name] = entry
        print(f"[{tag}] {name}: {entry}")

    return results, test_probs


def train_clustering_models(
    building_file: Path = BUILDING_FILE,
    models_dir: Path = MODELS_DIR,
) -> tuple[dict, list]:
    """
    Cluster building energy profiles without target labels.
    Compares K-Means (random vs k-means++) and Hierarchical (Ward) clustering,
    plus a quick k = 2..8 silhouette/inertia sweep to justify the choice of k.
    """
    if not Path(building_file).exists():
        print(f"Skipping clustering: {building_file} not found.")
        return {}, []

    profiles = pd.read_csv(building_file, dtype={"site_id": str})
    clust_pre = build_preprocessor(
        numeric_features=CLUSTERING_NUMERIC,
        categorical_features=CLUSTERING_CATEGORICAL,
        scaler_type="standard",
    )
    Xc = clust_pre.fit_transform(profiles)

    # K-Means++ sweep over k = 2..8 for elbow/silhouette reference
    k_sweep = []
    max_k = min(8, len(profiles) - 1)
    for k in range(2, max_k + 1):
        km_k = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=RANDOM_SEED).fit(Xc)
        metrics_k = clustering_metrics(Xc, km_k.labels_)
        k_sweep.append({
            "k": int(k),
            "inertia": round(float(km_k.inertia_), 2),
            "Silhouette": metrics_k["Silhouette"],
            "Davies_Bouldin": metrics_k["Davies_Bouldin"],
            "Calinski_Harabasz": metrics_k["Calinski_Harabasz"],
        })

    n_clusters = min(4, max(2, len(profiles) - 1))
    clust_results = {}

    # 1. K-Means (random initialization)
    t0 = time.perf_counter()
    km_rand = KMeans(n_clusters=n_clusters, init="random", n_init=10, random_state=RANDOM_SEED).fit(Xc)
    rand_time = round(time.perf_counter() - t0, 4)
    rand_metrics = clustering_metrics(Xc, km_rand.labels_)
    rand_metrics["train_time_s"] = rand_time
    rand_metrics["n_iter"] = int(km_rand.n_iter_)
    clust_results["kmeans_random"] = rand_metrics

    # 2. K-Means++ (smart initialization)
    t0 = time.perf_counter()
    km_pp = KMeans(n_clusters=n_clusters, init="k-means++", n_init=10, random_state=RANDOM_SEED).fit(Xc)
    pp_time = round(time.perf_counter() - t0, 4)
    pp_metrics = clustering_metrics(Xc, km_pp.labels_)
    pp_metrics["train_time_s"] = pp_time
    pp_metrics["n_iter"] = int(km_pp.n_iter_)
    clust_results["kmeans_plus_plus"] = pp_metrics

    # 3. Hierarchical (Agglomerative Ward linkage)
    t0 = time.perf_counter()
    agg = AgglomerativeClustering(n_clusters=n_clusters, linkage="ward").fit(Xc)
    agg_time = round(time.perf_counter() - t0, 4)
    agg_metrics = clustering_metrics(Xc, agg.labels_)
    agg_metrics["train_time_s"] = agg_time
    clust_results["hierarchical_ward"] = agg_metrics

    for label, info in clust_results.items():
        print(f"[CLUST] {label}: {info}")

    profiles["cluster_kmeans"] = km_pp.labels_
    profiles["cluster_hierarchical"] = agg.labels_
    profiles.to_csv(models_dir / "building_clusters.csv", index=False)

    km_path = models_dir / "kmeans_plus_plus.joblib"
    joblib.dump(
        Pipeline([("preprocessor", clust_pre), ("model", km_pp)]),
        km_path,
    )
    clust_results["kmeans_plus_plus"]["model_size_kb"] = round(km_path.stat().st_size / 1024, 2)
    return clust_results, k_sweep


def main():
    parser = argparse.ArgumentParser(description="Train Smart Energy ML models.")
    parser.add_argument(
        "--monotone",
        action="store_true",
        help="Constrain XGBoost Regressor and Classifier to be non-decreasing with square_feet (enabled by default).",
    )
    parser.add_argument(
        "--no-monotone",
        dest="monotone",
        action="store_false",
        help="Disable monotone constraints on XGBoost Regressor and Classifier.",
    )
    parser.set_defaults(monotone=True)
    args = parser.parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_processed_data(DATA_FILE)
    train_df, test_df = time_split(df, train_frac=0.8)
    targets = make_targets(train_df, test_df, quantile=0.75)

    X_train = train_df[ALL_MODEL_FEATURES].copy()
    X_test = test_df[ALL_MODEL_FEATURES].copy()

    print(f"Development rows: {len(X_train):,} | Independent test rows: {len(X_test):,}")
    print(f"High-demand threshold (75th pct on train only): {targets['peak_threshold']:.3f}")
    n_transformed = None
    if args.monotone:
        pre_check = build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES, scaler_type="none")
        n_transformed = int(pre_check.fit_transform(X_train).shape[1])
        print(f"Monotone constraint enabled: XGBoost Regressor & Classifier are non-decreasing with square_feet ({n_transformed} features).")

    reg_results, _ = train_supervised_group(
        models=get_regression_models(monotone_sqft=args.monotone, n_features=n_transformed),
        task="regression",
        X_train=X_train,
        y_train=targets["y_reg_train"],
        X_test=X_test,
        y_test=targets["y_reg_test"],
        models_dir=MODELS_DIR,
    )

    clf_results, eval_probs = train_supervised_group(
        models=get_classification_models(monotone_sqft=args.monotone, n_features=n_transformed),
        task="classification",
        X_train=X_train,
        y_train=targets["y_clf_train"],
        X_test=X_test,
        y_test=targets["y_clf_test"],
        models_dir=MODELS_DIR,
    )

    clust_results, k_sweep = train_clustering_models(
        building_file=BUILDING_FILE,
        models_dir=MODELS_DIR,
    )

    summary = {
        "peak_threshold_train_q75": round(targets["peak_threshold"], 3),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "random_seed": RANDOM_SEED,
        "regression": reg_results,
        "classification": clf_results,
        "clustering": clust_results,
        "clustering_k_sweep": k_sweep,
    }
    with open(MODELS_DIR / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    with open(MODELS_DIR / "test_eval_probs.json", "w", encoding="utf-8") as f:
        json.dump(eval_probs, f)

    print(f"\nDone! Saved all models and metrics to {MODELS_DIR}/")


if __name__ == "__main__":
    main()
