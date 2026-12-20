"""
Controlled experimental runner covering ALL 9 required experiments (E01-E09).

Experimental hygiene (leak-free):
- E01-E07 use 5-fold TimeSeriesSplit CV on development data (oldest 80%)
  to compare variants fairly. The test set (newest 20%) is reported ONLY as
  a final independent check and is never used to choose settings.
- E08-E09 cluster building profiles without target labels, comparing both
  k=2 and k=4 to show the separation vs granularity trade-off.

Outputs:
- models/experiments_e01_e09.csv
- models/experiments_e01_e09.json
"""

import json
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import AdaBoostClassifier, AdaBoostRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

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


def evaluate_supervised(pipe, X_train, y_train, X_test, y_test, task: str) -> tuple[dict, dict, float, object]:
    """
    Run 5-fold TimeSeriesSplit CV on development data, then refit on all
    development data and evaluate once on the independent test set.
    """
    t0 = time.perf_counter()
    cv_res = cross_validate_model(pipe, X_train, y_train, task=task, n_splits=5)

    fitted = clone(pipe)
    fitted.fit(X_train, y_train)
    elapsed = round(time.perf_counter() - t0, 3)

    if task == "regression":
        preds = np.clip(fitted.predict(X_test), 0, None)
        test_metrics = regression_metrics(y_test, preds)
    else:
        probs = fitted.predict_proba(X_test)[:, 1]
        test_metrics = classification_metrics(y_test, probs, threshold=0.5)

    return cv_res, test_metrics, elapsed, fitted


def iqr_clip_train_only(X_tr: pd.DataFrame, X_eval: pd.DataFrame, cols: list) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Learn IQR clipping bounds strictly from X_tr and apply to both splits."""
    tr_clipped = X_tr.copy()
    eval_clipped = X_eval.copy()

    for col in cols:
        if col not in tr_clipped.columns:
            continue
        q1 = tr_clipped[col].quantile(0.25)
        q3 = tr_clipped[col].quantile(0.75)
        iqr = q3 - q1
        if pd.notna(iqr) and iqr > 0:
            low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            tr_clipped[col] = tr_clipped[col].clip(low, high)
            eval_clipped[col] = eval_clipped[col].clip(low, high)

    return tr_clipped, eval_clipped


def run_e01_missing_values(X_tr, y_reg_tr, X_te, y_reg_te) -> list[dict]:
    """E01: Compare median vs mean numeric imputation."""
    rows = []
    for strategy in ("median", "mean"):
        pipe = Pipeline([
            ("pre", build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES, num_imputer_strategy=strategy, scaler_type="standard")),
            ("model", LinearRegression()),
        ])
        cv_res, test_m, dt, _ = evaluate_supervised(pipe, X_tr, y_reg_tr, X_te, y_reg_te, "regression")
        rows.append({
            "exp": "E01_MissingValues",
            "task": "regression",
            "variant": f"imputer={strategy}",
            "metric": "RMSE",
            "cv_mean": cv_res["CV_RMSE_mean"],
            "cv_std": cv_res["CV_RMSE_std"],
            "test_value": test_m["RMSE"],
            "details": f"CV_R2={cv_res['CV_R2_mean']}, Test_R2={test_m['R2']}",
            "time_s": dt,
        })
    return rows


def run_e02_outliers(X_tr, y_reg_tr, X_te, y_reg_te) -> list[dict]:
    """E02: Compare no outlier clipping vs fold-wise train-only IQR clipping."""
    outlier_cols = ["air_temperature", "dew_temperature", "wind_speed", "sea_level_pressure"]
    base_pipe = Pipeline([
        ("pre", build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES, scaler_type="standard")),
        ("model", LinearRegression()),
    ])

    # Variant 1: Without outlier treatment
    cv_raw, test_raw, dt_raw, _ = evaluate_supervised(base_pipe, X_tr, y_reg_tr, X_te, y_reg_te, "regression")

    # Variant 2: IQR clipping fitted strictly inside each CV fold (zero leakage)
    t0 = time.perf_counter()
    tscv = TimeSeriesSplit(n_splits=5)
    fold_rmse, fold_r2 = [], []
    for tr_idx, val_idx in tscv.split(X_tr):
        xtr_c, xval_c = iqr_clip_train_only(X_tr.iloc[tr_idx], X_tr.iloc[val_idx], outlier_cols)
        fold_pipe = clone(base_pipe)
        fold_pipe.fit(xtr_c, y_reg_tr[tr_idx])
        preds = np.clip(fold_pipe.predict(xval_c), 0, None)
        m = regression_metrics(y_reg_tr[val_idx], preds)
        fold_rmse.append(m["RMSE"])
        fold_r2.append(m["R2"])

    xtr_full_c, xte_full_c = iqr_clip_train_only(X_tr, X_te, outlier_cols)
    full_pipe = clone(base_pipe).fit(xtr_full_c, y_reg_tr)
    dt_clip = round(time.perf_counter() - t0, 3)
    test_clip = regression_metrics(y_reg_te, np.clip(full_pipe.predict(xte_full_c), 0, None))

    return [
        {
            "exp": "E02_Outliers",
            "task": "regression",
            "variant": "no_clipping",
            "metric": "RMSE",
            "cv_mean": cv_raw["CV_RMSE_mean"],
            "cv_std": cv_raw["CV_RMSE_std"],
            "test_value": test_raw["RMSE"],
            "details": f"CV_R2={cv_raw['CV_R2_mean']}, Test_R2={test_raw['R2']}",
            "time_s": dt_raw,
        },
        {
            "exp": "E02_Outliers",
            "task": "regression",
            "variant": "iqr_clipped",
            "metric": "RMSE",
            "cv_mean": round(float(np.mean(fold_rmse)), 4),
            "cv_std": round(float(np.std(fold_rmse)), 4),
            "test_value": test_clip["RMSE"],
            "details": f"CV_R2={round(float(np.mean(fold_r2)), 4)}, Test_R2={test_clip['R2']}",
            "time_s": dt_clip,
        },
    ]


def run_e03_scaling(X_tr, y_clf_tr, X_te, y_clf_te) -> list[dict]:
    """E03: Compare no scaling vs StandardScaler vs MinMaxScaler for LogisticRegression."""
    rows = []
    max_iter = 1000
    for scaler in ("none", "standard", "minmax"):
        pipe = Pipeline([
            ("pre", build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES, scaler_type=scaler)),
            ("model", LogisticRegression(max_iter=max_iter, random_state=RANDOM_SEED)),
        ])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            cv_res, test_m, dt, fitted = evaluate_supervised(pipe, X_tr, y_clf_tr, X_te, y_clf_te, "classification")

        n_iter = int(fitted.named_steps["model"].n_iter_[0])
        converged = n_iter < max_iter
        rows.append({
            "exp": "E03_Scaling",
            "task": "classification",
            "variant": f"scaler={scaler}",
            "metric": "ROC_AUC",
            "cv_mean": cv_res["CV_ROC_AUC_mean"],
            "cv_std": cv_res["CV_ROC_AUC_std"],
            "test_value": test_m["ROC_AUC"],
            "details": f"CV_F1={cv_res['CV_F1_mean']}, Test_F1={test_m['F1']}, n_iter={n_iter}, converged={converged}",
            "time_s": dt,
        })
    return rows


def run_e04_features(train_df, test_df, y_reg_tr, y_reg_te) -> list[dict]:
    """E04: Compare original features (including year_built) vs engineered features."""
    orig_num = [
        "square_feet",
        "year_built",
        "air_temperature",
        "cloud_coverage",
        "dew_temperature",
        "precip_depth_1_hr",
        "sea_level_pressure",
        "wind_direction",
        "wind_speed",
    ]
    rows = []
    for label, num_cols in [("original_features", orig_num), ("engineered_features", NUMERIC_FEATURES)]:
        cols = num_cols + CATEGORICAL_FEATURES
        pipe = Pipeline([
            ("pre", build_preprocessor(num_cols, CATEGORICAL_FEATURES, scaler_type="standard")),
            ("model", LinearRegression()),
        ])
        cv_res, test_m, dt, _ = evaluate_supervised(
            pipe, train_df[cols], y_reg_tr, test_df[cols], y_reg_te, "regression"
        )
        rows.append({
            "exp": "E04_Features",
            "task": "regression",
            "variant": label,
            "metric": "RMSE",
            "cv_mean": cv_res["CV_RMSE_mean"],
            "cv_std": cv_res["CV_RMSE_std"],
            "test_value": test_m["RMSE"],
            "details": f"n_input_cols={len(cols)}, CV_R2={cv_res['CV_R2_mean']}, Test_R2={test_m['R2']}",
            "time_s": dt,
        })
    return rows


def run_e05_pca(X_tr, y_reg_tr, X_te, y_reg_te) -> list[dict]:
    """E05: Compare LinearRegression without PCA vs with PCA retaining 95% variance."""
    rows = []
    for label, use_pca in [("without_pca", False), ("with_pca_95", True)]:
        steps = [("pre", build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES, scaler_type="standard"))]
        if use_pca:
            steps.append(("pca", PCA(n_components=0.95, random_state=RANDOM_SEED)))
        steps.append(("model", LinearRegression()))

        pipe = Pipeline(steps)
        cv_res, test_m, dt, fitted = evaluate_supervised(pipe, X_tr, y_reg_tr, X_te, y_reg_te, "regression")

        n_before = len(fitted.named_steps["pre"].get_feature_names_out())
        if use_pca:
            pca_step = fitted.named_steps["pca"]
            n_after = int(pca_step.n_components_)
            var_pct = round(float(pca_step.explained_variance_ratio_.sum() * 100), 2)
            details = f"features={n_before}->{n_after} ({var_pct}% var), CV_R2={cv_res['CV_R2_mean']}, Test_R2={test_m['R2']}"
        else:
            details = f"features={n_before}, CV_R2={cv_res['CV_R2_mean']}, Test_R2={test_m['R2']}"

        rows.append({
            "exp": "E05_PCA",
            "task": "regression",
            "variant": label,
            "metric": "RMSE",
            "cv_mean": cv_res["CV_RMSE_mean"],
            "cv_std": cv_res["CV_RMSE_std"],
            "test_value": test_m["RMSE"],
            "details": details,
            "time_s": dt,
        })
    return rows


def run_e06_tuning(X_tr, y_clf_tr, y_reg_tr, X_te, y_clf_te, y_reg_te) -> list[dict]:
    """E06: Default vs tuned Decision Trees (RandomizedSearchCV + 5-fold TimeSeriesSplit)."""
    rows = []
    tscv = TimeSeriesSplit(n_splits=5)

    # --- Classification ---
    dt_clf_pipe = Pipeline([
        ("pre", build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES, scaler_type="none")),
        ("model", DecisionTreeClassifier(random_state=RANDOM_SEED)),
    ])
    cv_def_c, test_def_c, dt_def_c, _ = evaluate_supervised(dt_clf_pipe, X_tr, y_clf_tr, X_te, y_clf_te, "classification")
    rows.append({
        "exp": "E06_Tuning",
        "task": "classification",
        "variant": "dt_clf_default",
        "metric": "ROC_AUC",
        "cv_mean": cv_def_c["CV_ROC_AUC_mean"],
        "cv_std": cv_def_c["CV_ROC_AUC_std"],
        "test_value": test_def_c["ROC_AUC"],
        "details": f"unpruned, CV_F1={cv_def_c['CV_F1_mean']}, Test_F1={test_def_c['F1']}",
        "time_s": dt_def_c,
    })

    t0 = time.perf_counter()
    clf_search = RandomizedSearchCV(
        estimator=clone(dt_clf_pipe),
        param_distributions={
            "model__max_depth": [4, 6, 8, 10, 14],
            "model__min_samples_leaf": [5, 10, 25, 50],
            "model__criterion": ["gini", "entropy"],
        },
        n_iter=12,
        cv=tscv,
        scoring="roc_auc",
        random_state=RANDOM_SEED,
        n_jobs=-1,
    ).fit(X_tr, y_clf_tr)
    dt_tuned_c = round(time.perf_counter() - t0, 3)
    best_i = clf_search.best_index_
    test_tuned_c = classification_metrics(y_clf_te, clf_search.predict_proba(X_te)[:, 1], threshold=0.5)
    rows.append({
        "exp": "E06_Tuning",
        "task": "classification",
        "variant": "dt_clf_tuned_5fold",
        "metric": "ROC_AUC",
        "cv_mean": round(float(clf_search.best_score_), 4),
        "cv_std": round(float(clf_search.cv_results_["std_test_score"][best_i]), 4),
        "test_value": test_tuned_c["ROC_AUC"],
        "details": f"Test_F1={test_tuned_c['F1']}, params={clf_search.best_params_}",
        "time_s": dt_tuned_c,
    })

    # --- Regression ---
    dt_reg_pipe = Pipeline([
        ("pre", build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES, scaler_type="none")),
        ("model", DecisionTreeRegressor(random_state=RANDOM_SEED)),
    ])
    cv_def_r, test_def_r, dt_def_r, _ = evaluate_supervised(dt_reg_pipe, X_tr, y_reg_tr, X_te, y_reg_te, "regression")
    rows.append({
        "exp": "E06_Tuning",
        "task": "regression",
        "variant": "dt_reg_default",
        "metric": "RMSE",
        "cv_mean": cv_def_r["CV_RMSE_mean"],
        "cv_std": cv_def_r["CV_RMSE_std"],
        "test_value": test_def_r["RMSE"],
        "details": f"unpruned, CV_R2={cv_def_r['CV_R2_mean']}, Test_R2={test_def_r['R2']}",
        "time_s": dt_def_r,
    })

    t0 = time.perf_counter()
    reg_search = RandomizedSearchCV(
        estimator=clone(dt_reg_pipe),
        param_distributions={
            "model__max_depth": [4, 6, 8, 10, 14],
            "model__min_samples_leaf": [5, 10, 25, 50],
        },
        n_iter=12,
        cv=tscv,
        scoring="neg_root_mean_squared_error",
        random_state=RANDOM_SEED,
        n_jobs=-1,
    ).fit(X_tr, y_reg_tr)
    dt_tuned_r = round(time.perf_counter() - t0, 3)
    best_i = reg_search.best_index_
    test_tuned_r = regression_metrics(y_reg_te, np.clip(reg_search.predict(X_te), 0, None))
    rows.append({
        "exp": "E06_Tuning",
        "task": "regression",
        "variant": "dt_reg_tuned_5fold",
        "metric": "RMSE",
        "cv_mean": round(float(-reg_search.best_score_), 4),
        "cv_std": round(float(reg_search.cv_results_["std_test_score"][best_i]), 4),
        "test_value": test_tuned_r["RMSE"],
        "details": f"Test_R2={test_tuned_r['R2']}, params={reg_search.best_params_}",
        "time_s": dt_tuned_r,
    })

    return rows


def run_e07_ensemble(X_tr, y_clf_tr, y_reg_tr, X_te, y_clf_te, y_reg_te) -> list[dict]:
    """E07: Fair Single Decision Tree vs AdaBoost using identical base-tree depth/leaf settings."""
    rows = []

    # Classification: both use max_depth=3, min_samples_leaf=10
    clf_base = DecisionTreeClassifier(max_depth=3, min_samples_leaf=10, random_state=RANDOM_SEED)
    for label, est in [
        ("single_dt_clf_d3", clone(clf_base)),
        ("adaboost_clf_d3_50", AdaBoostClassifier(estimator=clone(clf_base), n_estimators=50, learning_rate=0.5, random_state=RANDOM_SEED)),
    ]:
        pipe = Pipeline([
            ("pre", build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES, scaler_type="none")),
            ("model", est),
        ])
        cv_res, test_m, dt, _ = evaluate_supervised(pipe, X_tr, y_clf_tr, X_te, y_clf_te, "classification")
        rows.append({
            "exp": "E07_Ensemble",
            "task": "classification",
            "variant": label,
            "metric": "ROC_AUC",
            "cv_mean": cv_res["CV_ROC_AUC_mean"],
            "cv_std": cv_res["CV_ROC_AUC_std"],
            "test_value": test_m["ROC_AUC"],
            "details": f"base_depth=3, min_leaf=10, CV_F1={cv_res['CV_F1_mean']}, Test_F1={test_m['F1']}",
            "time_s": dt,
        })

    # Regression: both use max_depth=4, min_samples_leaf=10
    reg_base = DecisionTreeRegressor(max_depth=4, min_samples_leaf=10, random_state=RANDOM_SEED)
    for label, est in [
        ("single_dt_reg_d4", clone(reg_base)),
        ("adaboost_reg_d4_50", AdaBoostRegressor(estimator=clone(reg_base), n_estimators=50, learning_rate=0.5, random_state=RANDOM_SEED)),
    ]:
        pipe = Pipeline([
            ("pre", build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES, scaler_type="none")),
            ("model", est),
        ])
        cv_res, test_m, dt, _ = evaluate_supervised(pipe, X_tr, y_reg_tr, X_te, y_reg_te, "regression")
        rows.append({
            "exp": "E07_Ensemble",
            "task": "regression",
            "variant": label,
            "metric": "RMSE",
            "cv_mean": cv_res["CV_RMSE_mean"],
            "cv_std": cv_res["CV_RMSE_std"],
            "test_value": test_m["RMSE"],
            "details": f"base_depth=4, min_leaf=10, CV_R2={cv_res['CV_R2_mean']}, Test_R2={test_m['R2']}",
            "time_s": dt,
        })

    return rows


def run_e08_initialization(Xc: np.ndarray, k_values=(2, 4)) -> list[dict]:
    """E08: Compare random vs k-means++ initialization across 5 seeds for k=2 and k=4."""
    rows = []
    seeds = [0, 7, 21, 42, 99]

    for k in k_values:
        for init_method in ("random", "k-means++"):
            t0 = time.perf_counter()
            sils, inertias, iters = [], [], []
            for seed in seeds:
                km = KMeans(n_clusters=k, init=init_method, n_init=1, random_state=seed).fit(Xc)
                sils.append(clustering_metrics(Xc, km.labels_)["Silhouette"])
                inertias.append(km.inertia_)
                iters.append(km.n_iter_)
            elapsed = round(time.perf_counter() - t0, 4)

            rows.append({
                "exp": "E08_Initialization",
                "task": "clustering",
                "variant": f"k={k}, init={init_method}_5seeds",
                "metric": "mean_Silhouette",
                "cv_mean": None,
                "cv_std": None,
                "test_value": round(float(np.mean(sils)), 4),
                "details": (
                    f"sil_std={np.std(sils):.4f}, "
                    f"inertia={np.mean(inertias):.1f}+/-{np.std(inertias):.1f}, "
                    f"n_iter={np.mean(iters):.1f}+/-{np.std(iters):.1f}"
                ),
                "time_s": elapsed,
            })
    return rows


def run_e09_clustering(Xc: np.ndarray, k_values=(2, 4)) -> list[dict]:
    """E09: Compare K-Means++ vs Agglomerative (Ward) for both k=2 and k=4."""
    rows = []
    for k in k_values:
        configs = [
            ("kmeans_plus_plus", KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=RANDOM_SEED)),
            ("hierarchical_ward", AgglomerativeClustering(n_clusters=k, linkage="ward")),
        ]
        for label, model in configs:
            t0 = time.perf_counter()
            labels = model.fit_predict(Xc)
            elapsed = round(time.perf_counter() - t0, 4)
            m = clustering_metrics(Xc, labels)
            counts = pd.Series(labels).value_counts().sort_index().to_dict()
            sizes = {int(c): int(n) for c, n in counts.items()}

            rows.append({
                "exp": "E09_Clustering",
                "task": "clustering",
                "variant": f"k={k}, {label}",
                "metric": "Silhouette",
                "cv_mean": None,
                "cv_std": None,
                "test_value": m["Silhouette"],
                "details": f"DB={m['Davies_Bouldin']}, CH={m['Calinski_Harabasz']}, sizes={sizes}",
                "time_s": elapsed,
            })
    return rows


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_processed_data(DATA_FILE)
    train_df, test_df = time_split(df, train_frac=0.8)
    targets = make_targets(train_df, test_df, quantile=0.75)

    X_tr = train_df[ALL_MODEL_FEATURES].copy()
    X_te = test_df[ALL_MODEL_FEATURES].copy()
    y_reg_tr, y_reg_te = targets["y_reg_train"], targets["y_reg_test"]
    y_clf_tr, y_clf_te = targets["y_clf_train"], targets["y_clf_test"]

    print(f"Running E01-E09 on dev={len(X_tr):,} rows (5-fold TimeSeriesSplit), test={len(X_te):,} rows...")

    rows = []
    rows.extend(run_e01_missing_values(X_tr, y_reg_tr, X_te, y_reg_te))
    rows.extend(run_e02_outliers(X_tr, y_reg_tr, X_te, y_reg_te))
    rows.extend(run_e03_scaling(X_tr, y_clf_tr, X_te, y_clf_te))
    rows.extend(run_e04_features(train_df, test_df, y_reg_tr, y_reg_te))
    rows.extend(run_e05_pca(X_tr, y_reg_tr, X_te, y_reg_te))
    rows.extend(run_e06_tuning(X_tr, y_clf_tr, y_reg_tr, X_te, y_clf_te, y_reg_te))
    rows.extend(run_e07_ensemble(X_tr, y_clf_tr, y_reg_tr, X_te, y_clf_te, y_reg_te))

    if BUILDING_FILE.exists():
        profiles = pd.read_csv(BUILDING_FILE, dtype={"site_id": str})
        clust_pre = build_preprocessor(CLUSTERING_NUMERIC, CLUSTERING_CATEGORICAL, scaler_type="standard")
        Xc = clust_pre.fit_transform(profiles)
        k_values = [k for k in (2, 4) if k < len(profiles)]
        rows.extend(run_e08_initialization(Xc, k_values=k_values))
        rows.extend(run_e09_clustering(Xc, k_values=k_values))

    res_df = pd.DataFrame(rows)
    csv_path = MODELS_DIR / "experiments_e01_e09.csv"
    json_path = MODELS_DIR / "experiments_e01_e09.json"
    res_df.to_csv(csv_path, index=False)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)

    print("\n=== Completed Experiments E01-E09 ===")
    print(res_df.to_string(index=False))
    print(f"\nSaved results to {csv_path} and {json_path}")


if __name__ == "__main__":
    main()
