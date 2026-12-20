"""
Automated verification suite for the Smart Energy Analytics ML pipeline.

Works with both `python -m unittest discover -s tests -v` and `pytest`.
Tests:
1. Feature engineering consistency (cyclical encodings, flags, building_age, site_id normalization).
2. Batch inference validation on clean, reordered, missing, unknown-category, and invalid CSV samples.
3. End-to-end prediction using saved scikit-learn pipelines (XGBoost skipped gracefully if uninstalled).
4. Data-leakage guards (chronological split ordering and train-only peak threshold).
5. Artifact integrity checks (metrics JSON, experiments CSV, bonus outputs, and sample CSVs).
"""

import importlib.util
import json
import sys
import unittest
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import (
    ALL_MODEL_FEATURES,
    CLUSTERING_CATEGORICAL,
    CLUSTERING_NUMERIC,
    engineer_features,
    prepare_inference_df,
)
from src.utils import (
    AUDIT_FILE,
    BUILDING_FILE,
    DATA_FILE,
    MODELS_DIR,
    load_processed_data,
    make_targets,
    time_split,
)

SAMPLES_DIR = PROJECT_ROOT / "samples"
HAS_XGBOOST = importlib.util.find_spec("xgboost") is not None


class TestFeatureEngineering(unittest.TestCase):
    def test_timestamp_derivation_and_cyclical_encoding(self):
        raw = pd.DataFrame([
            {
                "timestamp": "2016-07-13 14:00:00",  # Wednesday (day_of_week=2)
                "site_id": 0.0,
                "primary_use": "  Education  ",
                "square_feet": 50000,
                "year_built": 1996,
            },
            {
                "timestamp": "2016-07-16 23:00:00",  # Saturday (day_of_week=5)
                "site_id": "Unknown",
                "primary_use": "nan",
                "square_feet": 20000,
                "year_built": 2050,  # Future year -> invalid negative age -> NaN
            },
        ])
        out = engineer_features(raw)

        self.assertEqual(out.loc[0, "hour"], 14)
        self.assertEqual(out.loc[0, "month"], 7)
        self.assertEqual(out.loc[0, "is_weekend"], 0.0)
        self.assertEqual(out.loc[0, "is_business_hour"], 1.0)
        self.assertEqual(out.loc[0, "building_age"], 20.0)
        self.assertEqual(out.loc[0, "site_id"], "0")
        self.assertEqual(out.loc[0, "primary_use"], "Education")

        # Cyclical unit-circle identity: sin^2 + cos^2 == 1
        self.assertAlmostEqual(out.loc[0, "hour_sin"] ** 2 + out.loc[0, "hour_cos"] ** 2, 1.0, places=6)
        self.assertAlmostEqual(out.loc[0, "month_sin"] ** 2 + out.loc[0, "month_cos"] ** 2, 1.0, places=6)

        # Edge cases on second row
        self.assertEqual(out.loc[1, "is_weekend"], 1.0)
        self.assertEqual(out.loc[1, "is_business_hour"], 0.0)
        self.assertTrue(pd.isna(out.loc[1, "building_age"]))
        self.assertEqual(out.loc[1, "site_id"], "Unknown")
        self.assertTrue(pd.isna(out.loc[1, "primary_use"]))


class TestBatchValidationAndSamples(unittest.TestCase):
    def test_valid_sample(self):
        raw = pd.read_csv(SAMPLES_DIR / "valid_sample.csv")
        X, report = prepare_inference_df(raw)
        self.assertEqual(list(X.columns), ALL_MODEL_FEATURES)
        self.assertEqual(len(X), len(raw))
        self.assertEqual(report["invalid_numeric_coerced"], 0)
        self.assertEqual(report["missing_columns_added"], [])

    def test_reordered_missing_unknown_invalid_sample(self):
        raw = pd.read_csv(SAMPLES_DIR / "reordered_missing_unknown_invalid.csv")
        X, report = prepare_inference_df(raw)
        self.assertEqual(list(X.columns), ALL_MODEL_FEATURES)
        self.assertEqual(len(X), 5)
        self.assertGreater(report["invalid_numeric_coerced"], 0)
        self.assertGreater(len(report["missing_columns_added"]), 0)
        self.assertGreater(report["missing_values_total"], 0)
        # Float-formatted integer site_id "2.0" normalized to "2"
        self.assertEqual(X.loc[2, "site_id"], "2")

    def test_minimal_timestamp_sample(self):
        raw = pd.read_csv(SAMPLES_DIR / "minimal_timestamp_sample.csv")
        X, report = prepare_inference_df(raw)
        self.assertEqual(list(X.columns), ALL_MODEL_FEATURES)
        self.assertEqual(len(X), 4)
        self.assertEqual(X.loc[0, "hour"], 14)
        self.assertEqual(X.loc[0, "building_age"], 21.0)
        self.assertTrue(pd.isna(X.loc[3, "building_age"]))

    def test_empty_sample_detected(self):
        raw = pd.read_csv(SAMPLES_DIR / "empty_sample.csv")
        self.assertTrue(raw.empty)


class TestSavedModelsInference(unittest.TestCase):
    def _load_quietly(self, filename: str):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return joblib.load(MODELS_DIR / filename)

    def test_sklearn_supervised_models_on_messy_csv(self):
        raw = pd.read_csv(SAMPLES_DIR / "reordered_missing_unknown_invalid.csv")
        X, _ = prepare_inference_df(raw)

        for fname in ("linear_regression.joblib", "decision_tree_reg.joblib", "adaboost_reg.joblib"):
            model = self._load_quietly(fname)
            preds = np.clip(model.predict(X), 0, None)
            self.assertEqual(len(preds), len(X))
            self.assertTrue(np.all(np.isfinite(preds)))

        for fname in ("logistic_regression.joblib", "decision_tree_clf.joblib", "adaboost_clf.joblib"):
            model = self._load_quietly(fname)
            try:
                probs = model.predict_proba(X)[:, 1]
            except AttributeError as exc:
                if "multi_class" in str(exc):
                    self.skipTest(
                        f"{fname} was serialized with scikit-learn 1.8+; install scikit-learn>=1.8.0 or rerun src/train.py"
                    )
                raise
            self.assertEqual(len(probs), len(X))
            self.assertTrue(np.all((probs >= 0.0) & (probs <= 1.0)))

    def test_fresh_pipeline_fit_and_messy_inference(self):
        """Verify end-to-end fit/predict using the active scikit-learn version."""
        from sklearn.linear_model import LinearRegression, LogisticRegression
        from sklearn.pipeline import Pipeline
        from src.preprocessing import CATEGORICAL_FEATURES, NUMERIC_FEATURES, build_preprocessor

        raw_train = pd.read_csv(SAMPLES_DIR / "valid_sample.csv")
        X_tr, _ = prepare_inference_df(raw_train)
        y_reg = np.array([120.0, 210.0, 80.0, 45.0, 350.0])
        y_clf = np.array([0, 1, 0, 0, 1])

        raw_messy = pd.read_csv(SAMPLES_DIR / "reordered_missing_unknown_invalid.csv")
        X_messy, _ = prepare_inference_df(raw_messy)

        reg_pipe = Pipeline([
            ("pre", build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES, scaler_type="standard")),
            ("model", LinearRegression()),
        ]).fit(X_tr, y_reg)
        preds = np.clip(reg_pipe.predict(X_messy), 0, None)
        self.assertTrue(np.all(np.isfinite(preds)))

        clf_pipe = Pipeline([
            ("pre", build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES, scaler_type="standard")),
            ("model", LogisticRegression(max_iter=500)),
        ]).fit(X_tr, y_clf)
        probs = clf_pipe.predict_proba(X_messy)[:, 1]
        self.assertTrue(np.all((probs >= 0.0) & (probs <= 1.0)))

    @unittest.skipUnless(HAS_XGBOOST, "xgboost is not installed in this Python environment")
    def test_xgboost_models_on_messy_csv(self):
        raw = pd.read_csv(SAMPLES_DIR / "reordered_missing_unknown_invalid.csv")
        X, _ = prepare_inference_df(raw)

        reg = self._load_quietly("xgboost_reg.joblib")
        clf = self._load_quietly("xgboost_clf.joblib")
        preds = np.clip(reg.predict(X), 0, None)
        probs = clf.predict_proba(X)[:, 1]
        self.assertTrue(np.all(np.isfinite(preds)))
        self.assertTrue(np.all((probs >= 0.0) & (probs <= 1.0)))

    def test_kmeans_cluster_assignment(self):
        km = self._load_quietly("kmeans_plus_plus.joblib")
        sample_b = pd.DataFrame([{
            "square_feet": 65000.0,
            "building_age": 20.0,
            "mean_consumption": 95.0,
            "std_consumption": 25.0,
            "max_consumption": 180.0,
            "weekend_ratio": 0.85,
            "energy_intensity": 95.0 / 65000.0,
            "avg_air_temp": 20.0,
            "primary_use": "Unknown_Type",
        }])[CLUSTERING_NUMERIC + CLUSTERING_CATEGORICAL]
        cluster_id = int(km.predict(sample_b)[0])
        self.assertIn(cluster_id, {0, 1, 2, 3})


class TestLeakageAndArtifacts(unittest.TestCase):
    def test_chronological_split_and_train_only_threshold(self):
        if not DATA_FILE.exists():
            self.skipTest("energy_sample.csv not available")
        df = load_processed_data(DATA_FILE)
        train_df, test_df = time_split(df, train_frac=0.8)
        self.assertLessEqual(train_df["timestamp"].max(), test_df["timestamp"].min())

        targets = make_targets(train_df, test_df, quantile=0.75)
        expected_thr = float(train_df["meter_reading"].quantile(0.75))
        self.assertAlmostEqual(targets["peak_threshold"], expected_thr, places=6)

        with open(MODELS_DIR / "metrics_summary.json", "r", encoding="utf-8") as f:
            ms = json.load(f)
        self.assertAlmostEqual(ms["peak_threshold_train_q75"], round(expected_thr, 3), places=3)

    def test_required_artifacts_exist(self):
        expected_paths = [
            AUDIT_FILE,
            BUILDING_FILE,
            MODELS_DIR / "metrics_summary.json",
            MODELS_DIR / "test_eval_probs.json",
            MODELS_DIR / "experiments_e01_e09.csv",
            MODELS_DIR / "bonus_summary.json",
            MODELS_DIR / "bonus_shap_importance.csv",
            MODELS_DIR / "bonus_robustness.csv",
            MODELS_DIR / "bonus_threshold_curve.csv",
            PROJECT_ROOT / "notebooks" / "01_phase1_eda.ipynb",
            PROJECT_ROOT / "notebooks" / "02_modeling_diagnostics_and_experiments.ipynb",
            PROJECT_ROOT / "README.md",
            PROJECT_ROOT / "requirements.txt",
        ]
        for path in expected_paths:
            self.assertTrue(path.exists(), f"Missing required artifact: {path}")


if __name__ == "__main__":
    unittest.main()
