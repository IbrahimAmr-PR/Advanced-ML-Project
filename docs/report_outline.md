# Technical Report Outline — Smart Energy Analytics

## Cover Page
- **Course:** Advanced Machine Learning
- **Project Title:** Smart Energy Analytics: End-to-End Building Energy Consumption System
- **Team Table:** Student Name | Section | Student ID | Role *(fill in team details)*

---

## 1. Problem Definition & Dataset *(Implemented)*
- Real-world objective, intended users (facility managers / energy operators), and practical value.
- Dataset: ASHRAE Great Energy Predictor III (`train.csv`: 20.2M rows, `building_metadata.csv`: 1,449 rows, `weather_train.csv`: 139,773 rows).
- Justified subset: electricity (`meter == 0`), sites `0–3` (`4,911,000` raw rows → `4,566,423` cleaned rows → `120,000` stratified sample across `80` buildings; `565` full building profiles for clustering).
- Task definitions (leak-free):
  - **Regression target:** `meter_reading` (kWh)
  - **Classification target:** `high_demand` (75th percentile threshold learned on **dev set only**: `134.060 kWh`)
  - **Clustering:** per-building aggregated profiles (**no target labels**)

## 2. Data Quality Audit & Preprocessing *(Implemented)*
- Reference `data/processed/prep_audit.json`:
  - Site 0 early-2016 outage zeros removed (`< 2016-05-21`): `344,577` rows.
  - Site 0 unit conversion: kBTU → kWh (`× 0.2931`).
  - Duplicates removed: `0` | Negative/invalid targets removed: `0`.
  - Top missingness: `floor_count` (90.19%, excluded), `cloud_coverage` (41.57%), `building_age` (37.26%), `precip_depth_1_hr` (10.25%).
- Feature engineering (`src/preprocessing.py`): cyclical `hour`/`month`, `is_weekend`, `is_business_hour`, `building_age`, normalized string `site_id`.
- Reusable `ColumnTransformer` + `Pipeline`, fitted strictly on training data / inside CV folds.

## 3. Exploratory Data Analysis *(Implemented)*
- Executed notebook: `notebooks/01_phase1_eda.ipynb`.
- **12 analytical questions** covering distribution, missingness, building types, hourly/daily/monthly patterns, sites, floor area, building age, weather, and correlations.
- **9 plot types:** `line`, `area`, `histogram`, `bar`, `pie`, `box`, `scatter`, `bubble`, and `heatmap`.
- **6 actionable insights** grounded directly in the processed dataset.

## 4. Machine Learning Models & XGBoost Extension *(Implemented)*
- **Regression:** Linear Regression, Decision Tree, AdaBoost, XGBoost (extension).
- **Classification:** Logistic Regression, Decision Tree, AdaBoost, XGBoost (extension).
- **Clustering:** K-Means (random vs `k-means++`), Hierarchical (Agglomerative Ward).
- Evaluation protocol: chronological 80/20 split, 5-fold `TimeSeriesSplit` CV on dev data only, independent test set held out.
- Source metrics: `models/metrics_summary.json`.

## 5. Controlled Experiments (E01–E09) *(Implemented)*
- Paste full comparison table from `models/experiments_e01_e09.csv`.
- Highlight key findings:
  - **E03 Scaling:** `StandardScaler` cut Logistic Regression runtime from `31.7s` to `1.9s` and lifted CV AUC `0.8078 → 0.8712`.
  - **E05 PCA:** `34 → 18` components (95.65% var) increased CV RMSE `107.23 → 127.02`.
  - **E06 Tuning:** Pruning boosted `dt_clf` CV AUC `0.9073 → 0.9666` and reduced `dt_reg` CV RMSE `63.04 → 53.40`.
  - **E07 Fair Ensemble:** Identical base trees proved AdaBoost beats single trees on both tasks.
  - **E08 & E09 Clustering:** Discuss `k=2` (higher Silhouette, outlier isolation) vs `k=4` (actionable operational segments).

## 6. Deployed Streamlit Application *(Implemented)*
- Include screenshots of all **10 sections** from `app/app.py`:
  1. Overview · 2. EDA & Data Insights · 3. Energy Prediction (Regression) · 4. High Demand (Classification) · 5. Batch Prediction · 6. Model Comparison & E01–E09 · 7. Building Clusters · 8. Explainable AI (SHAP) · 9. Robustness Testing · 10. Dynamic Decision Threshold.
- Live robustness proof: reordered CSV columns, missing columns, invalid text strings, and `"Unknown"` categories handled via `prepare_inference_df()`.

## 7. Three Bonus Challenges *(Implemented)*
1. **SHAP Explainable AI:** `models/bonus_shap_importance.csv`, `models/bonus_shap_local.json`, `models/bonus_shap_summary.png` (exact TreeSHAP via `xgboost.pred_contribs`).
2. **Robustness Testing:** `models/bonus_robustness.csv`, `models/bonus_robustness_curves.png` (missingness, Gaussian noise, extreme outliers comparing XGBoost vs Linear/Logistic).
3. **Dynamic Decision Threshold:** `models/bonus_threshold_curve.csv`, `models/bonus_threshold_curve.png`, `models/bonus_summary.json` (dev-validation threshold selection: `0.35` Logistic Regression, `0.65` XGBoost).

## 8. Limitations & Future Improvements *(Clearly Separated)*
- **Current Limitations:**
  - Uses sites `0–3` and electricity (`meter == 0`) rather than all 16 sites / 4 meter types.
  - Single-year 2016 data creates a cooler Nov–Dec test window relative to Jan–Oct training.
  - Native XGBoost `pred_contribs=True` is used instead of the optional `shap` package (whose `llvmlite` dependency stalled downloading locally).
- **Future Improvements (Not Yet Implemented):**
  - Extend to all 16 sites and chilled-water/steam/hot-water meters.
  - Add lag/rolling consumption features (carefully preventing leakage) for time-series forecasting.
  - Add automated `pytest` CI tests and Docker packaging for cloud deployment.
  - Install `shap` for beeswarm/waterfall plots when bandwidth allows.

## 9. References & Launch Instructions
- Dataset: Kaggle ASHRAE Great Energy Predictor III.
- Launch command: `streamlit run app/app.py` (see `README.md`).
