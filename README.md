# Smart Energy Analytics — End-to-End Machine Learning System

**University:** Benha National University  
**Faculty:** Faculty of Computer Science — El Obour Campus  
**Course:** Advanced Machine Learning (Group Project)  
**Dataset:** [ASHRAE Great Energy Predictor III (Kaggle)](https://www.kaggle.com/c/ashrae-energy-prediction/data)

An end-to-end, reproducible machine learning system that predicts hourly building electricity consumption, detects high-demand peak periods, and clusters buildings into operational energy profiles.

---

## 1. Problem Statement & Objectives
Facility managers, university operators, and energy teams need accurate hourly electricity forecasts and early peak-demand alerts to reduce operating costs, schedule HVAC/cooling loads, and prioritize audits on high-intensity buildings.

- **Regression:** Predict hourly electricity consumption (`meter_reading`, in **kWh**) before/at the start of the hour using building metadata, weather, and calendar features.
- **Classification:** Detect high-demand / peak hours (`high_demand`, defined using the **75th percentile learned on training data only**: `134.060 kWh`; `meter_reading` is excluded from model inputs).
- **Clustering:** Segment buildings into consumption profiles using unsupervised per-building aggregates (**no target labels**; `k` is not forced to equal any class count).
- **Deployment:** Deliver predictions, batch CSV processing, model comparisons, clustering + new-building assignment, experiments, and bonus features through a local 10-section Streamlit web dashboard.

---

## 2. Data Access, Licensing & Subset Strategy
- **Source:** Kaggle competition *ASHRAE – Great Energy Predictor III* (`https://www.kaggle.com/c/ashrae-energy-prediction/data`).
- **Access & Licensing Conditions:** Data is public for educational and research use subject to the **Kaggle Competition Rules** (requires a free Kaggle account to download; do **not** commit the raw `679 MB` `train.csv` to GitHub — it is excluded via `.gitignore`). No confidential, private, or personally identifiable data is used.
- **Raw tables:** `train.csv` (20,216,100 rows), `building_metadata.csv` (1,449 rows), `weather_train.csv` (139,773 rows).
- **Justified subset:** Electricity readings (`meter == 0`) for Sites `0–3` (`4,911,000` raw rows → `4,566,423` cleaned rows → `120,000`-row stratified sample across `80` diverse buildings; **all `565` valid buildings** are retained for clustering profiles).
- **Limitations:** Single-year 2016 window creates cooler Nov–Dec test conditions compared to Jan–Oct training; subset covers 4 of 16 sites and electricity only (not chilled water, steam, or hot water).

---

## 3. Feature Dictionary

### Supervised Modeling Features (`ALL_MODEL_FEATURES`, 20 input columns → 34 after One-Hot Encoding)
| Feature | Type | Unit / Values | Source | Role & Handling |
| :--- | :--- | :--- | :--- | :--- |
| `site_id` | Categorical | `"0"`, `"1"`, `"2"`, `"3"` | `building_metadata` | Normalized to string; most-frequent impute + One-Hot (`handle_unknown="ignore"`) |
| `primary_use` | Categorical | 12+ building categories | `building_metadata` | Most-frequent impute + One-Hot (`handle_unknown="ignore"`) |
| `square_feet` | Numeric | sq ft | `building_metadata` | Gross floor area; median impute + optional scaling |
| `building_age` | Numeric | years | Engineered (`ts.year - year_built`) | Replaces `year_built`; negative ages set to `NaN` (~37.3% missing → median impute) |
| `air_temperature` | Numeric | °C | `weather_train` | Median impute + optional scaling |
| `dew_temperature` | Numeric | °C | `weather_train` | Median impute + optional scaling |
| `cloud_coverage` | Numeric | oktas (0–9) | `weather_train` | ~41.6% missing → median impute |
| `precip_depth_1_hr` | Numeric | mm | `weather_train` | ~10.3% missing → median impute |
| `sea_level_pressure` | Numeric | mbar (hPa) | `weather_train` | ~1.2% missing → median impute |
| `wind_direction` | Numeric | degrees (0–360) | `weather_train` | ~3.1% missing → median impute |
| `wind_speed` | Numeric | m/s | `weather_train` | Median impute |
| `hour` | Numeric | 0–23 | Engineered (`timestamp`) | Hour of day |
| `day_of_week` | Numeric | 0 (Mon) – 6 (Sun) | Engineered (`timestamp`) | Day of week |
| `month` | Numeric | 1–12 | Engineered (`timestamp`) | Calendar month |
| `is_weekend` | Binary | `0.0` / `1.0` | Engineered (`day_of_week >= 5`) | Behavioral indicator |
| `is_business_hour` | Binary | `0.0` / `1.0` | Engineered (`8<=h<=18` & weekday) | Occupancy indicator |
| `hour_sin`, `hour_cos` | Numeric | `[-1, 1]` | Engineered (`sin/cos(2πh/24)`) | Cyclical wrap-around encoding (23:00 ↔ 00:00) |
| `month_sin`, `month_cos` | Numeric | `[-1, 1]` | Engineered (`sin/cos(2πm/12)`) | Cyclical wrap-around encoding (Dec ↔ Jan) |

*Excluded raw columns:* `floor_count` (~90.2% missing), `year_built` (replaced by `building_age`), `meter` (constant `0`), `building_id`/`timestamp` (identifiers / split key).

### Targets (Leak-Free)
| Target | Task | Definition |
| :--- | :--- | :--- |
| `meter_reading` | Regression | Hourly electricity consumption in **kWh** (Site 0 converted from kBTU via `× 0.2931`; 344,577 documented pre-`2016-05-21` Site 0 outage zeros removed) |
| `high_demand` | Classification | `1` if `meter_reading >= 134.060` (dev-set 75th percentile), else `0` |

### Unsupervised Clustering Features (`building_profiles.csv`, 565 buildings)
`square_feet`, `building_age`, `mean_consumption`, `std_consumption`, `max_consumption`, `weekend_ratio` (`weekend_mean / weekday_mean`), `energy_intensity` (`mean_consumption / square_feet`), `avg_air_temp`, and `primary_use` (One-Hot encoded). All numeric features are standardized via `StandardScaler`.

---

## 4. Project Structure
```text
smart-energy-ml/
├── app/
│   └── app.py                                    # 10-section interactive Streamlit dashboard
├── data/
│   ├── raw/                                      # Kaggle CSVs (gitignored — download separately)
│   └── processed/                                # energy_sample.csv, building_profiles.csv, prep_audit.json
├── docs/
│   ├── PROJECT_DOCUMENTATION.md                  # Concise Arabic study guide & defense Q&A
│   ├── TECHNICAL_REPORT.md                       # Full technical report (PDF-ready)
│   └── report_outline.md                         # Report outline checklist
├── models/
│   ├── *.joblib                                  # Saved leak-free sklearn/XGBoost pipelines
│   ├── metrics_summary.json                      # CV + test metrics + model_size_kb
│   ├── model_sizes.json                          # Exact .joblib artifact sizes (bytes & KB)
│   ├── experiments_e01_e09.csv / .json           # Controlled experiments E01–E09 results
│   ├── bonus_*.csv / .json / .png                # SHAP, Robustness, Dynamic Threshold outputs
│   ├── test_eval_probs.json                      # Saved test probabilities for ROC/threshold analysis
│   └── figures/                                  # Diagnostic plots exported by Notebook 02
├── notebooks/
│   ├── 01_phase1_eda.ipynb                       # Executed EDA: 12 Qs, 9 chart types, 6 insights
│   └── 02_modeling_diagnostics_and_experiments.ipynb  # Diagnostics, tuning, ROC, tree, dendrogram, E01–E09
├── samples/                                      # Edge-case CSVs for live demo & testing
│   ├── valid_sample.csv
│   ├── reordered_missing_unknown_invalid.csv
│   ├── minimal_timestamp_sample.csv
│   └── empty_sample.csv
├── src/
│   ├── __init__.py
│   ├── utils.py                                  # Paths, RANDOM_SEED=42, splitting, metrics, 5-fold CV
│   ├── preprocessing.py                          # Feature engineering, batch validation, ColumnTransformer
│   ├── data_prep.py                              # Chunked load, Site 0 cleaning, audit, sampling
│   ├── train.py                                  # Train & evaluate all 8 supervised + 3 clustering models
│   ├── experiments.py                            # Controlled experiments E01–E09
│   └── bonus.py                                  # TreeSHAP, Robustness Testing, Dynamic Threshold
├── tests/
│   └── test_pipeline.py                          # Automated unit & integration tests (unittest/pytest)
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 5. Model Results Summary (Independent Test Set)

### Regression (5-fold `TimeSeriesSplit` CV on Dev + Independent Test Set)
| Model | CV RMSE (mean ± std) | Test MAE | Test RMSE | Test R² | Train (s) | Infer (s) | Size (KB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Linear Regression | 107.23 ± 13.35 | 56.860 | 88.514 | 0.4692 | 0.264 | 0.046 | 5.78 |
| AdaBoost Regressor | 83.52 ± 17.02 | 48.827 | 70.339 | 0.6648 | 8.608 | 0.130 | 129.33 |
| Decision Tree Regressor | 63.34 ± 29.41 | 28.334 | 56.687 | 0.7823 | 0.745 | 0.023 | 70.53 |
| **XGBoost Regressor** | **49.81 ± 24.62** | **20.007** | **41.728** | **0.8820** | 0.616 | 0.035 | 692.16 |

### Classification (Threshold = `0.50`)
| Model | CV ROC-AUC (mean ± std) | Test Acc | Test Prec | Test Rec | Test F1 | Test Spec | Test ROC-AUC | Size (KB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.8712 ± 0.0333 | 0.8199 | 0.7410 | 0.2531 | 0.3774 | **0.9757** | 0.9042 | 5.82 |
| AdaBoost Classifier | 0.9226 ± 0.0263 | 0.8930 | 0.8497 | 0.6118 | 0.7114 | 0.9703 | 0.9227 | 61.41 |
| Decision Tree Classifier | 0.9440 ± 0.0553 | 0.9289 | 0.8741 | 0.7832 | 0.8261 | 0.9690 | 0.9500 | 30.93 |
| **XGBoost Classifier** | **0.9791 ± 0.0208** | **0.9336** | **0.8903** | **0.7892** | **0.8367** | 0.9733 | **0.9766** | 489.42 |

### Clustering (`565` Buildings, No Target Labels, `k = 4`)
| Method | Silhouette | Davies–Bouldin | Calinski–Harabasz | Iterations | Size (KB) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| K-Means (random) | 0.2084 | 1.4498 | 140.60 | 16 | — |
| **K-Means++** | 0.2068 | **1.4325** | **141.06** | **8** | 7.43 |
| Hierarchical (Ward) | 0.1868 | 1.5763 | 124.43 | — | — |

---

## 6. Controlled Experiments (E01–E09) & Extended Diagnostics
Full results live in `models/experiments_e01_e09.csv` and `notebooks/02_modeling_diagnostics_and_experiments.ipynb`:
- **E01 (Imputation):** Median (`107.23`) and mean (`107.24`) CV RMSE performed nearly identically.
- **E02 (Outliers):** Fold-wise train-only IQR weather clipping slightly increased CV RMSE (`107.23 → 107.26`). Notebook 02 additionally compares Z-score clipping (`|z| > 3`).
- **E03 (Scaling):** Unscaled Logistic Regression failed to converge (`31.7s`, CV AUC `0.8078`); `StandardScaler` converged in **49 iterations (`1.9s`)** with CV AUC **`0.8712`**.
- **E04 (Features):** Engineered features slightly trailed the 11-col baseline on CV for `LinearRegression` (`107.23` vs `106.72`), but improved Nov–Dec test RMSE (`88.51` vs `89.97`).
- **E05 (PCA):** PCA (`95.65%` variance) compressed `34 → 18` features but worsened CV RMSE (`107.23 → 127.02`).
- **E06 (Tuning):** 5-fold CV tuning pruned overfitting sharply (`dt_clf` CV AUC `0.9073 → 0.9666`; `dt_reg` CV RMSE `63.04 → 53.40`).
- **E07 (Fair Ensemble):** Identical base trees proved AdaBoost beats single Decision Trees on both tasks (`+0.0908` CV AUC; `-16.97` CV RMSE).
- **E08 & E09 (Clustering):** K-Means++ converged in fewer iterations than random (`11` vs `19`). Notebook 02 adds the **Ward dendrogram** and compares `ward` vs `complete`, `average`, and `single` linkage.
- **Notebook 02 Extensions:** Encoding comparison (`OneHotEncoder` vs `OrdinalEncoder`), Class imbalance (`class_weight="balanced"`), Feature selection (`VarianceThreshold` + `SelectKBest` + `Lasso`), Linear Regression residuals & Q-Q plots, ROC/PR curves for all 4 classifiers, Decision Tree depth/pruning curves + tree diagram, and AdaBoost `n_estimators × learning_rate` grid.

---

## 7. Three Bonus Challenges (`src/bonus.py`)
1. **Explainable AI — SHAP:** Global (`n=500`) and local high/low explanations for XGBoost Classification & Regression (top driver: `num__square_feet`), using `shap.TreeExplainer` when installed or XGBoost's native exact TreeSHAP (`pred_contribs=True`).
2. **Robustness Testing:** Clean vs. corrupted test evaluation under missing values (`10%–40%`), Gaussian noise (`0.25×–1.0× std`), and extreme additive outliers (`+3/+5/+10 std`).
3. **Dynamic Decision Threshold:** Evaluated `0.10–0.90` and selected optimal F1 on **dev-validation only** (`0.35` for Logistic Regression lifted independent test F1 from `0.3774 → 0.5444` and Recall from `0.2531 → 0.4479`).

---

## 8. Setup, Testing & Launch Instructions
```powershell
# 1. Install dependencies (inside smart-energy-ml/)
#    Note: committed .joblib models were serialized with scikit-learn 1.8.0.
#    If running an older scikit-learn (e.g., 1.7.x), upgrade it or re-run `python -m src.train`.
pip install -r requirements.txt

# 2. Download Kaggle ASHRAE files into data/raw/:
#    train.csv, building_metadata.csv, weather_train.csv

# 3. Run pipeline (already executed; rerun only to regenerate artifacts)
python -m src.data_prep
python -m src.train
python -m src.experiments
python -m src.bonus

# 4. Run automated tests (verifies feature engineering, messy sample CSVs, leakage guards & artifacts)
python -m unittest discover -s tests -v

# 5. Launch Streamlit dashboard (10 sections + live cluster assignment + diagnostic figures)
streamlit run app/app.py
```

### Live Demo Test Files (`samples/`)
- `valid_sample.csv`: Clean multi-building records.
- `reordered_missing_unknown_invalid.csv`: Tests reordered columns, missing optional columns, `NaN`, `"Unknown_Campus_Type"` / `"99"` categories, invalid numeric strings (`"abc"`, `"invalid_sqft"`), and extreme outliers (`5,000,000` sq ft, `55°C`).
- `minimal_timestamp_sample.csv`: Tests automatic derivation of `hour`, `day_of_week`, `month`, cyclical features, and `building_age` from `timestamp` + `year_built`.
- `empty_sample.csv`: Header-only CSV to verify graceful error handling.

---

## 9. Team Contributions
| # | Student Name | Student ID | Section | Contribution |
| :---: | :--- | :---: | :---: | :--- |
| 1 | ابراهيم عمرو ابراهيم | `23035003` | `[Section]` | `[Role / Modules]` |
| 2 | احمد حسام عبد المعطي | `23035001` | `[Section]` | `[Role / Modules]` |
| 3 | احمد عاطف عبد المنعم | `23035002` | `[Section]` | `[Role / Modules]` |
| 4 | بسمله فوزي محمد ابراهيم | `23035004` | `[Section]` | `[Role / Modules]` |
| 5 | ملك صالح الدين علي حسن | `23035010` | `[Section]` | `[Role / Modules]` |
| 6 | انجي احمد عطية عبداللطيف عطية | `23030035` | `[Section]` | `[Role / Modules]` |
