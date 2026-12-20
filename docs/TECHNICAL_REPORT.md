# Technical Report — Smart Energy Analytics

---

## Cover Page

- **University:** Benha National University
- **Faculty:** Faculty of Computer Science — El Obour Campus
- **Course:** Advanced Machine Learning (Group Project)
- **Project Title:** Smart Energy Analytics: End-to-End Building Electricity Consumption Prediction, Peak Demand Detection & Operational Segmentation
- **Dataset:** ASHRAE – Great Energy Predictor III (Kaggle)
- **Submission Date:** `[Add Submission Date]`

### Team Information
| # | Student Name | Section | Student ID | Primary Contribution |
| :---: | :--- | :---: | :---: | :--- |
| 1 | ابراهيم عمرو ابراهيم | `[Section]` | `23035003` | `[Role / Modules]` |
| 2 | احمد حسام عبد المعطي | `[Section]` | `23035001` | `[Role / Modules]` |
| 3 | احمد عاطف عبد المنعم | `[Section]` | `23035002` | `[Role / Modules]` |
| 4 | بسمله فوزي محمد ابراهيم | `[Section]` | `23035004` | `[Role / Modules]` |
| 5 | ملك صالح الدين علي حسن | `[Section]` | `23035010` | `[Role / Modules]` |
| 6 | انجي احمد عطية عبداللطيف عطية | `[Section]` | `23030035` | `[Role / Modules]` |

---

## Table of Contents
1. [Problem Definition, Objectives & Dataset](#1-problem-definition-objectives--dataset)
2. [Data Quality Audit & Advanced Preprocessing](#2-data-quality-audit--advanced-preprocessing)
3. [Exploratory Data Analysis & Actionable Insights](#3-exploratory-data-analysis--actionable-insights)
4. [Machine Learning Models, Principles & Diagnostics](#4-machine-learning-models-principles--diagnostics)
5. [Controlled Experiments (E01–E09) & Extended Studies](#5-controlled-experiments-e01e09--extended-studies)
6. [Deployed Streamlit Application & Live Testing](#6-deployed-streamlit-application--live-testing)
7. [Bonus Challenges (3/3 Completed)](#7-bonus-challenges-33-completed)
8. [Limitations, Future Work & Source-Code Reference](#8-limitations-future-work--source-code-reference)

---

## 1. Problem Definition, Objectives & Dataset

### 1.1 Real-World Problem & Practical Value
Commercial buildings, university campuses, and utility operators face rising electricity costs and grid instability driven by unpredictable hourly demand peaks. **Smart Energy Analytics** transforms raw hourly meter, building metadata, and weather feeds into an actionable, reproducible ML system that helps:
- **Facility Managers:** Forecast building-level electricity usage (`kWh`) and prioritize audits on high-intensity buildings.
- **Energy Operators:** Receive proactive **high-demand peak alerts** with adjustable decision thresholds aligned with operational tolerance.
- **Non-Technical Stakeholders:** Explore insights, upload batch CSVs, and segment buildings interactively without writing code.

### 1.2 Data Source, Licensing & Subset Strategy
- **Source:** [ASHRAE – Great Energy Predictor III (Kaggle)](https://www.kaggle.com/c/ashrae-energy-prediction/data), merging `train.csv` (`20,216,100` rows), `building_metadata.csv` (`1,449` buildings), and `weather_train.csv` (`139,773` hourly weather rows).
- **Access & Licensing Conditions:** Public benchmark dataset governed by **Kaggle Competition Rules** for educational/research use; requires a free Kaggle account to download. No confidential, proprietary, or personally identifiable data is included. Raw CSV files (~679 MB `train.csv`) are excluded from Git via `.gitignore` and documented in `README.md`.
- **Justified Subset (`src/data_prep.py`):** Filtered to electricity (`meter == 0`) across four diverse sites (`site_id ∈ {0, 1, 2, 3}`), yielding **`4,911,000` raw rows** and **`565` buildings** (`26` columns after feature engineering) — far exceeding the minimum requirement of `10,000` rows and `10` columns before cleaning.
  - After cleaning Site 0 outages (`344,577` rows removed) → **`4,566,423` valid rows**.
  - **Clustering profiles (`building_profiles.csv`):** Computed across **all `565` valid buildings** before row subsampling to preserve structural diversity.
  - **Supervised modeling sample (`energy_sample.csv`):** Stratified across `(site_id, primary_use)` to select **`80` diverse buildings**, capped evenly per building (`grp.sample()`) to **`120,000` rows**.

### 1.3 Leak-Free Task Definitions
| Task | Target | Prediction Time & Available Inputs | Leakage Prevention |
| :--- | :--- | :--- | :--- |
| **Regression** | `meter_reading` (kWh) | At/before hour start using building metadata, weather, and calendar features | No lagged/future meter readings used |
| **Classification** | `high_demand` (`1` if ≥ `134.060 kWh`) | Identical pre-outcome inputs | 75th-percentile threshold learned on **dev set only**; `meter_reading` dropped from inputs |
| **Clustering** | Building energy segments (`565` buildings) | Aggregated profiles (`square_feet`, `building_age`, `mean/std/max_consumption`, `weekend_ratio`, `energy_intensity`, `avg_air_temp`, `primary_use`) | **Zero target labels** used; `k` selected by analysis, not class count |

### 1.4 Feature Dictionary
Refer to `README.md` Section 3 for the complete 20-column supervised input schema (expanding to **34 transformed features** after One-Hot Encoding of `site_id` and `primary_use`), units, sources, engineered formulas (`hour_sin/cos`, `month_sin/cos`, `is_weekend`, `is_business_hour`, `building_age`), and excluded raw columns (`floor_count`, `year_built`, `meter`, `building_id`, `timestamp`).

---

## 2. Data Quality Audit & Advanced Preprocessing

### 2.1 Before vs. After Cleaning Audit (`data/processed/prep_audit.json`)
| Audit Item | Before Cleaning | After Cleaning | Action / Domain Cause |
| :--- | ---: | ---: | :--- |
| Rows (Sites 0–3, `meter == 0`) | 4,911,000 | 4,566,423 | Removed `344,577` documented early-2016 Site 0 outage zeros (`< 2016-05-21`) |
| Columns | 26 | 26 | Engineered calendar/cyclical/`building_age` features |
| Buildings | 565 | 565 | All valid buildings retained for clustering |
| Duplicates / Negative Targets | — | 0 / 0 | Verified no duplicate `(building_id, meter, timestamp)` keys or negative loads |
| Site 0 Unit Conversion | kBTU | kWh (`× 0.2931`) | Harmonized Site 0 electricity units with Sites 1–3 |
| Remaining Valid Zeros | — | 14,897 | Retained as genuine zero-load / off-hour readings |

**Top Missing Columns & Causes (cleaned full dataset → modeling sample):**
- `floor_count` (`90.19%` → `91.25%` in sample): Metadata absent at most sites → **excluded**.
- `cloud_coverage` (`41.57%` → `40.92%`): Scheduled / clear-sky station reporting gaps → **median imputed**.
- `building_age` / `year_built` (`37.26%` → `28.75%`): Missing historical construction dates → **median imputed**.
- `precip_depth_1_hr` (`10.25%` → `9.28%`): Unreported dry hours / gauge gaps → **median imputed**.
- `wind_direction` (`3.10%` → `3.34%`), `sea_level_pressure` (`1.24%` → `1.11%`), `dew_temperature` / `air_temperature` / `wind_speed` (`< 0.1%`): Occasional calm winds or sensor dropouts → **median imputed**.

### 2.2 Reproducible Pipeline (`src/preprocessing.py`)
All transformations use scikit-learn's `Pipeline` + `ColumnTransformer` fitted **strictly on training data / inside each CV fold**:
- **Numeric branch:** `SimpleImputer(median/mean)` → optional `StandardScaler` / `MinMaxScaler` / `none`.
- **Categorical branch:** `SimpleImputer(most_frequent)` → `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`.
- **Shared train/serve logic:** `engineer_features()` and `prepare_inference_df()` are reused directly inside `app/app.py` to prevent train/serve skew.

### 2.3 Extended Preprocessing Experiments (`notebooks/02_modeling_diagnostics_and_experiments.ipynb`)

#### Encoding Method Comparison (5-Fold `TimeSeriesSplit` Dev CV)
| Model | Encoding | CV RMSE (mean ± std) | CV R² | CV Time (s) |
| :--- | :--- | ---: | ---: | ---: |
| Linear Regression | **OneHotEncoder** | **107.2314 ± 13.3549** | **0.4955** | 1.263 |
| Linear Regression | OrdinalEncoder | 131.1954 ± 18.8497 | 0.2415 | 1.055 |
| Decision Tree Reg (`d=8`) | OneHotEncoder | 65.7650 ± 22.1912 | 0.7831 | 1.963 |
| Decision Tree Reg (`d=8`) | OrdinalEncoder | 65.6050 ± 24.7991 | 0.7773 | 1.572 |

*Conclusion:* `OneHotEncoder` is essential for nominal features with linear models (`-23.96 kWh` RMSE vs ordinal).

#### Outlier Clipping Strategy (`none` vs. `IQR` vs. `Z-score |z|>3`, Weather Columns, Train-Only)
| Method | CV RMSE (mean ± std) | CV R² |
| :--- | ---: | ---: |
| `none` (retain valid weather) | **107.2314 ± 13.3549** | **0.4955** |
| `zscore_3` | 107.2338 ± 13.3555 | 0.4954 |
| `iqr` (1.5× IQR) | 107.2644 ± 13.3619 | 0.4951 |

*Conclusion:* Valid extreme observations represent real peak weather/demand states; removing/clipping them offers zero gain.

#### Class Imbalance Analysis (Dev: `75.0% / 25.0%`; Test: `78.4% / 21.6%`)
| Model | `class_weight` | CV ROC-AUC | Test Precision | Test Recall | Test F1 | Test Specificity | Test ROC-AUC |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | `none` | 0.8712 | **0.7410** | 0.2531 | 0.3774 | **0.9757** | **0.9042** |
| Logistic Regression | `balanced` | **0.8752** | 0.6370 | **0.6104** | **0.6234** | 0.9044 | 0.8928 |
| Decision Tree (`d=8`) | `none` | **0.9456** | **0.8509** | 0.7807 | **0.8143** | **0.9624** | 0.9494 |
| Decision Tree (`d=8`) | `balanced` | 0.9424 | 0.6572 | **0.8642** | 0.7466 | 0.8761 | **0.9507** |

#### Feature Selection (`VarianceThreshold` + `SelectKBest(f_regression)` + `Lasso`)
| `SelectKBest` k | CV RMSE (mean ± std) | CV R² |
| :---: | ---: | ---: |
| 5 | 118.2818 ± 12.3516 | 0.3876 |
| 10 | 110.2816 ± 12.9853 | 0.4643 |
| 15 | 108.2536 ± 13.3444 | 0.4855 |
| 20 | 106.5028 ± 13.0081 | 0.5032 |
| **25** | **105.9930 ± 13.2617** | **0.5078** |
| all (34) | 107.2314 ± 13.3549 | 0.4955 |

`Lasso(alpha=1.0)` zeroed out **`15 / 34`** transformed features, assigning the largest weights to `primary_use_Utility (+451.99)`, `primary_use_Parking (-227.75)`, `square_feet (+90.91)`, `primary_use_Office (+37.87)`, and `primary_use_Education (+27.68)`.

![Feature Selection](../models/figures/feature_selection.png)
![Before vs After Preprocessing](../models/figures/preprocessing_before_after.png)

---

## 3. Exploratory Data Analysis & Actionable Insights

The executed notebook `notebooks/01_phase1_eda.ipynb` answers **12 analytical questions** using Plotly across **9 chart types** (`line`, `area`, `histogram`, `bar`, `pie`, `box`, `scatter`, `bubble`, and correlation `heatmap`).

**Six Actionable Insights:**
1. **Target large & high-intensity buildings first:** `square_feet` is the dominant linear driver (`r = +0.54`) and top SHAP feature; `Utility`, `Office`, and `Education` buildings lead hourly demand.
2. **Focus demand response on midday & summer peaks:** Average load rises **+23%** from midnight to noon (`98.5 → 121.6 kWh`) and **+35%** from December to August (`93.3 → 125.8 kWh`).
3. **Implement weekend HVAC/lighting setbacks:** Weekdays average **+14.4%** higher consumption than weekends (`113.7` vs `99.5 kWh`).
4. **Monitor meter health proactively:** Site 2 has the highest mean load (`136.8 kWh`), while Site 0 required removing `344,577` early-2016 outage zeros and kBTU→kWh conversion (`×0.2931`).
5. **Drop `floor_count`; impute weather/age inside pipelines:** Over 90% missingness makes `floor_count` unusable, whereas `cloud_coverage`, `building_age`, and `precip_depth_1_hr` are handled cleanly via train-fitted imputation.
6. **Adjust thresholds for seasonal shift:** Cooler Nov–Dec test conditions reduce peak frequency (`21.6%` vs `25.0%` dev), making dev-validated threshold tuning crucial for Logistic Regression recall.

---

## 4. Machine Learning Models, Principles & Diagnostics

### Evaluation Protocol
- **Chronological split:** Oldest 80% (`96,000` rows, `2016-01-01 → 2016-10-27`) = **development set**; newest 20% (`24,000` rows, `2016-10-27 → 2016-12-31`) = **untouched independent test set**.
- **Cross-validation:** 5-fold `TimeSeriesSplit` strictly on development data (`RANDOM_SEED = 42`).

### 4.1 Complete Fair Comparison Tables (Including Disk Sizes)

#### Regression
| Model | CV RMSE (mean ± std) | Test MAE | Test MSE | Test RMSE | Test R² | Train (s) | Infer (s) | Size (KB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Linear Regression | 107.23 ± 13.35 | 56.860 | 7,834.788 | 88.514 | 0.4692 | 0.390 | 0.020 | 5.80 |
| AdaBoost Regressor | 84.02 ± 17.15 | 53.808 | 5,252.633 | 72.475 | 0.6442 | 12.082 | 0.124 | 102.28 |
| Decision Tree Regressor | 63.18 ± 29.47 | 28.329 | 3,210.128 | 56.658 | 0.7825 | 0.809 | 0.030 | 70.65 |
| **XGBoost Regressor (`--monotone` `square_feet`)** | **53.23 ± 22.10** | **23.393** | **2,107.881** | **45.912** | **0.8572** | 0.617 | 0.031 | 689.92 |

#### Classification (Threshold = `0.50`)
| Model | CV ROC-AUC (mean ± std) | Acc | Prec | Rec | F1 | Spec | ROC-AUC | Train (s) | Infer (s) | Size (KB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.8712 ± 0.0333 | 0.8199 | 0.7410 | 0.2531 | 0.3774 | **0.9757** | 0.9042 | 0.541 | 0.022 | 5.82 |
| AdaBoost Classifier | 0.9226 ± 0.0263 | 0.8930 | 0.8497 | 0.6118 | 0.7114 | 0.9703 | 0.9227 | 11.435 | 0.170 | 61.41 |
| Decision Tree Classifier | 0.9456 ± 0.0560 | 0.9232 | 0.8509 | 0.7807 | 0.8143 | 0.9624 | 0.9494 | 0.744 | 0.025 | 31.69 |
| **XGBoost Classifier (Ext.)** | **0.9791 ± 0.0208** | **0.9336** | **0.8903** | **0.7892** | **0.8367** | 0.9733 | **0.9766** | 0.565 | 0.031 | 489.50 |

#### Clustering (`565` Buildings, `k = 4`, Zero Target Labels)
| Method | Silhouette | Davies–Bouldin | Calinski–Harabasz | Train (s) | Iterations | Size (KB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| K-Means (random) | **0.2084** | 1.4498 | 140.60 | 0.0333 | 16 | — |
| **K-Means++** | 0.2068 | **1.4325** | **141.06** | 0.0359 | **8** | 7.43 |
| Hierarchical (Ward) | 0.1868 | 1.5763 | 124.43 | 0.0557 | — | — |

![Model Comparison Overview](../models/figures/model_comparison_overview.png)

### 4.2 Linear Regression Diagnostics (OLS / MSE)
Linear Regression minimizes $\frac{1}{n}\sum (y_i - (\mathbf{w}^\top \mathbf{x}_i + b))^2$ via SVD. On the independent test set, **`3,848 / 24,000`** raw predictions were negative and clipped to `0 kWh`. Error analysis reveals strong **heteroscedasticity** and heavy-tailed residuals, concentrated in `Utility` (`MAE 248.39 kWh`, bias `-100.46`) and `Parking` (`MAE 104.77 kWh`, bias `-88.12`).

![Linear Regression Diagnostics](../models/figures/regression_diagnostics.png)

### 4.3 Logistic Regression, ROC Curves & Threshold Analysis
Comparing ROC and Precision–Recall curves across all 4 classifiers confirms XGBoost dominates at every operating point (`ROC-AUC = 0.9766`), while Logistic Regression still ranks reliably (`ROC-AUC = 0.9042`) once its threshold is moved from `0.50` to the dev-selected `0.35`.

![Classification ROC & PR](../models/figures/classification_roc_pr.png)
![LogReg Confusion Matrices](../models/figures/logreg_confusion_thresholds.png)

### 4.4 Decision Trees: Depth, Pruning & Visualization
Cost-complexity pruning (`ccp_alpha` on `max_depth=12`) proves pruning cuts complexity drastically while improving generalization: `ccp_alpha=0.0` yielded `621` leaves (train `0.9967` vs val `0.9691`, gap `0.0276`), whereas `ccp_alpha=0.0005` reduced the tree to **`64` leaves** (`~9.7×` smaller) with higher val ROC-AUC (`0.9710`, gap `0.0164`).

![Decision Tree Depth & Pruning](../models/figures/decision_tree_depth_pruning.png)
![Representative Decision Tree](../models/figures/decision_tree_representative.png)

### 4.5 AdaBoost Hyperparameter Study (`n_estimators × learning_rate`)
Evaluated on a fixed-seed `25,000`-row dev sub-train slice validated on `19,200` chronological dev-val rows:
- **Classifier (single DT `d=2` baseline = `0.8268`):** Boosting gains steadily with both parameters, peaking at **`lr=1.0, n_estimators=80` (`ROC-AUC = 0.9705`, `+0.1437`)**.
- **Regressor (single DT `d=3` baseline = `102.933 kWh`):** Moderate shrinkage (**`lr=0.1, n_estimators=30` → `87.027 kWh`**) beats the single tree decisively, whereas aggressive boosting (`lr=1.0, n_estimators=80` → `158.504 kWh`) amplifies extreme high-load outliers and degrades error — an important empirical warning for skewed energy targets.

![AdaBoost Hyperparameter Study](../models/figures/adaboost_hyperparam_study.png)

### 4.6 Hierarchical Clustering Dendrogram & Linkage Comparison (`565` Buildings)
| k | Linkage | Silhouette | Davies–Bouldin | Calinski–Harabasz | Cluster Sizes |
| :---: | :--- | ---: | ---: | ---: | :--- |
| 2 | `ward` | 0.6720 | 0.6510 | 158.19 | `{0: 553, 1: 12}` |
| 2 | `complete` | 0.6720 | 0.6510 | 158.19 | `{0: 553, 1: 12}` |
| 2 | `average` | 0.6960 | 0.6864 | 26.56 | `{0: 563, 1: 2}` |
| 2 | `single` | 0.6819 | 0.2235 | 14.71 | `{0: 564, 1: 1}` |
| 4 | **`ward`** | 0.1868 | 1.5763 | **124.43** | **`{0: 294, 1: 72, 2: 187, 3: 12}`** |
| 4 | `complete` | 0.5396 | 1.1273 | 78.68 | `{0: 8, 1: 6, 2: 545, 3: 6}` |
| 4 | `average` | 0.6692 | 0.4932 | 70.64 | `{0: 12, 1: 1, 2: 551, 3: 1}` |
| 4 | `single` | 0.6800 | 0.2055 | 19.35 | `{0: 562, 1: 1, 2: 1, 3: 1}` |

*Interpretation:* `single`, `average`, and `complete` achieve inflated Silhouette scores only through extreme outlier chaining (1–8 buildings isolated). **`ward` linkage** minimizes within-cluster variance and produces actionable groups comparable to **K-Means++ (`k=4`)**:
- **Cluster 0 (135 buildings):** Medium-large `Education`, weekday-driven (`weekend_ratio = 0.742`, mean `130.2 kWh`).
- **Cluster 1 (206 buildings):** Medium-large `Education`, steady schedule (`weekend_ratio = 0.918`, mean `132.9 kWh`).
- **Cluster 2 (208 buildings):** Smaller `Public services` (mean `33,022 sq ft`, `59.1 kWh`).
- **Cluster 3 (16 buildings):** Mega `Office`/high-load facilities (mean `407,254 sq ft`, `1,094.4 kWh`, peak `2,079.6 kWh`).

![Hierarchical Dendrogram](../models/figures/hierarchical_dendrogram.png)
![Linkage Comparison](../models/figures/hierarchical_linkage_comparison.png)
![Clustering Diagnostics](../models/figures/clustering_diagnostics.png)

### 4.7 Mandatory Advanced ML Extension: XGBoost Principles
XGBoost optimizes an additive ensemble with a **second-order Taylor approximation** (gradients + Hessians) and explicit tree regularization $\Omega(f) = \gamma T + \frac{1}{2}\lambda\|\mathbf{w}\|^2$. Combined with native sparsity-aware split finding for missing values and fast histogram tree construction, XGBoost trains **>18× faster than AdaBoost** (`0.617s` reg, `0.565s` clf) and achieves the best score on **every supervised metric**. Additionally, `xgboost_reg` is trained with `--monotone` (`monotone_constraints` = `+1` on `square_feet`), trading only `0.025 R²` (`0.8820 → 0.8572`, RMSE `41.73 → 45.91 kWh`) to eliminate non-monotonic jumps when users vary floor area interactively.

---

## 5. Controlled Experiments (E01–E09) & Extended Studies

Source: `models/experiments_e01_e09.csv` (single factor changed per experiment, `RANDOM_SEED = 42`, 5-fold `TimeSeriesSplit` CV):

| Experiment | Variant | Task | Metric | CV Mean ± Std | Test Value | Key Finding |
| :--- | :--- | :--- | :--- | ---: | ---: | :--- |
| **E01 Missing Values** | `median` vs `mean` | Reg | RMSE | 107.23 vs 107.24 | 88.514 vs 88.505 | Nearly identical |
| **E02 Outliers** | `no_clip` vs `iqr` | Reg | RMSE | 107.23 vs 107.26 | 88.514 vs 88.515 | Weather extremes are informative |
| **E03 Scaling** | `none` / `standard` / `minmax` | Clf | ROC-AUC | `0.8078` / **`0.8712`** / `0.8687` | `0.8356` / `0.9042` / `0.9043` | Unscaled failed to converge (`31.7s`, 1000 iters); `standard` converged in **49 iters (`1.9s`)** |
| **E04 Features** | `original` vs `engineered` | Reg | RMSE | 106.72 vs 107.23 | 89.971 vs **88.514** | Engineered improved Nov–Dec test set |
| **E05 PCA** | `without` vs `PCA(95%)` | Reg | RMSE | **107.23** vs 127.02 | **88.514** vs 110.085 | `34 → 18` PCs lost task-aligned variance |
| **E06 Tuning** | `dt_clf` default vs tuned | Clf | ROC-AUC | 0.9073 → **0.9666** | 0.8748 → **0.9524** | Tuning eliminated severe overfitting |
| **E06 Tuning** | `dt_reg` default vs tuned | Reg | RMSE | 63.04 → **53.40** | 53.157 → **51.895** | Pruning reduced variance |
| **E07 Ensemble** | Single DT vs AdaBoost (`d=3`) | Clf | ROC-AUC | 0.8571 → **0.9479** | 0.8634 → **0.9538** | `+0.0908` CV AUC |
| **E07 Ensemble** | Single DT vs AdaBoost (`d=4`) | Reg | RMSE | 100.29 → **83.32** | 75.767 → **74.495** | `-16.97` CV RMSE |
| **E08 Init (k=4)** | `random` vs `k-means++` (5 seeds) | Clust | iters / Sil | — | 19.2 vs **11.0** iters | K-Means++ converges faster |
| **E09 Clustering** | `k-means++` vs `ward` (`k=4`) | Clust | Sil / CH | — | **0.2068 / 141.06** vs 0.1868 / 124.43 | K-Means++ slightly sharper at `k=4` |

![E01–E09 Summary](../models/figures/experiments_e01_e09_summary.png)

---

## 6. Deployed Streamlit Application & Live Testing

Launch command: `streamlit run app/app.py` (loads saved `.joblib` pipelines with `@st.cache_resource` — **zero retraining on startup**).

### 10 Application Sections
1. **Overview:** Audit KPIs, best model highlights, key findings.
2. **EDA & Data Insights:** Interactive missingness, distribution, hourly, monthly, building-type, and correlation plots.
3. **Energy Prediction (Regression):** Manual form, model selector, live local TreeSHAP explanation.
4. **High Demand (Classification):** Manual form, model selector, probability output, live threshold slider.
5. **Batch CSV Prediction:** Robust upload handling reordered columns, missing optional columns, invalid text strings, and unknown categories + CSV download.
6. **Model Comparison & E01–E09:** Full metrics tables (incl. `model_size_kb`), filterable E01–E09 table, and **embedded Notebook 02 diagnostic plots expander**.
7. **Building Clusters:** `k=2..8` Silhouette/Elbow curves, interactive bubble plot, cluster profile table, **dendrogram/linkage expander**, and **new-building cluster assignment form** (`kmeans_plus_plus.joblib`).
8. **Explainable AI (SHAP):** Global & local high/low explanations.
9. **Robustness Testing:** Interactive corruption severity curves and full degradation table.
10. **Dynamic Decision Threshold:** Dev-selected vs `0.50` table, curve plots, and live threshold explorer with Confusion Matrix.

> **Application Screenshots Placeholder:** Insert screenshots of the running Streamlit sections here before exporting to PDF.

### Automated Verification & Live Demo Samples
- **Test suite:** `python -m unittest discover -s tests -v` (`tests/test_pipeline.py` — 11 tests covering feature engineering, all 4 sample CSVs, fresh end-to-end fit/predict, cluster assignment, leakage guards, and artifact integrity).
- **Sample CSVs (`samples/`):** `valid_sample.csv`, `reordered_missing_unknown_invalid.csv`, `minimal_timestamp_sample.csv`, `empty_sample.csv`.

---

## 7. Bonus Challenges (3/3 Completed)

### Bonus 1 — Explainable AI (SHAP / Exact Native TreeSHAP)
- **Purpose:** Interpret both global drivers and individual predictions of the winning XGBoost models.
- **Implementation (`src/bonus.py`):** Uses `shap.TreeExplainer` when `shap` is installed, with an automatic fallback to XGBoost's built-in exact TreeSHAP (`pred_contribs=True`). Evaluated on `n=500` test rows; integrated live into Streamlit Sections 3, 4, and 8.
- **Evaluation:** Top drivers are **`num__square_feet`** (`mean|SHAP| = 64.17 kWh` reg / `2.81` log-odds clf), **`num__building_age`** (`28.51` / `0.98`), `is_business_hour`, `air_temperature`, and `month`.
- **Limitations:** TreeSHAP assumes feature independence under the interventional/tree-path background; beeswarm/waterfall plots require installing optional `shap` (whose `llvmlite` build stalled locally).

![SHAP Summary](../models/bonus_shap_summary.png)

### Bonus 2 — Robustness Testing
- **Purpose:** Quantify degradation under realistic sensor/input corruption across severity levels.
- **Implementation (`src/bonus.py`):** Injected missing values (`10%/25%/40%`), Gaussian noise (`0.25×/0.5×/1.0× std`), and extreme additive outliers (`+3/+5/+10 std` on 5% of rows) on the independent test set (`40` evaluation rows saved to `models/bonus_robustness.csv`).
- **Evaluation:** Under `+10 std` outliers, `LinearRegression` RMSE explodes (`88.51 → 251.22 kWh`, `Δ = +162.70`), whereas **`XGBoost Regressor`** remains far better bounded (`41.73 → 130.20 kWh`, `Δ = +88.47`). Classification `ROC-AUC` drops only `-0.0287` for XGBoost (`0.9766 → 0.9479`).
- **Limitations:** Synthetic perturbations model independent column corruption rather than correlated multi-sensor outages.

![Robustness Curves](../models/bonus_robustness_curves.png)

### Bonus 3 — Dynamic Decision Threshold
- **Purpose:** Let operators trade Precision vs. Recall for peak-demand alerts without retraining or test-set leakage.
- **Implementation (`src/bonus.py` & `app/app.py` Section 10):** Sweeps thresholds `0.10–0.90`, selects optimal F1 strictly on a chronological **dev-validation split**, and evaluates once on the untouched test set.
- **Evaluation:** For Logistic Regression, dev-selected threshold **`0.35`** lifted independent test F1 from **`0.3774 → 0.5444`** and Recall from **`0.2531 → 0.4479`**. For XGBoost (`0.65`), Precision rose from `0.8903 → 0.9226` (Specificity `0.9825`, F1 `0.8322`).
- **Limitations:** Optimal F1 on warmer Jan–Oct validation may slightly over- or under-shoot during winter months due to seasonal distribution shift.

![Dynamic Threshold Curves](../models/bonus_threshold_curve.png)

---

## 8. Limitations, Future Work & Source-Code Reference

### Current Limitations
- Covers 4 of 16 ASHRAE sites (`0–3`) and electricity (`meter == 0`) only.
- Single-year 2016 data introduces seasonal drift between Jan–Oct dev and Nov–Dec test.
- Unconstrained trees trained on 80 buildings can memorize building sizes (`GroupKFold` unseen-building check); enabling `--monotone` on `square_feet` guarantees physically consistent upward scaling and improved unseen-building RMSE.
- Re-run `python -m src.bonus` after changing model training flags so SHAP/robustness plots reflect the latest `.joblib` artifact.
- External `shap` package plotting is replaced by native exact `xgboost.pred_contribs`.

### Future Work
- Expand to all 16 sites and steam/chilled-water/hot-water meters.
- Add strictly causal lag/rolling consumption features and multi-year validation.
- Add `pytest` GitHub Actions CI, Docker containerization, and cloud deployment.

### Source-Code Reference Map
| Module / File | Responsibility |
| :--- | :--- |
| `src/utils.py` | Paths, `RANDOM_SEED=42`, chronological split, leak-free targets, metrics, 5-fold CV |
| `src/preprocessing.py` | `engineer_features()`, `prepare_inference_df()`, `build_preprocessor()` |
| `src/data_prep.py` | Chunked loading, Site 0 cleaning & unit conversion, audit, building profiles, stratified sample |
| `src/train.py` | Trains & saves all 8 supervised + 3 clustering models + `metrics_summary.json` + `model_size_kb` |
| `src/experiments.py` | Executes controlled experiments E01–E09 |
| `src/bonus.py` | Exact TreeSHAP, Robustness Testing, Dynamic Decision Threshold |
| `notebooks/01_phase1_eda.ipynb` | Executed EDA (12 questions, 9 chart types, 6 actionable insights) |
| `notebooks/02_modeling_diagnostics_and_experiments.ipynb` | Executed diagnostics, extended preprocessing, pruning, AdaBoost grid, dendrogram, linkages, E01–E09 |
| `app/app.py` | 10-section interactive Streamlit web application |
| `tests/test_pipeline.py` | Automated unit & integration test suite |
| `samples/*.csv` | Live demonstration & robustness test CSVs |
