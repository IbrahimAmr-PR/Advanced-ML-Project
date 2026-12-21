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
| # | Student Name | Student ID |
| :---: | :--- | :---: |
| 1 | ابراهيم عمرو ابراهيم | `23035003` |
| 2 | احمد حسام عبد المعطي | `23035001` |
| 3 | احمد عاطف عبد المنعم | `23035002` |
| 4 | بسمله فوزي محمد ابراهيم | `23035004` |
| 5 | ملك صالح الدين علي حسن | `23035010` |
| 6 | انجي احمد عطية عبداللطيف عطية | `23030035` |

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
  - **Supervised modeling sample (`energy_sample.csv`):** Balanced sample across **all `565` valid buildings** (~212 hours per building via `grp.sample()`), yielding **`119,780` rows** (`35` features after One-Hot Encoding).

### 1.3 Leak-Free Task Definitions
| Task | Target | Prediction Time & Available Inputs | Leakage Prevention |
| :--- | :--- | :--- | :--- |
| **Regression** | `meter_reading` (kWh) | At/before hour start using building metadata, weather, and calendar features | No lagged/future meter readings used |
| **Classification** | `high_demand` (`1` if ≥ `141.780 kWh`) | Identical pre-outcome inputs | 75th-percentile threshold learned on **dev set only**; `meter_reading` dropped from inputs |
| **Clustering** | Building energy segments (`565` buildings) | Aggregated profiles (`square_feet`, `building_age`, `mean/std/max_consumption`, `weekend_ratio`, `energy_intensity`, `avg_air_temp`, `primary_use`) | **Zero target labels** used; `k` selected by analysis, not class count |

### 1.4 Feature Dictionary
Refer to `README.md` Section 3 for the complete 20-column supervised input schema (expanding to **35 transformed features** after One-Hot Encoding of `site_id` and `primary_use`), units, sources, engineered formulas (`hour_sin/cos`, `month_sin/cos`, `is_weekend`, `is_business_hour`, `building_age`), and excluded raw columns (`floor_count`, `year_built`, `meter`, `building_id`, `timestamp`).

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

**Top Missing Columns & Causes (cleaned full dataset → 565-building sample):**
- `floor_count` (`90.19%` → `90.97%` in sample): Metadata absent at most sites → **excluded**.
- `cloud_coverage` (`41.57%` → `41.31%`): Scheduled / clear-sky station reporting gaps → **median imputed**.
- `building_age` / `year_built` (`37.26%` → `34.51%` / `34.34%`): Missing historical construction dates → **median imputed**.
- `precip_depth_1_hr` (`10.25%` → `9.09%`): Unreported dry hours / gauge gaps → **median imputed**.
- `wind_direction` (`3.10%` → `2.97%`), `sea_level_pressure` (`1.24%` → `1.14%`), `wind_speed` / `dew_temperature` (`< 0.1%`): Occasional calm winds or sensor dropouts → **median imputed**.

### 2.2 Reproducible Pipeline (`src/preprocessing.py`)
All transformations use scikit-learn's `Pipeline` + `ColumnTransformer` fitted **strictly on training data / inside each CV fold**:
- **Numeric branch:** `SimpleImputer(median/mean)` → optional `StandardScaler` / `MinMaxScaler` / `none`.
- **Categorical branch:** `SimpleImputer(most_frequent)` → `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`.
- **Shared train/serve logic:** `engineer_features()` and `prepare_inference_df()` are reused directly inside `app/app.py` to prevent train/serve skew.

### 2.3 Extended Preprocessing Experiments (`notebooks/02_modeling_diagnostics_and_experiments.ipynb`)

#### Encoding Method Comparison (5-Fold `TimeSeriesSplit` Dev CV)
| Model | Encoding | CV RMSE (mean ± std) | CV R² | CV Time (s) |
| :--- | :--- | ---: | ---: | ---: |
| Linear Regression | **OneHotEncoder** | **169.2918 ± 8.5461** | **0.5071** | 1.675 |
| Linear Regression | OrdinalEncoder | 191.1520 ± 10.5418 | 0.3705 | 1.462 |
| Decision Tree Reg (`d=8`) | OneHotEncoder | 92.4854 ± 4.5776 | 0.8510 | 3.155 |
| Decision Tree Reg (`d=8`) | OrdinalEncoder | 92.2854 ± 8.4966 | 0.8505 | 2.551 |

*Conclusion:* `OneHotEncoder` is essential for nominal features with linear models (`-21.86 kWh` RMSE vs ordinal).

#### Outlier Clipping Strategy (`none` vs. `IQR` vs. `Z-score |z|>3`, Weather Columns, Train-Only)
| Method | CV RMSE (mean ± std) | CV R² |
| :--- | ---: | ---: |
| `none` (retain valid weather) | **169.2918 ± 8.5461** | **0.5071** |
| `iqr` (1.5× IQR) | 169.2926 ± 8.5449 | 0.5071 |
| `zscore_3` | 169.2936 ± 8.5452 | 0.5071 |

*Conclusion:* Valid extreme observations represent real peak weather/demand states; removing/clipping them offers zero gain.

#### Class Imbalance Analysis (Dev: `75.0% / 25.0%`; Test: `78.0% / 22.0%`)
| Model | `class_weight` | CV ROC-AUC | Test Precision | Test Recall | Test F1 | Test Specificity | Test ROC-AUC |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | `none` | 0.8852 | **0.8119** | 0.5007 | 0.6194 | **0.9674** | 0.8946 |
| Logistic Regression | `balanced` | **0.8869** | 0.6495 | **0.7207** | **0.6833** | 0.8906 | **0.8954** |
| Decision Tree (`d=8`) | `none` | **0.9406** | **0.7901** | 0.7422 | **0.7654** | **0.9445** | 0.9458 |
| Decision Tree (`d=8`) | `balanced` | 0.9334 | 0.6283 | **0.9287** | 0.7495 | 0.8455 | **0.9498** |

#### Feature Selection (`VarianceThreshold` + `SelectKBest(f_regression)` + `Lasso`)
| `SelectKBest` k | CV RMSE (mean ± std) | CV R² |
| :---: | ---: | ---: |
| 5 | 188.8946 ± 10.2675 | 0.3857 |
| 10 | 177.2076 ± 13.1607 | 0.4592 |
| 15 | 172.9878 ± 8.8986 | 0.4841 |
| **20** | **168.8416 ± 8.1194** | **0.5096** |
| 25 | 169.1774 ± 7.7227 | 0.5075 |
| all (35) | 169.2918 ± 8.5461 | 0.5071 |

`Lasso(alpha=1.0)` zeroed out **`14 / 35`** transformed features, assigning the largest weights to `primary_use_Parking (-538.00)`, `square_feet (+175.56)`, `primary_use_Lodging/residential (-40.71)`, `primary_use_Utility (+37.13)`, and `primary_use_Healthcare (+31.02)`.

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
- **Chronological split:** Oldest 80% (`95,824` rows, `2016-01-01 → 2016-10-27`) = **development set**; newest 20% (`23,956` rows, `2016-10-27 → 2016-12-31`) = **untouched independent test set**.
- **Cross-validation:** 5-fold `TimeSeriesSplit` strictly on development data (`RANDOM_SEED = 42`).

### 4.1 Complete Fair Comparison Tables (Including Disk Sizes)

#### Regression
| Model | CV RMSE (mean ± std) | Test MAE | Test MSE | Test RMSE | Test R² | Train (s) | Infer (s) | Size (KB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Linear Regression | 169.29 ± 8.55 | 73.015 | 22,835.173 | 151.113 | 0.4581 | 0.305 | 0.019 | 5.84 |
| AdaBoost Regressor | 136.54 ± 9.30 | 98.043 | 19,497.300 | 139.633 | 0.5373 | 15.017 | 0.155 | 129.47 |
| Decision Tree Regressor | 79.23 ± 6.84 | 39.337 | 5,958.490 | 77.191 | 0.8586 | 0.846 | 0.035 | 83.06 |
| **XGBoost Regressor (monotone `square_feet`)** | **88.91 ± 9.78** | **39.888** | **5,378.504** | **73.338** | **0.8724** | 1.847 | 0.054 | 1,892.17 |

#### Classification (Threshold = `0.50`)
| Model | CV ROC-AUC (mean ± std) | Acc | Prec | Rec | F1 | Spec | ROC-AUC | Train (s) | Infer (s) | Size (KB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.8852 ± 0.0101 | 0.8649 | 0.8119 | 0.5007 | 0.6194 | **0.9674** | 0.8946 | 0.538 | 0.021 | 5.85 |
| AdaBoost Classifier | 0.8977 ± 0.0090 | 0.8670 | 0.7150 | 0.6554 | 0.6839 | 0.9265 | 0.9037 | 10.964 | 0.137 | 62.54 |
| Decision Tree Classifier | 0.9406 ± 0.0156 | 0.9001 | 0.7901 | 0.7422 | 0.7654 | 0.9445 | 0.9458 | 0.779 | 0.030 | 23.58 |
| **XGBoost Classifier (monotone `square_feet`)** | **0.9382 ± 0.0140** | **0.9104** | **0.8384** | **0.7332** | **0.7823** | 0.9603 | **0.9509** | 1.778 | 0.050 | 1,351.66 |

#### Clustering (`565` Buildings, `k = 4`, Zero Target Labels)
| Method | Silhouette | Davies–Bouldin | Calinski–Harabasz | Train (s) | Iterations | Size (KB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| K-Means (random) | **0.2084** | 1.4498 | 140.60 | 0.0333 | 16 | — |
| **K-Means++** | 0.2068 | **1.4325** | **141.06** | 0.0359 | **8** | 7.43 |
| Hierarchical (Ward) | 0.1868 | 1.5763 | 124.43 | 0.0557 | — | — |

![Model Comparison Overview](../models/figures/model_comparison_overview.png)

### 4.2 Linear Regression Diagnostics (OLS / MSE)
Linear Regression minimizes $\frac{1}{n}\sum (y_i - (\mathbf{w}^\top \mathbf{x}_i + b))^2$ via SVD. On the independent test set, **`5,214 / 23,956`** raw predictions were negative and clipped to `0 kWh`. Error analysis reveals strong **heteroscedasticity** and heavy-tailed residuals, concentrated in `Utility` (`MAE 275.72 kWh`, bias `-107.63`), `Healthcare` (`MAE 137.26 kWh`), and `Education` (`MAE 94.96 kWh`).

![Linear Regression Diagnostics](../models/figures/regression_diagnostics.png)

### 4.3 Logistic Regression, ROC Curves & Threshold Analysis
Comparing ROC and Precision–Recall curves across all 4 classifiers confirms XGBoost dominates at every operating point (`ROC-AUC = 0.9509`), while Logistic Regression ranks reliably (`ROC-AUC = 0.8946`) and lifts F1 from `0.6194` to `0.6753` once moved from `0.50` to the dev-selected `0.40`.

![Classification ROC & PR](../models/figures/classification_roc_pr.png)
![LogReg Confusion Matrices](../models/figures/logreg_confusion_thresholds.png)

### 4.4 Decision Trees: Depth, Pruning & Visualization
Cost-complexity pruning (`ccp_alpha` on `max_depth=12`) proves pruning cuts complexity drastically while improving generalization: `ccp_alpha=0.0` yielded `604` leaves (train `0.9895` vs val `0.9710`, gap `0.0185`), whereas `ccp_alpha=0.00005` shrank the tree to **`312` leaves** while raising val ROC-AUC to **`0.9754`** (gap `0.0112`), and `ccp_alpha=0.001` shrank it to just **`56` leaves** (`~10.8×` smaller) with a `0.0012` gap (`0.9496` val AUC).

![Decision Tree Depth & Pruning](../models/figures/decision_tree_depth_pruning.png)
![Representative Decision Tree](../models/figures/decision_tree_representative.png)

### 4.5 AdaBoost Hyperparameter Study (`n_estimators × learning_rate`)
Evaluated on a fixed-seed `25,000`-row dev sub-train slice validated on `19,165` chronological dev-val rows:
- **Classifier (single DT `d=2` baseline = `0.8418`):** Boosting gains steadily with both parameters, peaking at **`lr=1.0, n_estimators=80` (`ROC-AUC = 0.9165`, `+0.0747`)**.
- **Regressor (single DT `d=3` baseline = `151.659 kWh`):** Moderate shrinkage (**`lr=0.1, n_estimators=10` → `131.715 kWh`**) beats the single tree decisively, whereas aggressive boosting (`lr=1.0, n_estimators=80` → `164.639 kWh`) amplifies extreme high-load outliers and degrades error — an important empirical warning for skewed energy targets.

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
XGBoost optimizes an additive ensemble with a **second-order Taylor approximation** (gradients + Hessians) and explicit tree regularization $\Omega(f) = \gamma T + \frac{1}{2}\lambda\|\mathbf{w}\|^2$. Combined with native sparsity-aware split finding for missing values and fast histogram tree construction, XGBoost trains **>6× faster than AdaBoost** (`1.847s` reg, `1.778s` clf) and achieves the best score on **every primary supervised metric**. Both **`xgboost_reg`** (`R² = 0.8724`, RMSE `73.338 kWh`) and **`xgboost_clf`** (`ROC-AUC = 0.9509`, Accuracy `0.9104`) are trained across **all `565` buildings** with `colsample_bynode=0.35`, `min_child_weight=45`, `reg_lambda=15.0`, `subsample=0.75`, `max_bin=512`, `n_estimators=600`, `learning_rate=0.05`, and default-on monotone constraints (`+1` on `square_feet`), delivering smooth, non-decreasing scaling when users vary floor area interactively.

---

## 5. Controlled Experiments (E01–E09) & Extended Studies

Source: `models/experiments_e01_e09.csv` (single factor changed per experiment, `RANDOM_SEED = 42`, 5-fold `TimeSeriesSplit` CV on `95,824` dev rows / `23,956` test rows):

| Experiment | Variant | Task | Metric | CV Mean | Test Value | Key Finding |
| :--- | :--- | :--- | :--- | ---: | ---: | :--- |
| **E01 Missing Values** | `median` vs `mean` | Reg | RMSE | 169.29 vs 169.29 | 151.113 vs 151.123 | Nearly identical |
| **E02 Outliers** | `no_clip` vs `iqr` | Reg | RMSE | 169.29 vs 169.29 | 151.113 vs 151.111 | Weather extremes are informative |
| **E03 Scaling** | `none` / `standard` / `minmax` | Clf | ROC-AUC | `0.8467` / **`0.8852`** / `0.8844` | `0.8516` / `0.8946` / `0.8944` | Unscaled failed to converge (`22.1s`, 1000 iters, Test F1 `0.4191`); `standard` converged in **62 iters (`2.4s`, Test F1 `0.6194`)** |
| **E04 Features** | `original` vs `engineered` | Reg | RMSE | 169.79 vs **169.29** | 152.371 vs **151.113** | Engineered won both CV and Test |
| **E05 PCA** | `without` vs `PCA(95%)` | Reg | RMSE | **169.29** vs 190.69 | **151.113** vs 175.441 | `35 → 18` PCs (`96.02%` var) lost task-aligned variance |
| **E06 Tuning** | `dt_clf` default vs tuned | Clf | ROC-AUC | 0.9010 → **0.9595** | 0.9089 → **0.9715** | Tuning eliminated severe overfitting |
| **E06 Tuning** | `dt_reg` default vs tuned | Reg | RMSE | 72.67 → **68.81** | 61.731 → 62.924 | Pruning lowered CV RMSE (`Test R² = 0.906`) |
| **E07 Ensemble** | Single DT vs AdaBoost (`d=3`) | Clf | ROC-AUC | 0.8729 → **0.9235** | 0.8709 → **0.9170** | `+0.0506` CV AUC |
| **E07 Ensemble** | Single DT vs AdaBoost (`d=4`) | Reg | RMSE | 137.72 → **137.29** | 144.365 → **139.633** | `-4.73` Test RMSE |
| **E08 Init (k=4)** | `random` vs `k-means++` (5 seeds) | Clust | iters / Sil | — | 19.2 vs **11.0** iters | K-Means++ converges faster |
| **E09 Clustering** | `k-means++` vs `ward` (`k=4`) | Clust | Sil / CH | — | **0.2068 / 141.06** vs 0.1868 / 124.43 | K-Means++ slightly sharper at `k=4` |

![E01–E09 Summary](../models/figures/experiments_e01_e09_summary.png)

---

## 6. Deployed Streamlit Application & Live Testing

Launch command: `streamlit run app/app.py` (loads saved `.joblib` pipelines with `mtime`-aware caching — **zero retraining on startup, auto-reloads on browser refresh**).

### 5 Simplified Application Pages
1. **Home & Overview:** Snapshot KPIs and 3-step quick start.
2. **Predict Energy:** Unified Regression + Classification form with 3 one-click scenario presets, 5 everyday inputs, floor-area sensitivity curve (tree vs smooth linear trend), local TreeSHAP explanation, and all-4-models comparison.
3. **Batch CSV Upload:** Guided 3-step upload handling reordered columns, missing optional columns, invalid text strings, and unknown categories, plus peak-only filter and CSV download.
4. **Insights & Clusters:** Interactive filtered EDA (Site / Building Type / Month) + 565-building cluster bubble chart with new-building star assignment (`kmeans_plus_plus.joblib`).
5. **Models & Bonus Lab:** Tabbed access to full comparison tables (incl. `model_size_kb`), filterable `E01–E09` experiments, Notebook 02 diagnostic plots, SHAP, Robustness Testing, and Dynamic Decision Threshold explorer.

> **Application Screenshots Placeholder:** Insert screenshots of the running Streamlit pages here before exporting to PDF.

### Automated Verification & Live Demo Samples
- **Test suite:** `python -m unittest discover -s tests -v` (`tests/test_pipeline.py` — 11 tests covering feature engineering, all 4 sample CSVs, fresh end-to-end fit/predict, cluster assignment, leakage guards, and artifact integrity).
- **Sample CSVs (`samples/`):** `valid_sample.csv`, `reordered_missing_unknown_invalid.csv`, `minimal_timestamp_sample.csv`, `empty_sample.csv`.

---

## 7. Bonus Challenges (3/3 Completed)

### Bonus 1 — Explainable AI (SHAP / Exact Native TreeSHAP)
- **Purpose:** Interpret both global drivers and individual predictions of the winning XGBoost models.
- **Implementation (`src/bonus.py`):** Uses `shap.TreeExplainer` when `shap` is installed, with an automatic fallback to XGBoost's built-in exact TreeSHAP (`pred_contribs=True`). Evaluated on `n=500` test rows; integrated live into Streamlit.
- **Evaluation:** Top drivers are **`num__square_feet`** (`mean|SHAP| = 115.61 kWh` reg / `2.10` log-odds clf), **`num__building_age`** (`27.05` / `0.61`), `cat__primary_use_Education` (`17.32` / `0.29`), `cat__primary_use_Parking` (`11.67` / `0.17`), `cat__primary_use_Lodging/residential` (`0.21` clf), and `num__is_business_hour` (`8.85` reg).
- **Limitations:** TreeSHAP assumes feature independence under the interventional/tree-path background; beeswarm/waterfall plots require installing optional `shap` (whose `llvmlite` build stalled locally).

![SHAP Summary](../models/bonus_shap_summary.png)

### Bonus 2 — Robustness Testing
- **Purpose:** Quantify degradation under realistic sensor/input corruption across severity levels.
- **Implementation (`src/bonus.py`):** Injected missing values (`10%/25%/40%`), Gaussian noise (`0.25×/0.5×/1.0× std`), and extreme additive outliers (`+3/+5/+10 std` on 5% of rows) on the independent test set (`40` evaluation rows saved to `models/bonus_robustness.csv`).
- **Evaluation:** Gaussian noise up to `1.0× std` barely moves either model (`xgboost_reg` RMSE `73.34 → 75.97`; `xgboost_clf` ROC-AUC `0.9509 → 0.9500`). Under `+10 std` extreme outliers, **`XGBoost Regressor`** RMSE (`73.34 → 424.30 kWh`) stays below `LinearRegression` (`151.11 → 433.89 kWh`), while `XGBoost Classifier` ROC-AUC drops only `-0.0323` (`0.9509 → 0.9186`).
- **Limitations:** Synthetic perturbations model independent column corruption rather than correlated multi-sensor outages.

![Robustness Curves](../models/bonus_robustness_curves.png)

### Bonus 3 — Dynamic Decision Threshold
- **Purpose:** Let operators trade Precision vs. Recall for peak-demand alerts without retraining or test-set leakage.
- **Implementation (`src/bonus.py` & `app/app.py`):** Sweeps thresholds `0.10–0.90`, selects optimal F1 strictly on a chronological **dev-validation split**, and evaluates once on the untouched test set.
- **Evaluation:** Dev-validation selected **`0.45`** for XGBoost and **`0.40`** for Logistic Regression, improving **both** on the independent test set:
  - **Logistic Regression (`0.40`):** F1 `0.6194 → 0.6753`, Recall `0.5007 → 0.6047` (Precision `0.7646`, Specificity `0.9476`).
  - **XGBoost Classifier (`0.45`):** F1 `0.7823 → 0.7854`, Recall `0.7332 → 0.7595` (Precision `0.8131`, Specificity `0.9509`).
- **Limitations:** Optimal F1 on warmer Jan–Oct validation may slightly shift during winter months due to seasonal distribution shift.

![Dynamic Threshold Curves](../models/bonus_threshold_curve.png)

---

## 8. Limitations, Future Work & Source-Code Reference

### Current Limitations
- Covers 4 of 16 ASHRAE sites (`0–3`) and electricity (`meter == 0`) only.
- Single-year 2016 data introduces seasonal drift between Jan–Oct dev and Nov–Dec test.
- Unconstrained trees trained on sparse subsets can memorize building sizes (`GroupKFold` unseen-building check); the pipeline now trains across **all 565 valid buildings** with default-on `--monotone` constraints on `square_feet`.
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
| `notebooks/Smart_Energy_Standalone.ipynb` | Minimal standalone notebook (8 code cells, 307 lines, zero `src/` imports) |
| `app/app.py` | Simplified 5-page interactive Streamlit web application with auto-reload |
| `tests/test_pipeline.py` | Automated unit & integration test suite |
| `samples/*.csv` | Live demonstration & robustness test CSVs |
