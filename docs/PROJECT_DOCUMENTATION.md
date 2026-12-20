# توثيق مبسّط لمشروع Smart Energy Analytics

توثيق سهل ومختصر يشرح فكرة المشروع، البيانات، الخطوات، النتائج، وكيف تشغّله وتناقشه بثقة.

---

## 1. فكرة المشروع إيه؟
نظام **Machine Learning** متكامل بيتوقع استهلاك الكهرباء في المباني، وبيكتشف ساعات الذروة (الاستهلاك العالي)، وبيقسّم المباني لمجموعات متشابهة حسب نمط استهلاكها.

المشروع مبني على داتاسيت حقيقية من Kaggle اسمها **ASHRAE Great Energy Predictor III**.

**المهام الثلاثة في المشروع:**
1. **Regression (تنبؤ رقمي):** يتوقع استهلاك الكهرباء في الساعة بوحدة **kWh**.
2. **Classification (تصنيف):** يحدد هل الساعة دي **High Demand (ذروة)** ولا **Normal Demand**.
3. **Clustering (تجميع بدون Labels):** يقسم المباني لمجموعات حسب نمط الاستهلاك.

---

## 2. هيكل المشروع (كل ملف وظيفته إيه؟)
```text
smart-energy-ml/
├── app/app.py                     # واجهة Streamlit فيها 10 صفحات تفاعلية
├── data/
│   ├── raw/                       # ملفات Kaggle الأصلية (train, building_metadata, weather_train)
│   └── processed/                 # الداتا المنظّفة وملف البروفايلات وملف الـ audit
├── docs/
│   ├── report_outline.md          # هيكل التقرير الفني
│   └── PROJECT_DOCUMENTATION.md   # الملف ده (شرح مبسّط للمشروع)
├── models/                        # الموديلات المتدرّبة (.joblib) + ملفات النتائج والرسوم
├── notebooks/
│   └── 01_phase1_eda.ipynb        # التحليل الاستكشافي (12 سؤال + 9 أنواع رسوم + 6 insights)
├── src/
│   ├── utils.py                   # ثوابت ومسارات، تقسيم زمني، حساب Metrics، و 5-Fold CV
│   ├── preprocessing.py           # تجهيز الـ Features، التحقق من CSV، و Pipeline ثابت
│   ├── data_prep.py               # دمج الداتا، تنظيف Site 0، وأخذ عينة متوازنة
│   ├── train.py                   # تدريب كل الموديلات وحفظها في models/
│   ├── experiments.py             # التجارب الـ 9 (E01–E09)
│   └── bonus.py                   # الـ 3 Bonus (SHAP، Robustness، Dynamic Threshold)
├── requirements.txt
└── README.md
```

---

## 3. البيانات وتنظيفها (باختصار)
- الداتا الأصلية فيها **20,216,100** صف.
- أخدنا كهرباء (`meter == 0`) للمواقع **0–3** → **4,911,000** صف لـ **565 مبنى**.
- **تنظيف مهم جدًا (Site 0):**
  - شلنا **344,577** قراءة صفرية وهمية ناتجة عن عطل العدادات في أوائل 2016 (قبل `2016-05-21`).
  - حوّلنا قراءات Site 0 من **kBTU** إلى **kWh** (`× 0.2931`) عشان كل المواقع تبقى بنفس الوحدة.
- **عينة التدريب:** **120,000** صف لـ **80 مبنى** موزّعين على الـ 4 مواقع و12 نوع مبنى وكل الـ 12 شهر.
- **بروفايلات الـ Clustering:** اتحسبت من **كل الـ 565 مبنى** عشان التجميع يبقى دقيق ومتنوع.
- **التقسيم بدون Data Leakage:**
  - أول **80%** زمنيًا (`96,000` صف) = **Development Set** (اتعمل عليها **5-fold TimeSeriesSplit CV**).
  - آخر **20%** زمنيًا (`24,000` صف) = **Test Set مستقلة** للتقييم النهائي فقط.
  - حد الذروة (`134.06 kWh`) اتحسب من الـ **Train فقط** (75th percentile).

---

## 4. أهم النتائج

### أ) Regression (أقل RMSE وأعلى R² هو الأفضل)
| الموديل | CV RMSE | Test RMSE | Test R² |
| :--- | ---: | ---: | ---: |
| Linear Regression | 107.23 ± 13.35 | 88.514 | 0.4692 |
| AdaBoost Regressor | 83.52 ± 17.02 | 70.339 | 0.6648 |
| Decision Tree Regressor | 63.34 ± 29.41 | 56.687 | 0.7823 |
| **XGBoost Regressor** | **49.81 ± 24.62** | **41.728** | **0.8820** |

### ب) Classification (عند threshold = 0.50)
| الموديل | CV ROC-AUC | Test Accuracy | Test F1 | Test Recall | Test ROC-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.8712 ± 0.0333 | 0.8199 | 0.3774 | 0.2531 | 0.9042 |
| AdaBoost Classifier | 0.9226 ± 0.0263 | 0.8930 | 0.7114 | 0.6118 | 0.9227 |
| Decision Tree Classifier | 0.9440 ± 0.0553 | 0.9289 | 0.8261 | 0.7832 | 0.9500 |
| **XGBoost Classifier** | **0.9791 ± 0.0208** | **0.9336** | **0.8367** | **0.7892** | **0.9766** |

### ج) Clustering (565 مبنى، بدون Labels، k = 4)
| الطريقة | Silhouette | Davies–Bouldin | Calinski–Harabasz | Iterations |
| :--- | ---: | ---: | ---: | ---: |
| K-Means (random) | 0.2084 | 1.4498 | 140.60 | 16 |
| **K-Means++** | 0.2068 | **1.4325** | **141.06** | **8** |
| Hierarchical (Ward) | 0.1868 | 1.5763 | 124.43 | — |

> **ملاحظة ذكية للمناقشة:** `k=2` بيدي Silhouette أعلى (`0.5649` / `0.6720`) لأنه بيفصل المباني الضخمة جدًا كـ outliers عن باقي المباني، بينما `k=4` بيقسم المباني لشرائح تشغيلية أكثر فائدة للإدارة.

---

## 5. ملخص التجارب (E01–E09)
- **E01 (Missing Values):** Median و Mean قريبين جدًا (`107.23` vs `107.24` CV RMSE).
- **E02 (Outliers):** قصّ قيم الطقس بـ IQR زوّد الخطأ بشكل بسيط جدًا (`107.23 → 107.26`).
- **E03 (Scaling):** **أهم تجربة!** بدون Scaling موديل Logistic Regression ماوصلش للحل (`31.7s`, AUC `0.8078`). مع `StandardScaler` خلص في **49 خطوة (`1.9s`)** والـ AUC طلع **`0.8712`**.
- **E04 (Features):** الـ engineered features فادت الـ Test set (`88.51` vs `89.97`) لكن كانت أعلى بسيط على الـ CV لـ Linear Regression بسبب تداخل الـ features الدورية.
- **E05 (PCA):** قللت الأعمدة من `34 → 18` (95.65% variance) لكن زودت الـ RMSE (`107.23 → 127.02`).
- **E06 (Tuning):** ضبط الـ Decision Tree بـ `RandomizedSearchCV` قلل الـ overfitting بشكل ضخم (Classification AUC: `0.9073 → 0.9666`، Regression RMSE: `63.04 → 53.40`).
- **E07 (Ensemble):** بنفس عمق الشجرة، **AdaBoost** كسب الـ Decision Tree المفرد في المهمتين (`+0.0908` AUC في التصنيف، و`-16.97` RMSE في الانحدار).
- **E08 & E09 (Clustering):** `k-means++` بيتقارب في خطوات أقل من `random` (`11` مقابل `19`).

---

## 6. المميزات الإضافية (الـ 3 Bonus)
1. **SHAP Explainable AI:** يوضح أكتر عوامل بتأثر في توقعات XGBoost (أهم عامل: **`square_feet`**) على مستوى الداتا كلها وعلى مستوى كل توقع فردي. *(شغال تلقائيًا عبر TreeSHAP المدمج في XGBoost).*
2. **Robustness Testing:** اختبرنا الموديلات تحت قيم مفقودة، Noise، و Outliers قوية. الخطأ بتاع Linear Regression انفجر مع الـ outliers (`88.5 → 251.2`) بينما XGBoost اتحكم فيه أحسن بكتير (`41.7 → 130.2`).
3. **Dynamic Decision Threshold:** اخترنا أحسن Threshold على **Validation split من الـ dev فقط** (بدون لمس الـ Test). لما نزلنا الـ threshold لـ Logistic Regression من `0.50` إلى **`0.35`**، الـ F1 على الـ Test طلع من **`0.3774 → 0.5444`** والـ Recall من **`0.2531 → 0.4479`**.

---

## 7. إزاي تشغّل المشروع؟
```powershell
cd smart-energy-ml
streamlit run app/app.py
```
الواجهة بتفتح وفيها **10 صفحات**: Overview، EDA، Regression، Classification، Batch CSV، Model Comparison & E01–E09، Building Clusters، SHAP، Robustness Testing، و Dynamic Decision Threshold.
*(التطبيق لا يعيد التدريب عند الفتح — بيحمّل الموديلات الجاهزة من `models/` فورًا).*

---

## 8. لو اتسألت في المناقشة: ليه عملنا كذا؟
- **ليه تقسيم زمني مش عشوائي؟** عشان بيانات الكهرباء Time-Series، فلو قسمنا عشوائي الموديل هيتعلم من المستقبل (Data Leakage).
- **ليه حسبنا حد الذروة من الـ Train بس؟** عشان مانسرّبش معلومات من الـ Test لتعريف الـ target.
- **ليه XGBoost كسب؟** لأنه بيتعامل كويس مع العلاقات غير الخطية، الـ missing values، والـ outliers، وبيتعلم بسرعة.
- **ليه Logistic Regression الـ Recall بتاعته كانت ضعيفة؟** لأن الشتاء (نوفمبر–ديسمبر) فيه ذروة أقل من الصيف، فـ threshold `0.50` كان متحفظ زيادة — وده اللي حلّه Bonus 3.
