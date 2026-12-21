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
├── app/app.py                     # واجهة Streamlit مبسّطة من 5 صفحات تفاعلية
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
- **عينة التدريب:** **119,780** صف موزّعين بالتساوي على **كل الـ 565 مبنى** (~212 ساعة لكل مبنى، `35` ميزة بعد One-Hot Encoding).
- **بروفايلات الـ Clustering:** اتحسبت من **كل الـ 565 مبنى** عشان التجميع يبقى دقيق ومتنوع.
- **التقسيم بدون Data Leakage:**
  - أول **80%** زمنيًا (`95,824` صف) = **Development Set** (اتعمل عليها **5-fold TimeSeriesSplit CV**).
  - آخر **20%** زمنيًا (`23,956` صف) = **Test Set مستقلة** للتقييم النهائي فقط.
  - حد الذروة (`141.78 kWh`) اتحسب من الـ **Train فقط** (75th percentile).

---

## 4. أهم النتائج

### أ) Regression (أقل RMSE وأعلى R² هو الأفضل)
| الموديل | CV RMSE | Test RMSE | Test R² |
| :--- | ---: | ---: | ---: |
| Linear Regression | 169.29 ± 8.55 | 151.113 | 0.4581 |
| AdaBoost Regressor | 136.54 ± 9.30 | 139.633 | 0.5373 |
| Decision Tree Regressor | 79.23 ± 6.84 | 77.191 | 0.8586 |
| **XGBoost Regressor (monotone)** | **82.20 ± 6.52** | **72.571** | **0.8750** |

### ب) Classification (عند threshold = 0.50)
| الموديل | CV ROC-AUC | Test Accuracy | Test F1 | Test Recall | Test ROC-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.8852 ± 0.0101 | 0.8649 | 0.6194 | 0.5007 | 0.8946 |
| AdaBoost Classifier | 0.8977 ± 0.0090 | 0.8670 | 0.6839 | 0.6554 | 0.9037 |
| Decision Tree Classifier | 0.9406 ± 0.0156 | 0.9001 | 0.7654 | 0.7422 | 0.9458 |
| **XGBoost Classifier (monotone)** | **0.9454 ± 0.0107** | **0.9142** | **0.7906** | **0.7378** | **0.9550** |

### ج) Clustering (565 مبنى، بدون Labels، k = 4)
| الطريقة | Silhouette | Davies–Bouldin | Calinski–Harabasz | Iterations |
| :--- | ---: | ---: | ---: | ---: |
| K-Means (random) | 0.2084 | 1.4498 | 140.60 | 16 |
| **K-Means++** | 0.2068 | **1.4325** | **141.06** | **8** |
| Hierarchical (Ward) | 0.1868 | 1.5763 | 124.43 | — |

> **ملاحظة ذكية للمناقشة:** `k=2` بيدي Silhouette أعلى (`0.5649` / `0.6720`) لأنه بيفصل المباني الضخمة جدًا كـ outliers عن باقي المباني، بينما `k=4` بيقسم المباني لشرائح تشغيلية أكثر فائدة للإدارة.

---

## 5. ملخص التجارب (E01–E09)
- **E01 (Missing Values):** Median و Mean قريبين جدًا (`169.29` vs `169.29` CV RMSE).
- **E02 (Outliers):** قصّ قيم الطقس بـ IQR متطابق تقريبًا مع بدون قصّ (`169.29`).
- **E03 (Scaling):** **أهم تجربة!** بدون Scaling موديل Logistic Regression ماوصلش للحل (`22.1s`, AUC `0.8467`, Test F1 `0.4191`). مع `StandardScaler` خلص في **62 خطوة (`2.4s`)** والـ CV AUC طلع **`0.8852`** وTest F1 **`0.6194`**.
- **E04 (Features):** الـ engineered features كسبت في الـ CV والـ Test معًا (`169.29` vs `169.79` CV، و`151.11` vs `152.37` Test).
- **E05 (PCA):** قللت الأعمدة من `35 → 18` (96.02% variance) لكن زودت الـ RMSE (`169.29 → 190.69`).
- **E06 (Tuning):** ضبط الـ Decision Tree بـ `RandomizedSearchCV` قلل الـ overfitting بوضوح (`dt_clf` Test AUC: `0.9089 → 0.9715`، `dt_reg` CV RMSE: `72.67 → 68.81`، Test `R² = 0.906`).
- **E07 (Ensemble):** بنفس عمق الشجرة، **AdaBoost** كسب الـ Decision Tree المفرد في المهمتين (`+0.0506` AUC في التصنيف، و`144.37 → 139.63` Test RMSE في الانحدار).
- **E08 & E09 (Clustering):** `k-means++` بيتقارب في خطوات أقل من `random` (`11` مقابل `19`).

---

## 6. المميزات الإضافية (الـ 3 Bonus)
1. **SHAP Explainable AI:** يوضح أكتر عوامل بتأثر في توقعات XGBoost (أهم عامل: **`square_feet`**) على مستوى الداتا كلها وعلى مستوى كل توقع فردي. *(شغال تلقائيًا عبر TreeSHAP المدمج في XGBoost).*
2. **Robustness Testing:** اختبرنا الموديلات تحت قيم مفقودة، Noise، و Outliers قوية. الخطأ بتاع Linear Regression وصل **`433.89`** مع الـ outliers بينما XGBoost اتحكم فيه أحسن (`394.35`) وROC-AUC للـ Classifier نزل `0.0328` فقط.
3. **Dynamic Decision Threshold:** اخترنا أحسن Threshold على **Validation split من الـ dev فقط** (بدون لمس الـ Test). عند **`0.40`**، الـ F1 على الـ Test تحسّن للموديلين (`Logistic Regression`: `0.6194 → 0.6753` وRecall `0.5007 → 0.6047`؛ `XGBoost`: `0.7906 → 0.7910` وRecall `0.7378 → 0.7939`).

---

## 7. إزاي تشغّل المشروع؟
```powershell
cd smart-energy-ml
streamlit run app/app.py
```
الواجهة بتفتح بـ **5 صفحات مبسّطة**: Home & Overview، Predict Energy، Batch CSV Upload، Insights & Clusters، وModels & Bonus Lab.
*(التطبيق لا يعيد التدريب عند الفتح — بيحمّل الموديلات الجاهزة من `models/` فورًا وبيعمل Auto-reload لو اتحدثت).*

---

## 8. لو اتسألت في المناقشة: ليه عملنا كذا؟
- **ليه تقسيم زمني مش عشوائي؟** عشان بيانات الكهرباء Time-Series، فلو قسمنا عشوائي الموديل هيتعلم من المستقبل (Data Leakage).
- **ليه حسبنا حد الذروة من الـ Train بس؟** عشان مانسرّبش معلومات من الـ Test لتعريف الـ target.
- **ليه XGBoost كسب؟** لأنه بيتعامل كويس مع العلاقات غير الخطية، الـ missing values، والـ outliers، وبيتعلم بسرعة.
- **ليه Logistic Regression الـ Recall بتاعته كانت ضعيفة؟** لأن الشتاء (نوفمبر–ديسمبر) فيه ذروة أقل من الصيف، فـ threshold `0.50` كان متحفظ زيادة — وده اللي حلّه Bonus 3.
