# دليل وسيناريو فيديو الديمو القصير (2.5 – 3 دقائق)

هذا السيناريو مُعد لتسجيل فيديو العرض العملي المطلوب في **Phase 2** واستعراض المشروع خلال المناقشة المباشرة (**Live Testing**).

## التجهيز قبل التسجيل
1. ثبّت المكتبات (يفضّل في بيئة نظيفة):
   ```powershell
   pip install -r requirements.txt
   # إذا ظهر تحذير نسخة scikit-learn، نفّذ:
   # pip install --upgrade scikit-learn>=1.8.0  أو أعد تشغيل: python -m src.train
   ```
2. شغّل التطبيق:
   ```powershell
   streamlit run app/app.py
   ```
3. افتح مجلد `samples/` جنب المتصفح لتجربة رفع الملفات بسرعة.

---

## التسلسل الزمني للتسجيل

| التوقيت | الصفحة / الخطوة | ماذا تفعل على الشاشة؟ | ماذا تقول باختصار؟ |
| :--- | :--- | :--- | :--- |
| **0:00 – 0:25** | `1. Overview` | اعرض بطاقات KPIs والرسمتين | نعرّف فكرة المشروع (توقع استهلاك الكهرباء، رصد ساعات الذروة، تجميع المباني) وبيانات ASHRAE وتنظيف Site 0. |
| **0:25 – 0:45** | `2. EDA & Data Insights` | مرّر سريعًا على Audit قبل/بعد ورسومات الساعات والشهور وCorrelation | نوضح أهم أنماط الاستهلاك (ذروة الظهر والصيف + فرق أيام العمل والعطلات + أهمية `square_feet`). |
| **0:45 – 1:10** | `3. Energy Prediction` + `4. High Demand` | اختَر `XGBoost`، جرّب إدخال مبنى (`Unknown` أو رقم كبير)، وغيّر `Decision Threshold` | نُظهر أن الـ Pipeline محفوظة ولا تعيد التدريب، ونعرض **Local TreeSHAP** وتأثير تغيير عتبة القرار. |
| **1:10 – 1:45** | `5. Batch Prediction` | ارفع `samples/reordered_missing_unknown_invalid.csv` ثم اضغط **Download Predictions CSV** (وجرّب `empty_sample.csv` سريعًا) | أبرز لحظة في المناقشة! نثبت معالجة الأعمدة المرتبة غلط، القيم الناقصة، الفئات المجهولة (`Unknown_Campus_Type`/`99`)، النصوص الخاطئة (`abc`)، والقيم المتطرفة مع تصدير CSV. |
| **1:45 – 2:10** | `6. Model Comparison & E01–E09` | اعرض جداول الأداء (مع `model_size_kb`) + افتح expander الرسومات التشخيصية | نلخّص فوز XGBoost (`RMSE 41.73`, `R² 0.882`, `AUC 0.977`) وأبرز تجربة (`E03 Scaling`, `E06 Pruning`, `E07 Ensemble`). |
| **2:10 – 2:30** | `7. Building Clusters` | اعرض رسم الـ Bubble وافتح Dendrogram ثم جرّب فورم **Assign a New Building** | نوضح الـ Clusters الـ 4 بدون أي Labels وإمكانية تصنيف مبنى جديد مباشرةً. |
| **2:30 – 3:00** | `8. SHAP`, `9. Robustness`, `10. Dynamic Threshold` | مرّر سريعًا على أهم الميزات، منحنى الـ outliers، وحرّك شريط Threshold لـ `Logistic Regression` إلى `0.35` | نختتم باستعراض تحديات البونص الثلاثة وكيف رفعت `0.35` الـ F1 من `0.377 → 0.544`. |
