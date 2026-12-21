# Short Demo Video Script (2.5 Minutes)

The Streamlit app is organized into **5 focused pages** — intuitive for non-technical users while still exposing full diagnostics and experiments for technical review.

## Setup
```powershell
pip install -r requirements.txt
streamlit run app/app.py
```

## Recording Timeline
| Time | Page | What to Do | Key Talking Points |
| :--- | :--- | :--- | :--- |
| **0:00 – 0:20** | `🏠 Home & Overview` | Show the KPI cards and the 3-step guide | Project objective, ASHRAE dataset scope (565 buildings, Sites 0–3), and Site 0 unit conversion. |
| **0:20 – 0:55** | `⚡ Predict Energy` | Click **Peak Summer Office** (or adjust Floor Area from `30k` to `100k`), click **Get Prediction Now**, and open **SHAP** and **Compare all 4 models** | Single-click hourly forecast (`kWh`) + peak-demand probability, monotonic smooth scaling with floor area, local SHAP attribution, and side-by-side model comparison. |
| **0:55 – 1:35** | `📁 Batch CSV Upload` | Download **Messy Stress-Test CSV**, upload it, toggle **Show Peak Alerts only**, and click **Download Predictions CSV** | Automated handling of reordered columns, missing values, unknown categories, and invalid numeric strings, plus instant export. |
| **1:35 – 2:05** | `📊 Insights & Clusters` | Filter EDA by Site/Month, then open **Building Groups** and test assigning a new building (shown as **★**) | Seasonal demand patterns, 4 unsupervised building profiles (K-Means++), and live cluster assignment. |
| **2:05 – 2:30** | `🧪 Models & Bonus Lab` | Briefly show `Models`, `E01–E09`, `Diagnostics`, `SHAP`, `Robustness`, and move the **Threshold** slider to **`0.45`** (XGBoost) / **`0.40`** (Logistic Regression) | Full benchmark comparison, ablation study, robustness tests, and the dev-selected alert thresholds (`0.45` XGBoost, `0.40` Logistic Regression). |
