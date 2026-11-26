# Home Credit Default Risk Prediction (GCI World 2026)

An end-to-end tabular machine learning pipeline developed for the **GCI World 2026** competition (Matsuo Laboratory, University of Tokyo) to predict the probability of a client defaulting on a loan using primary application data.

**🏆 Public Leaderboard Score:** `0.76434` (ROC-AUC) — achieved using only the core `application` datasets.

## 🛠️ Tech Stack & Libraries
- **Language:** Python
- **Data Manipulation:** Pandas, NumPy
- **Machine Learning:** LightGBM, Scikit-learn (`StratifiedKFold`, `LabelEncoder`, `roc_auc_score`)
- **Visualization:** Matplotlib, Seaborn

## ⚙️ Methodology & Pipeline

1. **Data Cleaning:**
   - Flagged and replaced the known anomaly value (`365243`) in `DAYS_EMPLOYED` with `NaN` to prevent model distortion.
2. **Feature Engineering:**
   - Created financial ratios (`CREDIT_INCOME_RATIO`, `ANNUITY_INCOME_RATIO`, `CREDIT_ANNUITY_RATIO`, `GOODS_CREDIT_RATIO`, `INCOME_PER_PERSON`).
   - Engineered demographic ratios (`AGE_YEARS`, `EMPLOYED_YEARS`, `EMPLOYED_BIRTH_RATIO`, `REGISTRATION_BIRTH_RATIO`).
   - Aggregated external credit scores (`EXT_SOURCE_1`, `EXT_SOURCE_2`, `EXT_SOURCE_3`) using mean, standard deviation, and product combinations.
3. **Categorical Encoding:**
   - Handled missing categorical values explicitly and applied `LabelEncoder` across combined train/test sets to maintain schema consistency.
4. **Validation & Modeling:**
   - Trained a **LightGBM** classifier (`learning_rate=0.02`, `num_leaves=31`) using **5-Fold Stratified Cross-Validation**.
   - Applied **Early Stopping** (100 rounds) to prevent overfitting on imbalanced target classes.

## 📊 Feature Importance
![Top 25 Feature Importance](feature_importance.png)

## 📂 Repository Contents
- `HOME_CREDIT_DEFAULT_RISK.ipynb` — Complete preprocessing, feature engineering, cross-validation, and submission script.
- `feature_importance.png` — Visualization of the top 25 most predictive features.
- `requirements.txt` — Required Python packages.
- ## 🚀 How to Run & Dataset Note

> **Note on Data Privacy:** Due to competition rules and data restrictions, the raw dataset files (`train.csv`, `test.csv`, `sample_submission.csv`) are not included in this repository.

To run this notebook on your own environment:
1. Obtain the competition dataset (`train.csv`, `test.csv`, and `sample_submission.csv`) from the official GCI / Kaggle competition source (or use any compatible tabular dataset with the same schema).
2. Upload the files to your Google Drive (or local directory).
3. Update the `BASE_PATH` variable in **Step 2** of the notebook to match your folder path:
   ```python
   BASE_PATH = '/content/drive/MyDrive/YOUR_FOLDER_PATH/'
