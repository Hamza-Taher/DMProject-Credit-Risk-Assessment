# Credit Risk Prediction — Member 2: EDA & Data Preprocessing Pipeline

## 📋 Overview
This module covers **Phase 1 through Phase 4** of the Credit Risk Prediction pipeline. The objective of this stage is to extract data from the Star Schema Data Warehouse (with a local CSV fallback), perform comprehensive Exploratory Data Analysis (EDA), prevent data leakage, engineer domain-specific financial features, and prepare clean, scaled, and balanced datasets ready for machine learning modeling (**Member 3**).

---

## 🛠️ Pipeline Architecture & Workflow

### Phase 1: Data Extraction
* **Primary Source:** Connects to the SQL Server Star Schema Data Warehouse (`credit_risk_dwh`) by joining `FACT_LOAN` with `DIM_BORROWER`, `DIM_CREDIT_HISTORY`, `DIM_LOAN_INTENT`, and `DIM_LOAN_GRADE`.
* **Fallback Mechanism:** Automatically loads the raw `credit_risk_dataset.csv` file if the SQL Server connection is unavailable, ensuring uninterrupted execution across environments.

### Phase 2: Exploratory Data Analysis (EDA)
Statistical diagnostics and visualizations revealed three critical data challenges:
1. **Domain Anomalies:** Impossible values such as `person_age = 144` and `person_emp_length = 123` years.
2. **Extreme Skewness & Outliers:** Severe right-skewness in financial variables (e.g., `person_income` reaching $6M with skewness $> 32$).
3. **Class Imbalance:** The target variable (`loan_status`) is imbalanced, with defaults (`1`) accounting for **~21.9%** and non-defaults (`0`) accounting for **~78.1%**.

### Phase 3: Leakage-Free Preprocessing & Feature Engineering
To strictly prevent **Data Leakage**, the dataset was split into **Train (80%)** and **Test (20%)** using stratified sampling *prior* to any imputation, scaling, or resampling.

* **Anomaly Filtering:** Converted ages $> 100$ and employment lengths $> 60$ to `NaN` inside a custom transformer.
* **Feature Engineering:** Created 3 financial ratios to capture borrower repayment capacity:
  * `emp_to_age_ratio`: Employment stability relative to borrower age.
  * `loan_to_income_ratio`: Requested loan burden relative to annual income.
  * `interest_burden`: Estimated annual interest cost relative to income.
* **Numerical Pipeline:**
  * `SimpleImputer(strategy='median')` to handle missing values without outlier distortion.
  * `PowerTransformer(method='yeo-johnson')` to normalize heavy skewness.
  * `RobustScaler()` to scale features using interquartile ranges (IQR), neutralizing extreme outliers.
* **Categorical Pipeline:**
  * `SimpleImputer(strategy='most_frequent')` followed by `OneHotEncoder(handle_unknown='ignore')`.
* **Class Imbalance Handling:** Applied **SMOTE** strictly to the processed training set (`X_train_proc`) to achieve a **50% / 50%** class balance, leaving the test set untouched.

---

## 📦 Handoff Guide for Member 3 (Modeling & Evaluation)

Running the notebook outputs the following ready-to-use variables in **Phase 4**:

| Variable | Description | Intended Use |
| :--- | :--- | :--- |
| `X_train_smote`, `y_train_smote` | Scaled, encoded, and SMOTE-balanced training set (50/50 split) | Models sensitive to class imbalance (e.g., **Logistic Regression**) |
| `X_train_proc`, `y_train` | Scaled and encoded training set preserving original class distribution | Tree-based models (e.g., **Decision Trees, XGBoost/GBDT**) with `class_weight='balanced'` |
| `X_test_proc`, `y_test` | Untouched, scaled, and encoded test set (~22% default rate) | Final evaluation and benchmarking across all models |
| `preprocessor` | Fitted `ColumnTransformer` pipeline object | Feature name extraction (`get_feature_names_out()`) & model deployment |

### ⚠️ Guidelines for Modeling
1. **No Redundant Preprocessing:** Do not re-apply scaling, encoding, or SMOTE—all arrays are ready to pass directly into `model.fit()`.
2. **Evaluation Metrics:** Because the test set reflects real-world class imbalance, prioritize **F1-Score (Class 1)**, **ROC-AUC**, **PR-AUC**, and the **Confusion Matrix** over raw Accuracy.

---

## 🚀 How to Run
1. Place `credit_risk_dataset.csv` in the same directory as the notebook (required if SQL Server is offline).
2. Ensure required libraries are installed:
   ```bash
   pip install pandas numpy scikit-learn imbalanced-learn sqlalchemy pyodbc matplotlib seaborn scipy
   ```
3. Run all cells in order (`Run All`) to generate the Phase 4 handoff arrays and verification summary.
