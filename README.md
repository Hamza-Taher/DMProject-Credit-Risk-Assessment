"""
================================================================================
Credit Risk Assessment Using Dimensional Data Warehousing & Machine Learning
================================================================================
Course: Data Mining
Repository: DMProject-Credit-Risk-Assessment
Team Members:
  1. Hamza Taher Essam          - Data Sourcing, ETL & Data Warehouse Lead
  2. Mostafa Abd Elhamied Ismael - Data Preprocessing & Feature Pipeline Lead
  3. Youssef Amr Mohie           - Modeling, Tuning & Evaluation Lead
  4. Raneem Khaled AbdElaziz     - IEEE Paper, Slide Deck & Submission Coordinator
================================================================================
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    classification_report,
)

# Optional SMOTE & XGBoost support (falls back gracefully if not installed)
try:
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
    HAS_IMBLEARN = True
except ImportError:
    HAS_IMBLEARN = False

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)


# ==============================================================================
# STAGE 1: DATA LOADING (FROM CURATED ETL CSV OR SQL SERVER DWH)
# ==============================================================================
def load_data(use_sql_server: bool = False, server_name: str = "DESKTOP-TQ4M1UM") -> pd.DataFrame:
    """
    Loads the deduplicated and ETL-audited credit risk dataset (32,416 rows).
    Can pull directly from Microsoft SQL Server Star Schema or credit_risk_clean.csv.
    """
    if use_sql_server:
        from sqlalchemy import create_engine
        conn_str = (
            f"mssql+pyodbc://{server_name}/credit_risk_dwh"
            "?driver=ODBC+Driver+17+for+SQL+Server&trusted_connection=yes"
        )
        engine = create_engine(conn_str)
        query = """
        SELECT 
            b.person_age,
            b.person_income,
            b.person_home_ownership,
            b.person_emp_length,
            i.loan_intent,
            g.loan_grade,
            f.loan_amnt,
            f.loan_int_rate,
            f.loan_percent_income,
            c.cb_person_default_on_file,
            c.cb_person_cred_hist_length,
            f.loan_status
        FROM FACT_LOAN f
        JOIN DIM_BORROWER b ON f.borrower_key = b.borrower_key
        JOIN DIM_CREDIT_HISTORY c ON f.credit_history_key = c.credit_history_key
        JOIN DIM_LOAN_INTENT i ON f.intent_key = i.intent_key
        JOIN DIM_LOAN_GRADE g ON f.grade_key = g.grade_key;
        """
        df = pd.read_sql(query, engine)
        print(f"[STAGE 1] Loaded {len(df):,} rows directly from SQL Server DWH (credit_risk_dwh).")
    else:
        df = pd.read_csv("credit_risk_clean.csv")
        print(f"[STAGE 1] Loaded {len(df):,} rows × {df.shape[1]} columns from credit_risk_clean.csv.")

    return df


# ==============================================================================
# STAGE 2: LEAK-FREE CUSTOM FEATURE ENGINEER & DOMAIN ANOMALY CLEANER
# ==============================================================================
class CreditRiskFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Fits domain outlier thresholds strictly on the training set (X_train)
    to prevent any data leakage into validation or test sets.
    """
    def __init__(self, max_age: int = 100, max_emp_length: int = 60):
        self.max_age = max_age
        self.max_emp_length = max_emp_length
        self.age_median_ = None
        self.emp_median_ = None

    def fit(self, X: pd.DataFrame, y=None):
        X_copy = X.copy()
        self.age_median_ = X_copy.loc[X_copy["person_age"] <= self.max_age, "person_age"].median()
        self.emp_median_ = X_copy.loc[X_copy["person_emp_length"] <= self.max_emp_length, "person_emp_length"].median()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df_t = X.copy()

        # 1. Replace biological/career anomalies using training-set medians
        df_t.loc[df_t["person_age"] > self.max_age, "person_age"] = self.age_median_
        df_t.loc[df_t["person_emp_length"] > self.max_emp_length, "person_emp_length"] = self.emp_median_

        # 2. Log1p transform heavy right-tailed financial features
        df_t["person_income_log"] = np.log1p(df_t["person_income"])
        df_t["loan_amnt_log"] = np.log1p(df_t["loan_amnt"])

        # 3. Financial domain interaction features
        df_t["income_to_loan_ratio"] = df_t["person_income"] / (df_t["loan_amnt"] + 1.0)
        df_t["interest_burden"] = df_t["loan_amnt"] * (df_t["loan_int_rate"] / 100.0)

        # 4. Ordinal & Binary encoding preserving domain order
        grade_map = {"A": 1, "B": 2, "C": 3, "D": 4, "E": 5, "F": 6, "G": 7}
        df_t["loan_grade_ord"] = df_t["loan_grade"].map(grade_map)
        df_t["default_on_file_bin"] = df_t["cb_person_default_on_file"].map({"N": 0, "Y": 1})

        return df_t


def build_preprocessor() -> ColumnTransformer:
    """
    Constructs the ColumnTransformer for numerical scaling and categorical one-hot encoding.
    """
    numerical_features = [
        "person_age",
        "person_income_log",
        "person_emp_length",
        "loan_amnt_log",
        "loan_int_rate",
        "loan_percent_income",
        "cb_person_cred_hist_length",
        "income_to_loan_ratio",
        "interest_burden",
        "loan_grade_ord",
        "default_on_file_bin",
    ]
    categorical_features = ["person_home_ownership", "loan_intent"]

    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_features),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features),
        ],
        remainder="drop",
    )


def save_preprocessing_audit(X_train: pd.DataFrame, X_test: pd.DataFrame, y_train: pd.Series, y_test: pd.Series):
    """
    Exports a documented summary table of the leak-free preprocessing splits for the IEEE paper.
    """
    summary = pd.DataFrame([
        {
            "Partition": "Training Set (80% Stratified)",
            "Total_Rows": len(X_train),
            "Non_Default_0": int((y_train == 0).sum()),
            "Default_1": int((y_train == 1).sum()),
            "Default_Rate_Pct": round(y_train.mean() * 100, 2),
            "Age_Anomalies_gt_100": int((X_train["person_age"] > 100).sum()),
            "Emp_Anomalies_gt_60": int((X_train["person_emp_length"] > 60).sum()),
        },
        {
            "Partition": "Held-Out Test Set (20% Stratified)",
            "Total_Rows": len(X_test),
            "Non_Default_0": int((y_test == 0).sum()),
            "Default_1": int((y_test == 1).sum()),
            "Default_Rate_Pct": round(y_test.mean() * 100, 2),
            "Age_Anomalies_gt_100": int((X_test["person_age"] > 100).sum()),
            "Emp_Anomalies_gt_60": int((X_test["person_emp_length"] > 60).sum()),
        },
    ])
    out_path = os.path.join(RESULTS_DIR, "preprocessing_summary.csv")
    summary.to_csv(out_path, index=False)
    print(f"[STAGE 2] Saved leak-free split & anomaly audit table -> {out_path}")


# ==============================================================================
# STAGE 3: MODEL TRAINING, HYPERPARAMETER TUNING & EVALUATION
# ==============================================================================
def train_and_evaluate_models(X_train: pd.DataFrame, X_test: pd.DataFrame, y_train: pd.Series, y_test: pd.Series):
    """
    Trains and tunes Logistic Regression, Decision Tree, and Gradient Boosting
    using 5-fold Stratified Cross-Validation, then evaluates on the held-out test set.
    """
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    model_configs = {
        "Logistic Regression": {
            "estimator": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            "params": {
                "clf__C": [0.1, 1.0, 10.0],
                "clf__class_weight": [None, "balanced"],
            },
        },
        "Decision Tree (CART)": {
            "estimator": DecisionTreeClassifier(random_state=RANDOM_STATE),
            "params": {
                "clf__max_depth": [6, 8, 10],
                "clf__min_samples_split": [20, 50],
                "clf__class_weight": [None, "balanced"],
            },
        },
        "Gradient Boosting": {
            "estimator": GradientBoostingClassifier(random_state=RANDOM_STATE),
            "params": {
                "clf__n_estimators": [150, 250],
                "clf__learning_rate": [0.05, 0.1],
                "clf__max_depth": [4, 5],
            },
        },
    }

    if HAS_XGBOOST:
        neg_pos_ratio = (y_train == 0).sum() / (y_train == 1).sum()
        model_configs["XGBoost"] = {
            "estimator": XGBClassifier(
                eval_metric="logloss",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            "params": {
                "clf__n_estimators": [200, 300],
                "clf__learning_rate": [0.05, 0.1],
                "clf__max_depth": [4, 6],
                "clf__scale_pos_weight": [1.0, round(neg_pos_ratio, 2)],
            },
        }

    results_records = []
    fitted_models = {}
    roc_data = {}
    cm_data = {}

    print("\n[STAGE 3] Training & Tuning Classification Models (5-Fold Stratified CV)...")
    print("-" * 85)

    for name, cfg in model_configs.items():
        # Build strictly leak-free pipeline
        steps = [
            ("feat_eng", CreditRiskFeatureEngineer()),
            ("prep", build_preprocessor()),
        ]
        # Optional SMOTE inside training folds if imbalanced-learn is installed & model lacks class_weight
        if HAS_IMBLEARN and name == "Gradient Boosting":
            steps.append(("smote", SMOTE(random_state=RANDOM_STATE)))
            steps.append(("clf", cfg["estimator"]))
            pipe = ImbPipeline(steps=steps)
        else:
            steps.append(("clf", cfg["estimator"]))
            pipe = Pipeline(steps=steps)

        grid = GridSearchCV(
            estimator=pipe,
            param_grid=cfg["params"],
            scoring="roc_auc",
            cv=cv,
            n_jobs=-1,
            refit=True,
        )
        grid.fit(X_train, y_train)
        best_model = grid.best_estimator_
        fitted_models[name] = best_model

        # Held-out test predictions
        y_pred = best_model.predict(X_test)
        y_prob = best_model.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_data[name] = (fpr, tpr, auc)
        cm_data[name] = confusion_matrix(y_test, y_pred)

        results_records.append({
            "Model": name,
            "CV_ROC_AUC": round(grid.best_score_, 4),
            "Test_Accuracy": round(acc, 4),
            "Test_Precision": round(prec, 4),
            "Test_Recall": round(rec, 4),
            "Test_F1_Score": round(f1, 4),
            "Test_ROC_AUC": round(auc, 4),
            "Best_Params": str(grid.best_params_),
        })

        print(
            f"{name:<22} | Acc: {acc:.4f} | Prec: {prec:.4f} | "
            f"Rec: {rec:.4f} | F1: {f1:.4f} | ROC-AUC: {auc:.4f}"
        )

    print("-" * 85)
    metrics_df = pd.DataFrame(results_records).sort_values(by="Test_ROC_AUC", ascending=False)
    metrics_path = os.path.join(RESULTS_DIR, "metrics_comparison.csv")
    metrics_df.to_csv(metrics_path, index=False)
    print(f"[STAGE 3] Saved model comparison table -> {metrics_path}")

    return metrics_df, fitted_models, roc_data, cm_data


# ==============================================================================
# STAGE 4: PUBLICATION-QUALITY VISUALIZATIONS FOR IEEE PAPER & PRESENTATION
# ==============================================================================
def generate_evaluation_plots(fitted_models: dict, roc_data: dict, cm_data: dict):
    """
    Exports high-resolution (300 DPI) ROC curves, Confusion Matrices, and Feature Importance plots.
    """
    plt.rcParams["font.sans-serif"] = "DejaVu Sans"

    # 1. Overlay ROC Curves
    plt.figure(figsize=(8.5, 6.5), dpi=300)
    colors = ["#1D4ED8", "#D97706", "#059669", "#7C3AED"]
    for idx, (name, (fpr, tpr, auc_val)) in enumerate(roc_data.items()):
        plt.plot(fpr, tpr, lw=2.3, color=colors[idx % len(colors)], label=f"{name} (AUC = {auc_val:.4f})")

    plt.plot([0, 1], [0, 1], linestyle="--", lw=1.5, color="#64748B", label="Random Classifier (AUC = 0.5000)")
    plt.title("Receiver Operating Characteristic (ROC) Curves — Held-Out Test Set", fontsize=12.5, fontweight="bold")
    plt.xlabel("False Positive Rate (1 - Specificity)", fontsize=10.5)
    plt.ylabel("True Positive Rate (Default Recall / Sensitivity)", fontsize=10.5)
    plt.legend(loc="lower right", frameon=True, fontsize=9.5)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    roc_path = os.path.join(RESULTS_DIR, "roc_curves.png")
    plt.savefig(roc_path, dpi=300)
    plt.close()

    # 2. Side-by-Side Confusion Matrices
    n_models = len(cm_data)
    fig, axes = plt.subplots(1, n_models, figsize=(5.2 * n_models, 4.6), dpi=300)
    if n_models == 1:
        axes = [axes]

    for ax, (name, cm) in zip(axes, cm_data.items()):
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=ax,
            annot_kws={"size": 12, "weight": "bold"},
            xticklabels=["Pred: Non-Default (0)", "Pred: Default (1)"],
            yticklabels=["Actual: Non-Default (0)", "Actual: Default (1)"],
        )
        ax.set_title(f"{name}\nConfusion Matrix", fontsize=11, fontweight="bold")

    plt.tight_layout()
    cm_path = os.path.join(RESULTS_DIR, "confusion_matrices.png")
    plt.savefig(cm_path, dpi=300)
    plt.close()

    # 3. Feature Importance from Top Tree Ensemble
    tree_model_name = "XGBoost" if "XGBoost" in fitted_models else "Gradient Boosting"
    best_pipe = fitted_models[tree_model_name]
    prep = best_pipe.named_steps["prep"]
    clf = best_pipe.named_steps["clf"]

    feature_names = prep.get_feature_names_out()
    clean_names = [f.replace("num__", "").replace("cat__", "") for f in feature_names]
    importances = clf.feature_importances_

    imp_df = (
        pd.DataFrame({"Feature": clean_names, "Importance": importances})
        .sort_values(by="Importance", ascending=True)
        .tail(12)
    )

    plt.figure(figsize=(9, 6), dpi=300)
    bars = plt.barh(imp_df["Feature"], imp_df["Importance"], color="#0F766E", edgecolor="#1E293B")
    plt.title(f"Top 12 Predictors of Credit Default Risk ({tree_model_name})", fontsize=12.5, fontweight="bold")
    plt.xlabel("Relative Feature Importance", fontsize=10.5)
    plt.grid(axis="x", linestyle="--", alpha=0.4)
    for bar, val in zip(bars, imp_df["Importance"]):
        plt.text(val + 0.003, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=9)
    plt.tight_layout()
    imp_path = os.path.join(RESULTS_DIR, "feature_importance.png")
    plt.savefig(imp_path, dpi=300)
    plt.close()

    print(f"[STAGE 4] Exported publication figures -> {roc_path}, {cm_path}, {imp_path}")


# ==============================================================================
# MAIN EXECUTION ENTRYPOINT
# ==============================================================================
if __name__ == "__main__":
    # 1. Load ETL-cleaned dataset (set use_sql_server=True to query SQL Server directly)
    df = load_data(use_sql_server=False)

    # 2. Stratified 80/20 Train/Test Split FIRST (strictly zero leakage)
    X = df.drop(columns=["loan_status"])
    y = df["loan_status"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    save_preprocessing_audit(X_train, X_test, y_train, y_test)

    # 3. Train, Tune & Evaluate Classifiers
    metrics_df, fitted_models, roc_data, cm_data = train_and_evaluate_models(
        X_train, X_test, y_train, y_test
    )

    # 4. Generate Plots for IEEE Paper & Slide Deck
    generate_evaluation_plots(fitted_models, roc_data, cm_data)

    # 5. Print Detailed Classification Report for Best Classifier
    top_model_name = metrics_df.iloc[0]["Model"]
    print(f"\n[FINAL REPORT] Detailed Classification Report for Top Model ({top_model_name}):")
    y_pred_best = fitted_models[top_model_name].predict(X_test)
    print(classification_report(y_test, y_pred_best, target_names=["Non-Default (0)", "Default (1)"]))
