<div align="center">

# 🏦 Credit Risk Assessment Using Dimensional Data Warehousing & Supervised Machine Learning

**An End-to-End Enterprise Data Warehousing (ETL/OLAP) and Leak-Free Classification System for Loan Default Prediction**

[![Course](https://img.shields.io/badge/Course-Data_Mining-1f4e78?style=for-the-badge)]()
[![Database](https://img.shields.io/badge/DWH-Microsoft_SQL_Server-CC2927?style=for-the-badge&logo=microsoftsqlserver&logoColor=white)]()
[![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)]()
[![Dataset](https://img.shields.io/badge/Dataset-Kaggle_Credit_Risk_(32.5k)-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)]()
[![Documentation](https://img.shields.io/badge/Format-IEEE_Conference_Standard-00629B?style=for-the-badge&logo=ieee&logoColor=white)]()

</div>

---

## 📑 Table of Contents
1. [Executive Summary & Problem Definition](#-1-executive-summary--problem-definition)
2. [End-to-End System Architecture](#-2-end-to-end-system-architecture)
3. [Course Guidelines & Grading Rubric Alignment](#-3-course-guidelines--grading-rubric-alignment)
4. [Team Architecture & Role Ownership](#-4-team-architecture--role-ownership)
5. [Repository Structure & Artifact Inventory](#-5-repository-structure--artifact-inventory)
6. [Dataset Profiling & Exploratory Data Audit](#-6-dataset-profiling--exploratory-data-audit)
7. [Data Warehouse & ETL Engineering (DWH)](#-7-data-warehouse--etl-engineering-dwh)
8. [Leak-Free Preprocessing & Feature Engineering Pipeline](#-8-leak-free-preprocessing--feature-engineering-pipeline)
9. [Supervised Modeling, Hyperparameter Tuning & Evaluation](#-9-supervised-modeling-hyperparameter-tuning--evaluation)
10. [Experimental Results & Literature Benchmarking](#-10-experimental-results--literature-benchmarking)
11. [IEEE Research Paper & Defense Deck Blueprint](#-11-ieee-research-paper--defense-deck-blueprint)
12. [Installation, Reproduction & Execution Guide](#-12-installation-reproduction--execution-guide)
13. [Submission Governance & Final Checklist](#-13-submission-governance--final-checklist)

---

## 🎯 1. Executive Summary & Problem Definition

### 1.1 Business & Financial Context
Credit risk assessment is a core analytical function in retail banking, fintech lending, and microfinance institutions. Every loan application presents an asymmetric financial trade-off:
* **False Negative Risk (Type II Error — Approving a Defaulter):** Results in direct principal write-offs, collection overhead, and capital reserve penalties.
* **False Positive Risk (Type I Error — Rejecting a Creditworthy Applicant):** Results in lost interest margin and customer attrition.

Traditional heuristic scorecards struggle to scale across tens of thousands of heterogeneous borrower profiles and fail to capture non-linear interactions among debt-to-income burdens, credit bureau default histories, and risk-priced interest rates.

### 1.2 Technical Objective & Two-Tier Architecture
This project delivers an auditable, end-to-end Data Mining pipeline structured into two integrated engineering tiers:
1. **Tier 1 — Enterprise Data Warehousing & OLAP (`credit_risk_dwh`):** Extracting raw credit records, resolving structural duplicates and missing values, and loading them into a normalized **5-table Star Schema** in **Microsoft SQL Server** with verified surrogate-key referential integrity.
2. **Tier 2 — Leak-Free Supervised Classification:** Designing a strictly leakage-free preprocessing and feature engineering pipeline in Python to classify loan outcomes (`loan_status = 0` for **Non-Default** vs. `loan_status = 1` for **Default**), benchmarking linear, tree-based, and gradient-boosted ensembles against published literature baselines.

---

## 🔄 2. End-to-End System Architecture

```text
┌──────────────────────┐    ┌──────────────────────┐    ┌──────────────────────┐    ┌──────────────────────┐    ┌──────────────────────┐
│  1. DATA EXTRACTION  │    │ 2. DWH & STAR SCHEMA │    │ 3. LEAK-FREE PREP    │    │  4. MODEL TRAINING   │    │ 5. EVAL & IEEE PAPER │
│  Hamza Taher (M1)    │───►│ Hamza Taher (M1)     │───►│ Mostafa Ismael (M2)  │───►│ Youssef Mohie (M3)   │───►│ Raneem Khaled (M4)   │
├──────────────────────┤    ├──────────────────────┤    ├──────────────────────┤    ├──────────────────────┤    ├──────────────────────┤
│ • Kaggle API         │    │ • Drop 165 Duplicates│    │ • Stratified 80/20   │    │ • Logistic Regression│    │ • Acc, Prec, Recall  │
│ • laotse/credit-risk │    │ • Median Imputation  │    │ • Cap Age/Emp Anom.  │    │ • Decision Tree      │    │ • F1-Score & ROC-AUC │
│ • 32,581 Raw Rows    │    │ • 4 Dimension Tables │    │ • Log1p + Scaling    │    │ • XGBoost / LightGBM │    │ • Literature Compare │
│ • 12 Attributes      │    │ • 32,416 Fact Rows   │    │ • SMOTE (Train Only) │    │ • Stratified K-Fold  │    │ • IEEE Paper & Deck  │
└──────────────────────┘    └──────────────────────┘    └──────────────────────┘    └──────────────────────┘    └──────────────────────┘
