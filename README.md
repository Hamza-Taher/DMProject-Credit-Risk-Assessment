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
6. [Dataset Profiling & Exploratory Audit](#-6-dataset-profiling--exploratory-audit)
7. [Data Warehouse & ETL Engineering (DWH)](#-7-data-warehouse--etl-engineering-dwh)
8. [Leak-Free Preprocessing & Feature Engineering Pipeline](#-8-leak-free-preprocessing--feature-engineering-pipeline)
9. [Supervised Modeling, Tuning & Evaluation Protocol](#-9-supervised-modeling-tuning--evaluation-protocol)
10. [Experimental Results & Literature Benchmarking](#-10-experimental-results--literature-benchmarking)
11. [Installation, Reproduction & Execution Guide](#-11-installation-reproduction--execution-guide)
12. [Submission Governance & Final Checklist](#-12-submission-governance--final-checklist)

---

## 🎯 1. Executive Summary & Problem Definition

### 1.1 Business & Financial Context
Credit risk assessment is a foundational decision-making problem in consumer banking and retail lending. Approving high-risk applicants leads to direct capital loss through loan defaults, whereas overly conservative rejection policies forfeit profitable interest revenue from creditworthy borrowers. Traditional rule-based underwriting struggles to scale across tens of thousands of applications and often misses non-linear interactions between debt-to-income ratios, historical credit bureau flags, and risk-adjusted interest tiers.

### 1.2 Technical Objective
This project implements a two-tier analytical architecture:
1. **Tier 1 — Enterprise Data Warehousing (OLAP):** Extracting raw credit application records, cleansing structural anomalies, and loading them into a normalized **Star Schema** (`credit_risk_dwh`) in **Microsoft SQL Server** with verified surrogate-key integrity.
2. **Tier 2 — Supervised Data Mining (Classification):** Building a strictly leak-free machine learning pipeline to classify applicants into binary outcomes (`loan_status = 0` for **Non-Default** vs. `loan_status = 1` for **Default**), benchmarking linear, tree-based, and gradient-boosted paradigms against published academic baselines.

---

## 🔄 2. End-to-End System Architecture

```text
┌──────────────────────┐    ┌──────────────────────┐    ┌──────────────────────┐    ┌──────────────────────┐    ┌──────────────────────┐
│  1. DATA EXTRACTION  │    │ 2. DWH & STAR SCHEMA │    │ 3. LEAK-FREE PREP    │    │  4. MODEL TRAINING   │    │ 5. EVAL & IEEE PAPER │
│  Member 1 (ETL)      │───►│ Member 1 (SQL Server)│───►│ Member 2 (Python)    │───►│ Member 3 (ML/XGB)    │───►│ Members 3 & 4        │
├──────────────────────┤    ├──────────────────────┤    ├──────────────────────┤    ├──────────────────────┤    ├──────────────────────┤
│ • Kaggle API         │    │ • Drop 165 Duplicates│    │ • Stratified 80/20   │    │ • Logistic Regression│    │ • Acc, Prec, Recall  │
│ • laotse/credit-risk │    │ • Median Imputation  │    │ • Cap Age/Emp Anom.  │    │ • Decision Tree      │    │ • F1-Score & ROC-AUC │
│ • 32,581 Raw Rows    │    │ • 4 Dimension Tables │    │ • Log1p + Scaling    │    │ • XGBoost / LightGBM │    │ • Literature Compare │
│ • 12 Attributes      │    │ • 32,416 Fact Rows   │    │ • SMOTE (Train Only) │    │ • Stratified K-Fold  │    │ • IEEE Paper & Deck  │
└──────────────────────┘    └──────────────────────┘    └──────────────────────┘    └──────────────────────┘    └──────────────────────┘
