CREATE DATABASE credit_risk_dwh;
USE credit_risk_dwh;
--Create the Dimension Tables()
CREATE TABLE DIM_BORROWER
(
    borrower_key INT IDENTITY(1,1) PRIMARY KEY,

    person_age INT,
    person_income DECIMAL(18,2),
    person_home_ownership VARCHAR(50),
    person_emp_length DECIMAL(10,2)
);

CREATE TABLE DIM_CREDIT_HISTORY
(
    credit_history_key INT IDENTITY(1,1) PRIMARY KEY,

    cb_person_default_on_file VARCHAR(5),
    cb_person_cred_hist_length INT
);

CREATE TABLE DIM_LOAN_INTENT
(
    intent_key INT IDENTITY(1,1) PRIMARY KEY,

    loan_intent VARCHAR(100)
);

CREATE TABLE DIM_LOAN_GRADE
(
    grade_key INT IDENTITY(1,1) PRIMARY KEY,

    loan_grade VARCHAR(5)
);
--Create the Fact Table
CREATE TABLE FACT_LOAN
(
    loan_key INT IDENTITY(1,1) PRIMARY KEY,

    borrower_key INT NOT NULL,
    credit_history_key INT NOT NULL,
    intent_key INT NOT NULL,
    grade_key INT NOT NULL,

    loan_amnt DECIMAL(18,2),
    loan_int_rate DECIMAL(10,4),
    loan_percent_income DECIMAL(10,4),

    loan_status INT,

    FOREIGN KEY (borrower_key)
        REFERENCES DIM_BORROWER(borrower_key),

    FOREIGN KEY (credit_history_key)
        REFERENCES DIM_CREDIT_HISTORY(credit_history_key),

    FOREIGN KEY (intent_key)
        REFERENCES DIM_LOAN_INTENT(intent_key),

    FOREIGN KEY (grade_key)
        REFERENCES DIM_LOAN_GRADE(grade_key)
);

SELECT TABLE_NAME
FROM INFORMATION_SCHEMA.TABLES;
--insert in Date
SELECT COUNT(*) FROM Dim_Applicant;

SELECT COUNT(*) FROM Dim_Loan;

SELECT COUNT(*) FROM Dim_Date;
