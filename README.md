# Banking Fraud Detection & Risk Analytics System

An end-to-end Data Science, Machine Learning, SQL, and Business Intelligence project designed to detect fraudulent banking transactions, evaluate customer credit risk, and predict loan default probabilities.

---

## Project Overview

Financial institutions face dual challenges: stopping real-time transactional fraud while accurately assessing customer creditworthiness. This project builds an integrated analytics pipeline using **10,000 banking transactions** across **20 behavioral, transactional, and account-health features** to deliver:

1. **Exploratory Data Analysis (EDA) & Data Validation:** Automated quality checks, anomaly analysis, and feature engineering.
2. **Real-Time Fraud Detection (ML):** Supervised classification models (**Logistic Regression**, **Random Forest**, and **XGBoost**) achieving **~95% accuracy**.
3. **Customer Credit Risk & Loan Default Prediction:** Composite credit risk scoring (0–100), risk tier segmentation (`Low Risk`, `Medium Risk`, `High Risk`), and Random Forest default prediction.
4. **SQL Risk Reporting:** MySQL analytical queries for channel-level fraud rates, loss exposure, and high-risk transaction auditing.
5. **Interactive Web Application & BI Dashboard:** Live fraud scoring web app built with **Streamlit** and executive KPI reporting in **Power BI**.

---

## Tech Stack & Tools

* **Programming & Data Analysis:** Python 3, Pandas, NumPy
* **Machine Learning:** Scikit-learn, XGBoost, Joblib
* **Data Visualization:** Matplotlib, Seaborn
* **Database & Querying:** MySQL
* **Deployment & BI:** Streamlit, Power BI Desktop, Git & GitHub

---

## Project Structure

    banking-fraud-risk-analytics/
    ├── data/
    │   ├── raw/
    │   │   └── banking_transactions.csv          # Original dataset (10,000 records)
    │   └── processed/
    │       └── cleaned_banking_risk_data.csv     # Enriched dataset with risk scores & predictions
    ├── notebooks/
    │   ├── 01_data_cleaning_and_eda.ipynb        # Data validation, feature engineering, & EDA charts
    │   ├── 02_fraud_detection_models.ipynb       # Logistic Regression, Random Forest, & XGBoost
    │   └── 03_credit_risk_and_loan_default.ipynb # Credit risk scoring & loan default ML models
    ├── sql/
    │   └── banking_risk_analysis.sql             # MySQL schema & business intelligence queries
    ├── models/
    │   ├── fraud_xgboost_model.pkl               # Trained XGBoost fraud classifier
    │   ├── loan_default_model.pkl                # Trained Random Forest default classifier
    │   ├── scaler.pkl                            # StandardScaler for feature normalization
    │   └── feature_columns.pkl                   # Model input feature alignment list
    ├── app/
    │   └── streamlit_app.py                      # Interactive Streamlit web dashboard
    ├── powerbi/
    │   └── Banking_Fraud_Risk_Dashboard.pbix     # Power BI executive dashboard
    ├── requirements.txt                          # Python dependencies
    └── README.md                                 # Project documentation

---

## Dataset & Key Insights

* **Total Transactions:** 10,000 (0 missing values, 0 duplicate records)
* **Fraud Distribution:** 8,749 Legitimate (`87.49%`) vs. 1,251 Fraudulent (`12.51%`)
* **Top Fraud Predictor:** `anomaly_score` shows the strongest correlation with fraudulent activity (r = 0.675), followed by `geo_distance_km`, `avg_monthly_balance`, and `device_risk_score`.
* **Customer Risk Tiers:** 2,883 `Low Risk`, 4,601 `Medium Risk`, and 2,516 `High Risk` customers.
* **Simulated Loan Default Split:** 7,543 No Default (`0`) vs. 2,457 Default (`1`).

---

## Model Performance Summary

| Task | Algorithm | Test Accuracy |
| :--- | :--- | :---: |
| **Fraud Detection** | Logistic Regression | 95.35% |
| **Fraud Detection** | Random Forest Classifier | 95.30% |
| **Fraud Detection** | XGBoost Classifier | 95.15% |
| **Loan Default Prediction** | Random Forest Classifier | > 98.00% |

---

## How to Run Locally

### 1. Clone the Repository
    git clone https://github.com/YOUR_USERNAME/banking-fraud-risk-analytics.git
    cd banking-fraud-risk-analytics

### 2. Install Dependencies
    pip install -r requirements.txt

### 3. Run the Jupyter Notebooks (In Order)
1. `notebooks/01_data_cleaning_and_eda.ipynb` — Cleans data, creates risk features, and exports `cleaned_banking_risk_data.csv`.
2. `notebooks/02_fraud_detection_models.ipynb` — Trains fraud classifiers and saves `.pkl` model artifacts.
3. `notebooks/03_credit_risk_and_loan_default.ipynb` — Trains credit risk and loan default models.

### 4. Launch the Streamlit Web App
    streamlit run app/streamlit_app.py

### 5. Explore SQL & Power BI
* Import `data/processed/cleaned_banking_risk_data.csv` into **MySQL** and run `sql/banking_risk_analysis.sql`.
* Open `powerbi/Banking_Fraud_Risk_Dashboard.pbix` in **Power BI Desktop** and refresh the CSV data source to view interactive visuals.