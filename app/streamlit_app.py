import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Banking Fraud & Risk Analytics", layout="wide")
st.title("Banking Fraud Detection & Risk Analytics System")

# Load data and trained models
@st.cache_data
def load_data():
    return pd.read_csv("data/processed/cleaned_banking_risk_data.csv")

df = load_data()
xgb_model = joblib.load("models/fraud_xgboost_model.pkl")
feature_cols = joblib.load("models/feature_columns.pkl")

# Navigation Tabs
tab1, tab2, tab3 = st.tabs(["Executive Overview", "Real-Time Fraud Predictor", "Credit Risk & Loan Default"])

with tab1:
    st.subheader("Transaction & Fraud KPIs")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Transactions", f"{len(df):,}")
    c2.metric("Detected Frauds", f"{df['fraud_flag'].sum():,}")
    c3.metric("Fraud Rate", f"{df['fraud_flag'].mean()*100:.2f}%")
    c4.metric("High-Risk Customers", f"{(df['customer_risk_category'] == 'High Risk').sum():,}")

    col1, col2 = st.columns(2)
    with col1:
        st.write("**Fraud Cases by Payment Channel**")
        channel_fraud = df.groupby("payment_channel")["fraud_flag"].sum()
        st.bar_chart(channel_fraud)
    with col2:
        st.write("**Customer Risk Tier Breakdown**")
        risk_counts = df["customer_risk_category"].value_counts()
        st.bar_chart(risk_counts)

with tab2:
    st.subheader("Live Transaction Fraud Scorer")
    col_a, col_b, col_c = st.columns(3)
    txn_amount = col_a.number_input("Transaction Amount ($)", min_value=1.0, value=15000.0)
    anomaly = col_b.slider("Anomaly Score (0.0 - 1.0)", 0.0, 1.0, 0.75)
    device_risk = col_c.slider("Device Risk Score (0 - 100)", 0.0, 100.0, 65.0)

    col_d, col_e, col_f = st.columns(3)
    geo_dist = col_d.number_input("Geo Distance (km)", min_value=0, value=4500)
    channel = col_e.selectbox("Payment Channel", ["Mobile App", "Web Banking", "POS Terminal", "ATM"])
    auth = col_f.selectbox("Authentication Type", ["OTP", "Two-Factor Authentication", "Password Only", "Biometric"])

    if st.button("Predict Fraud Risk"):
        # Build single-row input matching training columns
        input_data = pd.DataFrame([{
            'transaction_amount': txn_amount,
            'login_attempts': 5,
            'device_risk_score': device_risk,
            'transfer_frequency': 30,
            'anomaly_score': anomaly,
            'account_age_days': 1200,
            'transaction_time_hour': 14,
            'failed_transactions_last_30d': 8,
            'avg_monthly_balance': 85000.0,
            'daily_transaction_count': 45,
            'geo_distance_km': geo_dist,
            'session_duration_minutes': 25,
            'transaction_velocity_score': 60.0,
            'card_present_flag': 0,
            'international_transaction_flag': 1,
            'suspicious_ip_flag': 1,
            'amount_to_balance_ratio': txn_amount / 85001.0,
            'payment_channel': channel,
            'authentication_type': auth
        }])
        input_encoded = pd.get_dummies(input_data, columns=['payment_channel', 'authentication_type'])
        input_encoded = input_encoded.reindex(columns=feature_cols, fill_value=0)

        prob = xgb_model.predict_proba(input_encoded)[0][1]
        if prob >= 0.5:
            st.error(f"HIGH FRAUD ALERT! Fraud Probability: {prob*100:.2f}%")
        else:
            st.success(f"Transaction Appears Safe. Fraud Probability: {prob*100:.2f}%")

with tab3:
    st.subheader("Credit Risk & Loan Default Explorer")
    selected_tier = st.selectbox("Filter by Customer Risk Tier", ["All", "Low Risk", "Medium Risk", "High Risk"])
    filtered_df = df if selected_tier == "All" else df[df["customer_risk_category"] == selected_tier]
    st.dataframe(filtered_df[['transaction_id', 'avg_monthly_balance', 'failed_transactions_last_30d', 'credit_risk_score', 'customer_risk_category', 'loan_default_flag']].head(100))