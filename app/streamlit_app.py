import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

# ---------------------------------------------------------
# 1. PAGE CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="Banking Fraud Detection & Risk Analytics",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------
# 2. CUSTOM INSTITUTIONAL CSS (NO EMOJIS / NO ICONS)
# ---------------------------------------------------------
st.markdown("""
<style>
    /* Main background and typography */
    .stApp {
        background-color: #F8FAFC;
        color: #0F172A;
        font-family: 'Inter', 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
    }

    /* Hide default Streamlit top decoration */
    header[data-testid="stHeader"] {
        background-color: rgba(248, 250, 252, 0.9);
    }

    /* Executive Header Banner */
    .exec-banner {
        background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%);
        padding: 28px 34px;
        border-radius: 10px;
        margin-bottom: 24px;
        border-left: 6px solid #2563EB;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.08);
    }
    .exec-banner h1 {
        color: #FFFFFF;
        font-size: 28px;
        font-weight: 700;
        margin: 0 0 6px 0;
        letter-spacing: -0.3px;
    }
    .exec-banner p {
        color: #CBD5E1;
        font-size: 14px;
        margin: 0;
        font-weight: 400;
    }

    /* Custom KPI Metric Cards */
    .kpi-card {
        background-color: #FFFFFF;
        border-radius: 8px;
        padding: 20px 22px;
        border: 1px solid #E2E8F0;
        border-top: 4px solid #1E3A8A;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
        margin-bottom: 12px;
    }
    .kpi-card.alert {
        border-top-color: #DC2626;
    }
    .kpi-card.warning {
        border-top-color: #D97706;
    }
    .kpi-card.success {
        border-top-color: #059669;
    }
    .kpi-title {
        font-size: 12px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.6px;
        color: #64748B;
        margin-bottom: 8px;
    }
    .kpi-value {
        font-size: 28px;
        font-weight: 700;
        color: #0F172A;
        line-height: 1.1;
        margin-bottom: 6px;
    }
    .kpi-subtext {
        font-size: 12px;
        color: #475569;
    }

    /* Section Headers */
    .section-header {
        font-size: 18px;
        font-weight: 700;
        color: #0F172A;
        margin: 18px 0 12px 0;
        padding-bottom: 8px;
        border-bottom: 2px solid #E2E8F0;
    }

    /* Chart Container Cards */
    .chart-box {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 16px;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
    }

    /* Tab Styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #FFFFFF;
        padding: 6px 10px;
        border-radius: 8px;
        border: 1px solid #E2E8F0;
    }
    .stTabs [data-baseweb="tab"] {
        height: 40px;
        font-weight: 600;
        font-size: 14px;
        color: #475569;
        border-radius: 6px;
        padding: 0 18px;
    }
    .stTabs [aria-selected="true"] {
        background-color: #0F172A !important;
        color: #FFFFFF !important;
    }

    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8F0;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# 3. LOAD DATA & TRAINED MODELS
# ---------------------------------------------------------
@st.cache_data
def load_data():
    return pd.read_csv("data/processed/cleaned_banking_risk_data.csv")

@st.cache_resource
def load_models():
    xgb = joblib.load("models/fraud_xgboost_model.pkl")
    loan_model = joblib.load("models/loan_default_model.pkl")
    cols = joblib.load("models/feature_columns.pkl")
    return xgb, loan_model, cols

df = load_data()
xgb_model, loan_default_model, feature_cols = load_models()

# ---------------------------------------------------------
# 4. SIDEBAR CONTROLS
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("### Portfolio Filters")
    st.caption("Filter executive metrics and charts across channels and security tiers.")

    channels = ["All Channels"] + sorted(df["payment_channel"].unique().tolist())
    selected_channel = st.selectbox("Payment Channel", channels)

    auth_types = ["All Methods"] + sorted(df["authentication_type"].unique().tolist())
    selected_auth = st.selectbox("Authentication Method", auth_types)

    risk_tiers = ["All Tiers", "Low Risk", "Medium Risk", "High Risk"]
    selected_tier = st.selectbox("Customer Risk Tier", risk_tiers)

    st.markdown("---")
    st.markdown("### Model Benchmarks")
    st.markdown("""
    - **Fraud Model:** XGBoost Classifier
    - **Validation Accuracy:** 95.15%
    - **Credit Risk Model:** Random Forest
    - **Dataset Volume:** 10,000 Records
    """)

# Apply Sidebar Filters
filtered_df = df.copy()
if selected_channel != "All Channels":
    filtered_df = filtered_df[filtered_df["payment_channel"] == selected_channel]
if selected_auth != "All Methods":
    filtered_df = filtered_df[filtered_df["authentication_type"] == selected_auth]
if selected_tier != "All Tiers":
    filtered_df = filtered_df[filtered_df["customer_risk_category"] == selected_tier]

# ---------------------------------------------------------
# 5. EXECUTIVE BANNER
# ---------------------------------------------------------
st.markdown("""
<div class="exec-banner">
    <h1>Banking Fraud Detection & Risk Analytics System</h1>
    <p>Enterprise Transaction Surveillance, Machine Learning Fraud Scoring, and Credit Default Intelligence</p>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# 6. MAIN NAVIGATION TABS
# ---------------------------------------------------------
tab1, tab2, tab3 = st.tabs([
    "Executive Risk Overview",
    "Real-Time Transaction Scorer",
    "Credit Risk & Loan Default Analysis"
])

# =========================================================
# TAB 1: EXECUTIVE RISK OVERVIEW
# =========================================================
with tab1:
    st.markdown('<div class="section-header">Key Portfolio Indicators</div>', unsafe_allow_html=True)

    total_txns = len(filtered_df)
    fraud_txns = int(filtered_df["fraud_flag"].sum())
    fraud_rate = (fraud_txns / total_txns * 100) if total_txns > 0 else 0.0
    fraud_loss = filtered_df.loc[filtered_df["fraud_flag"] == 1, "transaction_amount"].sum()
    high_risk_count = int((filtered_df["customer_risk_category"] == "High Risk").sum())

    k1, k2, k3, k4 = st.columns(4)

    with k1:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title">Total Transactions</div>
            <div class="kpi-value">{total_txns:,}</div>
            <div class="kpi-subtext">Filtered portfolio volume</div>
        </div>
        """, unsafe_allow_html=True)

    with k2:
        st.markdown(f"""
        <div class="kpi-card alert">
            <div class="kpi-title">Detected Fraud Cases</div>
            <div class="kpi-value">{fraud_txns:,}</div>
            <div class="kpi-subtext">Fraud incidence rate: {fraud_rate:.2f}%</div>
        </div>
        """, unsafe_allow_html=True)

    with k3:
        st.markdown(f"""
        <div class="kpi-card warning">
            <div class="kpi-title">Fraud Exposure Value</div>
            <div class="kpi-value">${fraud_loss:,.0f}</div>
            <div class="kpi-subtext">Total flagged transaction value</div>
        </div>
        """, unsafe_allow_html=True)

    with k4:
        st.markdown(f"""
        <div class="kpi-card success">
            <div class="kpi-title">High-Risk Accounts</div>
            <div class="kpi-value">{high_risk_count:,}</div>
            <div class="kpi-subtext">Credit risk score above 55</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="section-header">Transaction & Fraud Analytics</div>', unsafe_allow_html=True)

    col_left, col_right = st.columns(2)

    with col_left:
        channel_summary = (
            filtered_df.groupby("payment_channel", as_index=False)
            .agg(
                Total_Transactions=("transaction_id", "count"),
                Fraud_Cases=("fraud_flag", "sum")
            )
            .sort_values("Fraud_Cases", ascending=True)
        )
        fig_channel = px.bar(
            channel_summary,
            x="Fraud_Cases",
            y="payment_channel",
            orientation="h",
            text="Fraud_Cases",
            title="Fraud Incidence by Payment Channel",
            labels={"Fraud_Cases": "Detected Fraud Cases", "payment_channel": "Payment Channel"},
            color_discrete_sequence=["#1E3A8A"]
        )
        fig_channel.update_traces(textposition="outside")
        fig_channel.update_layout(
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            margin=dict(l=20, r=40, t=50, b=20),
            height=360,
            xaxis=dict(showgrid=True, gridcolor="#F1F5F9"),
            yaxis=dict(showgrid=False)
        )
        st.plotly_chart(fig_channel, use_container_width=True)

    with col_right:
        risk_summary = (
            filtered_df["customer_risk_category"]
            .value_counts()
            .reindex(["Low Risk", "Medium Risk", "High Risk"])
            .dropna()
            .reset_index()
        )
        risk_summary.columns = ["Risk_Tier", "Customer_Count"]

        color_map = {
            "Low Risk": "#059669",
            "Medium Risk": "#D97706",
            "High Risk": "#DC2626"
        }
        fig_risk = px.pie(
            risk_summary,
            names="Risk_Tier",
            values="Customer_Count",
            hole=0.55,
            title="Customer Credit Risk Tier Distribution",
            color="Risk_Tier",
            color_discrete_map=color_map
        )
        fig_risk.update_traces(textinfo="percent+label", textfont_size=13)
        fig_risk.update_layout(
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            margin=dict(l=20, r=20, t=50, b=20),
            height=360,
            showlegend=False
        )
        st.plotly_chart(fig_risk, use_container_width=True)

    col_bottom_1, col_bottom_2 = st.columns(2)

    with col_bottom_1:
        hourly_fraud = (
            filtered_df.groupby("transaction_time_hour", as_index=False)
            .agg(Fraud_Rate=("fraud_flag", lambda x: round(x.mean() * 100, 2)))
        )
        fig_hour = px.line(
            hourly_fraud,
            x="transaction_time_hour",
            y="Fraud_Rate",
            markers=True,
            title="Hourly Fraud Rate Trend (24-Hour Cycle)",
            labels={"transaction_time_hour": "Hour of Day (0 - 23)", "Fraud_Rate": "Fraud Rate (%)"},
            color_discrete_sequence=["#DC2626"]
        )
        fig_hour.update_layout(
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            margin=dict(l=20, r=20, t=50, b=20),
            height=340,
            xaxis=dict(dtick=2, showgrid=False),
            yaxis=dict(showgrid=True, gridcolor="#F1F5F9")
        )
        st.plotly_chart(fig_hour, use_container_width=True)

    with col_bottom_2:
        auth_summary = (
            filtered_df.groupby("authentication_type", as_index=False)
            .agg(
                Fraud_Cases=("fraud_flag", "sum"),
                Legit_Cases=("fraud_flag", lambda x: (x == 0).sum())
            )
        )
        fig_auth = px.bar(
            auth_summary,
            x="authentication_type",
            y=["Legit_Cases", "Fraud_Cases"],
            barmode="group",
            title="Transaction Volume by Authentication Method",
            labels={"value": "Transaction Count", "authentication_type": "Authentication Method", "variable": "Status"},
            color_discrete_map={"Legit_Cases": "#94A3B8", "Fraud_Cases": "#1E3A8A"}
        )
        fig_auth.update_layout(
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            margin=dict(l=20, r=20, t=50, b=20),
            height=340,
            legend_title_text="Classification",
            yaxis=dict(showgrid=True, gridcolor="#F1F5F9")
        )
        st.plotly_chart(fig_auth, use_container_width=True)


# =========================================================
# TAB 2: REAL-TIME TRANSACTION SCORER
# =========================================================
with tab2:
    st.markdown('<div class="section-header">Real-Time Transaction Fraud Scoring Engine</div>', unsafe_allow_html=True)
    st.write("Enter transaction parameters below to evaluate fraud probability using the trained XGBoost classifier.")

    with st.form("fraud_prediction_form"):
        c1, c2, c3 = st.columns(3)
        txn_amount = c1.number_input("Transaction Amount ($)", min_value=1.0, max_value=100000.0, value=14500.0, step=100.0)
        anomaly_score = c2.slider("Behavioral Anomaly Score (0.00 - 1.00)", 0.0, 1.0, 0.72, step=0.01)
        device_risk = c3.slider("Device Risk Score (0 - 100)", 0.0, 100.0, 62.0, step=1.0)

        c4, c5, c6 = st.columns(3)
        geo_dist = c4.number_input("Geographic Distance (km)", min_value=0, max_value=20000, value=3800, step=50)
        channel = c5.selectbox("Payment Channel", ["Mobile App", "Web Banking", "POS Terminal", "ATM"])
        auth = c6.selectbox("Authentication Type", ["OTP", "Two-Factor Authentication", "Password Only", "Biometric"])

        c7, c8, c9 = st.columns(3)
        avg_balance = c7.number_input("Average Monthly Balance ($)", min_value=100.0, max_value=1000000.0, value=95000.0, step=500.0)
        failed_30d = c8.number_input("Failed Transactions (Last 30 Days)", min_value=0, max_value=50, value=6)
        suspicious_ip = c9.selectbox("Suspicious IP Flag", ["No (0)", "Yes (1)"])

        submitted = st.form_submit_button("Evaluate Transaction Risk")

    if submitted:
        ip_val = 1 if "Yes" in suspicious_ip else 0
        input_data = pd.DataFrame([{
            "transaction_amount": txn_amount,
            "login_attempts": 4,
            "device_risk_score": device_risk,
            "transfer_frequency": 28,
            "anomaly_score": anomaly_score,
            "account_age_days": 1450,
            "transaction_time_hour": 15,
            "failed_transactions_last_30d": failed_30d,
            "avg_monthly_balance": avg_balance,
            "daily_transaction_count": 40,
            "geo_distance_km": geo_dist,
            "session_duration_minutes": 22,
            "transaction_velocity_score": 55.0,
            "card_present_flag": 0,
            "international_transaction_flag": 1 if geo_dist > 1000 else 0,
            "suspicious_ip_flag": ip_val,
            "amount_to_balance_ratio": txn_amount / (avg_balance + 1.0),
            "payment_channel": channel,
            "authentication_type": auth
        }])

        input_encoded = pd.get_dummies(input_data, columns=["payment_channel", "authentication_type"])
        input_encoded = input_encoded.reindex(columns=feature_cols, fill_value=0)

        fraud_prob = float(xgb_model.predict_proba(input_encoded)[0][1])

        res_col1, res_col2 = st.columns([1, 1])

        with res_col1:
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=round(fraud_prob * 100, 2),
                number={"suffix": "%"},
                title={"text": "Predicted Fraud Probability"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#DC2626" if fraud_prob >= 0.5 else "#059669"},
                    "steps": [
                        {"range": [0, 30], "color": "#DCFCE7"},
                        {"range": [30, 60], "color": "#FEF3C7"},
                        {"range": [60, 100], "color": "#FEE2E2"}
                    ],
                    "threshold": {
                        "line": {"color": "#0F172A", "width": 3},
                        "thickness": 0.75,
                        "value": 50
                    }
                }
            ))
            fig_gauge.update_layout(height=300, margin=dict(l=20, r=20, t=50, b=20), paper_bgcolor="#FFFFFF")
            st.plotly_chart(fig_gauge, use_container_width=True)

        with res_col2:
            st.markdown("### Decision Summary")
            if fraud_prob >= 0.50:
                st.error(f"ACTION REQUIRED: High Fraud Risk Detected ({fraud_prob*100:.2f}% probability). Recommend blocking transaction and triggering step-up identity verification.")
            else:
                st.success(f"APPROVED: Transaction Within Normal Risk Threshold ({fraud_prob*100:.2f}% probability). Cleared for standard settlement.")

            st.markdown(f"""
            - **Transaction Amount:** ${txn_amount:,.2f}
            - **Channel & Auth:** {channel} via {auth}
            - **Anomaly Score:** {anomaly_score:.2f} / 1.00
            - **Amount-to-Balance Ratio:** {(txn_amount / (avg_balance + 1.0)):.3f}
            """)


# =========================================================
# TAB 3: CREDIT RISK & LOAN DEFAULT ANALYSIS
# =========================================================
with tab3:
    st.markdown('<div class="section-header">Customer Credit Risk & Loan Default Intelligence</div>', unsafe_allow_html=True)

    c_left, c_right = st.columns(2)

    with c_left:
        tier_stats = (
            filtered_df.groupby("customer_risk_category", as_index=False)
            .agg(
                Avg_Balance=("avg_monthly_balance", "mean"),
                Default_Rate=("loan_default_flag", lambda x: round(x.mean() * 100, 2)),
                Avg_Credit_Score=("credit_risk_score", "mean")
            )
        )
        fig_default = px.bar(
            tier_stats,
            x="customer_risk_category",
            y="Default_Rate",
            text="Default_Rate",
            title="Loan Default Rate (%) by Customer Risk Tier",
            labels={"customer_risk_category": "Customer Risk Tier", "Default_Rate": "Default Rate (%)"},
            color="customer_risk_category",
            color_discrete_map={"Low Risk": "#059669", "Medium Risk": "#D97706", "High Risk": "#DC2626"}
        )
        fig_default.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_default.update_layout(
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            showlegend=False,
            height=350,
            yaxis=dict(range=[0, 100], showgrid=True, gridcolor="#F1F5F9")
        )
        st.plotly_chart(fig_default, use_container_width=True)

    with c_right:
        sample_df = filtered_df.sample(min(1000, len(filtered_df)), random_state=42)
        fig_scatter = px.scatter(
            sample_df,
            x="avg_monthly_balance",
            y="credit_risk_score",
            color="customer_risk_category",
            title="Monthly Balance vs. Credit Risk Score (Sampled Accounts)",
            labels={"avg_monthly_balance": "Average Monthly Balance ($)", "credit_risk_score": "Credit Risk Score (0-100)"},
            color_discrete_map={"Low Risk": "#059669", "Medium Risk": "#D97706", "High Risk": "#DC2626"},
            opacity=0.7
        )
        fig_scatter.update_layout(
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            height=350,
            legend_title_text="Risk Tier"
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

    st.markdown('<div class="section-header">High-Priority Account Surveillance Table</div>', unsafe_allow_html=True)

    display_cols = [
        "transaction_id",
        "payment_channel",
        "transaction_amount",
        "avg_monthly_balance",
        "failed_transactions_last_30d",
        "credit_risk_score",
        "customer_risk_category",
        "loan_default_flag",
        "fraud_probability"
    ]
    available_cols = [c for c in display_cols if c in filtered_df.columns]

    st.dataframe(
        filtered_df[available_cols]
        .sort_values(by="credit_risk_score", ascending=False)
        .head(100),
        use_container_width=True,
        hide_index=True
    )