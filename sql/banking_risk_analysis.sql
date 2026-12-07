CREATE DATABASE IF NOT EXISTS banking_analytics;
USE banking_analytics;

-- 1. Overall Fraud & Transaction Summary
SELECT 
    COUNT(*) AS total_transactions,
    SUM(fraud_flag) AS total_fraud_cases,
    ROUND(AVG(fraud_flag) * 100, 2) AS fraud_rate_pct,
    ROUND(SUM(transaction_amount), 2) AS total_transaction_volume,
    ROUND(SUM(CASE WHEN fraud_flag = 1 THEN transaction_amount ELSE 0 END), 2) AS fraud_loss_amount
FROM cleaned_banking_risk_data;

-- 2. Fraud Breakdown by Payment Channel
SELECT 
    payment_channel,
    COUNT(*) AS total_txns,
    SUM(fraud_flag) AS fraud_txns,
    ROUND(AVG(fraud_flag) * 100, 2) AS fraud_rate_pct
FROM cleaned_banking_risk_data
GROUP BY payment_channel
ORDER BY fraud_rate_pct DESC;

-- 3. Customer Risk Classification & Loan Default Summary
SELECT 
    customer_risk_category,
    COUNT(*) AS customer_count,
    ROUND(AVG(avg_monthly_balance), 2) AS avg_balance,
    SUM(loan_default_flag) AS total_defaults,
    ROUND(AVG(loan_default_flag) * 100, 2) AS default_rate_pct
FROM cleaned_banking_risk_data
GROUP BY customer_risk_category;

-- 4. High-Risk Suspicious IP & International Transactions
SELECT 
    transaction_id,
    transaction_amount,
    anomaly_score,
    credit_risk_score,
    payment_channel
FROM cleaned_banking_risk_data
WHERE fraud_flag = 1 AND suspicious_ip_flag = 1 AND international_transaction_flag = 1
ORDER BY transaction_amount DESC
LIMIT 20;