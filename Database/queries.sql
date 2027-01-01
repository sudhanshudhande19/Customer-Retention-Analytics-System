USE retainiq;

-- Overall churn rate
SELECT COUNT(*) AS customers, ROUND(AVG(Churn='Yes')*100, 2) AS churn_percent FROM customers;

-- Churn by contract type
SELECT Contract, COUNT(*) AS customers, ROUND(AVG(Churn='Yes')*100, 2) AS churn_percent
FROM customers GROUP BY Contract ORDER BY churn_percent DESC;

-- Monthly revenue lost to churn
SELECT ROUND(SUM(MonthlyCharges), 2) AS lost_monthly_revenue FROM customers WHERE Churn='Yes';

-- High-value customers at risk
SELECT customerID, tenure, MonthlyCharges FROM customers
WHERE Churn='No' AND Contract='Month-to-month' AND MonthlyCharges > 90
ORDER BY MonthlyCharges DESC LIMIT 20;
