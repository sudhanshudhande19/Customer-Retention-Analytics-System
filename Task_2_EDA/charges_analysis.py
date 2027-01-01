
import pandas as pd

# Load Dataset
df = pd.read_csv("Task_1_Data_Preparation/dataset/Telco-Customer-Churn.csv")

# Convert TotalCharges into Numeric
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

# Fill Missing Values
df["TotalCharges"] = df["TotalCharges"].fillna(
    df["TotalCharges"].mean()
)

# 1. Average Monthly Charges by Churn
print("\n========== MONTHLY CHARGES ANALYSIS ==========")

monthly_analysis = df.groupby("Churn")["MonthlyCharges"].mean()

print(monthly_analysis)


# 2. Average Total Charges by Churn
print("\n========== TOTAL CHARGES ANALYSIS ==========")

total_analysis = df.groupby("Churn")["TotalCharges"].mean()

print(total_analysis)


# 3. Average Tenure by Churn
print("\n========== TENURE ANALYSIS ==========")

tenure_analysis = df.groupby("Churn")["tenure"].mean()

print(tenure_analysis)


# 4. Statistical Summary
print("\n========== CHARGES SUMMARY ==========")

print(df[["MonthlyCharges", "TotalCharges", "tenure"]].describe())
