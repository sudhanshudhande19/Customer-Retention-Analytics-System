
import pandas as pd

# Load Dataset
df = pd.read_csv("Task_1_Data_Preparation/dataset/Telco-Customer-Churn.csv")

# 1. Contract-wise Churn Analysis
print("\n========== CONTRACT ANALYSIS ==========")

contract_churn = pd.crosstab(
    df["Contract"],
    df["Churn"]
)

print(contract_churn)


# 2. Contract-wise Churn Percentage
print("\n========== CONTRACT CHURN PERCENTAGE ==========")

contract_percentage = pd.crosstab(
    df["Contract"],
    df["Churn"],
    normalize="index"
) * 100

print(contract_percentage.round(2))


# 3. Internet Service Analysis
print("\n========== INTERNET SERVICE ANALYSIS ==========")

internet_churn = pd.crosstab(
    df["InternetService"],
    df["Churn"]
)

print(internet_churn)


# 4. Internet Service Churn Percentage
print("\n========== INTERNET CHURN PERCENTAGE ==========")

internet_percentage = pd.crosstab(
    df["InternetService"],
    df["Churn"],
    normalize="index"
) * 100

print(internet_percentage.round(2))


# 5. Payment Method Analysis
print("\n========== PAYMENT METHOD ANALYSIS ==========")

payment_churn = pd.crosstab(
    df["PaymentMethod"],
    df["Churn"]
)

print(payment_churn)


# 6. Payment Method Churn Percentage
print("\n========== PAYMENT CHURN PERCENTAGE ==========")

payment_percentage = pd.crosstab(
    df["PaymentMethod"],
    df["Churn"],
    normalize="index"
) * 100

print(payment_percentage.round(2))
