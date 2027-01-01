
import pandas as pd

# Load Dataset
df = pd.read_csv("Task_1_Data_Preparation/dataset/Telco-Customer-Churn.csv")

# 1. Count Male and Female Customers
print("========== GENDER COUNT ==========")
print(df["gender"].value_counts())

# 2. Gender-wise Churn Count
print("\n========== GENDER-WISE CHURN COUNT ==========")
gender_churn = pd.crosstab(
    df["gender"],
    df["Churn"]
)

print(gender_churn)

# 3. Gender-wise Churn Percentage
print("\n========== GENDER-WISE CHURN PERCENTAGE ==========")
gender_percentage = pd.crosstab(
    df["gender"],
    df["Churn"],
    normalize="index"
) * 100

print(gender_percentage.round(2))
