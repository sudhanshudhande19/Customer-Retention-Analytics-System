import pandas as pd
import matplotlib.pyplot as plt

# Load Dataset
df = pd.read_csv("Task_1_Data_Preparation/dataset/Telco-Customer-Churn.csv")

# Count Churn Customers
print("Churn Count:")
print(df["Churn"].value_counts())

# Calculate Churn Percentage
print("\nChurn Percentage:")
print(df["Churn"].value_counts(normalize=True) * 100)

# Total Customers
print("\nTotal Customers:", len(df))