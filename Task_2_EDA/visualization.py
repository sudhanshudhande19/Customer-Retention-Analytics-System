import os

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load Dataset
df = pd.read_csv("Task_1_Data_Preparation/dataset/Telco-Customer-Churn.csv")

# Convert TotalCharges into numeric
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].mean())

os.makedirs("Task_2_EDA/charts", exist_ok=True)

sns.set_theme(style="whitegrid", palette="Set2")
order = ["No", "Yes"]


def save_chart(title, xlabel, ylabel, filename):
    plt.title(title, fontsize=14, fontweight="bold")
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(f"Task_2_EDA/charts/{filename}", dpi=150)
    plt.show()
    plt.close()


# 1. Churn Count Chart
plt.figure(figsize=(7, 5))
ax = sns.countplot(data=df, x="Churn", order=order, hue="Churn", legend=False)
for bars in ax.containers:
    ax.bar_label(bars)
save_chart("Customer Churn Count", "Churn", "Number of Customers", "churn_count.png")


# 2. Contract-wise Churn Chart
contract_churn = (
    pd.crosstab(df["Contract"], df["Churn"], normalize="index") * 100
).reset_index().melt(id_vars="Contract", value_name="Percentage")

plt.figure(figsize=(8, 5))
ax = sns.barplot(data=contract_churn, x="Contract", y="Percentage",
                 hue="Churn", hue_order=order)
for bars in ax.containers:
    ax.bar_label(bars, fmt="%.1f%%")
save_chart("Contract-wise Churn Percentage", "Contract Type", "Percentage",
           "contract_churn.png")


# 3 & 4. Average Monthly Charges and Average Tenure
for column, title, ylabel, filename in [
    ("MonthlyCharges", "Average Monthly Charges by Churn",
     "Average Monthly Charges", "monthly_charges.png"),
    ("tenure", "Average Tenure by Churn",
     "Average Tenure (Months)", "average_tenure.png"),
]:
    plt.figure(figsize=(7, 5))
    ax = sns.barplot(data=df, x="Churn", y=column, order=order,
                     hue="Churn", legend=False, errorbar=None)
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.2f")
    save_chart(title, "Churn", ylabel, filename)


# 5. Monthly Charges Distribution (KDE Plot)
plt.figure(figsize=(8, 5))
sns.kdeplot(data=df, x="MonthlyCharges", hue="Churn", hue_order=order,
            fill=True, common_norm=False, cut=0)
save_chart("Monthly Charges Distribution", "Monthly Charges", "Density",
           "charges_distribution.png")


# 6. Tenure Box Plot
plt.figure(figsize=(7, 5))
sns.boxplot(data=df, x="Churn", y="tenure", order=order,
            hue="Churn", legend=False)
save_chart("Tenure Spread by Churn", "Churn", "Tenure (Months)",
           "tenure_boxplot.png")


# 7. Correlation Heatmap
numeric = df[["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]].copy()
numeric["Churn"] = df["Churn"].map({"No": 0, "Yes": 1})

plt.figure(figsize=(8, 6))
sns.heatmap(numeric.corr(), annot=True, fmt=".2f", cmap="coolwarm",
            vmin=-1, vmax=1)
save_chart("Correlation Heatmap", "", "", "correlation_heatmap.png")

print("\nAll charts created successfully!")