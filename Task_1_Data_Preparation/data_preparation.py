
# =====================================================
# Project: Customer Churn Analysis and Prediction
# Task 1: Data Preparation
# =====================================================

import pandas as pd
from sklearn.model_selection import train_test_split


# -----------------------------------------------------
# Load Dataset
# -----------------------------------------------------

df = pd.read_csv("Task_1_Data_Preparation/dataset/Telco-Customer-Churn.csv")

print("\n========== DATASET LOADED ==========")
print(df.head())


# -----------------------------------------------------
# Explore Dataset
# -----------------------------------------------------

print("\n========== DATASET SHAPE ==========")
print(df.shape)

print("\n========== DATASET INFORMATION ==========")
df.info()

print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe())

print("\n========== COLUMN DATA TYPES ==========")
print(df.dtypes)


# -----------------------------------------------------
# Check Missing Values
# -----------------------------------------------------

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())


# -----------------------------------------------------
# Check Duplicate Rows
# -----------------------------------------------------

print("\n========== DUPLICATE ROWS ==========")
print(df.duplicated().sum())

df = df.drop_duplicates()


# -----------------------------------------------------
# Convert TotalCharges into Numeric
# -----------------------------------------------------

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

print("\n========== MISSING TOTAL CHARGES ==========")
print(df["TotalCharges"].isnull().sum())


# -----------------------------------------------------
# Handle Missing Values
# -----------------------------------------------------

mean_value = df["TotalCharges"].mean()

df["TotalCharges"] = df["TotalCharges"].fillna(mean_value)

print("\n========== MISSING VALUES AFTER HANDLING ==========")
print(df.isnull().sum().sum())


# -----------------------------------------------------
# Explore Categorical Columns
# -----------------------------------------------------

print("\n========== CATEGORICAL COLUMNS ==========")

categorical_cols = df.select_dtypes(
    include="object"
).columns

print(categorical_cols)


# -----------------------------------------------------
# Convert Target Column into Numeric
# -----------------------------------------------------

df["Churn"] = df["Churn"].map({
    "Yes": 1,
    "No": 0
})

print("\n========== CHURN VALUE COUNTS ==========")
print(df["Churn"].value_counts())


# -----------------------------------------------------
# Remove Customer ID
# -----------------------------------------------------

df = df.drop("customerID", axis=1)


# -----------------------------------------------------
# Encode Categorical Columns
# -----------------------------------------------------

df = pd.get_dummies(
    df,
    drop_first=True,
    dtype=int
)

print("\n========== ENCODED DATASET ==========")
print(df.head())

print("\n========== FINAL DATA TYPES ==========")
print(df.dtypes)


# -----------------------------------------------------
# Separate Features and Target
# -----------------------------------------------------

X = df.drop("Churn", axis=1)

y = df["Churn"]

print("\n========== FEATURES AND TARGET ==========")
print("X Shape:", X.shape)
print("y Shape:", y.shape)


# -----------------------------------------------------
# Split Training and Testing Data
# -----------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\n========== TRAIN TEST SPLIT ==========")

print("X_train:", X_train.shape)
print("X_test:", X_test.shape)

print("y_train:", y_train.shape)
print("y_test:", y_test.shape)


# -----------------------------------------------------
# Final Verification
# -----------------------------------------------------

print("\n========== FINAL VERIFICATION ==========")

print("Total Rows:", len(df))
print("Total Features:", X.shape[1])

print("Missing Values:", df.isnull().sum().sum())
print("Duplicate Rows:", df.duplicated().sum())

print("\nTASK 1 DATA PREPARATION COMPLETED!")
