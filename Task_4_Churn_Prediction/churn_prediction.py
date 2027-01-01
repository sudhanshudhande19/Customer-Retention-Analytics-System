
# =====================================================
# Project: Customer Churn Analysis and Prediction
# Task 4: Churn Prediction
# =====================================================

import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier


# -----------------------------------------------------
# Load Dataset
# -----------------------------------------------------

df = pd.read_csv("Task_1_Data_Preparation/dataset/Telco-Customer-Churn.csv")
print("\n========== DATASET LOADED ==========")
print("Dataset Shape:", df.shape)


# -----------------------------------------------------
#Prepare Target Column
# -----------------------------------------------------

df["Churn"] = df["Churn"].map({
    "Yes": 1,
    "No": 0
})

# TotalCharges has blank strings, so convert it to numeric
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

# Remove customerID
df = df.drop("customerID", axis=1)


# -----------------------------------------------------
# Separate Features and Target
# -----------------------------------------------------

X = df.drop("Churn", axis=1)
y = df["Churn"]

print("\n========== FEATURES AND TARGET ==========")
print("Features Shape:", X.shape)
print("Target Shape:", y.shape)


# -----------------------------------------------------
# Identify Numerical and Categorical Columns
# -----------------------------------------------------

numeric_columns = X.select_dtypes(
    include=["int64", "float64"]
).columns

categorical_columns = X.select_dtypes(
    include=["object", "str"]
).columns

# -----------------------------------------------------
# Create Preprocessing Pipelines
# -----------------------------------------------------

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_columns),
    ("categorical", categorical_pipeline, categorical_columns)
])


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
# Logistic Regression Model
# -----------------------------------------------------

logistic_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

logistic_model.fit(X_train, y_train)

print("\nLogistic Regression Model Trained Successfully!")


# -----------------------------------------------------
# Decision Tree Model
# -----------------------------------------------------

decision_tree_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", DecisionTreeClassifier(
        random_state=42,
        max_depth=5
    ))
])

decision_tree_model.fit(X_train, y_train)

print("Decision Tree Model Trained Successfully!")


# -----------------------------------------------------
# Make Predictions
# -----------------------------------------------------

logistic_predictions = logistic_model.predict(X_test)

tree_predictions = decision_tree_model.predict(X_test)

print("\n========== SAMPLE PREDICTIONS ==========")

print("Actual Values:          ", y_test.iloc[:10].tolist())

print("Logistic Predictions:   ", logistic_predictions[:10].tolist())

print("Decision Tree Predictions:", tree_predictions[:10].tolist())


# -----------------------------------------------------
# Save Trained Models
# -----------------------------------------------------

os.makedirs("Task_4_Churn_Prediction/results", exist_ok=True)

joblib.dump(
    logistic_model,
    "Task_4_Churn_Prediction/results/logistic_regression_model.pkl"
)

joblib.dump(
    decision_tree_model,
    "Task_4_Churn_Prediction/results/decision_tree_model.pkl"
)

print("\n========== TASK 4 COMPLETED ==========")
print("Both models saved successfully!")
