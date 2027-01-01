
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR
    / "Task_1_Data_Preparation"
    / 'dataset'
    / "Telco-Customer-Churn.csv"
)

MODEL_DIR = BASE_DIR / "Task_4_Churn_Prediction" / "results"

RESULT_DIR = Path(__file__).resolve().parent / "results"
RESULT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD DATASET
# ==========================================

df = pd.read_csv(DATA_PATH)

print("\n========== DATASET LOADED ==========")
print("Dataset Shape:", df.shape)


# ==========================================
# 3. PREPARE FEATURES AND TARGET
# ==========================================

df["Churn"] = df["Churn"].map({
    "Yes": 1,
    "No": 0
})

df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df = df.drop(columns=["customerID"])

X = df.drop(columns=["Churn"])
y = df["Churn"]


# ==========================================
# 4. TRAIN TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\n========== TEST DATA ==========")
print("X_test:", X_test.shape)
print("y_test:", y_test.shape)


# ==========================================
# 5. LOAD TRAINED MODELS
# ==========================================

logistic_model = joblib.load(
    MODEL_DIR / "logistic_regression_model.pkl"
)

decision_tree_model = joblib.load(
    MODEL_DIR / "decision_tree_model.pkl"
)

print("\nBoth models loaded successfully!")


# ==========================================
# 6. MAKE PREDICTIONS
# ==========================================

logistic_predictions = logistic_model.predict(X_test)

decision_tree_predictions = decision_tree_model.predict(X_test)


# ==========================================
# 7. EVALUATE MODELS
# ==========================================

def evaluate_model(model_name, actual, predicted):

    accuracy = accuracy_score(actual, predicted)
    precision = precision_score(actual, predicted, zero_division=0)
    recall = recall_score(actual, predicted, zero_division=0)
    f1 = f1_score(actual, predicted, zero_division=0)

    print(f"\n========== {model_name} ==========")

    print("Accuracy :", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall   :", round(recall, 4))
    print("F1 Score :", round(f1, 4))

    print("\nConfusion Matrix:")
    print(confusion_matrix(actual, predicted))

    print("\nClassification Report:")
    print(classification_report(
        actual,
        predicted,
        zero_division=0
    ))

    return {
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1
    }


# ==========================================
# 8. COMPARE BOTH MODELS
# ==========================================

logistic_results = evaluate_model(
    "Logistic Regression",
    y_test,
    logistic_predictions
)

decision_tree_results = evaluate_model(
    "Decision Tree",
    y_test,
    decision_tree_predictions
)

results_df = pd.DataFrame([
    logistic_results,
    decision_tree_results
])

print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))


# ==========================================
# 9. SAVE RESULTS
# ==========================================

results_df.to_csv(
    RESULT_DIR / "model_comparison.csv",
    index=False
)

print("\nModel comparison saved successfully!")

print("\n========== TASK 5 COMPLETED ==========")
