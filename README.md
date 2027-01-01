# Customer Retention Analytics System

Customer churn analysis and prediction with Python, MySQL, Machine Learning and NLP.

**Intern:** Sudhanshu Ravindra Dhande | 
**Domain:** Data Science

## Overview

This system studies why telecom customers leave, predicts which customers may churn, and lets you query the data by typing questions in English.

## Features

- Data cleaning and preparation
- Exploratory data analysis with charts
- Churn prediction (Logistic Regression and Decision Tree)
- Model evaluation and comparison
- MySQL database with ready-made business queries
- NLP assistant that turns English questions into SQL results

## Internship Tasks

| Task | Title |
|---|---|
| 1 | Data Preparation |
| 2 | Exploratory Data Analysis |
| 4 | Churn Prediction Model |
| 5 | Model Evaluation and Interpretation |

The assignment asks for any 4 of 6 tasks. **MySQL integration and the NLP assistant are additional enhancements** beyond these tasks.

## Tech Stack

- Python 
- Pandas 
- NumPy 
- Matplotlib 
- Seaborn 
- Scikit-learn
- Joblib 
- MySQL

## Dataset

IBM Telco Customer Churn: 7,043 rows, 21 columns, target column `Churn`.

## Key Insights

| Segment | Churn rate |
|---|---:|
| Overall | 26.54% |
| Month-to-month contract | 42.71% |
| Two-year contract | 2.83% |
| Fiber optic internet | 41.89% |
| Electronic check payment | 45.29% |

Customers who left had an average tenure of 17.98 months, compared with 37.57 months for those who stayed.

## Model Results (test set)

| Metric | Logistic Regression | Decision Tree |
|---|---:|---:|
| Accuracy | 80.55% | 79.84% |
| Precision | 65.72% | 63.47% |
| Recall | 55.88% | 56.68% |
| F1-Score | 60.40% | 59.89% |

Logistic Regression is better on accuracy, precision and F1-score. The Decision Tree has slightly higher recall.

## NLP Assistant

The question is converted to a TF-IDF vector (words and character n-grams). Cosine similarity finds the closest example question, and its predefined SQL query runs on MySQL. Questions with low similarity are rejected, and user text is never placed inside SQL.

```text
You: churn by contract
      Contract  customers churn_percent
Month-to-month       3875         42.71
      One year       1473         11.27
      Two year       1695          2.83
```

Sample questions:

- what is the overall churn rate
- which contract has the most churn
- do fiber optic users leave more
- churn by payment method
- do males or females churn more
- average monthly charges by churn
- how long do customers stay

**Limitation:** it supports only seven topics (overall, contract, internet, payment, gender, charges, tenure) and does not understand filters or combined questions.

## Project Structure

```text
Customer_Retention_Analytics_System/
├── Task_1_Data_Preparation/
├── Task_2_EDA/
├── Task_4_Churn_Prediction/
├── Task_5_Model_Evaluation/
├── Database/          # db_config.py, load_data.py, queries.sql
├── NLP_Assistant/     # ask.py
├── requirements.txt
└── README.md
```

## Setup

Requires Python and a running MySQL server. Run all commands from the project root.

```bash
pip install -r requirements.txt
```

Set your MySQL login (Windows PowerShell):

```powershell
$env:MYSQL_USER="root"
$env:MYSQL_PASSWORD="your_password"
```

Linux / macOS:

```bash
export MYSQL_USER=root
export MYSQL_PASSWORD=your_password
```

## Run

```bash
python Task_1_Data_Preparation/data_preparation.py
python Task_2_EDA/eda.py
python Task_2_EDA/visualization.py
python Task_4_Churn_Prediction/churn_prediction.py
python Task_5_Model_Evaluation/model_evaluation.py
python Database/load_data.py
python NLP_Assistant/ask.py
```

Run Task 4 before Task 5. `load_data.py` recreates the `customers` table each time.

---

**Prepared by:** Sudhanshu Ravindra Dhande