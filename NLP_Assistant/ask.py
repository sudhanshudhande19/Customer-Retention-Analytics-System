
import sys
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import make_union

sys.path.append(str(Path(__file__).resolve().parent.parent / "Database"))

RATE = "COUNT(*) AS customers, ROUND(AVG(Churn='Yes')*100, 2) AS churn_percent"


def by(column):
    return f"SELECT {column}, {RATE} FROM customers GROUP BY {column} ORDER BY churn_percent DESC"


INTENTS = {
    "overall": (f"SELECT {RATE} FROM customers",
                ["what is the overall churn rate", "how many customers left the company", "total churn percentage"]),
    "contract": (by("Contract"),
                 ["churn by contract type", "which contract has the most churn", "do monthly contract customers leave more"]),
    "internet": (by("InternetService"),
                 ["churn by internet service", "do fiber optic users leave more", "which internet service has highest churn"]),
    "payment": (by("PaymentMethod"),
                ["churn by payment method", "which payment type has most churn", "do electronic check users leave"]),
    "gender": (by("gender"),
               ["churn by gender", "do males or females churn more", "compare men and women leaving"]),
    "charges": ("SELECT Churn, ROUND(AVG(MonthlyCharges), 2) AS avg_monthly, "
                "ROUND(AVG(TotalCharges), 2) AS avg_total FROM customers GROUP BY Churn",
                ["average monthly charges by churn", "do customers who leave pay higher bills", "average total charges"]),
    "tenure": ("SELECT Churn, ROUND(AVG(tenure), 2) AS avg_tenure_months FROM customers GROUP BY Churn",
               ["average tenure by churn", "how long do customers stay", "tenure of customers who left"]),
}

EXAMPLES = [(q, name) for name, (_, qs) in INTENTS.items() for q in qs]
vectorizer = make_union(TfidfVectorizer(stop_words="english"),
                        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)))
MATRIX = vectorizer.fit_transform([q for q, _ in EXAMPLES])


def detect_intent(question, threshold=0.4):
    scores = cosine_similarity(vectorizer.transform([question.lower()]), MATRIX)[0]
    best = scores.argmax()
    return EXAMPLES[best][1] if scores[best] >= threshold else None


def main():
    import pandas as pd
    from db_config import get_connection

    conn = get_connection()
    cur = conn.cursor()
    print("RetainIQ Assistant. Type a question, or 'exit' to quit.")
    while True:
        question = input("\nYou: ").strip()
        if question.lower() == "exit":
            break
        intent = detect_intent(question)
        if intent is None:
            print("Sorry, ask about churn, contract, internet, payment, gender, charges or tenure.")
            continue
        cur.execute(INTENTS[intent][0])
        print(pd.DataFrame(cur.fetchall(), columns=cur.column_names).to_string(index=False))
    conn.close()


if __name__ == "__main__":
    main()
