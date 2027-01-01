"""Create the retainiq database and load the Telco CSV into MySQL."""
from pathlib import Path
import pandas as pd
from db_config import DB_NAME, get_connection

CSV = Path(__file__).resolve().parent.parent / "Task_1_Data_Preparation/dataset/Telco-Customer-Churn.csv"

df = pd.read_csv(CSV)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

columns = []
for name, dtype in df.dtypes.items():
    if dtype.kind == "i":
        columns.append(f"`{name}` INT")
    elif dtype.kind == "f":
        columns.append(f"`{name}` DECIMAL(10,2)")
    else:
        columns.append(f"`{name}` VARCHAR(40)")

conn = get_connection(database=None)
cur = conn.cursor()
cur.execute(f"CREATE DATABASE IF NOT EXISTS {DB_NAME}")
cur.execute(f"USE {DB_NAME}")
cur.execute("DROP TABLE IF EXISTS customers")
cur.execute(f"CREATE TABLE customers ({', '.join(columns)}, PRIMARY KEY (customerID))")

# Blank TotalCharges values are stored as NULL
rows = df.astype(object).where(df.notna(), None).values.tolist()
placeholders = ", ".join(["%s"] * len(df.columns))
cur.executemany(f"INSERT INTO customers VALUES ({placeholders})", rows)
conn.commit()

cur.execute("SELECT COUNT(*) FROM customers")
print("Rows loaded:", cur.fetchone()[0])
conn.close()
