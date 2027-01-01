"""MySQL connection settings, read from environment variables."""
import os
import mysql.connector

DB_NAME = "retainiq"


def get_connection(database=DB_NAME):
    return mysql.connector.connect(
        host=os.getenv("MYSQL_HOST", "localhost"),
        user=os.getenv("MYSQL_USER", "root"),
        password=os.getenv("MYSQL_PASSWORD", "password"),
        database=database,
    )
