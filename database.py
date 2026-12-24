import mysql.connector
import os
from dotenv import load_dotenv

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), ".env"))


def get_connection():
    connection = mysql.connector.connect(
        host=os.getenv("DB_HOST"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        database=os.getenv("DB_NAME")
    )
    return connection


def get_history():
    connection = get_connection()
    cursor = connection.cursor(dictionary=True)

    cursor.execute(
        "SELECT * FROM recognition_history ORDER BY id DESC"
    )

    history = cursor.fetchall()

    cursor.close()
    connection.close()

    return history


def clear_history():
    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute("DELETE FROM recognition_history")

    connection.commit()

    cursor.close()
    connection.close()


def delete_record(record_id):
    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute(
        "DELETE FROM recognition_history WHERE id = %s",
        (record_id,)
    )

    connection.commit()

    cursor.close()
    connection.close()


def search_history(search_term):
    connection = get_connection()
    cursor = connection.cursor(dictionary=True)

    query = """
        SELECT * FROM recognition_history
        WHERE CAST(id AS CHAR) LIKE %s
        OR predicted_letter LIKE %s
        ORDER BY id DESC
    """

    search_value = f"%{search_term}%"
    cursor.execute(query, (search_value, search_value))

    history = cursor.fetchall()

    cursor.close()
    connection.close()

    return history


def get_dashboard_stats():
    connection = get_connection()
    cursor = connection.cursor(dictionary=True)

    cursor.execute("""
        SELECT COUNT(*) AS total_predictions,
               COUNT(DISTINCT predicted_letter) AS different_letters
        FROM recognition_history
    """)

    stats = cursor.fetchone()

    cursor.execute("""
        SELECT predicted_letter, COUNT(*) AS total
        FROM recognition_history
        GROUP BY predicted_letter
        ORDER BY total DESC
        LIMIT 1
    """)

    most_common = cursor.fetchone()

    cursor.close()
    connection.close()

    stats["most_common_letter"] = (
        most_common["predicted_letter"] if most_common else "N/A"
    )

    return stats


def get_letter_counts():
    connection = get_connection()
    cursor = connection.cursor(dictionary=True)

    cursor.execute("""
        SELECT predicted_letter, COUNT(*) AS total
        FROM recognition_history
        GROUP BY predicted_letter
        ORDER BY predicted_letter
    """)

    results = cursor.fetchall()

    cursor.close()
    connection.close()

    return results


def get_recent_predictions():
    connection = get_connection()
    cursor = connection.cursor(dictionary=True)

    cursor.execute("""
        SELECT * FROM recognition_history
        ORDER BY id DESC
        LIMIT 5
    """)

    records = cursor.fetchall()

    cursor.close()
    connection.close()

    return records