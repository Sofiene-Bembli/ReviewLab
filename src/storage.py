import os
import sqlite3
import unicodedata
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def text_key(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


@contextmanager
def connect():
    path = Path(os.environ.get("REVIEWLAB_DB", ROOT / "data" / "reviews.db"))
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=10)
    connection.row_factory = sqlite3.Row
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def initialize():
    with connect() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS reviews (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                product TEXT NOT NULL,
                product_key TEXT NOT NULL,
                review TEXT NOT NULL,
                review_key TEXT NOT NULL,
                sentiment TEXT NOT NULL CHECK(sentiment IN ('Positive', 'Negative')),
                positive_probability REAL NOT NULL CHECK(positive_probability BETWEEN 0 AND 1),
                source TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE(product_key, review_key)
            )
        """)


def get_reviews():
    with connect() as connection:
        frame = pd.read_sql_query("SELECT * FROM reviews ORDER BY id DESC", connection)
    frame["confidence"] = frame["positive_probability"].where(
        frame["sentiment"] == "Positive", 1 - frame["positive_probability"]
    )
    return frame


def save_review(product, review, prediction, source="manual", review_id=None):
    product = " ".join(product.split()) or "General"
    review = review.strip()
    if len(product) > 100 or not review or len(review) > 2000:
        raise ValueError("Use a product name up to 100 characters and a review up to 2,000 characters.")
    product_key = text_key(product)
    review_key = text_key(review)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with connect() as connection:
        existing_product = connection.execute(
            "SELECT product FROM reviews WHERE product_key = ? LIMIT 1", (product_key,)
        ).fetchone()
        if existing_product:
            product = existing_product["product"]
        duplicate = connection.execute(
            "SELECT id FROM reviews WHERE product_key = ? AND review_key = ?",
            (product_key, review_key),
        ).fetchone()
        if duplicate and duplicate["id"] != review_id:
            return {"status": "duplicate", "id": duplicate["id"]}
        if review_id is not None:
            current = connection.execute("SELECT id FROM reviews WHERE id = ?", (review_id,)).fetchone()
            if not current:
                return {"status": "missing", "id": None}
            connection.execute("""
                UPDATE reviews SET product = ?, product_key = ?, review = ?, review_key = ?,
                    sentiment = ?, positive_probability = ?, updated_at = ? WHERE id = ?
            """, (product, product_key, review, review_key, prediction["sentiment"],
                  prediction["positive_probability"], now, review_id))
            return {"status": "updated", "id": review_id}
        cursor = connection.execute("""
            INSERT INTO reviews (product, product_key, review, review_key, sentiment,
                positive_probability, source, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (product, product_key, review, review_key, prediction["sentiment"],
              prediction["positive_probability"], source, now, now))
        return {"status": "saved", "id": cursor.lastrowid}


def import_reviews(records, source="csv"):
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    added = 0
    with connect() as connection:
        products = {row["product_key"]: row["product"] for row in connection.execute(
            "SELECT product_key, product FROM reviews"
        ).fetchall()}
        for record in records:
            product = " ".join(record["product"].split()) or "General"
            review = record["review"].strip()
            if not review or len(review) > 2000 or len(product) > 100:
                continue
            product_key = text_key(product)
            product = products.setdefault(product_key, product)
            cursor = connection.execute("""
                INSERT OR IGNORE INTO reviews (product, product_key, review, review_key,
                    sentiment, positive_probability, source, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (product, product_key, review, text_key(review), record["sentiment"],
                  record["positive_probability"], source, now, now))
            added += cursor.rowcount
    return added


def delete_review(review_id):
    with connect() as connection:
        connection.execute("DELETE FROM reviews WHERE id = ?", (int(review_id),))


def remove_samples():
    with connect() as connection:
        connection.execute("DELETE FROM reviews WHERE source = 'sample'")
