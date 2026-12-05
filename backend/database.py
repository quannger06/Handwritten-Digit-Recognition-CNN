"""Short SQLite transactions for local prediction history. Images stay in memory."""

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone


class History:
    def __init__(self, path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY, predicted_digit INTEGER NOT NULL, confidence REAL NOT NULL,
                probabilities TEXT NOT NULL, input_source TEXT NOT NULL, inference_time_ms REAL NOT NULL,
                created_at TEXT NOT NULL)""")

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def add(self, result, source):
        with self.connect() as db:
            cur = db.execute(
                """INSERT INTO prediction_history
                (predicted_digit, confidence, probabilities, input_source, inference_time_ms, created_at)
                VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    result["prediction"],
                    result["confidence"],
                    json.dumps(result["probabilities"]),
                    source,
                    result["inference_time_ms"],
                    datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                ),
            )
            return cur.lastrowid

    def page(self, digit=None, search="", sort="newest", page=1, size=20):
        ordering = {
            "newest": "id DESC",
            "oldest": "id ASC",
            "confidence": "confidence DESC, id DESC",
            "digit": "predicted_digit, id DESC",
            "fastest": "inference_time_ms, id DESC",
        }[sort]
        conditions, params = [], []
        if digit is not None:
            conditions.append("predicted_digit = ?")
            params.append(digit)
        if search:
            conditions.append(
                "(instr(lower(input_source),lower(?)) OR instr(created_at,?) OR CAST(id AS TEXT)=?)"
            )
            params.extend([search] * 3)
        where = " WHERE " + " AND ".join(conditions) if conditions else ""
        with self.connect() as db:
            db.execute("BEGIN")
            total = db.execute("SELECT count(*) FROM prediction_history" + where, params).fetchone()[0]
            rows = db.execute(
                "SELECT * FROM prediction_history" + where + " ORDER BY " + ordering + " LIMIT ? OFFSET ?",
                [*params, size, (page - 1) * size],
            ).fetchall()
            groups = db.execute(
                "SELECT predicted_digit,count(*) FROM prediction_history GROUP BY predicted_digit"
            )
            counts = dict(groups.fetchall())
            count, average = db.execute("SELECT count(*),avg(confidence) FROM prediction_history").fetchone()
        items = [dict(row) for row in rows]
        for item in items:
            item["probabilities"] = json.loads(item["probabilities"])
        return {
            "items": items,
            "total": total,
            "page": page,
            "size": size,
            "summary": {
                "count": count,
                "average_confidence": average,
                "digit_counts": [counts.get(i, 0) for i in range(10)],
            },
        }

    def delete(self, record_id=None):
        with self.connect() as db:
            if record_id is None:
                return db.execute("DELETE FROM prediction_history").rowcount
            return db.execute("DELETE FROM prediction_history WHERE id=?", (record_id,)).rowcount
