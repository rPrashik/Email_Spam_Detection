import sqlite3
from contextlib import closing, contextmanager


class Database:
    def __init__(self, path):
        self.path = path

    @contextmanager
    def connect(self):
        with closing(sqlite3.connect(self.path, timeout=10)) as connection, connection:
            connection.row_factory = sqlite3.Row
            yield connection

    def initialize(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""CREATE TABLE IF NOT EXISTS predictions (
                prediction_id TEXT PRIMARY KEY, timestamp TEXT NOT NULL,
                predicted_class TEXT NOT NULL, decision_score REAL NOT NULL,
                processing_ms REAL NOT NULL, char_count INTEGER NOT NULL,
                word_count INTEGER NOT NULL, source TEXT NOT NULL, model_version TEXT NOT NULL
            )""")
            db.execute("CREATE INDEX IF NOT EXISTS prediction_time ON predictions(timestamp, prediction_id)")

    def insert(self, predictions):
        with self.connect() as db:
            db.executemany("""INSERT INTO predictions VALUES (
                :prediction_id, :timestamp, :predicted_class, :decision_score,
                :processing_ms, :char_count, :word_count, :source, :model_version
            )""", predictions)

    def history(self, page, size):
        with self.connect() as db:
            db.execute("BEGIN")
            total = db.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
            items = db.execute("""SELECT * FROM predictions ORDER BY timestamp DESC, prediction_id DESC
                LIMIT ? OFFSET ?""", (size, (page - 1) * size)).fetchall()
        return {"items": [dict(row) for row in items], "total": total, "page": page, "page_size": size}

    def analytics(self):
        with self.connect() as db:
            db.execute("BEGIN")
            totals = db.execute("""SELECT COUNT(*) AS total,
                COALESCE(SUM(predicted_class = 'Spam'), 0) AS spam,
                COALESCE(SUM(predicted_class = 'Ham'), 0) AS ham,
                COALESCE(AVG(processing_ms), 0) AS average_latency_ms FROM predictions""").fetchone()
            activity = db.execute("""SELECT substr(timestamp, 1, 10) AS day, COUNT(*) AS count
                FROM predictions GROUP BY day ORDER BY day""").fetchall()
        return {**dict(totals), "activity": [dict(row) for row in activity]}
