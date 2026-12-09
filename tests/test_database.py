import sqlite3

import pytest

from backend.database import Database


def test_initialization_transactions_and_analytics(settings, predictor):
    db = Database(settings.db_path)
    db.initialize()
    db.initialize()
    assert db.analytics()["total"] == 0
    rows = predictor.predict(["hi", "cash prize"], "CSV")
    rows[0].update(predicted_class="Ham", processing_ms=2)
    rows[1].update(predicted_class="Spam", processing_ms=4, model_version="'; DROP TABLE predictions; --")
    db.insert(rows)
    assert db.history(1, 1)["total"] == 2
    assert len(db.history(2, 1)["items"]) == 1
    assert rows[1] in db.history(1, 10)["items"]
    with pytest.raises(sqlite3.IntegrityError):
        db.insert([{**rows[0], "prediction_id": "new"}, rows[0]])
    analytics = db.analytics()
    assert (analytics["total"], analytics["ham"], analytics["spam"], analytics["average_latency_ms"]) == (2, 1, 1, 3)
    assert analytics["activity"] == [{"day": rows[0]["timestamp"][:10], "count": 2}]
