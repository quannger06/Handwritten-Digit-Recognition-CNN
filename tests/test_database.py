"""Metadata persistence, filtering, sorting, aggregation and local deletion."""

from backend.database import History


def test_database(tmp_path):
    db = History(tmp_path / "history.db")
    for digit, confidence, source in [(0, 0.84, "canvas"), (7, 0.97, "upload"), (0, 0.76, "upload")]:
        db.add(
            {
                "prediction": digit,
                "confidence": confidence,
                "probabilities": [0.1] * 10,
                "inference_time_ms": 2,
            },
            source,
        )
    assert db.page(size=2)["total"] == 3
    assert len(db.page(size=2, page=2)["items"]) == 1
    assert db.page(digit=0, search="upload")["total"] == 1
    rows = db.page(sort="confidence")["items"]
    assert rows[0]["predicted_digit"] == 7
    assert db.page()["summary"]["digit_counts"][0] == 2
    assert db.page(search="' OR 1=1 --")["total"] == 0
    assert db.delete(rows[0]["id"]) == 1 and History(db.path).page()["total"] == 2
    assert db.delete() == 2 and db.page()["summary"]["average_confidence"] is None
