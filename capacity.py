"""Run a SQLite review-capacity analysis on the aggregate validation results."""
import csv
import sqlite3
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"


def scenarios(source=OUT / "validation_queue.csv"):
    """Select the largest attainable queue for each specified review budget."""
    with closing(sqlite3.connect(":memory:")) as db:
        db.row_factory = sqlite3.Row
        db.execute("""CREATE TABLE validation_queue (
                       alerts INTEGER PRIMARY KEY, tp INTEGER NOT NULL,
                       fp INTEGER NOT NULL, fn INTEGER NOT NULL, threshold REAL NOT NULL,
                       CHECK (alerts = tp + fp AND tp >= 0 AND fp >= 0 AND fn >= 0))""")
        with source.open(encoding="utf-8", newline="") as f:
            db.executemany(
                "INSERT INTO validation_queue VALUES (:alerts, :tp, :fp, :fn, :threshold)",
                csv.DictReader(f),
            )
        sql = (ROOT / "sql" / "review_capacity.sql").read_text(encoding="utf-8")
        return [dict(row) for row in db.execute(sql)]


if __name__ == "__main__":
    results = scenarios()
    if not results:
        raise SystemExit("No whole score group fits the requested budgets.")
    path = OUT / "review_capacity.csv"
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    print(path)
