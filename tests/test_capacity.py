"""Independent checks for the validation workload query."""
import tempfile
import unittest
from pathlib import Path

from capacity import scenarios


class CapacityTests(unittest.TestCase):
    def test_reference_queue(self):
        rows = {row["review_limit"]: row for row in scenarios()}
        self.assertEqual(rows[85]["fraud_found"], 75)
        self.assertEqual(rows[120]["additional_reviews"], 35)
        self.assertEqual(rows[120]["additional_fraud"], 8)
        self.assertEqual(rows[120]["additional_false_alerts"], 27)
        for limit, row in rows.items():
            self.assertLessEqual(row["alerts"], limit)
            self.assertEqual(row["fraud_found"] + row["fraud_missed"], 96)
            self.assertEqual(row["fraud_found"] + row["false_alerts"], row["alerts"])

    def test_budget_cannot_split_a_score_tie(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "validation_queue.csv"
            path.write_text("alerts,tp,fp,fn,threshold\n49,30,19,10,0.9\n"
                            "51,31,20,9,0.8\n", encoding="utf-8")
            rows = scenarios(path)
        self.assertEqual(rows[0]["review_limit"], 50)
        self.assertEqual(rows[0]["alerts"], 49)
        self.assertEqual(rows[1]["alerts"], 51)
        self.assertEqual(rows[1]["additional_fraud"], 1)
