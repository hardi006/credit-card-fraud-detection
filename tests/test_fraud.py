"""Small offline checks. No downloading or full model training."""
import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from fraud import (COMPONENTS, SAMPLERS, build_pipeline, choose_threshold, error_analysis,
                   features, metrics, split_by_time, workload)


class FraudTests(unittest.TestCase):
    def test_time_boundaries(self):
        d = pd.DataFrame({"Time": [0, 86399, 86400, 86400, 129599, 129600, 172792]})
        parts = split_by_time(d)
        self.assertEqual([len(p) for p in parts], [2, 3, 2])
        self.assertEqual(pd.concat(parts).index.tolist(), list(d.index))

    def test_time_and_label_are_excluded(self):
        d = pd.DataFrame({c: [1, 2] for c in COMPONENTS}).assign(
            Amount=[0, 9], Class=[0, 1], Time=[42, 77])
        X = features(d)
        self.assertEqual(list(X), COMPONENTS + ["log_amount"])
        np.testing.assert_allclose(X.log_amount, [0, np.log(10.)])

    def test_threshold_is_maximum_and_ties_stay_together(self):
        scores = np.array([.99, .8, .8, .42, .17, .01])
        labels = np.array([1, 0, 1, 0, 0, 1])
        t = choose_threshold(labels, scores)
        self.assertAlmostEqual(metrics(labels, scores, t)["f1"],
                               max(f1_score(labels, scores >= s) for s in scores))
        table = workload(labels, scores, t)
        self.assertEqual(table.alerts.tolist(), [1, 3, 4, 5, 6])
        self.assertEqual(int(table.selected.sum()), 1)
        for row in table.itertuples():
            actual = metrics(labels, scores, row.threshold)
            self.assertEqual(row.tp, actual["tp"])
            self.assertEqual(row.fp, actual["fp"])
            self.assertAlmostEqual(row.f1, actual["f1"])

    def test_precision_breaks_f1_tie(self):
        # 1 of 1 and 2 of 4 both have F1=2/3 with two positives.
        self.assertEqual(choose_threshold([1, 0, 0, 1], np.array([.9, .8, .7, .6])), .9)

    def test_zero_false_alarms_and_no_predictions(self):
        test = pd.DataFrame(dict(Amount=[15., 2., 4.], Class=[1, 0, 1]))
        scores = np.array([.8, .2, .1])
        table = error_analysis(test, scores, .5)
        self.assertEqual(table.loc["False alert", "count"], 0)
        self.assertEqual(table.loc["Missed fraud", "total_amount"], 4.)
        self.assertEqual(table["count"].sum(), len(test))
        self.assertEqual(metrics(test.Class, scores, .99)["precision"], 0.)

    def test_resampling_does_not_change_prediction_count(self):
        rng = np.random.default_rng(21)
        X = rng.normal(size=(410, 5))
        y = np.r_[np.zeros(400, dtype=int), np.ones(10, dtype=int)]
        holdout = rng.normal(size=(13, 5))
        for method in SAMPLERS:
            with self.subTest(method=method):
                pipe = build_pipeline("Logistic regression", method).fit(X, y)
                np.testing.assert_allclose(pipe["scale"].mean_, X.mean(axis=0))
                self.assertEqual(pipe.predict_proba(holdout).shape, (13, 2))


if __name__ == "__main__":
    unittest.main()
