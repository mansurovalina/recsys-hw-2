"""Проверки ошибок, которые могут незаметно завысить offline-метрики."""

import unittest
import numpy as np
from models.data import split_users, stable_int
from models.evaluation import ranking_metrics, grouped_ndcg


class ProtocolTests(unittest.TestCase):
    def test_missing_candidate_stays_in_denominator(self):
        got = ranking_metrics([10, 20], {10, 30, 40})
        self.assertAlmostEqual(got["Recall@10"], 1 / 3)
        self.assertAlmostEqual(got["NDCG@10"], 1 / (1 + 1 / np.log2(3) + 0.5))

    def test_position_and_empty_recommendations(self):
        self.assertAlmostEqual(
            ranking_metrics([9, 10], {10})["NDCG@10"], 1 / np.log2(3)
        )
        self.assertEqual(ranking_metrics([], {10})["Recall@10"], 0)
        self.assertIsNone(ranking_metrics([10], set()))
        with self.assertRaises(ValueError):
            ranking_metrics([10, 10], {10})

    def test_group_metric_matches_hand_calculation(self):
        self.assertAlmostEqual(
            grouped_ndcg([1, 0, 1], [0.2, 0.8, 0.1]),
            (1 / np.log2(3) + 0.5) / (1 + 1 / np.log2(3)),
        )
        self.assertIsNone(grouped_ndcg([0, 0], [0.2, 0.5]))

    def test_test_does_not_change_train_split(self):
        user = {
            "user": "example",
            "train": {str(i): i % 2 for i in range(50)},
            "test": {"999": 1},
        }
        first = split_users([user])[0]
        second = split_users([dict(user, test={"111": 0})])[0]
        for part in ("history", "fit", "valid"):
            self.assertEqual(first[part], second[part])
        a, b, c = [set(first[p]) for p in ("history", "fit", "valid")]
        self.assertFalse(a & b or b & c or a & c)
        self.assertEqual(a | b | c, set(user["train"]))

    def test_reverse_pairs_and_user_cohorts(self):
        a = np.arange(100)
        b = 137 - a

        def bucket(x, y):
            return (np.minimum(x, y) * 1000003 + np.maximum(x, y) * 9176 + 42) % 10

        np.testing.assert_array_equal(bucket(a, b), bucket(b, a))
        left = {u for u in range(100) if stable_int(u) % 2 == 0}
        right = {u for u in range(100) if stable_int(u) % 2 == 1}
        self.assertFalse(left & right)
        self.assertEqual(left | right, set(range(100)))


if __name__ == "__main__":
    unittest.main()
