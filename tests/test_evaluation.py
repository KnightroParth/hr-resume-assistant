import unittest

from evaluate_retrieval import score_at_k


class RetrievalMetricTests(unittest.TestCase):
    def test_ranked_relevant_result_scores(self):
        scores = score_at_k(["irrelevant", "relevant"], {"relevant"}, 5)

        self.assertAlmostEqual(scores["precision"], 0.2)
        self.assertEqual(scores["recall"], 1.0)
        self.assertEqual(scores["mrr"], 0.5)
        self.assertEqual(scores["hit_rate"], 1.0)

    def test_no_relevant_result_scores_zero_recall_and_mrr(self):
        scores = score_at_k(["first", "second"], {"relevant"}, 2)

        self.assertEqual(scores["recall"], 0.0)
        self.assertEqual(scores["mrr"], 0.0)
        self.assertEqual(scores["ndcg"], 0.0)

    def test_invalid_k_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "at least 1"):
            score_at_k(["document"], {"document"}, 0)


if __name__ == "__main__":
    unittest.main()
