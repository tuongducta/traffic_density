import unittest

from src.evaluate_detection import calculate_metrics, match_frame


class DetectionMetricsTest(unittest.TestCase):
    def test_one_to_one_matching_prevents_duplicate_true_positives(self):
        truth = [(0, 0, 20, 20)]
        predictions = [((0, 0, 20, 20), 2.0), ((1, 1, 20, 20), 1.0)]
        matches, missed = match_frame(predictions, truth)
        self.assertEqual(sum(int(item[1]) for item in matches), 1)
        self.assertEqual(sum(int(not item[1]) for item in matches), 1)
        self.assertEqual(missed, 0)

    def test_metrics_and_count_mae(self):
        truths = {"a.jpg": [(0, 0, 20, 20)], "b.jpg": []}
        predictions = {
            "a.jpg": [((0, 0, 20, 20), 2.0)],
            "b.jpg": [((10, 10, 10, 10), 1.0)],
        }
        metrics = calculate_metrics(predictions, truths)
        self.assertEqual(metrics["tp"], 1)
        self.assertEqual(metrics["fp"], 1)
        self.assertEqual(metrics["fn"], 0)
        self.assertAlmostEqual(metrics["precision"], 0.5)
        self.assertAlmostEqual(metrics["recall"], 1.0)
        self.assertAlmostEqual(metrics["count_mae"], 0.5)


if __name__ == "__main__":
    unittest.main()
