import unittest

from src.geometry import (
    intersection_over_min_area,
    non_max_suppression,
    normalized_center_distance,
)


class GeometryTest(unittest.TestCase):
    def test_nested_box_is_suppressed_by_iom(self):
        candidates = [((0, 0, 100, 100), 2.0), ((25, 25, 30, 30), 1.0)]
        kept = non_max_suppression(candidates, 0.5, iom_threshold=0.7)
        self.assertEqual(kept, [candidates[0]])

    def test_near_centers_are_suppressed_across_scales(self):
        candidates = [((0, 0, 30, 30), 2.0), ((-10, -10, 50, 50), 1.0)]
        kept = non_max_suppression(
            candidates, 0.9, iom_threshold=1.1, center_distance_ratio=0.35
        )
        self.assertEqual(len(kept), 1)

    def test_separate_boxes_are_kept(self):
        candidates = [((0, 0, 20, 20), 2.0), ((100, 100, 20, 20), 1.0)]
        kept = non_max_suppression(candidates, 0.3, 0.7, 0.35)
        self.assertEqual(len(kept), 2)
        self.assertEqual(intersection_over_min_area(*[item[0] for item in candidates]), 0.0)
        self.assertGreater(normalized_center_distance(*[item[0] for item in candidates]), 1.0)


if __name__ == "__main__":
    unittest.main()
