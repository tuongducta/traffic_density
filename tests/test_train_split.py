import unittest

from src.train_svm import split_frames


class GroupSplitTest(unittest.TestCase):
    def test_frames_never_overlap(self):
        frames = [f"frame-{index}.jpg" for index in range(20) for _ in range(3)]
        train, holdout = split_frames(frames)
        self.assertFalse(train & holdout)
        self.assertEqual(train | holdout, set(frames))

    def test_split_is_deterministic(self):
        frames = [f"frame-{index}.jpg" for index in range(20)]
        self.assertEqual(split_frames(frames), split_frames(list(reversed(frames))))


if __name__ == "__main__":
    unittest.main()
