"""Tiny examples for the post-hoc E03 result. No model or CUB files needed."""
import unittest

import numpy as np

from engines.E03_E05.e03.e03_correct_pairs import compare


class PeerComparison(unittest.TestCase):
    def sample(self):
        # In species 0, image 2 is a classification error. In species 1, image 3
        # is the only correct prediction, so it has no valid peer.
        top = np.tile(np.arange(2, 12), (5, 1))
        top[0, :2] = [0, 1]
        top[1, 0] = 0
        top[2:, 0] = 1
        labels = np.array([[1, 1], [0, 0], [1, 1], [1, 0], [1, 1]], dtype=bool)
        return dict(image_ids=np.arange(5), species=np.array([0, 0, 0, 1, 1]),
                    predictions=np.array([0, 0, 1, 1, 0]), columns=np.arange(2),
                    top10=top, strict=labels, lenient=np.ones_like(labels))

    def test_peers_are_correct_and_not_the_source(self):
        result = compare(self.sample(), repeats=100)
        row = result["correct_pairs"]
        self.assertEqual(result["correct_without_correct_peer"], 1)
        self.assertEqual(row["images"], 2)
        self.assertEqual(row["strict"]["slots"], 3)
        self.assertAlmostEqual(row["strict"]["original_rate"], 2 / 3)
        self.assertAlmostEqual(row["strict"]["same_species_peer_rate"], 1 / 3)
        self.assertAlmostEqual(row["strict"]["gap_pp"], 100 / 3)
        self.assertEqual(row["lenient"]["gap_pp"], 0)

    def test_repeated_image_id_rejected(self):
        data = self.sample()
        data["image_ids"][0] = 1
        with self.assertRaises(ValueError):
            compare(data, repeats=10)
