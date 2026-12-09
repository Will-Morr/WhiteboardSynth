import unittest

import cv2
import numpy as np

from marks import Section
from review import draw_curve_panel


class CurveReviewTests(unittest.TestCase):
    def test_raw_envelope_overlay_keeps_endpoints_and_plateau(self):
        board = np.full((160, 300, 3), 229, dtype=np.uint8)
        points = np.int32(
            [
                (24, 145),
                (42, 70),
                (63, 29),
                (89, 29),
                (101, 56),
                (134, 88),
                (178, 88),
                (191, 102),
                (229, 145),
            ]
        )
        cv2.polylines(board, [points], False, (24, 24, 24), 3, cv2.LINE_AA)
        section = Section("adsr")
        for now in (0.0, 0.2, 0.4):
            status, value = section.read(board, now)
        self.assertEqual(status, "ready")
        self.assertIsNotNone(value)
        trace = section.trace.copy()
        x, y = (trace * (299, 159)).T
        self.assertAlmostEqual(x[0], 24, delta=4)
        self.assertAlmostEqual(x[-1], 229, delta=4)
        self.assertAlmostEqual(y[-1], 145, delta=4)
        np.testing.assert_allclose(y[(142 < x) & (x < 170)], 88, atol=2)

        review = board.copy()
        draw_curve_panel(review, 0, "adsr", status, value, trace)
        # Render over the real plateau, not a fitted replacement at the
        # bottom, and do not overwrite an unrelated area of board.
        self.assertFalse(np.array_equal(review[88, 150], board[88, 150]))
        np.testing.assert_array_equal(review[50:120, 250:290], board[50:120, 250:290])
        self.assertEqual(board[88, 150, 0], 24)

        covered = np.zeros_like(board)
        self.assertEqual(section.read(covered, 1.0), ("occluded", None))
        np.testing.assert_array_equal(section.trace, trace)
        blank = np.full_like(board, 229)
        for now in (1.1, 1.3, 1.5):
            status, _ = section.read(blank, now)
        self.assertEqual(status, "blank")
        self.assertIsNone(section.trace)


if __name__ == "__main__":
    unittest.main()
