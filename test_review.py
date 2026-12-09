import unittest

import cv2
import numpy as np

from marks import Section
from review import draw_piano_roll


class PianoRollTests(unittest.TestCase):
    def test_stacked_strokes_survive_recognition_and_draw_as_a_chord(self):
        crop = np.full((210, 960, 3), 225, np.uint8)
        for y in (50, 100, 150):
            cv2.line(crop, (240, y), (480, y), (35, 35, 35), 3)
        reader = Section("sequence")
        for now in (0, 0.12, 0.32):
            status, notes = reader.read(crop, now)
        self.assertEqual(notes, ((4, 4, 4), (4, 4, 7), (4, 4, 11)))
        # Sample an interior time column in the piano roll and count distinct held bars.
        draw_piano_roll(crop, 0, notes, status, 6 / 16, [str(i) for i in range(15)])
        active = (crop[17:-14, 380] == (35, 190, 65)).all(axis=1)
        starts = np.count_nonzero(np.diff(np.r_[False, active].astype(int)) == 1)
        self.assertEqual(starts, 3)


if __name__ == "__main__":
    unittest.main()
