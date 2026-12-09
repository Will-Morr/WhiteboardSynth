import unittest

import cv2
import numpy as np

from marks import Section, _bridge_glare, _bend_contour


def draw_trace(image, x, y):
    cv2.polylines(
        image,
        [np.column_stack((x, y)).astype(np.int32)],
        False,
        (30, 30, 30),
        3,
        cv2.LINE_AA,
    )


class FreeStrokeTests(unittest.TestCase):
    def test_bend_requires_one_scale_degree_in_either_direction(self):
        for sign in (-1, 1):
            quiet = np.linspace(0, sign * 0.99, 64)
            self.assertEqual(_bend_contour(quiet), (0.0,) * 64)
            slide = np.linspace(0, sign, 64)
            self.assertEqual(_bend_contour(slide), tuple(slide))

    def test_swoop_keeps_full_span_and_retains_ending_vibrato(self):
        panel = np.full((78, 976, 3), 174, np.uint8)
        tail = np.arange(748, 973)
        x = np.r_[4, 120, 151, 166, 194, 206, 216, 245, 440, 462, 495, 530, 715, tail]
        y = np.r_[
            72,
            70,
            70,
            57,
            25,
            10,
            8,
            8,
            8,
            11,
            36,
            43,
            58,
            60 - 9 * np.sin((tail - 748) * 2 * np.pi / 70),
        ]
        draw_trace(panel, x, y)
        reader = Section("sequence", free_timing=True)
        for time in (0, 0.2, 0.4, 0.6, 0.8):
            status, notes = reader.read(panel, time)
            if notes is not None:
                break
        self.assertEqual(status, "ready")
        self.assertEqual(len(notes), 1)
        self.assertGreater(notes[0][1], 15.6)
        self.assertEqual(len(reader.bends[0]), 64)
        turns = np.diff(np.sign(np.diff(reader.bends[0][-16:])))
        self.assertGreaterEqual(np.count_nonzero(turns), 5)

    def test_nearby_ink_requires_glare_evidence_to_bridge_gap(self):
        mask = np.zeros((78, 976), np.uint8)
        cv2.line(mask, (115, 73), (166, 51), 1, 1)
        cv2.line(mask, (193, 35), (260, 6), 1, 1)
        blank = np.full((78, 976, 3), 174, np.uint8)
        np.testing.assert_array_equal(_bridge_glare(mask, blank), mask)
        cv2.line(blank, (164, 32), (196, 51), (255, 255, 255), 6)
        joined = _bridge_glare(mask, blank)
        self.assertEqual(cv2.connectedComponents(joined)[0], 2)

    def test_pitch_bend_mirrors_two_polyphonic_strokes_and_keeps_shape(self):
        panel = np.full((100, 640, 3), 224, np.uint8)
        draw_trace(panel, [55, 165, 250], [43, 32, 15])
        draw_trace(panel, [55, 162, 250], [60, 75, 86])
        reader = Section("sequence", free_timing=True)
        for time in (0, 0.2, 0.4, 0.6, 0.8):
            status, value = reader.read(panel, time)
            if value is not None:
                break
        self.assertEqual(status, "ready")
        self.assertEqual(len(value), 2)
        pairs = dict(zip((note[2] for note in value), reader.bends))
        rising = pairs[max(pairs)]
        falling = pairs[min(pairs)]
        self.assertEqual(len(rising), 64)
        self.assertEqual(rising[0], 0)
        self.assertEqual(falling[0], 0)
        self.assertGreater(rising[-1], 3.5)
        self.assertLess(falling[-1], -3.5)
        self.assertTrue(all(b > a for a, b in zip(rising, rising[1:])))
        self.assertTrue(all(b < a for a, b in zip(falling, falling[1:])))

    def test_bend_only_edit_reemits_note_and_holds_during_occlusion(self):
        reader = Section("sequence", free_timing=True)
        blank = np.full((100, 640, 3), 224, np.uint8)

        def settle(image, start):
            result = [reader.read(image, start + i * 0.08) for i in range(7)]
            return [value for _, value in result if value is not None]

        straight = blank.copy()
        draw_trace(straight, [66, 265], [56, 56])
        (first,) = settle(straight, 0)
        self.assertEqual(reader.bends, ((0.0,) * 64,))

        bent = blank.copy()
        draw_trace(bent, [66, 116, 174, 265], [56, 53, 39, 26])
        (changed,) = settle(bent, 1.0)
        self.assertEqual(changed, first)
        self.assertGreater(reader.bends[0][-1], 4)
        bend = reader.bends
        self.assertEqual(reader.read(np.zeros_like(blank), 2.0), ("occluded", None))
        self.assertEqual(reader.bends, bend)
        self.assertEqual(settle(blank, 2.2), [()])
        self.assertEqual(reader.bends, ())

    def test_clear_steeper_diagonal_remains_one_continuous_note(self):
        panel = np.full((100, 640, 3), 224, np.uint8)
        draw_trace(panel, [72, 130], [83, 24])
        for free in (False, True):
            with self.subTest(free=free):
                reader = Section("sequence", free_timing=free)
                for time in (0, 0.2, 0.4, 0.6, 0.8):
                    status, value = reader.read(panel, time)
                    if value is not None:
                        break
                self.assertEqual(status, "ready")
                self.assertEqual(len(value), 1)
                self.assertEqual(value[0][2], 2)
                self.assertGreater(reader.bends[0][-1], 8)

    def test_long_curved_notes_keep_endpoints_and_polyphony(self):
        panel = np.full((78, 976, 3), 224, np.uint8)
        xp = np.arange(86, 364)
        draw_trace(panel, xp, 12 + 9 * (xp - 86) / 277 + 3 * np.sin((xp - 86) / 35))
        xp = np.arange(161, 428)
        draw_trace(panel, xp, 49 - 12 * (xp - 161) / 266 + 2 * np.sin((xp - 161) / 35))
        draw_trace(panel, [902, 937], [65, 65])
        reader = Section("sequence", free_timing=True)
        for time in (0, 0.2, 0.4, 0.6, 0.8):
            status, value = reader.read(panel, time)
            if value is not None:
                break
        self.assertEqual(status, "ready")
        self.assertEqual(len(value), 3)
        notes_pixels = np.array(value)[:, :2] / 16 * panel.shape[1]
        np.testing.assert_allclose(
            notes_pixels, [(86, 278), (161, 267), (902, 36)], atol=4
        )
        self.assertGreater(value[0][2], value[1][2])
        self.assertEqual(reader.read(np.zeros_like(panel), 1.0), ("occluded", None))
        self.assertEqual(reader.value, value)

    def test_steep_bridge_does_not_merge_two_holds(self):
        panel = np.full((78, 976, 3), 224, np.uint8)
        draw_trace(panel, [112, 300, 320, 495], [19, 19, 56, 56])
        reader = Section("sequence", free_timing=True)
        for time in (0, 0.2, 0.4, 0.6, 0.8):
            status, value = reader.read(panel, time)
            if value is not None:
                break
        self.assertEqual(status, "ready")
        self.assertEqual(len(value), 2)
        self.assertGreater(value[0][2], value[1][2])
        self.assertLess(value[0][0] + value[0][1], value[1][0])


if __name__ == "__main__":
    unittest.main()
