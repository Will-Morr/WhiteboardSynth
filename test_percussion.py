import unittest

import cv2
import numpy as np

from percussion import DrumSection


def board():
    return np.full((100, 960, 3), (208, 230, 243), np.uint8)


def write(crop, step, y, instrument, r=11, pen=3, x_offset=0):
    x = int((step + 0.5) * crop.shape[1] / 16) + x_offset
    ink = (26, 26, 26)
    if instrument == "kick":
        cv2.ellipse(crop, (x, y), (r + 1, r), 15, 0, 360, ink, pen, cv2.LINE_AA)
    elif instrument == "hat":
        cv2.circle(crop, (x, y), r, ink, -1, cv2.LINE_AA)
    elif instrument == "snare":
        cv2.line(crop, (x - r, y - r + 2), (x + r, y + r), ink, pen, cv2.LINE_AA)
        cv2.line(crop, (x + r, y - r), (x - r + 2, y + r), ink, pen, cv2.LINE_AA)
    elif instrument == "triangle":
        points = np.array([(x - 2, y - r), (x - r, y + r), (x + r + 1, y + r - 2)])
        cv2.polylines(crop, [points], True, ink, pen, cv2.LINE_AA)


def observe(panel, crop, start=0, frames=8):
    return [panel.read(crop, start + i * 0.05) for i in range(frames)]


class TestPercussion(unittest.TestCase):
    def test_stacked_symbols_boundaries_and_erase(self):
        crop = board()
        write(crop, 0, 28, "kick")
        write(crop, 0, 70, "hat", r=7)
        write(crop, 7, 30, "snare")
        write(crop, 10, 51, "triangle", r=15, pen=5)
        write(crop, 15, 42, "hat", r=10)
        panel = DrumSection()
        expected = (
            (0, "hat"),
            (0, "kick"),
            (7, "snare"),
            (10, "triangle"),
            (15, "hat"),
        )
        self.assertEqual(
            [v for _, v in observe(panel, crop) if v is not None], [expected]
        )
        self.assertEqual([v for _, v in observe(panel, crop, 1) if v is not None], [])
        self.assertEqual(
            [v for _, v in observe(panel, board(), 2) if v is not None], [()]
        )

    def test_invalid_plus_holds_prior_and_occlusion_at_startup(self):
        crop = board()
        write(crop, 5, 50, "kick", r=15, pen=5)
        panel = DrumSection()
        covered = crop.copy()
        cv2.ellipse(covered, (310, 49), (78, 38), 0, 0, 360, (90, 145, 208), -1)
        self.assertTrue(
            all(result == ("occluded", None) for result in observe(panel, covered))
        )
        self.assertIn(("ready", ((5, "kick"),)), observe(panel, crop, 1))
        ambiguous = board()
        cv2.line(ambiguous, (315, 35), (315, 65), (18, 18, 18), 4)
        cv2.line(ambiguous, (300, 50), (330, 50), (18, 18, 18), 4)
        self.assertTrue(
            all(result == ("invalid", None) for result in observe(panel, ambiguous, 2))
        )
        self.assertTrue(all(v is None for _, v in observe(panel, crop, 3)))

    def test_free_timing_preserves_near_hits_and_accepted_glyphs(self):
        panel = DrumSection(free_timing=True)
        events = []
        for i in range(10):
            crop = board()
            for x, y in ((133, 23), (151, 23), (138, 65)):
                cv2.circle(crop, (x + i % 2, y), 4, (30, 30, 30), -1)
            status, value = panel.read(crop, i * 0.05)
            if value is not None:
                events.append(value)
        self.assertEqual(len(events), 1)
        self.assertEqual(len(events[0]), 3)
        for (time, kind), x in zip(events[0], (133, 138, 151)):
            self.assertEqual(kind, "hat")
            self.assertAlmostEqual(time, x * 16 / 960, delta=0.035)
        glyphs = panel.glyphs
        self.assertEqual(len(glyphs), 3)
        self.assertAlmostEqual(glyphs[1][1], 0.65)
        blocker = np.full_like(crop, 64)
        self.assertEqual(panel.read(blocker, 1), ("occluded", None))
        self.assertEqual(panel.glyphs, glyphs)
        self.assertIn(("blank", ()), observe(panel, board(), 2))
        self.assertEqual(panel.glyphs, ())

    def test_faint_pencil_pattern_stays_stable_in_glare(self):
        panel = DrumSection()
        rng = np.random.default_rng(18)
        expected = ((0, "hat"), (0, "kick"), (1, "snare"), (8, "hat"))
        events = []
        for frame in range(12):
            clean = np.full((78, 976, 3), (147, 186, 196), dtype=np.uint8)
            reflection = np.zeros(clean.shape[:2], dtype=np.float32)
            cv2.line(reflection, (25, 25), (113, 27), 91, 6)
            reflection = cv2.GaussianBlur(reflection, (15, 15), 3)
            noise = rng.normal(0, 3.5, reflection.shape)
            blank = np.clip(clean + (reflection + noise)[..., None], 0, 255).astype(
                np.uint8
            )
            marked = blank.copy()
            weak = (112, 143, 151)
            cv2.ellipse(marked, (32, 54), (9, 9), 20, 8, 344, weak, 2, cv2.LINE_AA)
            cv2.line(marked, (95, 43), (111, 57), weak, 2, cv2.LINE_AA)
            cv2.line(marked, (112, 38), (98, 62), weak, 2, cv2.LINE_AA)
            for center in ((30, 10), (53, 10), (521, 11)):
                cv2.ellipse(marked, center, (5, 3), 0, 0, 360, weak, -1, cv2.LINE_AA)
            status, value = panel.read(marked, frame * 0.045)
            if value is not None:
                events.append((status, value))
        self.assertEqual(events, [("ready", expected)])
        blocker = marked.copy()
        cv2.rectangle(blocker, (21, 5), (173, 70), (54, 54, 54), -1)
        self.assertTrue(
            all(v == ("occluded", None) for v in observe(panel, blocker, 1))
        )
        self.assertIn(("blank", ()), observe(panel, blank, 2))

    def test_smaller_marks(self):
        crop = board()[:70, :465].copy()
        for step, kind in enumerate(("kick", "snare", "triangle", "hat")):
            write(crop, step, 25, kind, r=6, pen=2)
        panel = DrumSection()
        self.assertIn(
            ("ready", ((0, "kick"), (1, "snare"), (2, "triangle"), (3, "hat"))),
            observe(panel, crop),
        )

    def test_uncertain_glyph_does_not_block_local_changes_or_clean_erase(self):
        panel = DrumSection()
        initial = board()
        write(initial, 4, 50, "kick")
        write(initial, 12, 40, "hat")
        self.assertIn(("ready", ((4, "kick"), (12, "hat"))), observe(panel, initial))

        changed = board()
        # Unclassifiable ink over the old O shields that O alone.
        cv2.line(changed, (270, 34), (270, 66), (18, 18, 18), 4)
        cv2.line(changed, (254, 50), (286, 50), (18, 18, 18), 4)
        write(changed, 9, 40, "snare")
        self.assertIn(
            ("ready", ((4, "kick"), (9, "snare"))), observe(panel, changed, 1, 12)
        )

        # Remove the other mark without having to resolve the local smudge.
        changed[:, 550:600] = board()[:, 550:600]
        self.assertIn(("ready", ((4, "kick"),)), observe(panel, changed, 2, 12))
        self.assertIn(("blank", ()), observe(panel, board(), 3))
        self.assertEqual(panel.glyphs, ())

    def test_clipped_hat_and_squashed_kick_survive_unrelated_edge_ink(self):
        panel = DrumSection()
        crop = board()
        cv2.ellipse(crop, (150, 4), (10, 6), 2, 0, 360, (18, 18, 18), -1, cv2.LINE_AA)
        cv2.ellipse(crop, (390, 50), (13, 8), -8, 0, 360, (18, 18, 18), 3, cv2.LINE_AA)
        cv2.line(crop, (730, 1), (920, 1), (40, 40, 40), 2)
        self.assertIn(("ready", ((2, "hat"), (6, "kick"))), observe(panel, crop))


if __name__ == "__main__":
    unittest.main()
