import unittest

import cv2
import numpy as np

from marks import ADSR_DEFAULT, WAVE_DEFAULT, Section


def frames(section, crop, start=0, duration=0.33):
    return [
        section.read(crop, start + i * 0.05) for i in range(1 + int(duration / 0.05))
    ]


def board(width=465):
    return np.full((225, width, 3), 229, np.uint8)


def draw_note(crop, start, stop, degree):
    h, w = crop.shape[:2]
    y = round((14.5 - degree) / 15 * h)
    cv2.line(
        crop, (round(w * start / 16), y), (round(w * stop / 16), y), (25, 25, 25), 4
    )


class TestMarks(unittest.TestCase):
    def test_notes_stabilize_and_hold_under_moving_and_stationary_occlusion(self):
        clean = board()
        draw_note(clean, 3, 7, 11)
        draw_note(clean, 8, 11, 2)
        seq = Section("sequence")

        covered = clean.copy()
        cv2.ellipse(covered, (143, 91), (78, 44), -17, 0, 360, (101, 147, 205), -1)
        self.assertTrue(
            all(
                s == "occluded" and v is None
                for s, v in frames(seq, covered, duration=1)
            )
        )

        readings = frames(seq, clean, start=2)
        self.assertEqual(
            [v for _, v in readings if v is not None], [((3, 4, 11), (8, 3, 2))]
        )

        for i in range(16):
            partial = clean.copy()
            cv2.rectangle(partial, (90 + i, 20), (220 + i, 90), (95, 95, 95), -1)
            self.assertEqual(seq.read(partial, 3 + i * 0.05), ("occluded", None))
        self.assertTrue(all(v is None for _, v in frames(seq, clean, start=4)))
        self.assertEqual(
            [v for _, v in frames(seq, board(), start=5) if v is not None], [()]
        )

    def test_full_cover_does_not_become_a_stable_erasure(self):
        section = Section("sequence")
        warm = np.full((225, 465, 3), (177, 218, 249), dtype=np.uint8)
        draw_note(warm, 7, 9, 8)
        self.assertIn(((7, 2, 8),), [v for _, v in frames(section, warm)])
        gray_sleeve = np.full_like(warm, 128)
        bright_sleeve = np.full_like(warm, (218, 143, 247))
        for time, blocker in [(1, gray_sleeve), (2, bright_sleeve)]:
            self.assertTrue(
                all(
                    result == ("occluded", None)
                    for result in frames(section, blocker, start=time, duration=0.7)
                )
            )
        self.assertTrue(all(v is None for _, v in frames(section, warm, start=3)))

    def test_high_gain_basler_noise_preserves_blank_and_thin_strokes(self):
        rng = np.random.default_rng(13)
        section = Section("sequence")
        for blank, expected in [(True, "blank"), (False, "ready")]:
            for frame in range(6):
                crop = np.full((234, 464, 3), (124, 170, 184), np.uint8)
                if not blank:
                    cv2.line(crop, (58, 55), (145, 55), (60, 75, 80), 2)
                noise = rng.normal(0, 13, (234, 464, 1))
                crop = np.clip(crop + noise, 0, 255).astype(np.uint8)
                status, _ = section.read(crop, frame / 15 + int(not blank))
            self.assertEqual(status, expected)
            if not blank:
                self.assertEqual(section.value, ((2, 3, 11),))

    def test_bright_fluorescent_glare_is_not_ink_or_a_dark_blocker(self):
        surface = np.full((69, 832, 3), (157, 194, 206), dtype=np.float32)
        glow = np.zeros(surface.shape[:2], np.float32)
        cv2.line(glow, (0, 4), (59, 30), 92, 9)
        cv2.line(glow, (86, 34), (183, 73), 92, 9)
        glow = cv2.GaussianBlur(glow, (23, 23), 4.5)
        noise = np.random.default_rng(38).normal(0, 5, glow.shape)
        reflected = np.clip(surface + (glow + noise)[..., None], 0, 255).astype(
            np.uint8
        )
        section = Section("sequence")
        self.assertIn(("blank", ()), frames(section, reflected))
        drawn = reflected.copy()
        draw_note(drawn, 1, 5, 7)
        self.assertIn(("ready", ((1, 4, 7),)), frames(section, drawn, start=1))
        covered = drawn.copy()
        cv2.rectangle(covered, (90, 3), (172, 61), (65, 65, 65), -1)
        self.assertTrue(
            all(
                result == ("occluded", None)
                for result in frames(section, covered, start=2)
            )
        )

    def test_local_lighting_and_transient_blank(self):
        clean = np.broadcast_to(
            np.linspace(122, 241, 465).astype(np.uint8)[None, :, None], (225, 465, 3)
        ).copy()
        marked = clean.copy()
        draw_note(marked, 0, 1, 14)
        section = Section("sequence")
        readings = frames(section, marked)
        self.assertEqual([v for _, v in readings if v is not None], [((0, 1, 14),)])
        self.assertTrue(
            all(v is None for _, v in frames(section, clean, start=1, duration=0.15))
        )
        self.assertTrue(all(v is None for _, v in frames(section, marked, start=1.2)))

    def test_wave_and_erase(self):
        wave = board(225)
        x = np.arange(15, 211)
        y = 112 - 69 * np.sin(np.linspace(0, 2 * np.pi, len(x)))
        cv2.polylines(
            wave, [np.stack([x, y], axis=1).astype(np.int32)], False, (32, 32, 32), 4
        )
        section = Section("wave")
        values = [v for _, v in frames(section, wave) if v is not None]
        self.assertEqual(len(values), 1)
        self.assertEqual(len(values[0]), 256)
        self.assertGreater(values[0][64], 0.55)
        self.assertLess(values[0][192], -0.55)
        self.assertEqual(
            [v for _, v in frames(section, board(225), start=1) if v is not None],
            [WAVE_DEFAULT],
        )

    def test_faint_wavetable_ignores_small_disconnected_marks(self):
        crop = np.full((126, 297, 3), (123, 166, 181), dtype=np.uint8)
        x = np.arange(7, 292)
        y = 62 - 48 * np.sin(np.linspace(-1, 2 * np.pi - 1, len(x)))
        cv2.polylines(
            crop, [np.column_stack([x, y]).astype(np.int32)], False, (89, 130, 141), 2
        )
        cv2.circle(crop, (58, 110), 2, (55, 55, 55), -1)
        noise = np.random.default_rng(44).normal(0, 5, crop.shape[:2])
        crop = np.clip(crop + noise[..., None], 0, 255).astype(np.uint8)
        emitted = [v for _, v in frames(Section("wave"), crop) if v is not None]
        self.assertEqual(len(emitted), 1)
        self.assertGreater(np.ptp(emitted[0]), 1.35)

    def test_free_timing_keeps_separated_short_marks_without_snapping(self):
        clean = np.full((78, 976, 3), (151, 189, 199), dtype=np.uint8)
        panel = Section("sequence", free_timing=True)
        emitted = []
        for i in range(10):
            crop = clean.copy()
            offset = i % 2
            cv2.line(crop, (115 + offset, 42), (128 + offset, 42), (31, 31, 31), 2)
            cv2.line(crop, (137 + offset, 42), (157 + offset, 42), (31, 31, 31), 2)
            status, value = panel.read(crop, i * 0.055)
            if value is not None:
                emitted.append(value)
        self.assertEqual(len(emitted), 1)
        self.assertEqual(len(emitted[0]), 2)
        for event, (x, length) in zip(emitted[0], [(115, 13), (137, 20)]):
            onset, duration, _ = event
            self.assertAlmostEqual(onset, x * 16 / 976, delta=0.05)
            self.assertAlmostEqual(duration, length * 16 / 976, delta=0.05)
            self.assertLess(duration, 0.5)
        self.assertIn(("blank", ()), frames(panel, clean, start=1))

    def test_free_timing_votes_per_note_when_other_strokes_are_unstable(self):
        panel = Section("sequence", free_timing=True)
        events = []
        # Use a high frame rate to exercise the elapsed-time debounce as
        # well as detection with a stroke appearing in alternating shots.
        for i in range(31):
            crop = np.full((78, 976, 3), 226, dtype=np.uint8)
            cv2.line(crop, (91 + i % 2, 35), (131 + i % 2, 35), (31, 31, 31), 2)
            cv2.line(crop, (350, 62), (424, 62), (31, 31, 31), 2)
            if i % 2:
                cv2.line(crop, (627, 26), (660, 26), (31, 31, 31), 2)
            _, value = panel.read(crop, i / 60)
            if value is not None:
                events.append((i / 60, value))
        self.assertEqual(len(events), 1)
        self.assertLess(events[0][0], 0.35)
        self.assertEqual(len(events[0][1]), 2)

    def test_neighbor_pitch_jitter_settles_without_chattering(self):
        h, w = 78, 976
        above = np.full((h, w, 3), (137, 177, 187), np.uint8)
        below = above.copy()
        cv2.line(above, (122, 40), (244, 40), (94, 135, 143), 1)
        cv2.line(below, (122, 43), (244, 43), (94, 135, 143), 1)
        panel = Section("sequence")
        emitted = [
            v
            for i in range(12)
            if (v := panel.read([above, below][i % 2], i * 0.06)[1]) is not None
        ]
        self.assertEqual(emitted, [((2, 2, 7),)])
        self.assertIn(("ready", ((2, 2, 6),)), frames(panel, below, start=1))

    def test_percussive_envelope_reaches_zero_without_a_shelf(self):
        crop = board(285)
        points = np.array(
            [
                (10, 215),
                (45, 28),
                (112, 28),
                (145, 87),
                (181, 149),
                (231, 199),
                (272, 221),
            ]
        )
        cv2.polylines(crop, [points], False, (34, 34, 34), 4)
        values = [v for _, v in frames(Section("adsr"), crop) if v is not None]
        self.assertEqual(len(values), 1)
        attack, decay, sustain, release = values[0]
        self.assertGreater(attack, 0.4)
        self.assertGreater(decay, 0.3)
        self.assertEqual(sustain, 0)
        self.assertLess(release, 0.1)

    def test_adsr_and_erase(self):
        envelope = board(225)
        coords = np.array([(10, 213), (45, 21), (86, 104), (153, 104), (211, 213)])
        cv2.polylines(envelope, [coords], False, (25, 25, 25), 4)
        section = Section("adsr")
        values = [v for _, v in frames(section, envelope) if v is not None]
        self.assertEqual(len(values), 1)
        a, d, s, r = values[0]
        self.assertAlmostEqual(a, 0.22, delta=0.07)
        self.assertAlmostEqual(d, 0.25, delta=0.07)
        self.assertAlmostEqual(s, 0.53, delta=0.07)
        self.assertAlmostEqual(r, 0.36, delta=0.07)
        self.assertEqual(
            [v for _, v in frames(section, board(225), start=1) if v is not None],
            [ADSR_DEFAULT],
        )


if __name__ == "__main__":
    unittest.main()
