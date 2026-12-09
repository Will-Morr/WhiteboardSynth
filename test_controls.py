from pathlib import Path
import unittest

import cv2
import numpy as np

from controls import read_controls

REGIONS = {"bpm": (0, 0, 340, 120), "scale": (0, 120, 340, 240)}
INK = (62, 82, 94)


def board(tempo="", scale=""):
    canvas = np.full((240, 340, 3), (170, 197, 212), np.uint8)
    for text, pos, size in (
        ("BPM", (10, 25), 0.65),
        ("Scale", (10, 145), 0.65),
        (tempo, (60, 91), 1.4),
        (scale, (46, 208), 1.0),
    ):
        cv2.putText(
            canvas, text, pos, cv2.FONT_HERSHEY_SIMPLEX, size, INK, 2, cv2.LINE_AA
        )
    return canvas


class TestControls(unittest.TestCase):
    def test_offset_figures_in_real_80_bpm_cell(self):
        path = Path(__file__).parent / "tests/fixtures/handwritten-80-bpm.png"
        cell = cv2.imread(str(path))
        height, width = cell.shape[:2]
        self.assertEqual(
            read_controls(cell, {"bpm": (0, 0, width, height)}), {"bpm": 80}
        )

    def test_actual_style_tall_nine_with_header_and_mix_alias(self):
        canvas = board(scale="C Mix")
        nine = np.array(
            [
                (101, 35),
                (93, 38),
                (86, 44),
                (84, 54),
                (87, 62),
                (93, 67),
                (101, 68),
                (101, 35),
                (102, 102),
            ],
            np.int32,
        )
        cv2.polylines(canvas, [nine], False, INK, 2, cv2.LINE_AA)
        cv2.ellipse(canvas, (135, 72), (18, 22), 9, 0, 360, INK, 2, cv2.LINE_AA)
        noise = np.random.default_rng(8).normal(0, 5, canvas.shape[:2])
        canvas = np.clip(canvas + noise[..., None], 0, 255).astype(np.uint8)
        self.assertEqual(
            read_controls(canvas, REGIONS), {"bpm": 90, "scale": (0, "mixolydian")}
        )

    def test_new_values_and_accidental_modes_are_not_snapped_or_guessed(self):
        for tempo, scale, expected in (
            ("100", "F# Dorian", (6, "dorian")),
            ("123", "Bb min", (10, "minor")),
            ("246", "Eb phry", (3, "phrygian")),
            ("144", "Db loc", (1, "locrian")),
            ("119", "E Chr", (4, "chromatic")),
            ("137", "A Lyd", (9, "lydian")),
            ("210", "F Pent", (5, "pentatonic")),
            ("85", "A maj", (9, "major")),
        ):
            with self.subTest(scale=scale):
                self.assertEqual(
                    read_controls(board(tempo, scale), REGIONS),
                    {"bpm": int(tempo), "scale": expected},
                )

    def test_faint_handwritten_tonic_next_to_darker_mode(self):
        path = Path(__file__).parent / "tests/fixtures/faint-d-dorian.png"
        cell = cv2.imread(str(path))
        height, width = cell.shape[:2]
        self.assertEqual(
            read_controls(cell, {"scale": (0, 0, width, height)}),
            {"scale": (2, "dorian")},
        )

    def test_handwritten_diagram_reports_free_phases_and_all_four_roots(self):
        path = Path(__file__).parent / "tests/fixtures/handwritten-progression.png"
        cell = cv2.imread(str(path))
        height, width = cell.shape[:2]
        regions = {"scale": (0, 0, width, height)}
        controls = read_controls(cell, regions)
        self.assertEqual(set(controls), {"progression"})
        progression = controls["progression"]
        self.assertEqual(tuple(root for _, root in progression), (0, 2, 11, 9))
        np.testing.assert_allclose(
            [phase for phase, _ in progression],
            [0, 129 / 283, 241 / 283, 269 / 283],
            atol=0.012,
        )
        for bounds, color in (
            ((220, 35, 282, 109), (110, 152, 180)),
            ((108, 32, 151, 83), (80, 80, 80)),
            ((6, 65, 63, 112), (148, 175, 182)),
        ):
            x, y, u, v = bounds
            covered = cell.copy()
            cv2.rectangle(covered, (x, y), (u, v), color, -1)
            self.assertEqual(read_controls(covered, regions), {})

    def test_blank_invalid_and_occluded_cells_are_omitted_independently(self):
        self.assertEqual(read_controls(board(), REGIONS), {})
        self.assertEqual(read_controls(board("777", "C Nonsense"), REGIONS), {})
        covered = board("90", "C Mix")
        cv2.ellipse(covered, (107, 83), (91, 58), 9, 0, 360, (60, 60, 60), -1)
        self.assertEqual(read_controls(covered, REGIONS), {"scale": (0, "mixolydian")})


if __name__ == "__main__":
    unittest.main()
