import json
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from board import Board, HEIGHT, WIDTH, _label_template, demo_frame, regions
from marks import Section
from percussion import DrumSection


class BoardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.demo = demo_frame()

    def test_demo_detects_taped_board_despite_room_edges(self):
        board = Board()
        rectified = board.locate(self.demo)
        self.assertIsNotNone(rectified)
        self.assertEqual(rectified.shape, (HEIGHT, WIDTH, 3))
        self.assertIsNone(board.measured_drums)
        self.assertEqual(board.control_regions, {})
        expected = np.float32([[158, 108], [1091, 74], [1148, 683], [120, 648]])
        self.assertLess(np.linalg.norm(board.corners - expected, axis=1).max(), 23)
        for x1, y1, x2, y2 in regions().values():
            crop = rectified[y1:y2, x1:x2]
            self.assertGreater((crop.mean(axis=2) > 190).mean(), 0.85)
            self.assertGreater((crop.mean(axis=2) < 90).sum(), 100)

    def test_demo_decodes_live_events_from_all_six_panels(self):
        board = Board()
        rectified = board.locate(self.demo)
        self.assertIsNotNone(rectified)
        self.assertIsNotNone(board.measured_regions)
        expected_notes = (
            ((1, 2, 10), (4, 1, 8), (6, 2, 11), (10, 3, 7), (14, 1, 9)),
            ((1, 3, 5), (6, 2, 6), (9, 2, 4), (13, 2, 7)),
        )
        for (voice, kind), (x1, y1, x2, y2) in board.measured_regions.items():
            with self.subTest(voice=voice, kind=kind):
                section = Section(kind)
                for now in (0, 0.1, 0.2):
                    status, event = section.read(rectified[y1:y2, x1:x2], now)
                self.assertEqual(status, "ready")
                if kind == "sequence":
                    self.assertEqual(event, expected_notes[voice])
                else:
                    self.assertEqual(len(event), 256 if kind == "wave" else 4)

    def test_blue_read_crop_removes_only_tape_and_recognized_label(self):
        board = Board()
        board._blue_data = {"version": 1}  # The read-path only needs the layout tag.
        warped = np.full((HEIGHT, WIDTH, 3), 230, dtype=np.uint8)
        key = (1, "wave")
        x, y, template = _label_template(key)
        h, w = template.shape
        warped[y : y + h, x : x + w][template.astype(bool)] = 26
        cv2.line(warped, (343, 373), (394, 383), (26, 26, 26), 3)
        cv2.line(warped, (342, 400), (342, 416), (150, 71, 29), 3)
        box = (340, 312, 666, 438)
        crop = board.read_crop(warped, key, box)
        self.assertEqual(crop.shape, (126, 326, 3))
        self.assertGreater(
            crop[y - 312 : y - 312 + h, x - 340 : x - 340 + w].min(), 200
        )
        self.assertEqual(crop[65, 25, 0], 26)
        self.assertGreater(crop[96, 3, 0], 200)
        self.assertEqual(warped[408, 343, 0], 150)

        # After erasure, this freshly drawn mark occupies the old label's
        # zone but does not resemble it, so it must pass through unchanged.
        warped[:] = 230
        cv2.line(warped, (356, 322), (450, 326), (22, 22, 22), 2)
        expected = warped[312:438, 340:666]
        np.testing.assert_array_equal(board.read_crop(warped, key, box), expected)

    def test_blue_drum_crop_keeps_real_left_step_and_removes_rim(self):
        board = Board()
        board._blue_data = {"version": 1}
        warped = np.full((HEIGHT, WIDTH, 3), 232, dtype=np.uint8)
        cv2.line(warped, (977, 229), (977, 261), (115, 115, 115), 2)
        cv2.circle(warped, (43, 245), 8, (28, 28, 28), 3)
        drums = DrumSection()
        crop = board.read_crop(warped, "drums", (12, 211, 988, 289))
        for now in (0, 0.2, 0.4):
            status, event = drums.read(crop, now)
        self.assertEqual((status, event), ("ready", ((0, "kick"),)))

    def test_blue_board_curved_outline_persistence_and_reacquisition(self):
        def curved(dx):
            frame = np.full((650, 900, 3), (84, 92, 102), dtype=np.uint8)
            xx = np.arange(145, 735)
            bend = ((xx - 440) / 295) ** 2 * 19
            top = np.column_stack((xx + dx, 100 + bend)).astype(np.int32)
            bottom = np.column_stack((xx + dx, 547 - bend)).astype(np.int32)
            cv2.fillPoly(frame, [np.vstack((top, bottom[::-1]))], (230, 238, 244))
            blue = (159, 67, 27)
            for y, curve in ((181, bend), (255, bend), (329, bend / 2), (438, -bend)):
                line = np.column_stack((xx + dx, y + curve)).astype(np.int32)
                cv2.polylines(frame, [line], False, blue, 8)
            for x in (350, 555):
                line = np.int32([[x + dx, 331], [x + dx + 3, 438], [x + dx + 11, 540]])
                cv2.polylines(frame, [line], False, blue, 8)
            return frame

        board = Board()
        with patch("board.time.monotonic", return_value=4):
            first = board.locate(curved(0))
        self.assertIsNotNone(first)
        self.assertIsNotNone(board.measured_drums)
        self.assertEqual(
            board.control_regions,
            {"bpm": (695, 310, 978, 438), "scale": (695, 460, 978, 584)},
        )
        self.assertGreater(len(board.outline), 100)
        np.testing.assert_allclose(board.outline[0], board.outline[-1])
        state = json.loads(json.dumps(board.calibration_data()))
        other = Board()
        self.assertTrue(other.restore_calibration(state))
        self.assertEqual(other.control_regions, board.control_regions)
        np.testing.assert_array_equal(other.outline, board.outline)
        np.testing.assert_array_equal(other.locate(curved(0)), first)
        baseline = board.corners.copy()
        stale = Board()
        self.assertTrue(stale.restore_calibration(state))
        with patch("board.time.monotonic", return_value=4):
            self.assertIsNone(stale.locate(np.zeros_like(curved(0))))
        with patch("board.time.monotonic", return_value=4.3):
            self.assertIsNotNone(stale.locate(curved(45)))
        np.testing.assert_allclose(stale.corners[:, 0] - baseline[:, 0], 45, atol=3)
        immediate = Board()
        self.assertTrue(immediate.restore_calibration(state))
        self.assertIsNotNone(immediate.locate(curved(45)))
        np.testing.assert_array_equal(immediate.corners, stale.corners)
        with patch("board.time.monotonic", return_value=5):
            self.assertIsNotNone(board.locate(np.zeros_like(curved(0))))
        np.testing.assert_array_equal(board.corners, baseline)
        with patch("board.time.monotonic", return_value=6):
            self.assertIsNotNone(board.locate(curved(45)))
        np.testing.assert_allclose(board.corners[:, 0] - baseline[:, 0], 45, atol=3)
        self.assertEqual(board.control_regions, other.control_regions)
        board.reset()
        self.assertEqual(board.control_regions, {})

    def test_finds_footer_and_keeps_its_marks_out_of_voice_regions(self):
        board = Board()
        rectified = board.locate(demo_frame(with_drums=True))
        self.assertIsNotNone(rectified)
        self.assertIsNotNone(board.measured_drums)
        x1, y1, x2, y2 = board.measured_drums
        self.assertEqual((x1, x2, y2), (18, WIDTH - 18, HEIGHT - 18))
        self.assertAlmostEqual(y1 - 18, 510, delta=14)
        for (voice, _), (_, _, _, bottom) in board.measured_regions.items():
            self.assertLessEqual(bottom, y1 - 36 if voice == 1 else 300)
        dark = cv2.cvtColor(rectified[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY) < 100
        active_steps = tuple(
            step
            for step, stripe in enumerate(np.array_split(dark, 16, axis=1))
            if np.count_nonzero(stripe) > 15
        )
        self.assertEqual(active_steps, (0, 2, 4, 6, 7, 8, 10, 12, 15))
        board.set_corners(board.corners)
        self.assertIsNone(board.measured_drums)
        board.locate(demo_frame(with_drums=True))
        self.assertIsNone(board.measured_drums)
        board.reset()
        self.assertIsNone(board.measured_drums)

    def test_does_not_treat_aligned_long_voice_marks_as_footer(self):
        frame = np.full((760, 1220, 3), 155, dtype=np.uint8)
        board_image = frame[80:680, 102:1102]
        board_image[:] = 239
        cv2.rectangle(board_image, (0, 0), (999, 599), (23, 23, 23), 12)
        for y in (60, 330):
            cv2.line(board_image, (0, y), (999, y), (23, 23, 23), 9)
        for x in (500, 750):
            cv2.line(board_image, (x, 60), (x, 599), (23, 23, 23), 9)
        # Together three aligned horizontal strokes cover over 78% of the
        # inner width but leave a large gap on the left edge.
        for left, right in ((138, 490), (511, 740), (764, 977)):
            cv2.line(board_image, (left, 508), (right, 508), (25, 25, 25), 4)
        board = Board()
        self.assertIsNotNone(board.locate(frame))
        self.assertIsNone(board.measured_drums)
        self.assertEqual(board.measured_regions[1, "sequence"][3], HEIGHT - 18)

    def test_measures_offset_tape_dividers_independently_by_row(self):
        frame = np.full((760, 1220, 3), 156, dtype=np.uint8)
        board_image = frame[80:680, 102:1102]
        board_image[:] = 238
        cv2.rectangle(board_image, (0, 0), (999, 599), (22, 22, 22), 12)
        rows = ((96, 355, 440, 804), (355, 599, 565, 708))
        for y in (96, 355):
            cv2.line(board_image, (0, y), (999, y), (24, 24, 24), 11)
        for ya, yb, xa, xb in rows:
            for x in (xa, xb):
                cv2.line(board_image, (x, ya), (x, yb), (24, 24, 24), 10)
        screen_y, screen_x = np.ogrid[:760, :1220]
        shadow = 1 - 0.36 * np.exp(-(((screen_x + screen_y - 990) / 200) ** 2))
        rng = np.random.default_rng(31)
        frame[:] = np.clip(
            frame * shadow[..., None] + rng.normal(0, 3, frame.shape), 0, 255
        ).astype(np.uint8)
        board = Board()
        rectified = board.locate(frame)
        cells = board.measured_regions
        self.assertIsNotNone(rectified)
        self.assertIsNotNone(cells)
        matrix = cv2.getPerspectiveTransform(
            board.corners, np.float32([[0, 0], [999, 0], [999, 599], [0, 599]])
        )
        for voice, (ya, yb, xa, xb) in enumerate(rows):
            corners = np.float32([[xa + 102, ya + 80], [xb + 102, yb + 80]])
            (xa, ya), (xb, yb) = cv2.perspectiveTransform(corners[None], matrix)[0]
            x1, y1, x2, y2 = cells[voice, "wave"]
            np.testing.assert_allclose(
                [x1 - 18, y1 - 18, x2 + 18], [xa, ya, xb], atol=4
            )
            if voice == 0:
                self.assertAlmostEqual(y2 + 18, yb, delta=4)
        for x1, y1, x2, y2 in cells.values():
            self.assertGreater(rectified[y1:y2, x1:x2].mean(axis=2).min(), 130)
        board.set_corners(board.corners)
        self.assertIsNone(board.measured_regions)

    def test_rejects_grid_like_broad_shadows(self):
        frame = np.full((480, 640, 3), 140, dtype=np.uint8)
        board_image = frame[40:440, 40:600]
        board_image[:] = 239
        cv2.rectangle(board_image, (0, 0), (559, 399), (23, 23, 23), 6)
        for y in (50, 220):
            cv2.line(board_image, (7, y), (552, y), (133, 133, 133), 30)
        for x in (280, 420):
            cv2.line(board_image, (x, 50), (x, 393), (133, 133, 133), 40)
        board = Board()
        self.assertIsNone(board.locate(frame))
        self.assertIsNone(board.measured_regions)

    def test_rejects_rectangle_without_grid(self):
        frame = np.full((480, 640, 3), 144, dtype=np.uint8)
        cv2.rectangle(frame, (70, 80), (567, 397), (247, 247, 247), -1)
        cv2.rectangle(frame, (70, 80), (567, 397), (22, 22, 22), 8)
        board = Board()
        self.assertIsNone(board.locate(frame))
        self.assertIsNone(board.corners)

    def test_locked_geometry_survives_occlusion_until_reset(self):
        board = Board()
        board.locate(self.demo)
        quad = board.corners.copy()
        occluded = np.zeros_like(self.demo)
        self.assertEqual(board.locate(occluded).shape, (HEIGHT, WIDTH, 3))
        np.testing.assert_array_equal(board.corners, quad)
        board.reset()
        self.assertIsNone(board.locate(occluded))

    def test_manual_fallback_orders_corners_and_creates_warp(self):
        frame = np.full((480, 640, 3), (45, 75, 105), dtype=np.uint8)
        tl, tr, br, bl = (70, 80), (567, 82), (587, 397), (51, 388)
        board = Board()
        board.set_corners([br, bl, tl, tr])
        np.testing.assert_array_equal(board.corners, [tl, tr, br, bl])
        result = board.locate(frame)
        np.testing.assert_array_equal(result[100, 200], [45, 75, 105])
        with self.assertRaises(ValueError):
            board.set_corners([(1, 1)] * 4)
        np.testing.assert_array_equal(board.corners, [tl, tr, br, bl])

    def test_regions_are_equal_height_inside_each_cell(self):
        cells = regions()
        self.assertEqual(len(cells), 6)
        for voice, (top, bottom) in enumerate(((60, 330), (330, 600))):
            for kind, (left, right) in zip(
                ("sequence", "wave", "adsr"), ((0, 500), (500, 750), (750, 1000))
            ):
                x1, y1, x2, y2 = cells[voice, kind]
                self.assertEqual(
                    (x1 - left, right - x2, y1 - top, bottom - y2), (18,) * 4
                )


if __name__ == "__main__":
    unittest.main()
