import tempfile
import unittest
from concurrent.futures import Future
from pathlib import Path
from unittest.mock import Mock, PropertyMock, patch

import cv2
import numpy as np

from board import Board, HEIGHT, WIDTH, demo_frame, regions
from live import Session


class LiveTests(unittest.TestCase):
    def test_musician_can_cover_one_sequence_while_other_updates(self):
        frame = Board().locate(demo_frame())
        engine = Mock()
        live = Session(engine, None)
        live.board.set_corners(
            [(0, 0), (WIDTH - 1, 0), (WIDTH - 1, HEIGHT - 1), (0, HEIGHT - 1)]
        )

        def settle(start):
            for dt in (0, 0.1, 0.2, 0.3, 0.4):
                with patch("live.time.monotonic", return_value=start + dt):
                    live.process(frame)

        def panel(voice):
            x1, y1, x2, y2 = regions()[voice, "sequence"]
            return frame[y1:y2, x1:x2]

        settle(0)
        original = live.values[0, "sequence"]
        clear = panel(0).copy()
        engine.reset_mock()
        panel(0)[:] = (65, 90, 115)
        panel(1)[:] = (245, 247, 248)
        cv2.line(panel(1), (58, 180), (174, 180), (22, 25, 26), 4)
        settle(1)
        self.assertEqual(live.status[0, "sequence"], "occluded")
        self.assertEqual(live.values[0, "sequence"], original)
        self.assertEqual(
            [c.args[0] for c in engine.update_sequence.call_args_list], [1]
        )
        np.testing.assert_allclose(live.values[1, "sequence"][0][:2], (2, 4), atol=0.12)

        engine.reset_mock()
        clear[:] = (245, 247, 248)
        panel(0)[:] = clear
        settle(2)
        engine.update_sequence.assert_called_once_with(0, (), ())

    def test_stacked_lanes_render_the_same_transport_sample(self):
        frame = np.full((HEIGHT, WIDTH, 3), 210, np.uint8)
        engine = Mock()
        phase = PropertyMock(side_effect=[0.289, 0.32, 0.38])
        type(engine).phase = phase
        session = Session(engine, None)
        session.layout[0, "sequence"] = (100, 20, 900, 90)
        session.layout[1, "sequence"] = (100, 110, 900, 180)
        session.drum_region = (100, 210, 900, 280)
        with patch("live.cv2.imshow"):
            session.display(frame, frame, "test")
        phase.assert_called_once()
        annotated = session.displayed_frames[1]
        expected_x = round(100 + 0.289 * 800)
        for y in (55, 145, 245):
            np.testing.assert_array_equal(annotated[y, expected_x], (240, 155, 0))
        # The lower feed starts below the camera, also after GUI downscaling.
        session.edit = "drums"
        for x, y in [(160, 120), (480, 240)]:
            session.mouse(cv2.EVENT_LBUTTONDOWN, x, session.camera_height + y, 0, None)
        self.assertEqual(session.drum_region, (200, 150, 600, 300))

    def test_control_cells_apply_independently_after_matching_observations(self):
        engine = Mock()
        live = Session(engine, None)
        live.control_overrides = {"bpm": (10, 10, 180, 80), "scale": (210, 10, 380, 80)}
        live.next_control_read = float("inf")

        def observed(result):
            live.control_boxes = live.control_regions
            live.control_task = Future()
            live.control_task.set_result(result)
            live.poll_controls(None, 0)

        observed({"bpm": 90, "scale": (0, "mixolydian")})
        engine.set_controls.assert_not_called()
        observed({"bpm": 90, "scale": (0, "mixolydian")})
        engine.set_controls.assert_called_once_with(90, (0, 2, 4, 5, 7, 9, 10), 48)
        observed({"bpm": 100})
        observed({})
        observed({"bpm": 100})
        self.assertEqual(live.bpm, 90)
        observed({"bpm": 100})
        self.assertEqual((live.bpm, live.scale_name), (100, "mixolydian"))
        observed({"scale": (2, "minor")})
        observed({"scale": (2, "minor")})
        engine.set_controls.assert_called_with(100, (0, 2, 3, 5, 7, 8, 10), 50)
        self.assertEqual(live.pitch_names[:3], ["D3", "E3", "F3"])

        progression = ((0.0, 0), (0.456, 2), (0.85, 11), (0.95, 9))
        observed({"progression": progression})
        engine.set_progression.assert_not_called()
        observed({"progression": ((0.0, 0), (0.453, 2), (0.851, 11), (0.948, 9))})
        self.assertEqual([pc for _, pc in live.progression], [0, 2, 11, 9])
        engine.set_progression.assert_called_once_with(live.progression)
        observed({})
        self.assertTrue(live.progression)
        observed({"scale": (2, "minor")})
        observed({"scale": (2, "minor")})
        engine.set_progression.assert_called_with(())
        self.assertFalse(live.progression)

    def test_managed_restart_holds_percussion_until_new_pattern_is_read(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "drums.json"
            previous = Session(None, None)
            previous.configure_drum_cache(path, False)
            previous.drum_events = ((0.42, "snare"),)
            previous.drum_reader.glyphs = ((0.42 / 16, 0.5, "snare"),)
            previous.save_drums()
            engine = Mock()
            next_run = Session(engine, None)
            next_run.configure_drum_cache(path, True)
            engine.update_drums.assert_called_once_with(((0.42, "snare"),))
            self.assertEqual(next_run.drum_reader.glyphs, previous.drum_reader.glyphs)

    def test_calibration_restores_manual_regions_on_next_launch(self):
        frame = demo_frame()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corners.json"
            live = Session(None, path)
            live.restore(frame.shape)
            live.process(frame)
            self.assertEqual(live.layout, live.board.measured_regions)
            live.layout[1, "wave"] = (513, 362, 720, 549)
            live.manual_layout = True
            live.save()
            second = Session(None, path)
            second.restore(frame.shape)
            np.testing.assert_allclose(second.board.corners, live.board.corners)
            self.assertEqual(second.layout, live.layout)
            self.assertTrue(second.manual_layout)


if __name__ == "__main__":
    unittest.main()
