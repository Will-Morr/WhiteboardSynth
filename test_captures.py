import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from frame_log import FrameLog
from sharing import share_frame


class CaptureTests(unittest.TestCase):
    def test_significant_frames_include_image_and_state_only_after_events(self):
        with tempfile.TemporaryDirectory() as temp:
            recorder = FrameLog(temp)
            image = np.full((100, 180, 3), 214, np.uint8)
            state = {"step": 2}
            recorder.record(image, image, [], state)
            self.assertFalse(recorder.root.exists())
            recorder.record(image, image, ["Board locked"], state)
            recorder.record(image, image, ["Voice 1 sequence changed"], {"step": 3})
            recorder.close()
            snapshots = sorted(recorder.root.glob("*/events.json"))
            self.assertEqual(len(snapshots), 2)
            self.assertEqual(json.loads(snapshots[-1].read_text())["step"], 3)
            for snapshot in snapshots:
                for name in ("camera.jpg", "board.jpg"):
                    self.assertIsNotNone(cv2.imread(str(snapshot.parent / name)))

    def test_share_saves_camera_and_overlay_then_messages_bound_chat(self):
        image = np.full((60, 80, 3), 199, np.uint8)
        with tempfile.TemporaryDirectory() as temp, patch(
            "sharing.__file__", str(Path(temp) / "sharing.py")
        ), patch.dict(
            "os.environ", {"T3CODE_THREAD_ID": "test-thread", "WAYLAND_DISPLAY": ""}
        ), patch(
            "sharing.shutil.which",
            side_effect=lambda name: "/test/t3" if name == "t3" else None,
        ), patch(
            "sharing.subprocess.run"
        ) as send:
            send.return_value.returncode = 0
            self.assertEqual(share_frame(image, image, image), "Frame sent to chat")
            command = send.call_args.args[0]
            self.assertEqual(command[:4], ["/test/t3", "thread", "send", "test-thread"])
            paths = list((Path(temp) / ".runtime/captures").glob("*/*"))
            self.assertEqual(
                {p.name for p in paths}, {"camera.jpg", "preview.png", "processed.png"}
            )
            for p in paths:
                self.assertIn(str(p), command[-1])
