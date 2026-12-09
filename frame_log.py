"""Event-triggered, rate-limited frame capture for a live performance."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from pathlib import Path
import shutil
import time

import cv2


class FrameLog:
    def __init__(self, root):
        self.root = Path(root) / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.task = None
        self.pending = set()
        self.last_write = float("-inf")
        self.last = None

    def record(self, camera, board, events, state):
        self.pending.update(events)
        if not self.pending:
            return
        # Capture the latest state after related edits, at most once per second.
        # Camera frames and annotated board images have independent backing arrays.
        self.last = (camera, board, state)
        now = time.monotonic()
        if now - self.last_write < 1 or (self.task and not self.task.done()):
            return
        self._submit()
        self.last_write = now

    def _submit(self):
        if self.task:
            self.task.result()
        timestamp = datetime.now().astimezone()
        camera, board, state = self.last
        self.task = self.worker.submit(
            self._save, timestamp, camera, board, sorted(self.pending), state
        )
        self.pending.clear()
        self.last = None

    def _save(self, timestamp, camera, board, reasons, state):
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            if shutil.disk_usage(self.root).free < 300 * 1024**2:
                print("Frame log paused: less than 300 MiB free", flush=True)
                return
            folder = self.root / timestamp.strftime("%H%M%S-%f")
            folder.mkdir()
            h, w = camera.shape[:2]
            scale = min(1, 1024 / w)
            resized = cv2.resize(
                camera,
                (round(w * scale), round(h * scale)),
                interpolation=cv2.INTER_AREA,
            )
            for name, image in (("camera.jpg", resized), ("board.jpg", board)):
                if image is not None and not cv2.imwrite(
                    str(folder / name), image, [cv2.IMWRITE_JPEG_QUALITY, 87]
                ):
                    raise OSError(f"Failed to write {folder / name}")
            payload = dict(timestamp=timestamp.isoformat(), events=reasons, **state)
            (folder / "events.json").write_text(
                json.dumps(payload, indent=2, default=lambda x: x.item())
            )
        except (OSError, cv2.error) as error:
            print(f"Could not log significant frame: {error}", flush=True)

    def close(self):
        if self.pending and self.last is not None:
            self._submit()
        self.worker.shutdown(wait=True)
