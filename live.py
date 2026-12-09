import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
from pathlib import Path
import signal
import sys
import time

import cv2
import numpy as np

from harmony import bend_midi, note_midi
from board import Board, HEIGHT, WIDTH, demo_frame, regions
from controls import read_controls
from camera import live_basler
from frame_log import FrameLog
from marks import Section
from percussion import DrumSection
from sharing import share_frame
from review import draw_curve_panel, draw_piano_roll, draw_drum_lane

WINDOW = "Whiteboard Synth"
SAVE = Path(".whiteboard-corners.json")
KINDS = ("sequence", "wave", "adsr")
KEYS = [(voice, kind) for voice in range(2) for kind in KINDS]
SCALES = {
    "major": (0, 2, 4, 5, 7, 9, 11),
    "minor": (0, 2, 3, 5, 7, 8, 10),
    "dorian": (0, 2, 3, 5, 7, 9, 10),
    "phrygian": (0, 1, 3, 5, 7, 8, 10),
    "lydian": (0, 2, 4, 6, 7, 9, 11),
    "mixolydian": (0, 2, 4, 5, 7, 9, 10),
    "locrian": (0, 1, 3, 5, 6, 8, 10),
    "pentatonic": (0, 2, 4, 7, 9),
    "chromatic": tuple(range(12)),
}


NOTE_NAMES = "C C# D D# E F F# G G# A A# B".split()


def pitch_labels(root, scale):
    notes = [
        root + 12 * (degree // len(scale)) + scale[degree % len(scale)]
        for degree in range(15)
    ]
    return [f"{NOTE_NAMES[note%12]}{note//12-1}" for note in notes]


class Session:
    def __init__(
        self, engine, saved, rotation=0, root=48, scale=SCALES["major"], bpm=120
    ):
        self.engine = engine
        self.root = root
        self.bpm = bpm
        self.scale_name = next(
            name for name, steps in SCALES.items() if steps == tuple(scale)
        )
        self.pitch_names = pitch_labels(root, scale)
        self.progression = ()
        self.bends = {}
        self.control_overrides = {}
        self.last_control_sample = {}
        self.confirmed_controls = {}
        self.control_worker = None
        self.control_task = None
        self.control_boxes = {}
        self.next_control_read = 0.0
        self.saved = saved
        self.rotation = rotation
        self.board = Board()
        self.layout = dict(regions())
        self.drum_region = None
        self.drum_reader = DrumSection(free_timing=True)
        self.drum_cache = None
        self.drum_events = ()
        self.drum_status = "waiting"
        self.manual_layout = False
        self.readers = {key: Section(key[1], free_timing=True) for key in KEYS}
        self.status = {}
        self.values = {}
        self.clicks = []
        self.edit = None
        self.camera_scale = None
        self.warp_scale = None
        self.camera_width = 0
        self.camera_height = 0
        self.frame_shape = None
        self.share_button = None
        self.displayed_frames = None
        self.share_task = None
        self.share_status = ""
        self.share_worker = None
        self.events = []
        self.logged_blockage = {}

    def restore(self, shape):
        self.frame_shape = shape[:2]
        if not self.saved or not self.saved.exists():
            return
        try:
            data = json.loads(self.saved.read_text())
            if (
                tuple(data["shape"]) != self.frame_shape
                or data.get("rotation", 0) != self.rotation
            ):
                return
            layout = dict(zip(KEYS, map(tuple, data["regions"]), strict=True))
            drum_region = tuple(data["drums"]) if data.get("drums") else None
            overrides = {
                k: tuple(v)
                for k, v in data.get("control_regions", {}).items()
                if k in ("bpm", "scale")
            }
            bounds = (
                list(layout.values())
                + ([drum_region] if drum_region else [])
                + list(overrides.values())
            )
            for x1, y1, x2, y2 in bounds:
                if not (0 <= x1 < x2 <= WIDTH and 0 <= y1 < y2 <= HEIGHT):
                    raise ValueError("section outside board")
            if data.get("warp") is not None:
                if not self.board.restore_calibration(data["warp"]):
                    raise ValueError("unreadable board warp")
            else:
                self.board.set_corners(np.array(data["corners"], np.float32))
            self.control_overrides = overrides
            self.drum_region = drum_region
            self.layout = layout
            self.manual_layout = data.get("manual_layout", True)
            print("Loaded board calibration", flush=True)
        except (OSError, TypeError, KeyError, ValueError) as error:
            print(f"Skipping unreadable calibration: {error}", file=sys.stderr)

    def configure_drum_cache(self, path, resume):
        self.drum_cache = path
        if not resume:
            path.unlink(missing_ok=True)
            return
        if not path.exists():
            return
        try:
            state = json.loads(path.read_text())
            events = tuple((float(t), sound) for t, sound in state["hits"])
            if not all(
                0 <= t < 16 and sound in ("kick", "snare", "triangle", "hat")
                for t, sound in events
            ):
                raise ValueError("invalid percussion cache")
            if self.engine:
                self.engine.update_drums(events)
            self.drum_events = events
            self.drum_reader.glyphs = tuple(tuple(glyph) for glyph in state["glyphs"])
            print(f"Resumed percussion: {len(events)} hits", flush=True)
        except (OSError, ValueError, TypeError, KeyError) as error:
            print(f"Skipping percussion cache: {error}", flush=True)

    def save_drums(self):
        if self.drum_cache is None:
            return
        try:
            tmp = self.drum_cache.with_suffix(".tmp")
            tmp.write_text(
                json.dumps(
                    {"hits": self.drum_events, "glyphs": self.drum_reader.glyphs}
                )
            )
            tmp.replace(self.drum_cache)
        except OSError as error:
            print(f"Could not cache percussion: {error}", flush=True)

    def reset_readers(self):
        self.readers = {key: Section(key[1], free_timing=True) for key in KEYS}
        self.status.clear()
        self.invalidate_control_read()
        self.drum_reader = DrumSection(free_timing=True)
        self.drum_status = "waiting"

    def save(self):
        if self.saved:
            data = dict(
                shape=self.frame_shape,
                manual_layout=self.manual_layout,
                rotation=self.rotation,
                corners=self.board.corners.tolist(),
                warp=self.board.calibration_data(),
                regions=[self.layout[k] for k in KEYS],
                drums=self.drum_region,
                control_regions=self.control_overrides,
            )
            tmp = self.saved.with_suffix(".tmp")
            tmp.write_text(json.dumps(data))
            tmp.replace(self.saved)

    def mouse(self, event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if self.share_button:
            x1, y1, x2, y2 = self.share_button
            if x1 <= x <= x2 and y1 <= y <= y2:
                if self.share_task is None and self.displayed_frames is not None:
                    if self.share_worker is None:
                        self.share_worker = ThreadPoolExecutor(max_workers=1)
                    self.share_status = "Saving frame..."
                    self.share_task = self.share_worker.submit(
                        share_frame, *self.displayed_frames
                    )
                return
        if self.edit is None:
            return
        if self.edit == "corners":
            if (
                x >= self.camera_width
                or not self.camera_scale
                or y >= self.camera_height
            ):
                return
            self.clicks.append((x / self.camera_scale, y / self.camera_scale))
            if len(self.clicks) == 4:
                points = np.array(self.clicks, np.float32)
                if (
                    cv2.isContourConvex(points.astype(np.int32))
                    and cv2.contourArea(points) > 500
                ):
                    self.board.set_corners(points)
                    self.reset_readers()
                    self.save()
                self.edit = None
                self.clicks = []
        elif y >= self.camera_height and self.warp_scale:
            fx, fy, w, h = self.warp_scale
            point = (int(x / fx), int((y - self.camera_height) / fy))
            if not (0 <= point[0] < w and 0 <= point[1] < h):
                return
            self.clicks.append(point)
            if len(self.clicks) == 2:
                (x1, y1), (x2, y2) = self.clicks
                if abs(x2 - x1) >= 24 and abs(y2 - y1) >= 24:
                    bounds = (
                        min(x1, x2),
                        min(y1, y2),
                        max(x1, x2),
                        max(y1, y2),
                    )
                    if self.edit in ("bpm", "scale"):
                        self.control_overrides[self.edit] = bounds
                        self.invalidate_control_read()
                    elif self.edit == "drums":
                        self.drum_region = bounds
                        self.drum_reader = DrumSection(free_timing=True)
                    else:
                        self.layout[self.edit] = bounds
                        self.readers[self.edit] = Section(
                            self.edit[1], free_timing=True
                        )
                    if self.edit not in ("bpm", "scale"):
                        self.manual_layout = True
                    self.save()
                self.edit = None
                self.clicks = []

    @property
    def control_regions(self):
        return self.board.control_regions | self.control_overrides

    def invalidate_control_read(self):
        self.last_control_sample.clear()
        self.control_boxes = {}

    def apply_control_sample(self, sample):
        # Confirm each cell independently across two separate camera observations.
        for cell in ("bpm", "scale", "progression"):
            value = sample.get(cell)
            if cell == "progression":
                if not value:
                    continue

                def matches(previous):
                    return (
                        previous
                        and len(value) == len(previous)
                        and all(
                            a == b and abs(x - y) <= 0.015
                            for (x, a), (y, b) in zip(value, previous)
                        )
                    )

                if matches(self.progression) or not matches(
                    self.last_control_sample.get(cell)
                ):
                    continue
                self.progression = value
                self.confirmed_controls[cell] = value
                self.events.append("Board progression accepted")
                continue
            if (
                value is None
                or value != self.last_control_sample.get(cell)
                or (
                    value == self.confirmed_controls.get(cell)
                    and not (cell == "scale" and self.progression)
                )
            ):
                continue
            if cell == "bpm":
                if not isinstance(value, int) or not 20 <= value <= 400:
                    continue
                self.bpm = value
            else:
                pitch_class, scale_name = value
                if not 0 <= pitch_class < 12 or scale_name not in SCALES:
                    continue
                self.progression = ()
                self.confirmed_controls.pop("progression", None)
                self.root = self.root // 12 * 12 + pitch_class
                self.scale_name = scale_name
                self.pitch_names = pitch_labels(self.root, SCALES[scale_name])
            self.confirmed_controls[cell] = value
            self.events.append(f"Board {cell} accepted")
        self.last_control_sample = dict(sample)

    def poll_controls(self, warped, now):
        boxes = self.control_regions
        if self.control_task is not None and self.control_task.done():
            try:
                reading = self.control_task.result()
            except Exception as error:
                print(f"Control reader: {error}", flush=True)
                reading = {}
            self.control_task = None
            if boxes and boxes == self.control_boxes:
                previous = self.confirmed_controls.copy()
                self.apply_control_sample(reading)
                if self.confirmed_controls != previous:
                    if self.engine:
                        self.engine.set_controls(
                            self.bpm, SCALES[self.scale_name], self.root
                        )
                        if previous.get("progression") != self.confirmed_controls.get(
                            "progression"
                        ):
                            self.engine.set_progression(self.progression)
                    print(f"Board controls: {self.transport_label}", flush=True)
        if boxes and self.control_task is None and now >= self.next_control_read:
            if self.control_worker is None:
                self.control_worker = ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="board-ocr"
                )
            self.control_boxes = boxes.copy()
            self.control_task = self.control_worker.submit(read_controls, warped, boxes)
            self.next_control_read = now + 0.55

    @property
    def transport_label(self):
        text = f"{self.bpm:g} BPM  |  {NOTE_NAMES[self.root%12]} {self.scale_name}"
        if self.progression:
            text += "  |  " + " - ".join(
                NOTE_NAMES[root] for _, root in self.progression
            )
        return text

    def note_label(self, degree, onset, curve=(), fraction=0.0):
        scale = SCALES[self.scale_name]
        midi = note_midi(degree, onset, scale, self.root, self.progression)
        if curve:
            offsets = [bend_midi(degree, value, scale) for value in curve]
            midi += np.interp(fraction, np.linspace(0, 1, len(curve)), offsets)
        note = round(midi)
        return f"{NOTE_NAMES[note % 12]}{note // 12 - 1}"

    def close(self):
        if self.control_worker is not None:
            self.control_worker.shutdown(wait=True, cancel_futures=True)
        if self.share_worker is not None:
            self.share_worker.shutdown(wait=True)

    def process(self, frame):
        self.events = []
        previous = self.board.corners
        warped = self.board.locate(frame)
        if (
            warped is not None
            and not self.manual_layout
            and self.board.measured_regions
        ):
            self.layout = self.board.measured_regions
            self.drum_region = self.board.measured_drums
        if warped is None or self.edit is not None:
            return warped
        if previous is None or self.board.corners is not previous:
            self.events.append("Board aligned")
        now = time.monotonic()
        self.poll_controls(warped, now)
        for key, bounds in self.layout.items():
            crop = self.board.read_crop(warped, key, bounds)
            status, value = self.readers[key].read(crop, now)
            self.status[key] = status
            if value is not None:
                self.events.append(f"Voice {key[0]+1} {key[1]} changed")
                self.values[key] = value
                if key[1] == "sequence":
                    self.bends[key] = self.readers[key].bends
                    if self.engine:
                        self.engine.update_sequence(key[0], value, self.bends[key])
                elif self.engine:
                    self.engine.update(*key, value)
                summary = f"{len(value)} notes" if key[1] == "sequence" else status
                print(f"Voice {key[0]+1} {key[1]}: {summary}", flush=True)
        if self.drum_region:
            crop = self.board.read_crop(warped, "drums", self.drum_region)
            self.drum_status, hits = self.drum_reader.read(crop, now)
            if hits is not None:
                self.events.append("Percussion changed")
                self.drum_events = hits
                self.save_drums()
                if self.engine:
                    self.engine.update_drums(hits)
                print(f"Percussion: {len(hits)} hits", flush=True)
        availability = {
            f"Voice {v+1} {kind}": status for (v, kind), status in self.status.items()
        }
        if self.drum_region:
            availability["Percussion"] = self.drum_status
        for panel, status in availability.items():
            if status == "settling":
                continue
            blocked = status == "occluded"
            if panel in self.logged_blockage and self.logged_blockage[panel] != blocked:
                self.events.append(f"{panel} {'occluded' if blocked else 'visible'}")
            self.logged_blockage[panel] = blocked
        return warped

    def frame_state(self):
        return {
            "panels": {
                f"voice{v+1}_{kind}": {
                    "status": self.status.get((v, kind)),
                    "bounds": self.layout[v, kind],
                    "value": self.values.get((v, kind)),
                    **(
                        {"bends": self.bends.get((v, kind), ())}
                        if kind == "sequence"
                        else {}
                    ),
                    "trace": (
                        self.readers[v, kind].trace.round(5).tolist()
                        if self.readers[v, kind].trace is not None
                        else None
                    ),
                }
                for v, kind in KEYS
            },
            "percussion": {
                "status": self.drum_status,
                "bounds": self.drum_region,
                "hits": self.drum_events,
                "glyphs": self.drum_reader.glyphs,
            },
            "controls": {
                "bpm": self.bpm,
                "scale": self.scale_name,
                "root": self.root,
                "read": self.confirmed_controls.copy(),
            },
            "phase": self.engine.phase if self.engine is not None else None,
            "corners": (
                self.board.corners.tolist() if self.board.corners is not None else None
            ),
        }

    def display(self, frame, warped, transport_info):
        width = 800
        self.camera_scale = width / frame.shape[1]
        camera = cv2.resize(
            frame,
            None,
            fx=self.camera_scale,
            fy=self.camera_scale,
            interpolation=cv2.INTER_AREA,
        )
        h, self.camera_width = camera.shape[:2]
        self.camera_height = h
        board_height = round(width * HEIGHT / WIDTH)
        footer = h + board_height
        canvas = np.zeros((footer + 78, width, 3), np.uint8)
        canvas[:h] = camera
        if self.board.corners is not None:
            perimeter = (
                self.board.outline
                if self.board.outline is not None
                else self.board.corners
            )
            points = np.rint(np.asarray(perimeter) * self.camera_scale).astype(np.int32)
            cv2.polylines(canvas, [points], True, (80, 230, 100), 2)
        self.warp_scale = None
        if warped is not None:
            phase = self.engine.phase if self.engine is not None else None
            view = warped.copy()
            for key, (x1, y1, x2, y2) in self.layout.items():
                state = self.status.get(key, "waiting")
                color = (80, 195, 55) if state in ("ready", "blank") else (0, 155, 255)
                cv2.rectangle(view, (x1, y1), (x2, y2), color, 2)
                voice, kind = key
                if kind in ("wave", "adsr") and self.edit is None:
                    draw_curve_panel(
                        view[y1:y2, x1:x2],
                        voice,
                        kind,
                        state,
                        self.values.get(key),
                        self.readers[key].trace,
                    )
                    continue
                if kind == "sequence" and self.edit is None:
                    draw_piano_roll(
                        view[y1:y2, x1:x2],
                        voice,
                        self.values.get(key, ()),
                        state,
                        phase,
                        self.pitch_names,
                        self.bends.get(key, ()),
                        self.note_label,
                    )
                    continue
                label = f"V{voice+1} {kind} {state}"
                if kind == "sequence" and key in self.values:
                    label += f" ({len(self.values[key])} notes)"
                cv2.putText(
                    view,
                    label,
                    (x1 + 3, y1 + 17),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.46,
                    (30, 30, 30),
                    3,
                )
                cv2.putText(
                    view,
                    label,
                    (x1 + 3, y1 + 17),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.46,
                    color,
                    1,
                )
                if key[1] == "sequence":
                    for start, length, degree in self.values.get(key, ()):
                        px = lambda step: round(x1 + (x2 - x1) * step / 16)
                        py = round(y2 - (degree + 0.5) * (y2 - y1) / 15)
                        cv2.line(
                            view,
                            (px(start), py),
                            (px(start + length), py),
                            (255, 100, 30),
                            2,
                        )
            H, W = view.shape[:2]
            if self.drum_region:
                x1, y1, x2, y2 = self.drum_region
                color = (
                    (80, 195, 55)
                    if self.drum_status in ("ready", "blank")
                    else (0, 155, 255)
                )
                cv2.rectangle(view, (x1, y1), (x2, y2), color, 2)
                if self.edit is None:
                    draw_drum_lane(
                        view[y1:y2, x1:x2],
                        self.drum_events,
                        self.drum_status,
                        self.drum_reader.glyphs,
                    )
            if phase is not None:
                lanes = [self.layout[v, "sequence"] for v in range(2)]
                if self.drum_region:
                    lanes.append(self.drum_region)
                for x1, y1, x2, y2 in lanes:
                    cursor = min(x2 - 1, round(x1 + phase * (x2 - x1)))
                    cv2.line(view, (cursor, y1 + 1), (cursor, y2 - 1), (240, 155, 0), 1)
            for name, (x1, y1, x2, y2) in self.control_regions.items():
                value = self.confirmed_controls.get(name)
                if value is None:
                    caption = f"{name.upper()}  reading"
                else:
                    label = (
                        f"{value} BPM"
                        if name == "bpm"
                        else f"{NOTE_NAMES[value[0]]} {value[1]}"
                    )
                    caption = (
                        f"Applied: {label}"
                        if self.last_control_sample.get(name) == value
                        else f"Holding: {label}"
                    )
                if name == "scale" and self.progression:
                    caption = "Roots  " + " - ".join(
                        NOTE_NAMES[root] for _, root in self.progression
                    )
                    if phase is not None:
                        x = x1 + round(phase * (x2 - x1 - 1))
                        cv2.line(view, (x, y1), (x, y2 - 18), (240, 155, 0), 1)
                for ink, thickness in [((28, 28, 28), 3), ((245, 245, 245), 1)]:
                    cv2.putText(
                        view,
                        caption,
                        (x1 + 3, y2 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        ink,
                        thickness,
                        cv2.LINE_AA,
                    )
            s = width / W
            thumb = cv2.resize(view, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            th, tw = thumb.shape[:2]
            canvas[h : h + th, :tw] = thumb
            self.warp_scale = (tw / W, th / H, W, H)
        else:
            cv2.putText(
                canvas,
                "Waiting for board",
                (24, h + 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.88,
                (160, 165, 170),
                1,
            )
        hint = "C corners   1-6 voices   P drums   B BPM   K scale   V rotate   R reset   Q quit"
        if self.edit == "corners":
            hint = (
                "Click board in TOP feed: "
                + ("top left", "top right", "bottom right", "bottom left")[
                    len(self.clicks)
                ]
            )
        elif self.edit:
            name = (
                "percussion"
                if self.edit == "drums"
                else (
                    self.edit
                    if self.edit in ("bpm", "scale")
                    else f"voice {self.edit[0]+1} {self.edit[1]}"
                )
            )
            hint = f"Click two interior corners in LOWER feed: {name} ({len(self.clicks)}/2)"
        for x, y in self.clicks:
            if self.edit == "corners":
                pos = (int(x * self.camera_scale), int(y * self.camera_scale))
            elif self.warp_scale:
                pos = (
                    int(x * self.warp_scale[0]),
                    int(self.camera_height + y * self.warp_scale[1]),
                )
            else:
                continue
            cv2.circle(canvas, pos, 5, (0, 120, 255), -1)
        state = (
            "Board locked"
            if warped is not None
            else "Searching for tape. Press C for manual corners."
        )
        cv2.putText(
            canvas,
            state,
            (10, footer + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (130, 235, 165),
            1,
        )
        cv2.putText(
            canvas,
            f"{transport_info}  |  {self.transport_label}",
            (10, footer + 43),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (200, 205, 210),
            1,
        )
        cv2.putText(
            canvas,
            hint,
            (10, footer + 67),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.53,
            (235, 235, 235),
            1,
        )
        x1, y1, x2, y2 = width - 182, footer + 5, width - 8, footer + 48
        self.share_button = (x1, y1, x2, y2)
        if self.share_task is not None and self.share_task.done():
            try:
                self.share_status = self.share_task.result()
            except Exception as error:
                self.share_status = "Share failed - see terminal"
                print(f"Share failed: {error}", flush=True)
            self.share_task = None
        # Each display pass owns these arrays. Keep the exact frame the operator clicks.
        self.displayed_frames = (
            frame,
            view if warped is not None else None,
            canvas[:footer],
        )
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (68, 99, 49), -1)
        cv2.putText(
            canvas,
            "Share frame",
            (x1 + 17, y1 + 29),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (255, 255, 255),
            2,
        )
        if self.share_status:
            cv2.rectangle(
                canvas, (0, footer + 25), (x1 - 2, footer + 49), (0, 0, 0), -1
            )
            cv2.putText(
                canvas,
                self.share_status,
                (10, footer + 43),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (165, 235, 185),
                1,
            )
        cv2.imshow(WINDOW, canvas)

    def key(self, key):
        if key in (ord("q"), 27):
            return False
        if key == ord("c"):
            self.edit = "corners"
            self.clicks = []
        if ord("1") <= key <= ord("6") and self.board.corners is not None:
            self.edit = KEYS[key - ord("1")]
            self.clicks = []
        if key == ord("p") and self.board.corners is not None:
            self.edit = "drums"
            self.clicks = []
        if key in (ord("b"), ord("k")) and self.board.corners is not None:
            self.edit = "bpm" if key == ord("b") else "scale"
            self.clicks = []
        if key in (ord("r"), ord("v")):
            self.control_overrides = {}
            self.drum_region = None
            self.drum_events = ()
            self.drum_reader.glyphs = ()
            self.save_drums()
            if self.engine:
                self.engine.update_drums(())
            self.manual_layout = False
            self.layout = dict(regions())
            if key == ord("v"):
                self.rotation = (self.rotation + 180) % 360
            self.board.reset()
            self.reset_readers()
            self.edit = None
            self.clicks = []
            if self.saved:
                self.saved.unlink(missing_ok=True)
        return True


def main():
    parser = argparse.ArgumentParser(
        description="Two-voice Basler whiteboard synthesizer"
    )
    parser.add_argument(
        "--demo", action="store_true", help="use a pre-drawn synthetic board"
    )
    parser.add_argument(
        "--silent", action="store_true", help="run CV without starting audio"
    )
    parser.add_argument(
        "--headless", action="store_true", help="run without a preview window"
    )
    parser.add_argument(
        "--resume-percussion", action="store_true", help=argparse.SUPPRESS
    )
    parser.add_argument("--seconds", type=float, help="stop after this many seconds")
    parser.add_argument("--bpm", type=float, default=120)
    parser.add_argument("--scale", choices=SCALES, default="major")
    parser.add_argument(
        "--root", type=int, default=48, help="bottom lane MIDI pitch (48=C3)"
    )
    parser.add_argument(
        "--rotation",
        type=int,
        choices=(0, 180),
        help="camera rotation, default 180 on this rig",
    )
    parser.add_argument("--ip", default="192.168.31.8")
    parser.add_argument(
        "--exposure", type=float, default=5000, help="Basler exposure in microseconds"
    )
    parser.add_argument("--packet-size", type=int, default=1500)
    args = parser.parse_args()
    if not (20 <= args.bpm <= 400 and 0 <= args.root <= 96):
        parser.error("choose BPM 20..400 and a MIDI root 0..96")
    cv2.setNumThreads(2)
    snapshot_requested = False

    def request_snapshot(*_):
        nonlocal snapshot_requested
        snapshot_requested = True

    with ExitStack() as stack:
        previous_handler = signal.signal(signal.SIGUSR1, request_snapshot)
        stack.callback(signal.signal, signal.SIGUSR1, previous_handler)
        if args.demo:
            demo = demo_frame(with_drums=True)
            demo_next = time.monotonic()

            def read():
                nonlocal demo_next
                time.sleep(max(0, demo_next - time.monotonic()))
                demo_next = max(demo_next + 1 / 15, time.monotonic())
                return demo

        else:
            read = stack.enter_context(
                live_basler(args.ip, args.exposure, args.packet_size)
            )
        engine = None
        if not args.silent:
            from audio import Engine

            engine = Engine(args.bpm, SCALES[args.scale], args.root)
            stack.callback(engine.close)
            engine.start()
        rotation = (
            args.rotation if args.rotation is not None else (0 if args.demo else 180)
        )
        session = Session(
            engine,
            None if args.demo else SAVE,
            rotation,
            args.root,
            SCALES[args.scale],
            args.bpm,
        )
        if not args.demo and not args.silent:
            runtime = Path(".runtime")
            runtime.mkdir(exist_ok=True)
            session.configure_drum_cache(
                runtime / "percussion.json", args.resume_percussion
            )
        stack.callback(session.close)
        frame_log = FrameLog(Path("logs/frames") / ("demo" if args.demo else "live"))
        stack.callback(frame_log.close)
        print(f"Significant frames: {frame_log.root.resolve()}", flush=True)
        if not args.headless:

            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            cv2.resizeWindow(WINDOW, 650, 900)
            cv2.setMouseCallback(WINDOW, session.mouse)
            stack.callback(cv2.destroyAllWindows)
        mode = "CV only" if args.silent else "SuperCollider"
        start = time.monotonic()
        frames = 0
        locked = False
        while args.seconds is None or time.monotonic() - start < args.seconds:
            frame = read()
            if frame is None:
                if not args.headless:
                    offline = np.zeros((420, 1000, 3), np.uint8)
                    cv2.putText(
                        offline,
                        "Waiting for Basler camera - Q to quit",
                        (40, 210),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (200, 200, 200),
                        1,
                    )
                    cv2.imshow(WINDOW, offline)
                    if (
                        cv2.waitKey(1) & 255 in (ord("q"), 27)
                        or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
                    ):
                        break
                continue
            if session.rotation:
                frame = cv2.rotate(frame, cv2.ROTATE_180)
            if frames == 0:
                session.restore(frame.shape)
            warped = session.process(frame)
            if (warped is not None) != locked:
                locked = warped is not None
                session.events.append("Board locked" if locked else "Board lost")
                print("Board locked" if locked else "Searching for board", flush=True)
            if not args.headless:
                session.display(frame, warped, mode)
                key = cv2.waitKey(1) & 255
                if key == ord("s"):
                    request_snapshot()
                if (
                    not session.key(key)
                    or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
                ):
                    break
            if session.events or frame_log.pending:
                annotated = (
                    session.displayed_frames[1]
                    if session.displayed_frames is not None
                    else warped
                )
                frame_log.record(
                    frame, annotated, session.events, session.frame_state()
                )
            if snapshot_requested:
                out = Path(".runtime")
                out.mkdir(exist_ok=True)
                cv2.imwrite(str(out / "camera.jpg"), frame)
                if warped is not None:
                    cv2.imwrite(str(out / "board.jpg"), warped)
                else:
                    (out / "board.jpg").unlink(missing_ok=True)
                print("Saved camera snapshot; panels:", session.status, flush=True)
                snapshot_requested = False
            frames += 1
        print(
            f"{frames} frames, {frames/max(.001,time.monotonic()-start):.1f} FPS; board locked={locked}"
        )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except RuntimeError as error:
        sys.exit(str(error))
