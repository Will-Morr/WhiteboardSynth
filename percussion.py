"""Read isolated percussion glyphs from a horizontal timing strip.

An outline O is a kick, X is a snare, outline triangle is a triangle,
and a filled dot is a closed hi-hat. Glyph centers set time, and y is free.
Leave a little board showing between glyphs, including same-step stacks.
"""

from collections import deque

import cv2
import numpy as np

from marks import Section, _components, _observation


def _glyph(mask):
    """Classify a single isolated symbol without relying on absolute size."""
    contours, hierarchy = cv2.findContours(
        mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )
    if hierarchy is None:
        return None
    relations = hierarchy[0]
    exterior = max(
        (i for i, row in enumerate(relations) if row[3] == -1),
        key=lambda i: cv2.contourArea(contours[i]),
    )
    outline = contours[exterior]
    area = cv2.contourArea(outline)
    perimeter = cv2.arcLength(outline, True)
    if area < 8 or perimeter <= 0:
        return None
    hull = cv2.convexHull(outline)
    hull_area = cv2.contourArea(hull)
    roundness = 4 * np.pi * area / perimeter**2
    solidity = area / max(1.0, hull_area)
    holes = [
        cv2.contourArea(contours[i])
        for i, row in enumerate(relations)
        if row[3] == exterior and cv2.contourArea(contours[i]) > area * 0.045
    ]
    height, width = mask.shape
    aspect = width / height

    def ellipse_enclosure():
        ellipse = outline.astype(np.float32) / np.array(
            [max(1, width - 1), max(1, height - 1)], np.float32
        )
        _, radius = cv2.minEnclosingCircle(ellipse)
        return cv2.contourArea(ellipse) / (np.pi * radius**2)

    if holes:
        if len(holes) != 1 or not 0.55 <= aspect <= 1.85 or solidity < 0.85:
            return None
        hull_length = cv2.arcLength(hull, True)
        corners = cv2.approxPolyDP(hull, 0.062 * hull_length, True)
        if len(corners) == 3:
            return "triangle"
        if len(corners) >= 4 and roundness > 0.67 and ellipse_enclosure() > 0.65:
            return "kick"
        return None

    if 0.45 <= aspect <= 2.2 and solidity > 0.85 and roundness > 0.64:
        # Marker dots are often oval, especially when the tip is dragged
        # slightly. Judge the contour in a square aspect-ratio-normalized box.
        if ellipse_enclosure() > 0.62:
            return "hat"

    # Glare can interrupt part of an O while leaving a clearly empty
    # center and curved ink in nearly every direction. Recover only rings
    # with enough angular coverage to rule out arcs and diagonal crosses.
    if min(width, height) >= 10 and 0.68 <= aspect <= 1.5:
        coords = np.argwhere(mask)
        ry = (coords[:, 0] + 0.5) * 2 / height - 1
        rx = (coords[:, 1] + 0.5) * 2 / width - 1
        radius = np.hypot(rx, ry)
        sectors = np.bincount(
            (np.arctan2(ry, rx) * (6 / np.pi) + 6).astype(int) % 12,
            minlength=12,
        )
        if (
            np.mean(radius < 0.40) < 0.035
            and np.count_nonzero(sectors >= max(2, len(radius) * 0.01)) >= 11
            and 0.70 < np.median(radius) < 0.87
        ):
            return "kick"

    # A cross has four diagonal arms and empty cardinal zones. Assess these
    # relative to its own bounds, so stroke width, scale and mild hand jitter
    # are tolerated without accepting a plus sign or scribbled line.
    if not 0.55 <= aspect <= 1.8 or solidity > 0.78:
        return None
    points = np.argwhere(mask)
    yy = (points[:, 0] + 0.5) / height
    xx = (points[:, 1] + 0.5) / width
    arms = (
        (xx < 0.43) & (yy < 0.42),
        (xx > 0.57) & (yy < 0.42),
        (xx < 0.43) & (yy > 0.58),
        (xx > 0.57) & (yy > 0.58),
    )
    along_diagonals = (np.abs(xx - yy) < 0.22) | (np.abs(xx + yy - 1) < 0.22)
    center = (np.abs(xx - 0.5) < 0.21) & (np.abs(yy - 0.5) < 0.21)
    if (
        min(np.mean(arm) for arm in arms) > 0.035
        and np.mean(along_diagonals) > 0.80
        and np.mean(center) > 0.05
    ):
        return "snare"
    return None


class DrumSection(Section):
    """Return sorted (time, instrument) pairs and accepted glyph centers.

    In free timing, time is the measured horizontal coordinate in [0, 16).
    Otherwise time is a 0–15 step index. The last accepted glyphs are
    (normalized_x, normalized_y, instrument) triples, retained on occlusion.
    """

    def __init__(self, free_timing=False):
        super().__init__("sequence", free_timing=free_timing)
        self.glyphs = ()
        self._glyph_frames = deque(maxlen=32)
        self._observed_glyphs = deque(maxlen=5)
        self._wide_blocker = False
        self._gray = None

    def read(self, crop, now):
        self._wide_blocker = False
        status, value = super().read(crop, now)
        if self._wide_blocker:
            status = "occluded"
        if status in {"occluded", "invalid", "blank"}:
            self._observed_glyphs.clear()
        if value == ():
            self.glyphs = ()
        elif value is not None and self._glyph_frames:
            self.glyphs = self._glyph_frames[-1][1]
            for events, glyphs in reversed(self._glyph_frames):
                if events == value:
                    self.glyphs = glyphs
                    break
        return status, value

    def _same(self, left, right):
        if not self.free_timing:
            return super()._same(left, right)
        if (
            not isinstance(left, tuple)
            or not isinstance(right, tuple)
            or len(left) != len(right)
        ):
            return False
        # Match each instrument separately, allowing same-position stacks
        # to swap centroid order under noise without changing the beat.
        left = sorted(left, key=lambda hit: (hit[1], hit[0]))
        right = sorted(right, key=lambda hit: (hit[1], hit[0]))
        return all(
            a[1] == b[1] and abs(a[0] - b[0]) <= 8 * self._timing_pixel
            for a, b in zip(left, right)
        )

    def _observe(self, crop):
        status, mask = _observation(crop, compact_symbols=True)
        self._gray = (
            cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if status == "drawn" else None
        )
        if status != "drawn":
            self._observed_glyphs.clear()
        return status, mask

    def _consensus(self, detections, width, height):
        self._observed_glyphs.append(detections)
        votes = []
        tolerance_x, tolerance_y = 7 / width, 5 / height
        for frame in reversed(self._observed_glyphs):
            used = set()
            for hit, glyph in frame:
                x, y, kind = glyph
                neighbors = (
                    (
                        abs(x - column[0][1][0]) / tolerance_x
                        + abs(y - column[0][1][1]) / tolerance_y,
                        i,
                    )
                    for i, column in enumerate(votes)
                    if i not in used
                    and column[0][1][2] == kind
                    and abs(x - column[0][1][0]) <= tolerance_x
                    and abs(y - column[0][1][1]) <= tolerance_y
                )
                _, index = min(neighbors, default=(float("inf"), len(votes)))
                if index == len(votes):
                    votes.append([])
                votes[index].append((hit, glyph))
                used.add(index)
        required = len(self._observed_glyphs) // 2 + 1
        return [column[0] for column in votes if len(column) >= required]

    def _decode(self, mask):
        height, width = mask.shape
        joined = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        n, labels, stats, _ = _components(joined)
        detections = []
        uncertain = []
        recognized = []
        for label in range(1, n):
            x, y, w, h, area = stats[label]
            if area < 15:
                continue
            # Rectified cell edges can retain a thin strip of rim or glare.
            # Drop only shallow fragments, not complete symbols near an edge.
            shallow_edge = (h <= 7 and (y < 2 or y + h >= height - 2)) or (
                w <= 4 and (x < 2 or x + w >= width - 2)
            )
            if w <= 4 and (x + w <= 26 or x >= width - 26):
                continue
            on_edge = x == 0 or y == 0 or x + w == width or y + h == height
            if (
                h > height * 0.55
                and w > max(26, width * 0.045)
                and (on_edge or area > 0.60 * w * h)
            ):
                # Broad attached regions can pass the color filter when a
                # sleeve is shadowed. Don't mistake their hidden hits for erases.
                self._wide_blocker = True
                return None
            box = (x, y, w, h)
            if not (5 <= w <= max(30, width * 0.085) and 5 <= h <= height * 0.85):
                if not shallow_edge:
                    uncertain.append(box)
                continue
            patch = (labels[y : y + h, x : x + w] == label).astype(np.uint8)
            original = patch & mask[y : y + h, x : x + w]
            kind = _glyph(original) or _glyph(patch)
            if kind is None and y + h >= height - 3 and self._gray is not None:
                # At the tape, a soft marker halo can fill the spaces between
                # the arms. Recheck the darker core of this component.
                region = self._gray[y : y + h, x : x + w]
                background = np.percentile(
                    self._gray[max(0, y - 4) : y + h, max(0, x - 4) : x + w + 4], 85
                )
                for delta in (32, 44, 60):
                    core = ((region < background - delta) & (original > 0)).astype(
                        np.uint8
                    )
                    cx, cy, cw, ch = cv2.boundingRect(core)
                    if (
                        cw >= 5
                        and ch >= 5
                        and _glyph(core[cy : cy + ch, cx : cx + cw]) == "snare"
                    ):
                        kind = "snare"
                        break
            if on_edge and kind not in ("hat", "snare"):
                kind = None
            if kind is None:
                # A faint strip along the border is harmless. Other
                # ambiguities only shield previous hits at that location.
                if not (shallow_edge and (w >= 1.5 * h or h >= 1.8 * w)):
                    uncertain.append(box)
                continue
            ys, xs = np.nonzero(original)
            center_x = float((x + xs.mean()) / width)
            center_y = float((y + ys.mean()) / height)
            onset = (
                center_x * 16
                if self.free_timing
                else min(15, int((x + (w - 1) / 2) * 16 / width))
            )
            detections.append(((onset, kind), (center_x, center_y, kind)))
            recognized.append(box)

        def covers(box, glyph, margin):
            x, y, w, h = box
            gx, gy, _ = glyph
            return (
                x - margin <= gx * width <= x + w + margin
                and y - margin <= gy * height <= y + h + margin
            )

        held = []
        if self.glyphs and isinstance(self.value, tuple):
            for hit, glyph in zip(self.value, self.glyphs):
                if any(covers(box, glyph, 5) for box in uncertain) and not any(
                    covers(box, glyph, 3) for box in recognized
                ):
                    held.append((hit, glyph))
        if not detections:
            if uncertain and not self.glyphs:
                return None
            if held and self._same(self.value, tuple(sorted(hit for hit, _ in held))):
                return None
        detections = self._consensus(detections, width, height)
        voted = tuple(glyph for _, glyph in detections)
        for hit, glyph in held:
            x, y, kind = glyph
            if not any(
                kind == k and abs(x - gx) <= 7 / width and abs(y - gy) <= 5 / height
                for gx, gy, k in voted
            ):
                detections.append((hit, glyph))
        if not self.free_timing:
            detections = list(dict(detections).items())
        detections.sort()
        if not detections:
            return () if self.glyphs else None
        events, glyphs = (tuple(items) for items in zip(*detections))
        self._glyph_frames.append((events, glyphs))
        return events
