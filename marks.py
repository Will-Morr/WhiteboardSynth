"""Interpret the three rectified whiteboard panels.

Pass untaped interiors in BGR order. The sequencer uses a 16-step by 15-degree
grid, with degree 0 at the bottom. Draw horizontal notes from a step boundary
to their desired end boundary. Wave and envelope panels each take one continuous
left-to-right trace. Wave amplitude is relative to the vertical center. Draw
an envelope from the bottom up to a peak, down to a sustain shelf, then back
to the bottom. Wave/ADSR trace width is normalized independently of placement.
"""

from collections import Counter, deque

import cv2
import numpy as np

WAVE_DEFAULT = tuple(np.sin(np.arange(256) * (2 * np.pi / 256)))
ADSR_DEFAULT = (0.01, 0.12, 0.65, 0.18)
_DEFAULTS = {"sequence": (), "wave": WAVE_DEFAULT, "adsr": ADSR_DEFAULT}
_UNSET = object()


def _kernel(w, h=None):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (w, w if h is None else h))


def _components(mask):
    return cv2.connectedComponentsWithStats(mask, connectivity=8)


def _suppress_glare(gray):
    """Cap positive specular highlights without filling in dark objects."""
    if gray.max() < 239:
        return gray
    h, w = gray.shape
    coarse = cv2.resize(
        gray, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA
    )
    ambient = cv2.resize(
        cv2.medianBlur(coarse, 17), (w, h), interpolation=cv2.INTER_LINEAR
    )
    bright = ((gray >= 225) & (cv2.subtract(gray, ambient) > 21)).astype(np.uint8)
    if not np.any(bright):
        return gray
    flare = cv2.dilate(bright, _kernel(21)).astype(bool)
    corrected = gray.copy()
    corrected[flare] = np.minimum(gray[flare], cv2.add(ambient, 6)[flare])
    return corrected


def _observation(crop, compact_symbols=False, kind=None, free_timing=False):
    """Separate thin, high-local-contrast ink from plausible blockers."""
    # At 24 dB gain, individual sensor pixels can be darker than faint ink.
    raw_gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = (
        cv2.GaussianBlur(raw_gray, (3, 3), 0.6)
        if compact_symbols
        else cv2.GaussianBlur(raw_gray, (5, 5), 1.0)
    )
    corrected = _suppress_glare(gray)
    if corrected is not gray:
        raw_gray = np.where(corrected < gray, np.minimum(raw_gray, corrected), raw_gray)
        gray = corrected
    h, w = gray.shape
    scale = max(0.7 if compact_symbols else 0.0, min(h, w) / 225.0)
    k = lambda n: max(3, int(round(n * scale)) | 1)
    # Closing fills marker strokes without requiring one brightness threshold
    # for the board, so a gradient or a soft shadow does not become a note.
    background_kernel = (
        np.ones((k(57), k(57)), np.uint8) if compact_symbols else _kernel(k(17))
    )
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, background_kernel)
    contrast = cv2.subtract(background, gray)
    ink = (contrast >= (43 if compact_symbols else 22)).astype(np.uint8)
    # Broad occlusion is a lower-resolution problem. Thin colored ink
    # disappears in the opening, while a hand or sleeve remains visible.
    small = cv2.resize(crop, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    coarse_k = lambda n: k(n / 2)
    sat = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[..., 1]
    colored = ((sat > 72) & (sat > np.median(sat[::3, ::3]) + 24)).astype(np.uint8)
    broad_color = cv2.morphologyEx(
        colored, cv2.MORPH_OPEN, _kernel(coarse_k(34 if compact_symbols else 17))
    )

    # Broad neutral blockers can have little local contrast in the interior.
    coarse_gray = cv2.resize(raw_gray, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    smooth = cv2.GaussianBlur(coarse_gray, (coarse_k(19), coarse_k(19)), 0)
    envelope = cv2.dilate(smooth, np.ones((coarse_k(73), coarse_k(73)), np.uint8))
    neutral = (
        (cv2.subtract(envelope, smooth) > 40)
        & (coarse_gray < smooth.astype(np.int16) + 10)
    ).astype(np.uint8)
    # A conventional marker stroke remains thin even in a short crop.
    broad_dark = cv2.morphologyEx(
        neutral,
        cv2.MORPH_OPEN,
        _kernel(max(5, coarse_k(34 if compact_symbols else 17))),
    )
    # Thick dark edges and large non-line shapes (e.g. a cuff) are blockers.
    thick_width = k(46 if compact_symbols else 15)
    if kind == "sequence":
        thick_width = max(9, thick_width)
    thick = cv2.morphologyEx(ink, cv2.MORPH_OPEN, _kernel(thick_width))
    blocked = (
        np.count_nonzero(broad_color) > broad_color.size * 0.012
        or np.count_nonzero(broad_dark) > broad_dark.size * 0.020
        or np.count_nonzero(thick) > h * w * 0.007
        or np.count_nonzero(ink) > h * w * 0.23
    )
    if blocked:
        return "occluded", None
    # A faint or distant marker stroke may only be a few luminance levels
    # below the board once blurred. Recover it when its pixels form a shape,
    # without lowering the thresholds that protect against large blockers.
    if compact_symbols:
        ink = (contrast >= 19).astype(np.uint8)
    elif kind == "sequence":
        ridge = cv2.morphologyEx(
            gray, cv2.MORPH_CLOSE, np.ones((max(7, k(17)), 1), np.uint8)
        )
        weak = (cv2.subtract(ridge, gray) >= 14).astype(np.uint8)
        ink = cv2.morphologyEx(
            ink | weak,
            cv2.MORPH_CLOSE,
            np.ones((1, 3 if free_timing else max(3, round(w / 115) | 1)), np.uint8),
        )
    elif kind in ("wave", "adsr"):
        ridge = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, _kernel(max(9, k(17))))
        ink = (cv2.subtract(ridge, gray) >= 9).astype(np.uint8)

    n, labels, stats, _ = _components(ink)
    areas = stats[:, cv2.CC_STAT_AREA]
    keep = areas >= max(4, round(6 * scale**2))
    if compact_symbols:
        # Keep weak pixels only when part of a darker mark. Broad, faint
        # halos near an erased edge otherwise look like percussion ink.
        seed = np.bincount(labels[contrast >= 28], minlength=n)
        keep &= seed >= 3
    elif kind is not None:
        strong = np.bincount(labels[contrast >= 22], minlength=n)
        if kind == "sequence":
            long_weak = (
                stats[:, cv2.CC_STAT_WIDTH] >= (7 if free_timing else max(7, w / 45))
            ) & (areas >= (11 if free_timing else w / 35))
        else:
            long_weak = areas >= max(15, min(h, w) / 4)
        keep &= (strong >= 5) | long_weak
        # Ignore a clipped frame/tape fringe confined to the extreme edge.
        y = stats[:, cv2.CC_STAT_TOP]
        height = stats[:, cv2.CC_STAT_HEIGHT]
        x = stats[:, cv2.CC_STAT_LEFT]
        width = stats[:, cv2.CC_STAT_WIDTH]
        fringe = (height <= 2) & ((y == 0) | (y + height == h))
        if kind == "sequence":
            fringe |= (height <= 4) & (y == 0) & (width >= 3 * w / 16)
        fringe |= (width <= 2) & ((x == 0) | (x + width == w))
        keep &= ~fringe
    keep[0] = False
    ink = keep[labels].astype(np.uint8)
    blank_limit = (
        9 if compact_symbols or free_timing else max(9, round(h * w * 0.00027))
    )
    if np.count_nonzero(ink) <= blank_limit:
        return "blank", ink
    return "drawn", ink


_MIN_BEND_DEGREES = 1.0
_BEND_POINTS = 64
_STRAIGHT_BEND = (0.0,) * _BEND_POINTS


def _bend_contour(offsets):
    if np.max(np.abs(offsets)) < _MIN_BEND_DEGREES:
        return _STRAIGHT_BEND
    return tuple(float(offset) for offset in offsets)


def _bridge_glare(mask, crop):
    """Rejoin two compatible contour ends only across visible specular glare."""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    hot = (gray >= 236).astype(np.uint8)
    if not np.any(hot):
        return mask
    h, w = mask.shape
    _, labels, stats, _ = _components(mask)
    contours = []
    for i, (x, y, width, height, _) in enumerate(stats[1:], 1):
        if width < max(10, 0.025 * w):
            continue
        yy, xx = np.nonzero(labels[y : y + height, x : x + width] == i)
        cols, counts = np.unique(xx, return_counts=True)
        sums = np.bincount(xx, weights=yy)
        centers = sums[cols] / counts + y
        n = min(len(cols), 10)
        if n < 4:
            continue
        contours.append(
            (
                x + cols[0],
                x + cols[-1],
                centers[0],
                centers[-1],
                np.polyfit(cols[:n], centers[:n], 1)[0],
                np.polyfit(cols[-n:], centers[-n:], 1)[0],
            )
        )
    halo = cv2.dilate(hot, np.ones((21, 21), np.uint8))
    joined = mask.copy()
    for left, right in zip(sorted(contours), sorted(contours)[1:]):
        _, xa, _, ya, _, ta = left
        xb, _, yb, _, tb, _ = right
        dx, dy = xb - xa, yb - ya
        if not 3 <= dx <= max(12, round(w * 0.04)) or abs(dy) > h * 0.66:
            continue
        slope = dy / dx
        if any(abs(t - slope) > 0.76 for t in (ta, tb)):
            continue
        if abs(slope) > 0.42 and any(t * slope <= 0.10 for t in (ta, tb)):
            continue
        xx = np.arange(xa, xb + 1)
        yy = np.rint(ya + (xx - xa) * slope).astype(int)
        if np.mean(halo[yy, xx]) >= 0.48:
            cv2.line(joined, (xa, round(ya)), (xb, round(yb)), 1, 1)
    return joined


def _has_held_step(path, height):
    """A short, straight ramp bracketed by two genuinely level holds."""
    speed = np.diff(path)
    fast = abs(speed) > 0.34
    crossings = np.flatnonzero(np.diff(np.r_[False, fast, False]))
    side = max(12, min(30, len(path) // 12))
    for lo, hi in zip(crossings[::2], crossings[1::2]):
        if not 3 <= hi - lo <= 32 or lo < side or hi + side >= len(path):
            continue
        if abs(path[hi] - path[lo]) < 0.15 * height:
            continue
        a, b = path[lo - side : lo - 2], path[hi + 2 : hi + side]
        if max(np.ptp(a), np.ptp(b)) > max(1.6, height * 0.021):
            continue
        ramp = path[lo : hi + 1]
        if np.max(abs(ramp - np.linspace(ramp[0], ramp[-1], len(ramp)))) < 2.4:
            return True
    return False


def _sequence(mask, free_timing=False, with_bends=False):
    h, w = mask.shape
    # Connect small breaks along a row, never between pitch rows.
    merged = mask.copy()
    if free_timing:
        # A cropped vertical rim can be connected to the first ink pixel.
        # Trim only columns at the extreme edge that span much of the lane.
        for x in (*range(min(3, w)), *range(max(3, w - 3), w)):
            if np.count_nonzero(merged[:, x]) > h * 0.24:
                merged[:, x] = 0
    if not free_timing:
        merged = cv2.morphologyEx(
            mask, cv2.MORPH_CLOSE, np.ones((1, max(3, round(w / 115) | 1)), np.uint8)
        )
    n, labels, stats, _ = _components(merged)
    notes = []

    def note(left, right, path, vertical_offset, cap):
        if free_timing:
            start = float(max(0, left + cap) * 16 / w)
            end = float(min(w, right - cap) * 16 / w)
        else:
            start = max(0, min(15, round((left + cap) * 16 / w)))
            end = max(start + 1, min(16, round((right - cap) * 16 / w)))
        edge = min(cap, (len(path) - 1) / 3)
        sample = np.interp(
            np.linspace(edge, len(path) - 1 - edge, _BEND_POINTS),
            np.arange(len(path)),
            path,
        )
        baseline = vertical_offset + sample[0]
        degree = 14 - min(14, max(0, int(baseline * 15 / h)))
        displacement = (sample[0] - sample) * (15 / h)
        bend = _bend_contour(displacement)
        notes.append(((start, end - start, degree), bend))

    for label in range(1, n):
        x, y, width, height, _ = stats[label]
        if width < (6 if free_timing else w / 43) or width < height * 0.75:
            continue
        yy, xx = np.nonzero(labels[y : y + height, x : x + width] == label)
        counts = np.bincount(xx)
        occupied = counts > 0
        centers = np.bincount(xx, weights=yy)[occupied] / counts[occupied]
        cap = min(h / 75, np.median(counts[occupied]) / 2)
        spread = np.ptp(np.percentile(centers, [10, 90]))
        positions = np.arange(width)
        dense = np.interp(positions, positions[occupied], centers)
        smooth = cv2.GaussianBlur(dense[None, :], (7, 1), 1.2)[0]
        # Distinguish an intentional single diagonal from a fast connector
        # linking two sustained runs. The latter won't fit one regression
        # across its full width.
        linear = np.linspace(smooth[0], smooth[-1], width)
        diagonal = (
            width >= 13
            and abs(smooth[-1] - smooth[0]) >= max(3, h * 0.04)
            and np.percentile(np.abs(linear - smooth), 90) <= max(2, h * 0.035)
            and np.percentile(counts[occupied], 90) <= max(8, h * 0.145)
        )
        if height <= h / 8 and spread <= h / 19:
            note(x, x + width, smooth, y, cap)
        elif diagonal:
            note(x, x + width, smooth, y, cap)
        elif free_timing:
            # Follow the stroke rather than bounding its whole vertical
            # excursion. A long hand-drawn note can drift several staff
            # lanes while staying almost horizontal at any local point.
            radius = min(max(4, round(w / 125)), width // 3)
            low = np.maximum(0, positions - radius)
            high = np.minimum(width - 1, positions + radius)
            delta = np.abs(smooth[high] - smooth[low])
            shallow = delta <= 1.0 + (high - low) * 0.21
            # Guard against treating the center between two simultaneously
            # visible branches as a single stroke after a crossing.
            thinnest = np.full(width, height, dtype=int)
            thickest = np.full(width, -1, dtype=int)
            np.minimum.at(thinnest, xx, yy)
            np.maximum.at(thickest, xx, yy)
            separation = thickest - thinnest + 1 - counts
            single = (counts <= max(9, h * 0.16)) & (separation <= max(4, h * 0.07))
            if np.mean(single) >= 0.95 and not _has_held_step(smooth, h):
                note(x, x + width, smooth, y, cap)
                continue
            shallow &= single
            transitions = np.flatnonzero(np.diff(np.r_[False, shallow, False]))
            for left, right in zip(transitions[::2], transitions[1::2]):
                if right - left >= max(8, round(w / 100)):
                    note(x + left, x + right, smooth[left:right], y, cap)
        elif width >= w / 8 and np.median(counts) < h / 12:
            # A joined stroke can contain held horizontal runs on either
            # side of a diagonal transition. Keep the holds, not the join.
            positions = np.arange(width)
            dense = np.interp(positions, positions[occupied], centers)
            radius = max(3, round(w / 125))
            low = np.maximum(0, positions - radius)
            high = np.minimum(width - 1, positions + radius)
            flat = np.abs(dense[high] - dense[low]) <= h / 22
            transitions = np.flatnonzero(np.diff(np.r_[False, flat, False]))
            for left, right in zip(transitions[::2], transitions[1::2]):
                piece = dense[left:right]
                if (
                    right - left >= w / 27
                    and np.ptp(np.percentile(piece, [10, 90])) < h / 18
                ):
                    note(x + left, x + right, smooth[left:right], y, cap)
    if not notes:
        return (None, ()) if with_bends else None
    if not free_timing:
        notes = list(dict(notes).items())
    notes.sort()
    plain, bends = tuple(zip(*notes))
    return (plain, bends) if with_bends else plain


def _trace(mask, with_points=False):
    h, w = mask.shape
    joined = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _kernel(5))
    n, labels, stats, _ = _components(joined)
    if n == 1:
        return None
    ix = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1
    if stats[ix, cv2.CC_STAT_AREA] < 0.67 * np.count_nonzero(joined):
        return None
    component = labels == ix
    counts = np.count_nonzero(component, axis=0)
    cols = np.flatnonzero(counts)
    if cols[-1] - cols[0] < w * 0.27:
        return None
    # An up/down loop can have two marks per x. Reject broad ambiguity, but
    # allow a steep attack or release and an occasional thick stroke.
    columns = component[:, cols]
    spreads = h - 1 - np.argmax(columns, axis=0) - np.argmax(columns[::-1], axis=0)
    if np.mean((spreads > h * 0.12) & (spreads - counts[cols] > h * 0.06)) > 0.11:
        return None
    cumulative = np.cumsum(columns, axis=0, dtype=np.int32)
    heights = (
        np.argmax(cumulative > counts[cols] // 2, axis=0)
        + np.argmax(cumulative >= (counts[cols] + 1) // 2, axis=0)
    ) / 2
    curve = np.interp(np.linspace(cols[0], cols[-1], 256), cols, heights)
    curve = cv2.GaussianBlur(np.pad(curve, 4, mode="edge")[None, :], (9, 1), 1.6)[
        0, 4:-4
    ]
    fitted = curve / max(1, h - 1)
    if not with_points:
        return fitted
    # Keep centerline points in the original crop coordinate space,
    # independently of the smoothing and x normalization for synthesis.
    points = np.column_stack((cols / max(1, w - 1), heights / max(1, h - 1)))
    return fitted, points


def _same_trace(left, right):
    if left is None or right is None:
        return left is right
    position = np.linspace(0, 1, 81)
    samples = [
        np.column_stack(
            [np.interp(position, np.linspace(0, 1, len(trace)), xy) for xy in trace.T]
        )
        for trace in (left, right)
    ]
    distance = np.linalg.norm(samples[0] - samples[1], axis=1)
    return np.mean(distance) <= 0.013 and np.percentile(distance, 95) <= 0.031


def _wave(curve):
    return tuple(np.clip(1 - 2 * curve, -1, 1))


def _adsr(curve):
    level = 1 - curve
    # Infer breakpoints by fitting every pair of sustain boundaries after the
    # peak. Use the horizontal width as time and the drawn level as amplitude.
    n = len(level)
    peak = int(np.argmax(level))
    peak_level = level[peak]
    tail = float(np.median(level[-8:]))
    if (
        peak < 3
        or peak > 0.72 * n
        or peak_level - max(level[:3].mean(), tail) < 0.15
        or np.percentile(level[2 * n // 3 :], 90) - tail < 0.065
    ):
        return None
    # A continuous fall to the bottom is a valid one-shot envelope. A
    # drawn shelf remains a sustained ADSR, but a peak hold is part of the
    # attack and should not be mistaken for an intermediate sustain level.
    if tail < 0.085:
        candidates = np.flatnonzero(level[peak:] < peak_level * 0.93)
        if candidates.size:
            decay_start = peak + int(candidates[0])
            decay_levels = level[decay_start:]
            windows = (
                np.lib.stride_tricks.sliding_window_view(decay_levels, 22)
                if len(decay_levels) >= 22
                else np.empty((0, 22))
            )
            shelf = (np.ptp(windows, axis=1) < 0.035) & (
                np.median(windows, axis=1) > 0.15
            )
            upward_steps = np.maximum(np.diff(decay_levels[::5]), 0).sum()
            if not np.any(shelf) and upward_steps < 0.17:
                zero = np.flatnonzero(decay_levels < max(0.055, tail + 0.03))
                if zero.size:
                    return (
                        max(0.005, 1.25 * decay_start / (n - 1)),
                        max(0.01, 1.25 * int(zero[0]) / (n - 1)),
                        0.0,
                        0.045,
                    )
    x = np.arange(peak, n, 4)[None, :]
    decay, release = np.meshgrid(
        np.arange(peak + 4, n - 10, 6), np.arange(peak + 12, n - 4, 6)
    )
    valid = release >= decay + 4
    decay, release = decay[valid, None], release[valid, None]
    if not len(decay):
        return None
    # Each candidate fit is affine in the unknown sustain level. Solve its
    # least-squares value directly and compare the residuals in one pass.
    bottom = tail
    before = np.clip((decay - x) / (decay - peak), 0, 1)
    after = np.clip((x - release) / (n - 1 - release), 0, 1)
    weight = 1 - before - after
    residual = level[x] - before * peak_level - after * bottom
    sustain = np.sum(residual * weight, axis=1) / np.sum(weight**2, axis=1)
    scores = np.mean((residual - weight * sustain[:, None]) ** 2, axis=1)
    scores[(sustain <= bottom + 0.09) | (sustain > peak_level + 0.01)] = np.inf
    fit = int(np.argmin(scores))
    if scores[fit] > 0.022:
        return None
    decay, release, sustain = (
        int(decay[fit, 0]),
        int(release[fit, 0]),
        float(sustain[fit]),
    )
    return (
        max(0.005, 1.25 * peak / (n - 1)),
        max(0.01, 1.25 * (decay - peak) / (n - 1)),
        float(np.clip(sustain, 0, 1)),
        max(0.01, 1.25 * (n - 1 - release) / (n - 1)),
    )


class Section:
    """Debounce a panel in isolation without clearing it during occlusion.

    Returns (status, value). Status is 'settling', 'occluded', 'invalid',
    'blank', or 'ready'. A non-None value is an event, emitted once per
    significant, stable change. A confirmed blank emits the panel default.
    For a curve, trace holds accepted (x, y) points normalized to [0, 1]
    relative to the original crop. It is None after a confirmed erase.
    For a pitched sequence, bends parallels the accepted notes. Each bend
    contains 64 signed scale-degree offsets from the drawn start height.
    """

    def __init__(self, kind, free_timing=False):
        if kind not in _DEFAULTS:
            raise ValueError(f"unknown panel kind: {kind}")
        self.kind = kind
        self.trace = None
        self.bends = ()
        self._decoded_trace = None
        self._candidate_trace = None
        self._decoded_bends = ()
        self._candidate_bends = ()
        self.free_timing = free_timing
        self._timing_pixel = 16 / 960
        self.value = _UNSET
        self._board_color = None
        self._candidate = None
        self._candidate_status = None
        self._since = 0.0
        self._frames = 0
        self._pitch_history = deque(maxlen=5)
        self._free_note_frames = deque(maxlen=5)

    def _same(self, left, right):
        if left is _UNSET or right is _UNSET or left is None or right is None:
            return False
        if self.kind == "sequence":
            if self.free_timing:
                return len(left) == len(right) and all(
                    a[2] == b[2] and self._near_note_time(a, b)
                    for a, b in zip(left, right)
                )
            return left == right
        delta = np.abs(np.asarray(left) - right)
        if self.kind == "adsr":
            return np.max(delta) <= 0.035
        return np.mean(delta) <= 0.027 and np.percentile(delta, 95) <= 0.10

    def _near_note_time(self, a, b):
        if not self.free_timing:
            return a[:2] == b[:2]
        return (
            abs(a[0] - b[0]) <= 5 * self._timing_pixel
            and abs(a[1] - b[1]) <= 8 * self._timing_pixel
        )

    @staticmethod
    def _same_bends(left, right):
        return len(left) == len(right) and (
            not len(left) or np.max(np.abs(np.asarray(left) - right)) <= 0.23
        )

    def _near_pitches(self, left, right):
        return (
            bool(left)
            and bool(right)
            and len(left) == len(right)
            and len(left[0]) == len(right[0]) == 3
            and all(
                self._near_note_time(a, b) and abs(a[2] - b[2]) <= 1
                for a, b in zip(left, right)
            )
        )

    def _vote_pitches(self, value):
        history = self._pitch_history
        previous = self.value if self.value is not _UNSET else None
        chosen = []
        for i, event in enumerate(value):
            grades = [frame[i][2] for frame in history]
            tally = Counter(grades)
            most = max(tally.values())
            if previous and self._near_pitches(value, previous):
                # A mark straddling a lane boundary shouldn't oscillate. A
                # deliberate adjacent-lane edit wins after three matching views.
                old = previous[i][2]
                latest = grades[-1]
                degree = latest if all(g == latest for g in grades[-3:]) else old
            else:
                degree = next(g for g in grades if tally[g] == most)
            chosen.append((*event[:2], degree))
        return tuple(chosen)

    def _note_match_cost(self, earlier, later):
        """Association tolerance is in camera pixels, not musical divisions."""
        onset = abs(earlier[0] - later[0]) / self._timing_pixel
        length = abs(earlier[1] - later[1]) / self._timing_pixel
        pitch = abs(earlier[2] - later[2])
        if (
            onset > 10
            or length > max(10, 0.30 * earlier[1] / self._timing_pixel)
            or pitch > 1
        ):
            return None
        return onset + length * 0.45 + pitch * 4

    def _read_free_sequence(self, notes, now, color):
        frames = self._free_note_frames
        if self._candidate_status != "ready":
            frames.clear()
        self._candidate_status = "ready"
        if frames and now - frames[-1][0] < 0.049:
            return (
                "ready" if self.value is not _UNSET and self.value else "settling"
            ), None
        frames.append((now, list(zip(notes, self._decoded_bends))))
        if len(frames) < 4 or now - frames[0][0] < 0.18:
            return "settling", None

        groups = []
        for _, sample in frames:
            options = []
            for j, group in enumerate(groups):
                for k, (note, _) in enumerate(sample):
                    cost = self._note_match_cost(group[-1][0], note)
                    if cost is not None:
                        options.append((cost, j, k))
            used_groups, used_notes = set(), set()
            for _, j, k in sorted(options):
                if j in used_groups or k in used_notes:
                    continue
                groups[j].append(sample[k])
                used_groups.add(j)
                used_notes.add(k)
            groups.extend(
                [note] for k, note in enumerate(sample) if k not in used_notes
            )

        previous = self.value if self.value is not _UNSET else ()
        previous_bends = self.bends
        associations = []
        for j, group in enumerate(groups):
            for k, note in enumerate(previous):
                distances = [
                    cost
                    for sample, _ in group
                    if (cost := self._note_match_cost(note, sample)) is not None
                ]
                if distances:
                    associations.append((float(np.median(distances)), j, k))
        links, used = {}, set()
        for _, j, k in sorted(associations):
            if j not in links and k not in used:
                links[j] = (
                    previous[k],
                    previous_bends[k] if k < len(previous_bends) else _STRAIGHT_BEND,
                )
                used.add(k)

        minimum = (3 * len(frames) + 3) // 4
        accepted = []
        for j, samples in enumerate(groups):
            old, old_bend = links.get(j, (None, _STRAIGHT_BEND))
            group, group_bends = zip(*samples)
            if len(group) < minimum:
                if old is not None and len(group) >= 2:
                    accepted.append((old, old_bend))
                continue
            pitches = Counter(note[2] for note in group)
            most = max(pitches.values())
            if old is not None and pitches[old[2]] == most:
                degree = old[2]
            else:
                degree = next(
                    note[2] for note in reversed(group) if pitches[note[2]] == most
                )
            # Select an actually observed stroke rather than quantizing or
            # averaging its onset and duration onto artificial positions.
            middle = np.median(np.array(group)[:, :2], axis=0)
            note = min(
                (note for note in group if note[2] == degree),
                key=lambda note: abs(note[0] - middle[0]) + abs(note[1] - middle[1]),
            )
            if old is not None and old[2] == degree and self._near_note_time(old, note):
                note = old
            bend = _bend_contour(np.median(group_bends, axis=0))
            if self._same_bends((old_bend,), (bend,)):
                bend = old_bend
            accepted.append((note, bend))
        if not accepted:
            return "settling", None
        if self._board_color is None:
            self._board_color = color
        elif np.max(np.abs(color - self._board_color)) < 20:
            self._board_color = 0.98 * self._board_color + 0.02 * color
        accepted, bends = tuple(zip(*sorted(accepted)))
        if self._same(self.value, accepted) and self._same_bends(self.bends, bends):
            return "ready", None
        self.value = accepted
        self.bends = bends
        return "ready", accepted

    def _looks_covered(self, color):
        brightness = float(color.mean())
        tint = color / max(1, brightness)
        if self._board_color is None:
            # Cold start has no reference, so only strong deviations from a
            # plausible whiteboard can safely veto an otherwise blank view.
            return brightness < 105 or np.ptp(tint) > 0.53
        baseline = float(self._board_color.mean())
        tint_before = self._board_color / max(1, baseline)
        return (baseline - brightness > 35 and brightness < 0.81 * baseline) or np.max(
            np.abs(tint - tint_before)
        ) > 0.24

    def _observe(self, crop):
        status, mask = _observation(
            crop,
            kind=self.kind,
            free_timing=self.free_timing and self.kind == "sequence",
        )
        if status == "drawn" and self.free_timing and self.kind == "sequence":
            mask = _bridge_glare(mask, crop)
        return status, mask

    def _decode(self, mask):
        if self.kind == "sequence":
            notes, self._decoded_bends = _sequence(
                mask, free_timing=self.free_timing, with_bends=True
            )
            return notes
        observed = _trace(mask, with_points=True)
        if observed is None:
            return None
        curve, points = observed
        value = _wave(curve) if self.kind == "wave" else _adsr(curve)
        if value is not None:
            self._decoded_trace = points
        return value

    def read(self, crop, now):
        self._decoded_trace = None
        self._decoded_bends = ()
        if (
            crop is None
            or crop.ndim != 3
            or crop.shape[2] != 3
            or min(crop.shape[:2]) < 20
        ):
            status, value = "invalid", None
        else:
            self._timing_pixel = 16 / crop.shape[1]
            color = np.median(crop[::9, ::9].reshape(-1, 3), axis=0)
            if self._looks_covered(color):
                status, mask = "occluded", None
            else:
                status, mask = self._observe(crop)
            value = None
            if status == "blank":
                value = _DEFAULTS[self.kind]
            elif status == "drawn":
                value = self._decode(mask)
                status = "ready" if value is not None else "invalid"
        if value is None:
            self._candidate = self._candidate_status = None
            self._candidate_trace = None
            self._candidate_bends = ()
            self._frames = 0
            self._pitch_history.clear()
            self._free_note_frames.clear()
            return status, None
        pitches = self.kind == "sequence" and bool(value) and len(value[0]) == 3
        if self.free_timing and pitches:
            return self._read_free_sequence(value, now, color)
        self._free_note_frames.clear()
        compatible = self._same(value, self._candidate) or (
            pitches and self._near_pitches(value, self._candidate)
        )
        if self.kind != "sequence":
            compatible &= _same_trace(self._decoded_trace, self._candidate_trace)
        elif pitches:
            compatible &= self._same_bends(self._decoded_bends, self._candidate_bends)
        if status != self._candidate_status or not compatible:
            self._pitch_history.clear()
            self._candidate, self._candidate_status = value, status
            self._candidate_trace = self._decoded_trace
            self._candidate_bends = self._decoded_bends
            self._since, self._frames = now, 1
        else:
            self._frames += 1
        if pitches:
            self._pitch_history.append(value)
        delay = 0.25 if status == "blank" else 0.18
        if self._frames < 3 or now - self._since < delay:
            return "settling", None
        if self._board_color is None:
            self._board_color = color
        elif np.max(np.abs(color - self._board_color)) < 20:
            self._board_color = 0.98 * self._board_color + 0.02 * color
        accepted = self._vote_pitches(value) if pitches else self._candidate
        if self.kind != "sequence":
            if not _same_trace(self.trace, self._candidate_trace):
                self.trace = self._candidate_trace
        accepted_bends = self._candidate_bends if pitches else ()
        if self._same(self.value, accepted) and self._same_bends(
            self.bends, accepted_bends
        ):
            return status, None
        self.value = accepted
        self.bends = accepted_bends
        return status, self.value
