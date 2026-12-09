"""Handwritten whiteboard tempo and scale controls.

Recognition is restricted to the musical value vocabulary, with local stroke
matching instead of a general-purpose OCR dependency. Unknown or covered
values are omitted, allowing the caller to keep its last confirmed setting.
"""

from functools import lru_cache

import cv2
import numpy as np

from marks import _suppress_glare

_MODES = {
    "major": ("MAJ", "MAJOR", "ION", "IONIAN"),
    "minor": ("MIN", "MINOR", "AEOL", "AEOLIAN"),
    "dorian": ("DOR", "DORIAN"),
    "phrygian": ("PHR", "PHRY", "PHRYGIAN"),
    "lydian": ("LYD", "LYDIAN"),
    "mixolydian": ("MIX", "MIXO", "MIXOLYDIAN"),
    "locrian": ("LOC", "LOCRIAN"),
    "pentatonic": ("PENT", "PENTA", "PENTATONIC"),
    "chromatic": ("CHR", "CHROM", "CHROMATIC"),
}
_PITCH = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}

# Alternate marker shapes that differ most from composed lettering. Each
# glyph is one or more polylines in a normalized 0–10 coordinate space.
_STROKES = {
    "0": [
        [
            [
                (5, 0),
                (8, 0),
                (10, 3),
                (10, 7),
                (8, 10),
                (4, 10),
                (1, 8),
                (0, 5),
                (1, 2),
                (5, 0),
            ]
        ]
    ],
    "1": [
        [[(4, 0), (5, 10)]],
        [[(2, 2), (5, 0), (5, 10)]],
        [[(2, 2), (5, 0), (5, 10)], [(1, 10), (9, 10)]],
    ],
    "2": [[[(0, 3), (1, 1), (4, 0), (8, 0), (10, 2), (9, 4), (0, 10), (10, 10)]]],
    "3": [
        [
            [
                (0, 1),
                (6, 0),
                (10, 2),
                (9, 4),
                (4, 5),
                (9, 6),
                (10, 8),
                (7, 10),
                (1, 10),
                (0, 8),
            ]
        ]
    ],
    "4": [
        [[(7, 0), (0, 6), (10, 6)], [(7, 0), (7, 10)]],
        [[(1, 0), (0, 6), (10, 6)], [(6, 2), (6, 10)]],
    ],
    "5": [
        [[(10, 0), (1, 0), (0, 5), (6, 4), (9, 5), (10, 8), (7, 10), (2, 10), (0, 9)]]
    ],
    "6": [
        [
            [
                (9, 0),
                (4, 1),
                (0, 5),
                (0, 8),
                (3, 10),
                (8, 10),
                (10, 8),
                (8, 6),
                (3, 5),
                (0, 6),
            ]
        ]
    ],
    "7": [[[(0, 0), (10, 0), (3, 10)]], [[(0, 0), (10, 0), (3, 10)], [(2, 5), (9, 5)]]],
    "8": [
        [
            [
                (5, 0),
                (9, 1),
                (9, 3),
                (5, 5),
                (1, 6),
                (0, 8),
                (3, 10),
                (8, 10),
                (10, 8),
                (8, 6),
                (5, 5),
                (1, 3),
                (1, 1),
                (5, 0),
            ]
        ]
    ],
    "9": [
        [[(9, 0), (5, 0), (1, 2), (0, 3), (2, 5), (9, 6), (9, 0), (9, 10)]],
        [
            [
                (9, 6),
                (4, 6),
                (0, 4),
                (0, 2),
                (2, 0),
                (7, 0),
                (10, 2),
                (10, 6),
                (7, 10),
                (4, 10),
            ]
        ],
    ],
    "C": [
        [[(9, 1), (6, 0), (3, 1), (1, 3), (0, 6), (1, 8), (3, 10), (7, 10), (10, 8)]]
    ],
    "M": [
        [[(0, 10), (3, 0), (6, 7), (8, 0), (10, 10)]],
        [[(0, 10), (0, 0), (5, 5), (10, 0), (10, 10)]],
    ],
    "I": [[[(4, 0), (5, 10)]], [[(4, 0), (4, 0)], [(4, 3), (5, 10)]]],
    "X": [[[(0, 0), (10, 10)], [(10, 0), (0, 10)]]],
    "#": [[[(3, 0), (1, 10)], [(8, 0), (6, 10)], [(0, 3), (10, 3)], [(0, 7), (10, 7)]]],
    "b": [[[(1, 0), (1, 10), (7, 8), (10, 6), (9, 5), (6, 4), (2, 6)]]],
}


def _normalized(mask):
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    tight = mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    return cv2.copyMakeBorder(
        cv2.resize(tight, (26, 34), interpolation=cv2.INTER_NEAREST),
        2,
        2,
        2,
        2,
        cv2.BORDER_CONSTANT,
        value=0,
    ).astype(bool)


_DIGITS = "0123456789"
_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_ALPHABET = _LETTERS + "#b"


@lru_cache(maxsize=3)
def _templates(alphabet):
    labels, masks = [], []
    fonts = (
        cv2.FONT_HERSHEY_SIMPLEX,
        cv2.FONT_HERSHEY_PLAIN,
        cv2.FONT_HERSHEY_DUPLEX,
        cv2.FONT_HERSHEY_TRIPLEX,
    )
    for label in alphabet:
        canvases = []
        for font in fonts:
            for token in set((label, label.lower())) if label not in "#b" else (label,):
                for thickness in (2, 4):
                    canvas = np.zeros((76, 84), np.uint8)
                    cv2.putText(canvas, token, (5, 59), font, 2.25, 1, thickness)
                    canvases.append(canvas)
        for strokes in _STROKES.get(label, ()):
            for thickness in (2, 4, 7):
                canvas = np.zeros((80, 80), np.uint8)
                for line in strokes:
                    points = np.array(line, np.int32) * 6 + 8
                    cv2.polylines(canvas, [points], False, 1, thickness)
                canvases.append(canvas)
        for canvas in canvases:
            for shear in (0, -0.12, 0.12):
                transformed = cv2.warpAffine(
                    canvas,
                    np.float32([[1, shear, -shear * 36], [0, 1, 0]]),
                    (canvas.shape[1], canvas.shape[0]),
                    flags=cv2.INTER_NEAREST,
                )
                mask = _normalized(transformed)
                if mask is not None:
                    labels.append(label)
                    masks.append(mask)
    masks = np.stack(masks)
    distances = np.stack(
        [
            cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 3)
            for mask in masks
        ]
    )
    classes = np.asarray([alphabet.index(label) for label in labels])
    return (
        classes,
        masks.reshape(len(masks), -1).astype(np.float32),
        distances.reshape(len(masks), -1),
        masks.sum(axis=(1, 2)),
    )


def _scores(mask, alphabet=_ALPHABET):
    normalized = _normalized(mask)
    if normalized is None:
        return {}
    return _match_normalized(normalized.tobytes(), alphabet)


@lru_cache(maxsize=160)
def _match_normalized(packed, alphabet):
    signed = np.frombuffer(packed, dtype=bool).reshape(38, 30)
    classes, refs, distances, sizes = _templates(alphabet)
    to_ink = cv2.distanceTransform((~signed).astype(np.uint8), cv2.DIST_L2, 3)
    ink = signed.reshape(-1).astype(np.float32)
    misses = np.einsum("ij,j->i", distances, ink) / ink.sum()
    extras = np.einsum("ij,j->i", refs, to_ink.reshape(-1)) / sizes
    costs = np.full(len(alphabet), np.inf)
    np.minimum.at(costs, classes, 0.5 * (misses + extras))
    return dict(zip(alphabet, map(float, costs)))


def _glyph_masks(crop, threshold=22):
    if min(crop.shape[:2]) < 24:
        return []
    h, w = crop.shape[:2]
    raw = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    if np.median(raw[::5, ::5]) < 102:
        return []
    gray = _suppress_glare(cv2.GaussianBlur(raw, (5, 5), 0.9))
    median_color = np.median(crop[::5, ::5].reshape(-1, 3), axis=0)
    if np.ptp(median_color) / max(1, median_color.mean()) > 0.58:
        return []
    smooth = cv2.GaussianBlur(gray, (17, 17), 0)
    wide = cv2.dilate(smooth, np.ones((39, 39), np.uint8))
    dark = (cv2.subtract(wide, smooth) > 45).astype(np.uint8)
    broad = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
    broad[:, :8] = broad[:, -12:] = 0
    if np.mean(broad) > 0.09:
        return []

    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((17, 17), np.uint8))
    contrast = cv2.subtract(bg, gray)
    mask = (contrast >= threshold).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    ink = []
    for i in range(1, n):
        x, y, width, height, area = map(int, stats[i])
        if area < 10 or width < 2 or height < 2:
            continue
        # The controls may display part of a rim, even inside the inset.
        if (y < 3 and height < h * 0.09) or (y + height >= h - 1 and height < 7):
            continue
        edge = x < 5 or x + width >= w - 4
        if edge and (height >= h * 0.52 or width < height * 0.30 or y < 4):
            continue
        ink.append((x, y, width, height, labels[y : y + height, x : x + width] == i))

    # Physical headings are the small marks in the upper-left of the cell.
    # Keep a value that happens to overlap vertically with the heading as
    # long as its own baseline extends down into the writing area.
    heading = [
        g for g in ink if g[0] < w * 0.34 and g[1] < h * 0.19 and g[1] + g[3] < h * 0.40
    ]
    if len(heading) >= 2 or any(g[2] >= w * 0.12 for g in heading):
        ink = [g for g in ink if not any(g is a for a in heading)]
    writing = [g for g in ink if g[1] >= 0.28 * h and g[3] >= 0.25 * h]
    if len(writing) >= 2:
        first = min(g[0] for g in writing)
        ink = [
            g
            for g in ink
            if not (
                g[0] + g[2] < first
                and g[0] < 0.34 * w
                and g[1] < 0.25 * h
                and g[1] + g[3] < 0.48 * h
            )
        ]

    # Associate the disconnected dot of a handwritten lowercase i with
    # its stem, using a gap criterion independent of absolute cell size.
    merged = []
    consumed = set()
    for i, (x, y, width, height, patch) in enumerate(ink):
        if height < h * 0.14:
            continue
        for j, (dx, dy, dw, dh, dot) in enumerate(ink):
            if j == i or j in consumed or dh > h * 0.13:
                continue
            if not (
                -2 <= y - dy - dh <= h * 0.14 and x - 4 <= dx + dw / 2 <= x + width + 4
            ):
                continue
            if dot.sum() > patch.sum() * 0.35:
                continue
            xx, yy = min(x, dx), min(y, dy)
            ww, hh = max(x + width, dx + dw) - xx, max(y + height, dy + dh) - yy
            combined = np.zeros((hh, ww), np.uint8)
            combined[y - yy : y - yy + height, x - xx : x - xx + width] |= patch
            combined[dy - yy : dy - yy + dh, dx - xx : dx - xx + dw] |= dot
            merged.append((xx, yy, ww, hh, combined))
            consumed.update((i, j))
            break

    merged.extend(
        g
        for i, g in enumerate(ink)
        if i not in consumed and g[3] >= h * 0.11 and g[4].sum() >= 16
    )
    return sorted(merged, key=lambda g: (g[0] + g[2] / 2, g[0]))


def _bpm(glyphs):
    if len(glyphs) not in (2, 3):
        return None
    result = []
    for _, _, width, height, mask in glyphs:
        scores = _scores(mask, _DIGITS).copy()
        if width / height < 0.20:
            scores["1"] *= 0.45
        # Two stacked enclosed counters distinguish figure-eight handwriting
        # even when one loop is much wider and offset from the other.
        contours, hierarchy = cv2.findContours(
            mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
        )
        holes = (
            [
                cv2.boundingRect(contour)
                for contour, info in zip(contours, hierarchy[0])
                if info[3] >= 0 and cv2.contourArea(contour) >= 0.026 * width * height
            ]
            if hierarchy is not None
            else []
        )
        if len(holes) == 2:
            top, bottom = sorted(holes, key=lambda hole: hole[1])
            if (
                bottom[1] + bottom[3] / 2 - top[1] - top[3] / 2 >= 0.26 * height
                and abs(top[0] + top[2] / 2 - bottom[0] - bottom[2] / 2) <= 0.48 * width
                and scores["8"] < 1.35
            ):
                scores["8"] -= 0.32
        digits = sorted((scores[d], d) for d in _DIGITS)
        margin = 0.055 if digits[0][0] < 0.20 else 0.12
        if digits[0][0] > 2.15 or digits[1][0] - digits[0][0] < margin:
            return None
        result.append(digits[0][1])
    value = int("".join(result))
    return value if 20 <= value <= 400 else None


def _scale(glyphs, scored=False):
    if not 3 <= len(glyphs) <= 12:
        return None
    scores = [_scores(glyphs[0][4], "ABCDEFG")] + [_scores(g[4]) for g in glyphs[1:]]
    pitches = sorted((scores[0][letter], letter) for letter in _PITCH)
    root_cost, root = pitches[0]
    if root_cost > 2.15 or pitches[1][0] - root_cost < (
        0.055 if root_cost < 0.18 else 0.12
    ):
        return None
    x0, _, w0, h0, _ = glyphs[0]
    x1, _, _, h1, _ = glyphs[1]
    adjoining = x1 - (x0 + w0) <= 0.24 * min(h0, h1)
    mode_initials = {alias[0] for aliases in _MODES.values() for alias in aliases}
    strongest_accidental = min("#b", key=scores[1].get)
    force_accidental = adjoining and (
        scores[1][strongest_accidental]
        + (0.065 if strongest_accidental == "#" else 0.12)
        < min(scores[1][letter] for letter in mode_initials)
    )
    candidates = []
    for shift, accidental in ((0, ""), (1, "#"), (-1, "b")):
        if force_accidental and accidental != strongest_accidental:
            continue
        start = 2 if accidental else 1
        if accidental:
            accidental_cost = scores[1][accidental]
            other = scores[1]["b" if accidental == "#" else "#"]
            if accidental_cost > 1.65 or accidental_cost - other > 0.20:
                continue
        else:
            accidental_cost = 0.0
        for name, aliases in _MODES.items():
            for alias in aliases:
                if len(alias) != len(scores) - start:
                    continue
                differences = [
                    row[letter] for row, letter in zip(scores[start:], alias)
                ]
                regrets = [
                    difference - min(row[key] for key in _LETTERS)
                    for row, difference in zip(scores[start:], differences)
                ]
                if max(differences) <= 2.2 and max(regrets) <= 1.05:
                    candidates.append(
                        (
                            (sum(differences) + 0.55 * sum(regrets)) / len(alias)
                            + accidental_cost * 0.22,
                            shift,
                            name,
                        )
                    )
    if not candidates:
        return None
    candidates.sort()
    score, shift, name = candidates[0]
    competing = next((c for c in candidates[1:] if c[1:] != (shift, name)), None)
    margin = 0.055 if score < 0.25 else 0.12
    if score > 1.82 or (competing and competing[0] - score < margin):
        return None
    value = (_PITCH[root] + shift) % 12, name
    return (score + root_cost * 0.18, value) if scored else value


def _recover_scale_root(crop, glyphs):
    """Read a faint tonic separately when a clear gap precedes the mode."""
    if len(glyphs) < 3:
        return None
    gaps = [b[0] - a[0] - a[2] for a, b in zip(glyphs, glyphs[1:])]
    split = int(np.argmax(gaps)) + 1
    mode = glyphs[split:]
    if len(mode) < 2:
        return None
    height = max(g[3] for g in mode)
    if gaps[split - 1] < max(12, height * 0.55):
        return None
    end = mode[0][0] - gaps[split - 1] // 2
    baseline = int(np.median([g[1] + g[3] for g in mode]))
    top = max(0, baseline - round(height * 1.55))
    bottom = min(len(crop), baseline + round(height * 0.5))
    gray = cv2.cvtColor(crop[top:bottom, :end], cv2.COLOR_BGR2GRAY)
    if min(gray.shape) < 12:
        return None
    gray = cv2.GaussianBlur(gray, (5, 5), 0.9)
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((17, 17), np.uint8))
    contrast = cv2.subtract(bg, gray)
    candidates = []
    for threshold in (12, 15, 18):
        n, labels, stats, _ = cv2.connectedComponentsWithStats(
            np.uint8(contrast >= threshold)
        )
        prefix = []
        for k in range(1, n):
            x, y, w, h, area = stats[k]
            if x < 3 or x + w >= end or h < height * 0.42 or area < 18:
                continue
            if abs(top + y + h - baseline) > height * 0.52:
                continue
            prefix.append((x, y + top, w, h, labels[y : y + h, x : x + w] == k))
        prefix.sort(key=lambda g: g[0])
        if len(prefix) not in (1, 2) or prefix[0][3] < height * 0.8:
            continue
        if len(prefix) == 2 and prefix[1][0] < prefix[0][0] + prefix[0][2] - 2:
            continue
        candidate = _scale(prefix + mode, scored=True)
        if candidate:
            candidates.append(candidate)
    if candidates and len({val for _, val in candidates}) == 1:
        return min(candidates)
    return None


def _progression_components(contrast, threshold):
    height, width = contrast.shape
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        np.uint8(contrast >= threshold)
    )
    letters, guides = [], []
    for i in range(1, n):
        x, y, w, h, area = map(int, stats[i])
        if y < height * 0.25 or area < 24 or min(w, h) < 4:
            continue
        patch = labels[y : y + h, x : x + w] == i
        if 0.105 * height <= h <= 0.40 * height and 0.56 <= w / h <= 1.9:
            scores = sorted(
                (score, root) for root, score in _scores(patch, "ABCDEFG").items()
            )
            if scores[0][0] < 0.91 and scores[1][0] - scores[0][0] > 0.055:
                letters.append(
                    (x + (w - 1) / 2, y + (h - 1) / 2, w, h, _PITCH[scores[0][1]])
                )
                continue
        if w < width * 0.035 or h < height * 0.085 or area > w * h * 0.47:
            continue
        yy, xx = np.nonzero(patch)
        sigma = np.linalg.eigvalsh(np.cov(xx, yy))
        if sigma[0] > sigma[1] * 0.16:
            continue
        left = xx < (w - 1) * 0.18
        right = xx > (w - 1) * 0.82
        y0, y1 = y + np.median(yy[left]), y + np.median(yy[right])
        if abs(y1 - y0) >= 0.08 * height:
            guides.append((x, y0, x + w - 1, y1))
    return sorted(letters), guides


def _progression_links(letters, guides, width, height):
    if not 2 <= len(letters) <= 10 or not guides:
        return False
    if letters[-1][0] - letters[0][0] < 0.23 * width:
        return False
    used = set()
    for a, b in zip(letters, letters[1:]):
        ax, ay, aw, ah, _ = a
        bx, by, bw, bh, _ = b
        dx, dy = bx - ax, by - ay
        if dx < width * 0.045:
            return False
        choices = []
        for j, (x0, y0, x1, y1) in enumerate(guides):
            if j in used or x1 - x0 < max(0.48 * dx, 0.025 * width):
                continue
            if not (
                abs(x0 - ax) < aw / 2 + 0.075 * width
                and abs(x1 - bx) < bw / 2 + 0.075 * width
                and abs(y0 - ay) < ah / 2 + 0.31 * height
                and abs(y1 - by) < bh / 2 + 0.31 * height
            ):
                continue
            if abs(dy) > height * 0.06 and dy * (y1 - y0) < 0:
                continue
            choices.append((abs(x0 - ax) + abs(x1 - bx), j))
        if not choices:
            return False
        used.add(min(choices)[1])
    # Leftover long strokes at either end indicate a possibly covered
    # endpoint, not a confidently shorter progression.
    return not any(
        j not in used
        and x1 - x0 > 0.10 * width
        and (x0 < letters[0][0] - width * 0.10 or x1 > letters[-1][0] + width * 0.10)
        for j, (x0, _, x1, _) in enumerate(guides)
    )


def _read_progression(crop):
    """Return (recognized progression, saw diagram or blocker evidence)."""
    height, width = crop.shape[:2]
    if min(height, width) < 30:
        return None, False
    raw = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = _suppress_glare(cv2.GaussianBlur(raw, (3, 3), 0.6))
    if np.median(gray[::5, ::5]) < 105:
        return None, True
    smooth = cv2.GaussianBlur(gray, (15, 15), 0)
    surround = cv2.dilate(smooth, np.ones((43, 43), np.uint8))
    broad = (cv2.subtract(surround, smooth) > 43).astype(np.uint8)
    broad = cv2.morphologyEx(broad, cv2.MORPH_OPEN, np.ones((13, 13), np.uint8))
    broad[:, :7] = broad[:, -9:] = 0
    sat = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)[..., 1]
    colored = (sat.astype(np.float32) > np.median(sat) + 60).astype(np.uint8)
    colored = cv2.morphologyEx(colored, cv2.MORPH_OPEN, np.ones((13, 13), np.uint8))
    blocked = np.mean(broad) > 0.048 or np.mean(colored) > 0.045

    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    contrast = cv2.subtract(background, gray)
    candidates = []
    line_evidence = False
    weak_guides = []
    for threshold in (18, 21, 24, 26):
        letters, guides = _progression_components(contrast, threshold)
        line_evidence |= any(x1 - x0 >= 0.16 * width for x0, _, x1, _ in guides)
        if not weak_guides:
            weak_guides = guides
        if _progression_links(letters, guides, width, height) or _progression_links(
            letters, weak_guides, width, height
        ):
            candidates.append(letters)
    signatures = {tuple(note[-1] for note in letters) for letters in candidates}
    if blocked or len(candidates) < 2 or len(signatures) != 1:
        return None, line_evidence
    centers = np.asarray([[note[0] for note in letters] for letters in candidates])
    if np.max(np.ptp(centers, axis=0)) > 0.035 * width:
        return None, True
    centers = np.median(centers, axis=0)
    pitches = next(iter(signatures))
    return (
        tuple(
            (0.0 if i == 0 else float(x / width), pitch)
            for i, (x, pitch) in enumerate(zip(centers, pitches))
        ),
        True,
    )


def read_controls(warped, regions):
    """Return unambiguous handwritten controls from their rectified cells."""
    found = {}
    if warped is None or warped.ndim != 3 or warped.shape[2] != 3:
        return found
    for name in ("bpm", "scale"):
        box = regions.get(name)
        if not box or len(box) != 4:
            continue
        x, y, right, bottom = box
        if not (
            0 <= x < right <= warped.shape[1] and 0 <= y < bottom <= warped.shape[0]
        ):
            continue
        crop = warped[y:bottom, x:right]
        if name == "scale":
            progression, diagram = _read_progression(crop)
            if progression is not None:
                found["progression"] = progression
                continue
            if diagram:
                continue
        scores = {}
        for threshold in (22, 29, 37, 46, 58):
            glyphs = _glyph_masks(crop, threshold)
            if name == "bpm":
                value = _bpm(glyphs)
                if value is not None:
                    found[name] = value
                    break
                continue
            candidate = _scale(glyphs, scored=True)
            if candidate is None or candidate[0] > 0.5:
                recovered = _recover_scale_root(crop, glyphs)
                if recovered and (candidate is None or recovered[0] < candidate[0]):
                    candidate = recovered
            if candidate is not None:
                cost, value = candidate
                scores[value] = min(cost, scores.get(value, float("inf")))
                if cost < 0.13:
                    break
        if scores:
            options = sorted((cost, value) for value, cost in scores.items())
            if options[0][0] < 0.90 and (
                len(options) == 1 or options[1][0] - options[0][0] > 0.055
            ):
                found[name] = options[0][1]
    return found
