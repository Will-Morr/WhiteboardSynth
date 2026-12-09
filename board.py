"""Find a taped landscape board and rectify it into fixed-size sections."""

import base64
import time
import zlib
from functools import lru_cache

import cv2
import numpy as np

WIDTH, HEIGHT = 1000, 600
X_LINES = (0, WIDTH // 2, WIDTH * 3 // 4, WIDTH)
Y_LINES = (0, HEIGHT // 10, HEIGHT * 55 // 100, HEIGHT)
KINDS = ("sequence", "wave", "adsr")
_CROP_PAD = 18
_DST = np.float32([[0, 0], [WIDTH - 1, 0], [WIDTH - 1, HEIGHT - 1], [0, HEIGHT - 1]])


def regions():
    """Map (zero-based voice, section name) to exclusive-end rectangle bounds."""
    pad = _CROP_PAD
    return {
        (voice, kind): (
            X_LINES[column] + pad,
            Y_LINES[voice + 1] + pad,
            X_LINES[column + 1] - pad,
            Y_LINES[voice + 2] - pad,
        )
        for voice in range(2)
        for column, kind in enumerate(KINDS)
    }


def _ordered(points):
    """Return a convex quad in TL, TR, BR, BL order for an upright camera."""
    p = np.asarray(points, dtype=np.float32)
    if p.shape != (4, 2) or not np.isfinite(p).all():
        raise ValueError("Expected four finite (x, y) corners.")
    hull = cv2.convexHull(p, clockwise=False).reshape(-1, 2)
    if len(hull) != 4 or abs(cv2.contourArea(hull)) < 100:
        raise ValueError("Corners must enclose a convex quadrilateral.")
    start = np.argmin(hull.sum(axis=1))
    return np.roll(hull, -start, axis=0)


def _measure_line(image, bounds, full_width=False):
    """Find a dark narrow band between two brighter flanks.

    Each column is a potential divider. Broad light changes do not create
    the two bright flanks, and a marker stroke cannot cover most scanlines.
    """
    width = image.shape[1]
    flank = max(5, round(width * 0.026))
    lo, hi = (round((width - 1) * fraction) for fraction in bounds)
    cols = np.arange(lo, hi + 1)
    image = cv2.blur(image.astype(np.float32), (3, 1))
    contrast = (
        np.minimum(image[:, cols - flank], image[:, cols + flank]) - image[:, cols]
    )
    hits = contrast > 28
    coverage = hits.mean(axis=0)
    response = coverage * np.clip(contrast / 125, 0, 1).mean(axis=0)
    if full_width:
        chunks = np.array_split(hits, 6, axis=0)
        minimum_chunk_coverage = np.min(
            [chunk.mean(axis=0) for chunk in chunks], axis=0
        )
        response[(coverage < 0.78) | (minimum_chunk_coverage < 0.64)] = 0
    peak = int(response.argmax())
    if coverage[peak] < 0.56 or response[peak] < 0.26:
        return None
    # A wide central plateau is normal with tape. Measure its midpoint rather
    # than preferring the first highest-scoring column.
    left = right = peak
    cutoff = 0.78 * response[peak]
    while left > 0 and response[left - 1] >= cutoff:
        left -= 1
    while right + 1 < len(cols) and response[right + 1] >= cutoff:
        right += 1
    if right - left + 1 > max(7, width * 0.032):
        return None
    return (cols[left] + cols[right]) / 2, float(response[peak])


def _measure_grid(gray, quad):
    check_w, check_h = 360, 216
    check_dst = _DST / np.float32(
        [(WIDTH - 1) / (check_w - 1), (HEIGHT - 1) / (check_h - 1)]
    )
    t = cv2.getPerspectiveTransform(quad, check_dst)
    normalized = cv2.warpPerspective(gray, t, (check_w, check_h))
    across = normalized[:, 12:-12].T
    # Include a small margin for candidate quads found on the inside of tape.
    header = _measure_line(across, (0.065, 0.185))
    middle = _measure_line(across, (0.445, 0.635))
    footer = _measure_line(across, (0.795, 0.895), full_width=True)
    if header is None or middle is None:
        return 0.0, None, None
    evidence = [header[1], middle[1]]
    measured = {}
    voice_bottom = footer[0] if footer is not None else check_h - 1
    y_edges = [header[0], middle[0], voice_bottom]
    pad = _CROP_PAD
    for voice, (upper, lower) in enumerate(zip(y_edges, y_edges[1:])):
        strip = normalized[round(upper) + 8 : round(lower) - 8]
        first = _measure_line(strip, (0.415, 0.585))
        second = _measure_line(strip, (0.685, 0.825))
        if first is None or second is None:
            return 0.0, None, None
        evidence.extend((first[1], second[1]))
        x_edges = [0, first[0], second[0], check_w - 1]
        y1 = round(upper * (HEIGHT - 1) / (check_h - 1)) + pad
        y2 = (
            round(lower * (HEIGHT - 1) / (check_h - 1))
            + (voice == 1 and footer is None)
            - pad
        )
        for kind, x0, x3 in zip(KINDS, x_edges, x_edges[1:]):
            x1 = round(x0 * (WIDTH - 1) / (check_w - 1)) + pad
            x2 = round(x3 * (WIDTH - 1) / (check_w - 1)) + (kind == "adsr") - pad
            measured[voice, kind] = (x1, y1, x2, y2)
    score = float(np.mean(evidence))
    if score < 0.46:
        return 0.0, None, None
    drums = None
    if footer is not None:
        footer_y = round(footer[0] * (HEIGHT - 1) / (check_h - 1))
        drums = (pad, footer_y + pad, WIDTH - pad, HEIGHT - pad)
        # Prefer an otherwise comparable candidate enclosing the full footer.
        score += 0.05 * footer[1]
    return score, measured, drums


def _candidates(gray):
    h, w = gray.shape
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    adaptive = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 51, 10
    )
    edges = cv2.Canny(blurred, 45, 115)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    # Closing the bright interior supplies a quad even when room edges or
    # dark furnishings touch the outside of the tape.
    bright = cv2.morphologyEx(
        255 - binary,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (17, 17)),
    )
    seen = set()
    for mask in (binary, bright, adaptive, edges):
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:35]:
            if cv2.contourArea(contour) < 0.10 * w * h:
                break
            perimeter = cv2.arcLength(contour, True)
            for epsilon in (0.012, 0.021, 0.033):
                p = cv2.approxPolyDP(contour, epsilon * perimeter, True)
                if len(p) != 4 or not cv2.isContourConvex(p):
                    continue
                quad = _ordered(p.reshape(4, 2))
                top, right, bottom, left = np.linalg.norm(
                    np.roll(quad, -1, axis=0) - quad, axis=1
                )
                if min(top, right, bottom, left) < 0.12 * min(w, h):
                    continue
                if not 0.95 < (top + bottom) / (left + right) < 3.8:
                    continue
                key = tuple(np.round(quad.ravel() / 5).astype(int))
                if key not in seen:
                    seen.add(key)
                    yield quad


def _fit_rim(gray, along, expected, polarity, radius):
    """Follow a bright board's rim near the geometry predicted by its tape."""
    offsets = np.arange(-radius, radius + 1)
    center = np.round(expected).astype(int)
    candidates = np.clip(center[:, None] + offsets[None, :], 4, gray.shape[0] - 5)
    dim = along[:, None]
    delta = gray[candidates + 3, dim] - gray[candidates - 3, dim]
    gradient = np.linalg.norm(delta, axis=-1) if gray.ndim == 3 else polarity * delta
    rank = gradient - abs(offsets) * 0.72
    selected = rank.argmax(axis=1)
    strength = gradient[np.arange(len(along)), selected]
    observed = candidates[np.arange(len(along)), selected]
    trusted = strength >= 20
    if trusted.mean() < 0.31:
        return None
    fit = np.polyfit(along[trusted], observed[trusted], 2)
    for _ in range(2):
        inliers = trusted & (abs(np.polyval(fit, along) - observed) <= 4)
        if inliers.mean() < 0.27:
            return None
        fit = np.polyfit(along[inliers], observed[inliers], 2)
    if np.max(abs(np.polyval(fit, along) - expected)) > 1.6 * radius:
        return None
    return fit.tolist()


def _blue_outer(small, centers, left, right, fits):
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(
        np.float32
    )
    h, w = gray.shape
    x = np.arange(max(left) + 5, min(right) - 5)
    a, b, c, d = [np.polyval(fit, x) for fit in fits]
    y_lo = centers[0] - (centers[1] - centers[0]) * 0.93
    y_hi = centers[3] + (centers[3] - centers[2]) * 0.99
    y = np.arange(max(5, round(y_lo) + 12), min(h - 5, round(y_hi) - 12))
    side_y_left = np.asarray([np.polyval(fit, xi) for fit, xi in zip(fits, left)])
    side_y_right = np.asarray([np.polyval(fit, xi) for fit, xi in zip(fits, right)])
    top = _fit_rim(gray, x, a - (b - a) * 0.93, 1, max(9, h // 33))
    bottom = _fit_rim(gray, x, d + (d - c) * 0.99, -1, max(9, h // 33))
    xl = np.polyval(np.polyfit(side_y_left, left, 2), y)
    xr = np.polyval(np.polyfit(side_y_right, right, 2), y)
    left_rim = _fit_rim(gray.T, y, xl, 1, max(8, w // 56))
    side_channels = (
        cv2.GaussianBlur(small, (5, 5), 0).astype(np.float32).transpose(1, 0, 2)
    )
    right_rim = _fit_rim(side_channels, y, xr, -1, max(8, w // 56))
    return [top, bottom, left_rim, right_rim]


def _tape_inner_edges(mask, lines):
    """Fit the inward-facing edges of both side strips between horizontal seams."""
    edges = []
    for column in (1, 2):
        xs = np.array([line[column] for line in lines])
        ys = np.array([np.polyval(line[3], x) for line, x in zip(lines, xs)])
        expected = np.polyfit(ys, xs, 2)
        top = max(0, round(ys[0] - 0.9 * (ys[1] - ys[0])))
        bottom = min(len(mask), round(ys[3] + 0.9 * (ys[3] - ys[2])))
        samples = []
        for y in range(top, bottom, 2):
            if min(abs(ys - y)) < 10:
                continue
            center = round(np.polyval(expected, y))
            start = max(0, center - 20)
            band = mask[y, start : center + 21] > 0
            transitions = np.flatnonzero(np.diff(np.r_[False, band, False]))
            candidates = [
                (a, b)
                for a, b in zip(transitions[::2], transitions[1::2])
                if 3 <= b - a <= 16 and a > 0 and b < len(band)
            ]
            if candidates:
                a, b = min(candidates, key=lambda ab: abs(start + sum(ab) / 2 - center))
                samples.append((y, start + (b if column == 1 else a - 1)))
        if len(samples) < 12:
            return None
        y, x = np.asarray(samples).T
        fit = np.polyfit(y, x, 2)
        keep = abs(x - np.polyval(fit, y)) <= 2.5
        for lo, hi in zip((top, *ys[:2]), ys[:3]):
            if np.count_nonzero(keep & (y >= lo) & (y < hi)) < (hi - lo) * 0.15:
                return None
        edges.append(np.polyfit(y[keep], x[keep], 2).tolist())
    return edges


def _blue_geometry(frame):
    """Recover the labeled five-row layout using the blue tape centerlines."""
    h, w = frame.shape[:2]
    if min(w, h) < 100:
        return None
    sw = min(w, 800)
    sh = round(h * sw / w)
    small = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (87, 65, 35), (132, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 5), np.uint8))
    horizontal = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, np.ones((1, max(13, sw // 32)), np.uint8)
    )
    n, labels, stats, _ = cv2.connectedComponentsWithStats(horizontal)
    lines = []
    for i in range(1, n):
        x, y, width, height, area = stats[i]
        if width < sw * 0.37 or height > width * 0.23 or area < width * 1.6:
            continue
        yy, xx = np.nonzero(labels[y : y + height, x : x + width] == i)
        xx, yy = xx + x, yy + y
        cols = np.unique(xx)
        centers = np.array([np.median(yy[xx == j]) for j in cols])
        fit = np.polyfit(cols, centers, 2)
        if np.percentile(abs(np.polyval(fit, cols) - centers), 90) > 5:
            continue
        lines.append((np.polyval(fit, sw / 2), x, x + width - 1, fit))
    if len(lines) != 4:
        return None
    lines.sort(key=lambda line: line[0])
    centers, left, right, fits = zip(*lines)
    if min(np.diff(centers)) < sh * 0.045 or max(np.diff(centers)) > sh * 0.26:
        return None
    if max(left) - min(left) > sw * 0.12 or max(right) - min(right) > sw * 0.12:
        return None

    # Below the third blue divider, look for two lines connecting the last
    # two rows. Work only within the four detected horizontal tape spans.
    x0, x1 = max(left), min(right)
    y0 = round(centers[2] + 10)
    y1 = min(sh, round(centers[3] + (centers[3] - centers[2]) * 1.27))
    vertical = cv2.morphologyEx(
        mask[y0:y1, x0:x1], cv2.MORPH_OPEN, np.ones((max(12, sh // 23), 1), np.uint8)
    )
    n, labels, stats, _ = cv2.connectedComponentsWithStats(vertical)
    vertical_fits = []
    for i in range(1, n):
        x, y, width, height, _ = stats[i]
        if height < (y1 - y0) * 0.58 or width > height * 0.33:
            continue
        yy, xx = np.nonzero(labels[y : y + height, x : x + width] == i)
        xx, yy = xx + x + x0, yy + y + y0
        rows = np.unique(yy)
        medians = np.array([np.median(xx[yy == j]) for j in rows])
        fit = np.polyfit(rows, medians, 2)
        x_mid = np.polyval(fit, centers[3])
        if x0 + (x1 - x0) * 0.18 < x_mid < x1 - (x1 - x0) * 0.16:
            vertical_fits.append((x_mid, fit))
    if len(vertical_fits) != 2:
        return None
    vertical_fits.sort(key=lambda line: line[0])
    if vertical_fits[1][0] - vertical_fits[0][0] < (x1 - x0) * 0.16:
        return None

    outer = _blue_outer(small, centers, left, right, fits)
    data = {
        "version": 1,
        "outer": outer,
        "loop_edges": _tape_inner_edges(mask, lines),
        "frame_shape": [h, w],
        "work_shape": [sh, sw],
        "lines": [
            [float(y), int(x0), int(x1), fit.tolist()] for y, x0, x1, fit in lines
        ],
        "vertical_fits": [[float(x), fit.tolist()] for x, fit in vertical_fits],
    }
    return data, _blue_remap(data)


def _blue_remap(data):
    h, w = data["frame_shape"]
    sh, sw = data["work_shape"]
    centers, left, right, fits = zip(*data["lines"])
    vertical_fits = data["vertical_fits"]
    top_rim, bottom_rim, left_rim, right_rim = data.get("outer", [None] * 4)
    # Build an inverse remap. Each horizontal tape curve is a seam between
    # output rows. In the last two rows, the vertical curves also set seams.
    out_y = (0, 100, 200, 300, 450, HEIGHT - 1)
    out_x = np.arange(WIDTH)
    map_x = np.zeros((HEIGHT, WIDTH), np.float32)
    map_y = np.zeros_like(map_x)
    left = np.asarray(left, float)
    right = np.asarray(right, float)
    left_bounds = np.r_[left[0] + (left[0] - left[1]), left, left[-1] + 5]
    right_bounds = np.r_[right[0] + (right[0] - right[1]), right, right[-1] - 4]
    mid_y_bounds = [
        centers[0] - (centers[1] - centers[0]) * 0.93,
        *centers,
        centers[-1] + (centers[-1] - centers[-2]) * 0.99,
    ]

    def sample_curves(x):
        horizontal_y = [np.polyval(fit, x) for fit in fits]
        a, b, c, d = horizontal_y
        top = np.polyval(top_rim, x) if top_rim is not None else a - (b - a) * 0.93
        bottom = (
            np.polyval(bottom_rim, x) if bottom_rim is not None else d + (d - c) * 0.99
        )
        return [top, a, b, c, d, bottom]

    for row, (a, b) in enumerate(zip(out_y, out_y[1:])):
        for y in range(a, b + (row == 4)):
            t = (y - a) / (b - a)
            u = (1 - t) * left_bounds[row] + t * left_bounds[row + 1]
            v = (1 - t) * right_bounds[row] + t * right_bounds[row + 1]
            if left_rim is not None:
                ly = sample_curves(u)
                u = np.polyval(left_rim, (1 - t) * ly[row] + t * ly[row + 1])
            if right_rim is not None:
                ry = sample_curves(v)
                v = np.polyval(right_rim, (1 - t) * ry[row] + t * ry[row + 1])
            if row >= 3:
                y_mid = (1 - t) * mid_y_bounds[row] + t * mid_y_bounds[row + 1]
                divs = [np.polyval(fit, y_mid) for _, fit in vertical_fits]
                x = np.interp(out_x, (0, 330, 680, WIDTH - 1), (u, *divs, v))
                # The vertical dividers curve with y, and y itself depends on
                # x. Evaluate each seam's own y once to remove this coupling.
                seams = [sample_curves(d) for d in divs]
                divs = [
                    np.polyval(fit, (1 - t) * ys[row] + t * ys[row + 1])
                    for (_, fit), ys in zip(vertical_fits, seams)
                ]
                x = np.interp(out_x, (0, 330, 680, WIDTH - 1), (u, *divs, v))
            elif data.get("loop_edges"):
                inner = []
                for fit, guess in zip(data["loop_edges"], (u, v)):
                    for _ in range(2):
                        seam = sample_curves(guess)
                        guess = np.polyval(fit, (1 - t) * seam[row] + t * seam[row + 1])
                    inner.append(guess)
                x = np.interp(
                    out_x,
                    (0, 12, 987, WIDTH - 1),
                    (min(u, inner[0] - 1), *inner, max(v, inner[1] + 1)),
                )
            else:
                x = np.linspace(u, v, WIDTH)
            ys = sample_curves(x)
            map_x[y] = x * (w / sw)
            map_y[y] = ((1 - t) * ys[row] + t * ys[row + 1]) * (h / sh)

    p = np.float32(
        [
            [map_x[y, x], map_y[y, x]]
            for x, y in (
                (0, 0),
                (WIDTH - 1, 0),
                (WIDTH - 1, HEIGHT - 1),
                (0, HEIGHT - 1),
            )
        ]
    )
    # All three time lanes have the same horizontal mapping and use the
    # available drawing surface. Only omit tape and the visible outer rim.
    measured = {
        (0, "sequence"): (12, 12, 988, 90),
        (1, "sequence"): (12, 110, 988, 189),
        (0, "wave"): (20, 312, 317, 438),
        (1, "wave"): (344, 312, 666, 438),
        (0, "adsr"): (10, 462, 317, 592),
        (1, "adsr"): (344, 462, 666, 590),
    }
    drums = (12, 211, 988, 292)
    edge_sample = np.r_[np.arange(0, WIDTH - 1, 12), WIDTH - 1]
    side_sample = np.r_[np.arange(0, HEIGHT - 1, 12), HEIGHT - 1]
    yy = np.r_[
        np.zeros_like(edge_sample),
        side_sample,
        np.full_like(edge_sample, HEIGHT - 1),
        side_sample[::-1],
    ]
    xx = np.r_[
        edge_sample,
        np.full_like(side_sample, WIDTH - 1),
        edge_sample[::-1],
        np.zeros_like(side_sample),
    ]
    outline = np.column_stack((map_x[yy, xx], map_y[yy, xx]))
    return p, (map_x, map_y), measured, drums, outline


# The board labels have compact, measured text silhouettes. Match
# their shapes before suppressing the ink, so a fresh drawing in the same
# corner is not erased merely because it overlaps a reserved rectangle.
_BLUE_LABELS = {
    (0, "sequence"): (
        18,
        13,
        31,
        91,
        "eJyVjzEOwjAMRX8UpDBUZGVADcfoUFSOxNiNIC6WiWsQhMQcNoaqxnVKOuPBevqyv79hI3LpYIcZcbKfH25MQRXLAFpX0FzZoss2qQXOJLg1Cd0l5ZkuOIzKy51BP8n3IrtI5GuI3h7I6yC6vnHr84WGja2WCVNxhjc77is8ArwbgZWKtbsPoAAcHSlirZmyUjQvXpn25mfC1NaCuxIeOVSuZkGzINKCFf6tL+04NGc=",
    ),
    (1, "sequence"): (
        23,
        111,
        38,
        106,
        "eJyNkM1txCAQhR/hwCUKDaxMGzlYS1G57CGKLaUxUsG2QKQtgNyQgvx2AHvDMbb4+eDNvBmAf35l2CuON4x9tatMPnXwVeLCrqgSs8NCSaX3GMeqyx10qMfnR+L8FwR8yNgO8HXEA8RXF1Er2djYTohJCrG1GJUYnUSa5jIvxXKFbmA9zW+Car2pK3WWJN3kLaBMwHt3SDhLd62y4GbYz9hcMZsrzFeCJW8yfd/iT4EmmRXzUuojLELwm90MQ9UxaCr5Y7tKeIbD9Cq5no7mXsbH1etIcYTTCGYEFUa6jDDt6x3DTGTN",
    ),
    "drums": (
        27,
        219,
        36,
        91,
        "eJyFkDFOxDAQRb9liWmiBLotLOcKKVNYSkHDMSJxgSAadzsoxXZwA46CvNqCawzaA+COFBFhV1knBUJM9fSKPzMf+G+IVx5XLMOC6nvVjSQ50FuSE38kvY3GpoSo+0sICXzdzjygIDOjhZLbeb2OcOguO0BPGVpk7VnHG85qej1ptleV3qmvDRB1eEcXt0cgh99IbouxggqFNuqwn3LAKbln45s93xE70+kXqurmGKl/xoMI6WlEfAy5A4QmtrlXn+ewMujDjkuBYlzDR1HDfFXhDLL0cL+UthRy+mH4u+Xf8wN+kkfX",
    ),
    (0, "wave"): (
        19,
        312,
        26,
        86,
        "eJyNTkEKgzAQnLDQ9GSuPYj2CR4FRfsUnyD04kHqQu/tj0rAB/QLKf1AoJccpNQk4LkDOzsMw+4ANTbYTRGHtVsni06KEn2UA4zQQQlDWkZTsqJDlBmy1GAfo8OZURx9VLwd8GIfpbsD3RSgkExcJMUFa4/qAV3NC+Aw9sSTsiAjPjoXS8tQWj6xkF2P5Ehq2airYYyobTo28gsYzLrr+tz5x8pTG1qWnsbQ7IR/8QNGpjD4",
    ),
    (0, "adsr"): (
        16,
        462,
        35,
        77,
        "eJx9kCEOwkAQRf9kCINoKLgVDcVhkSuahqP0CCsRJEyCQHIErjJguMYeYWUFATZpQfLVS+ZnZv4H/mr7BbYRutUIos+RGukHoFTHgUo96kAeLfj0REeGPQ51YkyhUeI7VnATtoOUiNCFCBoveYn6QDfzWBS4o6jIyNa8hZigJSwVPTzbjK4qSubQzd7aYo7IeLyoR5CmmiJJYvUxdqwbq+h8Esz5ggDnAoJrGdmIfC85MKU8YB1zoRhe77/hy18fu/91ZX0AumM2GQ==",
    ),
    (1, "wave"): (
        350,
        312,
        22,
        99,
        "eJyFTzsKAjEUnLDFa4RcIGwOYaurR/EYW4jGykt4CA8gmK08xmaxsI3dCsFnEmRN58CD4c3M+wBfiBETKi743U1c+PYntBKFy0LY5DBJAbap6WPVgDQzQJHNJl8Z0MFnsV67s3K7bKqCaugU95JZYH87Wr7GeZ6MDEOQHG9oyIEvq445gNhDswy6fwM8QvQdv54xrePY+bjkJl+LlNIPWzywwR98AJUzPug=",
    ),
    (1, "adsr"): (
        361,
        463,
        26,
        108,
        "eJx9UDtuwzAMfQKBqENg9QBpfIWOHoLoShk9GBEBD71FexWiGTLmCgJ6gHKrhkCsnADZWg584OPnEQ/4O4Y77G/ZMw4LlFtVEBgYkwJbBHEG9G/GaERFX0Ga2oghZGeKyX8ITNtUMA4Yp2XrpeDn6tTPDCd0YR9ylOl1kd2NKEeq/nORpbOEOUdNGVAMe4xb2FyBDjSr50wl5nYCyTB2CNR+GVbe1Is8a38FnbJ987Shd3fJSDXwRCdOuTvCGyvJ7kAFX60lARuqiFiv4TOykyiQuwsdnqg8rGnk6h/nHvELwgJeqA==",
    ),
}


@lru_cache(maxsize=8)
def _label_template(key):
    x, y, h, w, data = _BLUE_LABELS[key]
    bits = np.frombuffer(zlib.decompress(base64.b64decode(data)), np.uint8)
    return x, y, np.unpackbits(bits, count=h * w).reshape(h, w)


def _match_blue_label(warped, key):
    x, y, template = _label_template(key)
    h, w = template.shape
    pad = 16
    px, py = max(0, x - pad), max(0, y - pad)
    patch = warped[py : y + h + pad, px : x + w + pad]
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    ink = (cv2.subtract(bg, gray) > 22).astype(np.uint8)
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    ink[cv2.inRange(hsv, (85, 60, 30), (133, 255, 255)) != 0] = 0
    match = cv2.matchTemplate(ink, template, cv2.TM_CCORR_NORMED)
    _, score, _, (mx, my) = cv2.minMaxLoc(match)
    if score < 0.60:
        return None
    # Expand the matched silhouette by a few pixels for stroke-width and
    # alignment changes. Do not fill the unmatched corners of its box.
    footprint = cv2.dilate(template, np.ones((5, 5), np.uint8)).astype(bool)
    return px + mx, py + my, footprint


def _clean_blue_crop(warped, key, box):
    x, y, right, bottom = box
    crop = warped[y:bottom, x:right]
    if crop.size == 0:
        return crop
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    blue = cv2.inRange(hsv, (85, 60, 30), (133, 255, 255))
    yy, xx = np.ogrid[y:bottom, x:right]
    seams = (
        (abs(yy - 100) <= 13)
        | (abs(yy - 200) <= 13)
        | (abs(yy - 300) <= 15)
        | (abs(yy - 450) <= 15)
        | ((yy >= 297) & ((abs(xx - 330) <= 16) | (abs(xx - 680) <= 16)))
    )
    outer = (xx < 24) | (xx > WIDTH - 24) | (yy < 16) | (yy > HEIGHT - 17)
    mask = (blue != 0) & (seams | outer)
    # Remove only elongated, edge-following dark rim pixels. A horizontal
    # note meeting the left or right edge is not a vertical rim component.
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    mid = np.percentile(gray, 53)
    dark = (gray < mid - 29).astype(np.uint8)
    vertical_rim = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((23, 1), np.uint8))
    mask |= vertical_rim.astype(bool) & ((xx < 19) | (xx >= WIDTH - 19))
    rim_mask = np.zeros_like(mask)
    if key == "drums":
        # The thin, near-vertical frame traces can survive the compact-symbol
        # threshold. Restrict the cleanup to components within the physical
        # edge band and leave round, interior symbols alone.
        small = cv2.GaussianBlur(gray, (3, 3), 0.6)
        close = cv2.morphologyEx(small, cv2.MORPH_CLOSE, np.ones((41, 41), np.uint8))
        edge_pixels = cv2.subtract(close, small) > 28
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            edge_pixels.astype(np.uint8)
        )
        for label in range(1, count):
            lx, ly, width, height, _ = stats[label]
            edge = x + lx + width <= 31 or x + lx >= WIDTH - 31
            corner = ly <= 3 or ly + height >= crop.shape[0] - 3
            if edge and (width <= 4 or height >= 1.25 * width or corner):
                rim_mask |= cv2.dilate(
                    (labels == label).astype(np.uint8), np.ones((5, 5), np.uint8)
                ).astype(bool)
    if key in _BLUE_LABELS:
        label = _match_blue_label(warped, key)
        if label is not None:
            lx, ly, footprint = label
            h, w = footprint.shape
            xa, ya = max(x, lx), max(y, ly)
            xb, yb = min(right, lx + w), min(bottom, ly + h)
            if xa < xb and ya < yb:
                mask[ya - y : yb - y, xa - x : xb - x] |= footprint[
                    ya - ly : yb - ly, xa - lx : xb - lx
                ]
    if not np.any(mask | rim_mask):
        return crop
    cleaned = crop.copy()
    # For pixels on the support itself, use the board just inboard as the
    # replacement. Inpainting can otherwise propagate the dark support.
    if np.any(rim_mask):
        for left in (True, False):
            side = rim_mask & (xx < WIDTH // 2 if left else xx >= WIDTH // 2)
            ys, xs = np.nonzero(side)
            if not len(ys):
                continue
            neighborhood = (
                (32 <= xx[0]) & (xx[0] < 53)
                if left
                else ((WIDTH - 53 <= xx[0]) & (xx[0] < WIDTH - 32))
            )
            if np.any(neighborhood):
                reference = np.median(crop[:, neighborhood], axis=1).astype(np.uint8)
                cleaned[ys, xs] = reference[ys]
    # Fill other removed pixels from their local background.
    if np.any(mask & ~rim_mask):
        cleaned = cv2.inpaint(
            cleaned, (mask & ~rim_mask).astype(np.uint8), 2, cv2.INPAINT_TELEA
        )
    return cleaned


class Board:
    """Lock onto the first quad with reliable grid evidence.

    Move the camera only before calibration, or reset the lock afterwards.
    After automatic lock, measured_regions contains the six observed crops
    and measured_drums contains the optional full-width footer crop.
    A manual corner lock leaves it unset so callers can fall back to regions().
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.corners = None
        self.outline = None
        self.measured_regions = None
        self.measured_drums = None
        self._transform = None
        self._remap = None
        self._blue_data = None
        self._last_check = 0.0
        self._verify_restore = False

    def set_corners(self, points):
        """Manually lock four input-frame pixel points, in any click order."""
        self.corners = _ordered(points)
        self.outline = self.corners.copy()
        self.measured_regions = None
        self.measured_drums = None
        self._transform = cv2.getPerspectiveTransform(self.corners, _DST)
        self._remap = None
        self._blue_data = None
        self._verify_restore = False

    @property
    def control_regions(self):
        """Return BPM and scale cell bounds in rectified blue-board coordinates."""
        if self._blue_data is None:
            return {}
        return {"bpm": (695, 310, 978, 438), "scale": (695, 460, 978, 584)}

    def calibration_data(self):
        """Return JSON-compatible curve coefficients for the blue layout, if locked."""
        return self._blue_data

    def restore_calibration(self, data):
        """Restore a saved blue-tape calibration, returning True on success."""
        if not isinstance(data, dict) or data.get("version") != 1:
            return False
        try:
            if len(data["lines"]) != 4 or len(data["vertical_fits"]) != 2:
                return False
            result = _blue_remap(data)
            if not np.isfinite(result[0]).all():
                return False
        except (ValueError, KeyError, TypeError, IndexError, ZeroDivisionError):
            return False
        self._set_blue(data, result)
        # Saved geometry is a hint, not a frame the reader should publish.
        # The camera or board may have moved while the app was closed.
        self._verify_restore = True
        self._last_check = -float("inf")
        return True

    def _set_blue(self, data, result):
        self._blue_data = data
        (
            self.corners,
            self._remap,
            self.measured_regions,
            self.measured_drums,
            self.outline,
        ) = result
        self._transform = None
        self._verify_restore = False
        self._last_check = time.monotonic()

    def read_crop(self, warped, key, box):
        """Return a scale-preserving panel crop, cleaned on the blue-tape layout."""
        if self._blue_data is not None:
            return _clean_blue_crop(warped, key, box)
        x, y, right, bottom = box
        return warped[y:bottom, x:right]

    def locate(self, frame):
        """Return a rectified BGR copy, or None while looking for the board."""
        if self._remap is not None:
            if list(frame.shape[:2]) != self._blue_data["frame_shape"]:
                self.reset()
            elif time.monotonic() - self._last_check >= (
                0.22 if self._verify_restore else 0.7
            ):
                self._last_check = time.monotonic()
                blue = _blue_geometry(frame)
                if blue is not None:
                    data, result = blue
                    moved = (
                        np.max(np.linalg.norm(result[0] - self.corners, axis=1)) >= 7
                    )
                    prior = self._blue_data.get("loop_edges")
                    edges = data.get("loop_edges")
                    changed = edges and prior is None
                    if edges and prior:
                        ys = [line[0] for line in data["lines"][:3]]
                        changed = any(
                            np.max(abs(np.polyval(a, ys) - np.polyval(b, ys))) > 2
                            for a, b in zip(edges, prior)
                        )
                    # Strong movement in the four dividers or both interior
                    # verticals is independent of an obscured perimeter.
                    same_work_size = data["work_shape"] == self._blue_data["work_shape"]
                    old_rows = [line[0] for line in self._blue_data["lines"]]
                    new_rows = [line[0] for line in data["lines"]]
                    old_cols = [v[0] for v in self._blue_data["vertical_fits"]]
                    new_cols = [v[0] for v in data["vertical_fits"]]
                    inner_moved = same_work_size and (
                        np.median(np.abs(np.subtract(old_rows, new_rows))) > 5
                        or np.min(np.abs(np.subtract(old_cols, new_cols))) > 6
                    )
                    if (
                        self._verify_restore
                        or changed
                        or (moved and (edges or prior is None or inner_moved))
                    ):
                        self._set_blue(data, result)
            if self._verify_restore:
                return None
            if self._remap is not None:
                return cv2.remap(frame, *self._remap, cv2.INTER_LINEAR)
        if self._transform is None:
            blue = _blue_geometry(frame)
            if blue is not None:
                self._set_blue(*blue)
                return cv2.remap(frame, *self._remap, cv2.INTER_LINEAR)
            h, w = frame.shape[:2]
            scale = min(1.0, 800 / max(h, w))
            small = (
                cv2.resize(
                    frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
                )
                if scale < 1
                else frame
            )
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            best, best_score, measured, drums = None, 0.0, None, None
            for quad in _candidates(gray):
                score, cells, drum_crop = _measure_grid(gray, quad)
                if score > best_score:
                    best, best_score, measured, drums = quad, score, cells, drum_crop
            if best is None:
                return None
            self.set_corners(
                best * np.float32([w / small.shape[1], h / small.shape[0]])
            )
            self.measured_regions = measured
            self.measured_drums = drums
        return cv2.warpPerspective(frame, self._transform, (WIDTH, HEIGHT))


def demo_frame(with_drums=False):
    """Mock camera view, optionally with a full-width drum lane after y=510.

    The footer uses 16 equal slots. Demo marks use zero-based steps 0 and 8
    (open circle), 4 and 12 (X), 2, 6 and 10 (triangle), and 7 and 15 (dot).
    """
    rng = np.random.default_rng(27)
    board = np.full((HEIGHT, WIDTH, 3), (245, 247, 248), dtype=np.uint8)
    tape = (25, 29, 30)
    cv2.rectangle(board, (0, 0), (WIDTH - 1, HEIGHT - 1), tape, 16)
    header_y = Y_LINES[1]
    middle_y = 282 if with_drums else Y_LINES[2]
    voice_bottom = 510 if with_drums else HEIGHT - 1
    for x in X_LINES[1:-1]:
        cv2.line(board, (x, header_y), (x, voice_bottom), tape, 10)
    for y in (header_y, middle_y, voice_bottom) if with_drums else (header_y, middle_y):
        cv2.line(board, (0, y), (WIDTH - 1, y), tape, 10)
    cv2.putText(
        board,
        "WHITEBOARD SYNTH",
        (25, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.95,
        (65, 70, 75),
        2,
        cv2.LINE_AA,
    )

    for (voice, kind), (x1, y1, x2, y2) in regions().items():
        if with_drums:
            y1 = (header_y if voice == 0 else middle_y) + _CROP_PAD
            y2 = (middle_y if voice == 0 else voice_bottom) - _CROP_PAD
        width, height = x2 - x1, y2 - y1
        if kind == "sequence":
            notes = (
                ((1, 2, 10), (4, 1, 8), (6, 2, 11), (10, 3, 7), (14, 1, 9)),
                ((1, 3, 5), (6, 2, 6), (9, 2, 4), (13, 2, 7)),
            )[voice]
            for start, length, degree in notes:
                y = round(y1 + (14.5 - degree - 0.2 * voice) / 15 * height)
                cv2.line(
                    board,
                    (round(x1 + start / 16 * width), y),
                    (round(x1 + (start + length) / 16 * width), y),
                    tape,
                    5,
                    cv2.LINE_AA,
                )
            continue
        if kind == "wave":
            x = np.linspace(0.08, 0.92, 100)
            y = 0.5 - 0.32 * np.sin(np.linspace(0, 2 * np.pi, len(x)))
            if voice:
                y = 0.5 - 0.32 * (2 / np.pi) * np.arcsin(
                    np.sin(np.linspace(0, 2 * np.pi, len(x)))
                )
        else:
            x = np.array([0.04, 0.26, 0.45, 0.68, 0.90])
            y = np.array(
                [
                    0.78,
                    0.17,
                    0.42 if voice == 0 else 0.62,
                    0.42 if voice == 0 else 0.62,
                    0.78,
                ]
            )
        points = np.column_stack((x1 + x * width, y1 + y * height)).astype(np.int32)
        cv2.polylines(board, [points], False, tape, 3, cv2.LINE_AA)

    if with_drums:
        cy = (voice_bottom + HEIGHT) // 2
        for step, symbol in {
            0: "circle",
            2: "triangle",
            4: "x",
            6: "triangle",
            7: "dot",
            8: "circle",
            10: "triangle",
            12: "x",
            15: "dot",
        }.items():
            cx = round(_CROP_PAD + (step + 0.5) / 16 * (WIDTH - 2 * _CROP_PAD))
            if symbol == "circle":
                cv2.circle(board, (cx, cy), 9, tape, 2, cv2.LINE_AA)
            elif symbol == "x":
                cv2.line(
                    board, (cx - 8, cy - 8), (cx + 8, cy + 8), tape, 2, cv2.LINE_AA
                )
                cv2.line(
                    board, (cx - 8, cy + 8), (cx + 8, cy - 8), tape, 2, cv2.LINE_AA
                )
            elif symbol == "triangle":
                triangle = np.int32([[cx, cy - 10], [cx - 9, cy + 8], [cx + 9, cy + 8]])
                cv2.polylines(board, [triangle], True, tape, 2, cv2.LINE_AA)
            else:
                cv2.circle(board, (cx, cy), 3, tape, -1, cv2.LINE_AA)

    frame = np.full((800, 1280, 3), (123, 145, 158), dtype=np.uint8)
    cv2.rectangle(frame, (12, 84), (223, 690), (59, 74, 84), 12)
    cv2.rectangle(frame, (1030, 40), (1210, 285), (85, 92, 98), 8)
    cv2.line(frame, (0, 715), (1279, 715), (89, 99, 107), 8)
    cv2.ellipse(frame, (1108, 730), (210, 68), 0, 0, 360, (68, 78, 93), -1)
    corners = np.float32([[158, 108], [1091, 74], [1148, 683], [120, 648]])
    transform = cv2.getPerspectiveTransform(_DST, corners)
    warped = cv2.warpPerspective(board, transform, (1280, 800))
    opaque = cv2.warpPerspective(
        np.full((HEIGHT, WIDTH), 255, np.uint8), transform, (1280, 800)
    )
    frame[opaque > 200] = warped[opaque > 200]
    shade = np.linspace(17, -12, frame.shape[1])[None, :]
    grain = rng.normal(0, 2, frame.shape[:2])
    return np.clip(
        frame.astype(np.float32) + (shade + grain)[..., None], 0, 255
    ).astype(np.uint8)
