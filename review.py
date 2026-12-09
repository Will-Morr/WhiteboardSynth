"""Draw the musical values currently accepted by the board reader."""

import cv2
import numpy as np

INK = (232, 236, 240)
TRACE = {"wave": (104, 81, 6), "adsr": (130, 28, 94)}
GRID = (78, 70, 62)


def _text(panel, text, y, size, color):
    width = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, size, 1)[0][0]
    scale = size * min(1, (panel.shape[1] - 12) / max(1, width))
    cv2.putText(
        panel, text, (6, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA
    )


def _curve_caption(panel, caption, baseline, scale):
    """Overprint a small caption without clearing the board under it."""
    w = panel.shape[1]
    font = cv2.FONT_HERSHEY_SIMPLEX
    width = cv2.getTextSize(caption, font, scale, 1)[0][0]
    scale *= min(1, (w - 12) / max(1, width))
    at = (5, baseline)
    cv2.putText(panel, caption, at, font, scale, (246, 247, 248), 3, cv2.LINE_AA)
    cv2.putText(panel, caption, at, font, scale, (27, 22, 20), 1, cv2.LINE_AA)


def _curve_stroke(panel, points, color):
    # Blend into the source rather than replacing its ink pixels with an
    # opaque line. The pale halo also works over a dark occluding object.
    for thickness, tint, strength in ((3, (250, 249, 246), 0.44), (1, color, 0.90)):
        mask = np.zeros(panel.shape[:2], dtype=np.uint8)
        cv2.polylines(mask, [points], False, 255, thickness, cv2.LINE_AA)
        used = mask > 0
        opacity = mask[used, None] * (strength / 255)
        panel[used] = np.rint(panel[used] * (1 - opacity) + np.asarray(tint) * opacity)


def draw_curve_panel(panel, voice, kind, state, value, trace=None):
    """Overlay accepted crop-relative points without resynthesizing the shape."""
    h, w = panel.shape[:2]
    if h < 24 or w < 24:
        return
    if trace is not None:
        points = np.asarray(trace)
        if points.ndim == 2 and points.shape[1] == 2 and len(points) >= 2:
            points = np.rint(points * (w - 1, h - 1)).astype(np.int32)
            _curve_stroke(panel, points, TRACE[kind])
    label = "Wavetable" if kind == "wave" else "ADSR"
    detail = {"blank": "default", "ready": ""}.get(state, state)
    if trace is not None and state not in ("blank", "ready"):
        detail += " / held"
    _curve_caption(panel, f"V{voice + 1}  {label}   {detail}".rstrip(), 14, 0.48)
    if kind == "adsr" and value is not None and h >= 53:
        attack, decay, sustain, release = value
        _curve_caption(
            panel,
            f"A {attack * 1000:.0f}ms   D {decay * 1000:.0f}ms   S {sustain:.0%}   R {release * 1000:.0f}ms",
            h - 5,
            0.47,
        )


def _ink_label(panel, text, x, y, size=0.44):
    pos = (int(x), int(y))
    for color, thickness in [((30, 29, 26), 3), ((246, 244, 242), 1)]:
        cv2.putText(
            panel,
            text,
            pos,
            cv2.FONT_HERSHEY_SIMPLEX,
            size,
            color,
            thickness,
            cv2.LINE_AA,
        )


def draw_piano_roll(
    panel, voice, notes, state, phase, pitch_names, bends=(), note_label=None
):
    """Overlay the accepted note gates on the original ink at full lane scale."""
    h, w = panel.shape[:2]
    if h < 24 or w < 50:
        return
    sounding = set()
    pos = phase * 16 if phase is not None else None
    lane_colors = ((18, 117, 193), (188, 104, 34))
    onsets = {}
    for i, (start, duration, degree) in enumerate(notes):
        label = note_label(degree, start) if note_label else pitch_names[degree]
        curve = bends[i] if i < len(bends) else ()
        active = pos is not None and start <= pos < start + duration
        if active:
            if note_label and curve and any(curve):
                sounding.add(note_label(degree, start, curve, (pos - start) / duration))
            else:
                sounding.add(label)
        x = min(w - 1, round(start * w / 16))
        end = min(w - 1, max(x + 1, round((start + duration) * w / 16)))
        y = min(h - 1, round((14.5 - degree) * h / 15))
        color = (35, 190, 65) if active else lane_colors[voice]
        # Place the accepted bar beside its pitch center so thin original marks
        # and diagonal joins remain visible in the rectified camera image.
        y_bar = min(h - 1, y + 2)
        if curve and any(curve):
            points = np.column_stack(
                (
                    np.linspace(x, end, len(curve)),
                    np.clip(y_bar - np.asarray(curve) * h / 15, 0, h - 1),
                )
            )
            cv2.polylines(
                panel, [np.rint(points).astype(np.int32)], False, color, 2, cv2.LINE_AA
            )
        else:
            cv2.line(panel, (x, y_bar), (end, y_bar), color, 2, cv2.LINE_AA)
        cv2.line(panel, (x, max(0, y_bar - 3)), (x, y_bar), color, 2, cv2.LINE_AA)
        onsets.setdefault(x, []).append(label)
    last_right = -1
    for x, names in sorted(onsets.items()):
        text = "+".join(names)
        tw = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)[0][0]
        if x > last_right and x + tw < w:
            _ink_label(panel, text, x, h - 3, 0.36)
            last_right = x + tw + 3
    title = f"V{voice+1}   {len(notes)} notes"
    if phase is not None:
        title += "   " + (" + ".join(sorted(sounding)) or "rest")
    if state not in ("ready", "blank"):
        title += f"   {state}"
    _ink_label(panel, title, 4, 13)


def draw_drum_lane(panel, hits, state, glyphs):
    """Leave every drawn glyph visible alongside its interpreted instrument."""
    h, w = panel.shape[:2]
    if h < 24 or w < 50:
        return
    symbols = {"kick": "K", "snare": "S", "triangle": "T", "hat": "H"}
    if glyphs:
        for x, y, kind in glyphs:
            _ink_label(
                panel,
                symbols[kind],
                min(w - 10, round(x * (w - 1)) + 5),
                min(h - 2, max(12, round(y * (h - 1)) + 8)),
                0.38,
            )
    else:
        for start, kind in hits:
            row = ("kick", "snare", "triangle", "hat").index(kind)
            _ink_label(
                panel,
                symbols[kind],
                min(w - 11, round(start * w / 16)),
                h - 2 - row * 9,
                0.33,
            )
    _ink_label(panel, f"Drums   {len(hits)} hits   {state}", 4, 13)
