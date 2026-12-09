"""Pitch mapping shared by the whiteboard's audio engine and preview."""

import math


def _scale_pitch(degree, scale):
    row = math.floor(degree)

    def semitones(index):
        octave, offset = divmod(index, len(scale))
        return 12 * octave + scale[offset]

    low = semitones(row)
    return low + (degree - row) * (semitones(row + 1) - low)


def bend_midi(degree, offset, scale):
    """Return a scale-degree bend as a signed, interpolated semitone offset."""
    return _scale_pitch(degree + offset, scale) - _scale_pitch(degree, scale)


def _chord_classes(pitch_class, scale, root):
    intervals = tuple(scale)
    relative = (pitch_class - root) % 12
    nearest = min(
        range(len(intervals)),
        key=lambda i: abs((intervals[i] - relative + 6) % 12 - 6),
    )
    bass = root + intervals[nearest]
    if len(intervals) == 7:
        # Stack diatonic thirds, including modal and diminished triads.
        return tuple(
            (root + _scale_pitch(nearest + n, intervals)) % 12 for n in (0, 2, 4)
        )
    # For pentatonic/chromatic sets, pick the in-scale third and fifth
    # closest to the conventional intervals instead of stacking degrees.
    others = tuple(
        sorted({(step - intervals[nearest]) % 12 for step in intervals} - {0})
    )
    if not others:
        return (bass % 12,)
    third = min(others, key=lambda interval: abs(interval - 4))
    fifth = min(others, key=lambda interval: (interval == third, abs(interval - 7)))
    return ((bass % 12), ((bass + third) % 12), ((bass + fifth) % 12))


def note_midi(degree, onset, scale, root, progression=()):
    """Map a degree to MIDI; onset is in 0..16 loop units.

    Chord markers are (normalized phase, pitch class) and wrap around the
    loop. A chord fits each new gate to its nearest available triad tone.
    For a held contour, keep this gate pitch and add `bend_midi` offsets.
    """
    pitch = root + _scale_pitch(degree, scale)
    if not progression:
        return pitch
    phase = (onset / 16.0) % 1.0
    _, chord = min(progression, key=lambda marker: (phase - marker[0] + 1e-12) % 1.0)
    octave = math.floor(pitch / 12)
    chord_classes = _chord_classes(chord, scale, root)
    choices = (
        12 * register + pitch_class
        for register in (octave - 1, octave, octave + 1)
        for pitch_class in chord_classes
    )
    return min(choices, key=lambda choice: (abs(choice - pitch), choice))
