"""Continuous transport tests without touching speakers or the live SuperCollider."""

from contextlib import contextmanager
import math
import queue
import threading
import time
import unittest
from unittest.mock import patch

from audio import Engine, _Clock, _occurrences
from harmony import bend_midi, note_midi


class CaptureServer:
    def __init__(self):
        self.bundles = queue.Queue()

    @contextmanager
    def at(self):
        start = time.monotonic()
        self.current = []
        yield
        self.bundles.put((start, self.current))

    def add_synth(self, definition, **controls):
        self.current.append((definition, controls))


class TestContinuousTransport(unittest.TestCase):
    def test_harmony_wraps_and_bend_follows_uneven_scale_intervals(self):
        major = (0, 2, 4, 5, 7, 9, 11)
        progression = ((0.25, 0), (0.75, 7))
        self.assertEqual(note_midi(2, 0, major, 60, progression), 62)
        self.assertEqual(note_midi(2, 4, major, 60, progression), 64)
        self.assertEqual(note_midi(2, 12, major, 60, progression), 62)
        self.assertEqual(note_midi(2.5, 4, major, 60), 64.5)
        self.assertEqual(note_midi(-0.5, 4, major, 60), 59.5)
        self.assertEqual(bend_midi(2, 0.5, major), 0.5)
        self.assertEqual(bend_midi(2, -0.5, major), -1)

    def test_bent_voice_sends_one_continuous_envelope_and_legacy_voice_is_flat(self):
        major = (0, 2, 4, 5, 7, 9, 11)
        engine = Engine(120, major, 60)
        engine.set_progression(((0.0, 7), (0.1, 0)))
        engine.update_sequence(
            0, ((0.0, 2.5, 2),), ((0, 0.25, 0.5, 1, 0.5, 0, -0.5, -1),)
        )
        engine.update(1, "sequence", ((0.0, 2.5, 2),))
        server = CaptureServer()
        engine._clock = _Clock(
            time.monotonic(), 0, *engine._controls, engine._progression
        )
        engine._thread = threading.Thread(
            target=engine._play, args=(server, "note", [0, 1], {}), daemon=True
        )
        engine._thread.start()
        try:
            _, bundle = server.bundles.get(timeout=1)
            bent, flat = (controls for _, controls in bundle)
            self.assertAlmostEqual(bent["frequency"], 293.6647679)
            self.assertEqual(flat["frequency"], bent["frequency"])
            self.assertEqual(len(bent["bend"]), 64)
            self.assertEqual(bent["bend"][::9], (0, 0.25, 0.5, 1, 0.5, 0, -1, -2))
            self.assertNotIn("bend", flat)
        finally:
            engine.close()

    def test_fractional_hits_chord_and_drums_share_deadline(self):
        engine = Engine(120, (0, 2, 4, 5, 7, 9, 11), 60)
        engine.update(0, "sequence", ((0.75, 1.25, 0), (0.75, 1.0, 2)))
        engine.update_drums(((0.75, "kick"), (0.75, "snare"), (0.91, "kick")))
        server = CaptureServer()
        engine._clock = _Clock(time.monotonic(), 0, *engine._controls)
        engine._thread = threading.Thread(
            target=engine._play,
            args=(server, "note", [0, 1], {"kick": "kick", "snare": "snare"}),
            daemon=True,
        )
        engine._thread.start()
        try:
            first_time, first = server.bundles.get(timeout=1)
            # Retaining a fired hit across live updates must not replay it.
            engine.update_drums(
                ((0.5, "snare"), (0.75, "kick"), (0.91, "kick"), (1.75, "snare"))
            )
            second_time, second = server.bundles.get(timeout=1)
            _, third = server.bundles.get(timeout=1)
            self.assertEqual([name for name, _ in first].count("note"), 2)
            self.assertEqual({name for name, _ in first}, {"note", "kick", "snare"})
            self.assertAlmostEqual(first[0][1]["hold"], 0.15625)
            self.assertEqual(second, [("kick", {})])
            self.assertEqual(third, [("snare", {})])
            self.assertGreater(second_time, first_time)
            self.assertTrue(0 <= engine.phase < 1)
        finally:
            engine.close()

    def test_lateness_wrap_and_edit_watermark(self):
        before_wrap = (15.99, 2, "kick", None)
        wrap = (0, 2, "hat", None)
        events = {before_wrap: 0, wrap: 0}
        clock = _Clock(100, 0, 0.125, (0,), 60)
        due, deadline = _occurrences(
            events, clock, -math.inf, clock.position_at(102.001), 102.001
        )
        self.assertEqual([items for _, items in due], [[before_wrap], [wrap]])
        self.assertAlmostEqual(deadline, 103.99875)
        events[wrap] = 102.0005  # inserted after its nominal deadline
        due, _ = _occurrences(events, clock, 15.99, clock.position_at(102.001), 102.001)
        self.assertEqual(due, [])
        due, deadline = _occurrences(
            events,
            clock,
            clock.position_at(102.001),
            clock.position_at(260.25),
            260.25,
        )
        self.assertEqual(due, [])
        self.assertAlmostEqual(deadline, 261.99875)

    def test_close_fractional_hits_keep_separate_deadlines(self):
        earlier = (0.75, 2, "kick", None)
        later = (0.91, 2, "kick", None)
        clock = _Clock(100, 0, 0.125, (0,), 60)
        due, _ = _occurrences(
            {earlier: 0, later: 0}, clock, 0, clock.position_at(100.12), 100.12
        )
        self.assertEqual([hits for _, hits in due], [[earlier], [later]])
        self.assertAlmostEqual(
            clock.time_at(due[1][0]) - clock.time_at(due[0][0]), 0.02
        )

    def test_live_controls_preserve_phase_and_reschedule_pending_hits(self):
        engine = Engine(120, (0, 2, 4), 60)
        engine._clock = _Clock(100, 0, *engine._controls)
        with patch("audio.time.monotonic", return_value=100.1):
            engine.update(0, "sequence", ((3, 1, 1), (4, 1, 1), (8, 1, 1)))
        with patch("audio.time.monotonic", return_value=100.375):
            before = engine.phase
            engine.set_controls(240, (0, 3, 7), 65)
            self.assertEqual(before, engine.phase)
            self.assertEqual(engine.step, 3)
        with patch("audio.time.monotonic", return_value=100.39):
            before = engine.phase
            engine.set_controls(360, (0, 3, 5), 69)
            self.assertEqual(before, engine.phase)

        # The old hit lands exactly at the first retiming boundary. The
        # next hit is due only on the third clock, earlier than on either old clock.
        due, deadline, cursor = engine._due_events(2.5, 100.425)
        self.assertEqual([events[0][0] for _, events in due], [3, 4])
        self.assertEqual(
            [(clock.period, clock.root) for clock, _ in due],
            [(0.125, 60), (1 / 24, 69)],
        )
        self.assertEqual([clock.scale for clock, _ in due], [(0, 2, 4), (0, 3, 5)])
        self.assertAlmostEqual(deadline, 100.39 + (8 - 3.24) / 24)
        due, _, _ = engine._due_events(cursor, 100.426)
        self.assertEqual(due, [])


if __name__ == "__main__":
    unittest.main()
