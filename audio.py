"""SuperCollider audio engine and a continuous, four-beat transport."""

from __future__ import annotations

from concurrent.futures import InvalidStateError
from dataclasses import dataclass
import math
import os
from pathlib import Path
import socket
import threading
import time

import numpy as np

from supriya import Envelope, Server, SynthDefBuilder, ugens

from harmony import bend_midi, note_midi

WAVE_SIZE = 256
STEPS = 16
MAX_EVENT_LATENESS = 0.075
DEFAULT_WAVE = tuple(
    math.sin(math.tau * index / WAVE_SIZE) for index in range(WAVE_SIZE)
)
DEFAULT_ADSR = (0.01, 0.12, 0.65, 0.18)
DRUMS = ("kick", "snare", "triangle", "hat")
BEND_SAMPLES = 64
FLAT_BEND = (0.0,) * BEND_SAMPLES


def _note_synthdef():
    with SynthDefBuilder(
        frequency=440.0,
        waveform=0.0,
        hold=0.2,
        attack=DEFAULT_ADSR[0],
        decay=DEFAULT_ADSR[1],
        sustain=DEFAULT_ADSR[2],
        release=DEFAULT_ADSR[3],
        pan=0.0,
        bend=FLAT_BEND,
    ) as builder:
        pitch = ugens.EnvGen.ar(
            envelope=Envelope(
                amplitudes=tuple(builder["bend"]),
                durations=(1 / (BEND_SAMPLES - 1),) * (BEND_SAMPLES - 1),
            ),
            time_scale=builder["hold"],
        )
        ratio = (69.0 + pitch).midi_to_hz() / 440.0
        phase = ugens.Phasor.ar(
            rate=builder["frequency"] * ratio * WAVE_SIZE * ugens.SampleDur.ir(),
            stop=WAVE_SIZE,
        )
        wave = ugens.BufRd.ar(buffer_id=builder["waveform"], phase=phase)
        gate = ugens.Trig1.kr(source=1.0, duration=builder["hold"])
        env = ugens.EnvGen.ar(
            envelope=Envelope.adsr(
                attack_time=builder["attack"],
                decay_time=builder["decay"],
                sustain=builder["sustain"],
                release_time=builder["release"],
            ),
            gate=gate,
            done_action=2,
        )
        channels = ugens.Pan2.ar(
            source=ugens.LeakDC.ar(source=wave) * env,
            position=builder["pan"],
            level=0.20,
        )
        ugens.Out.ar(bus=0, source=channels)
    return builder.build(name="whiteboard_note")


def _percussion_envelope(attack, decay, *, done=0):
    return ugens.EnvGen.ar(
        envelope=Envelope.percussive(attack_time=attack, release_time=decay),
        done_action=done,
    )


def _drum_synthdefs():
    definitions = {}
    for instrument in DRUMS:
        with SynthDefBuilder() as builder:
            pan = 0.0
            if instrument == "kick":
                sweep = _percussion_envelope(0.001, 0.055)
                click = ugens.HPF.ar(source=ugens.WhiteNoise.ar(), frequency=2400)
                source = 0.41 * ugens.SinOsc.ar(frequency=51 + 110 * sweep)
                source += (
                    0.13
                    * ugens.SinOsc.ar(frequency=102 + 130 * sweep)
                    * (0.55 + 0.45 * _percussion_envelope(0.002, 0.23))
                )
                source += 0.064 * click * _percussion_envelope(0.001, 0.010)
                decay = 0.41
            elif instrument == "snare":
                shell = ugens.SinOsc.ar(frequency=184) + 0.38 * ugens.SinOsc.ar(
                    frequency=329
                )
                wire = ugens.BPF.ar(
                    source=ugens.WhiteNoise.ar(),
                    frequency=2100,
                    reciprocal_of_q=1.3,
                )
                source = 1.6 * (
                    0.16 * shell * _percussion_envelope(0.001, 0.07) + 0.37 * wire
                )
                decay = 0.20
            elif instrument == "triangle":
                # Inharmonic partials and a longer tail approximate a struck metal triangle.
                source = (
                    0.11 * ugens.SinOsc.ar(frequency=2027)
                    + 0.071 * ugens.SinOsc.ar(frequency=2911)
                    + 0.038 * ugens.SinOsc.ar(frequency=4293)
                    + 0.03
                    * ugens.SinOsc.ar(frequency=6179)
                    * _percussion_envelope(0.001, 0.14)
                )
                decay, pan = 0.78, 0.23
            else:
                sizzle = ugens.HPF.ar(source=ugens.WhiteNoise.ar(), frequency=7000)
                source = 0.24 * sizzle
                decay, pan = 0.085, -0.32
            signal = source * _percussion_envelope(0.002, decay, done=2)
            ugens.Out.ar(bus=0, source=ugens.Pan2.ar(source=signal, position=pan))
        definitions[instrument] = builder.build(name=f"whiteboard_{instrument}")
    return definitions


def _server_port():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _boot(server):
    """Prefer the optional repo-local SuperCollider runtime when installed."""
    runtime = Path(__file__).resolve().parent / ".runtime" / "usr"
    executable = runtime / "bin" / "scsynth"
    env = {}
    options = dict(
        port=_server_port(),
        input_bus_channel_count=0,
        output_bus_channel_count=2,
        load_synthdefs=False,
    )
    # scsynth alone does not set the JACK defaults that the SuperCollider IDE sets.
    if "SC_JACK_DEFAULT_OUTPUTS" not in os.environ:
        env["SC_JACK_DEFAULT_OUTPUTS"] = "system"
    if "PIPEWIRE_PROPS" not in os.environ:
        env["PIPEWIRE_PROPS"] = "{ jack.default-as-system = true }"
    if executable.is_file():
        lib = runtime / "lib"
        paths = [str(path) for path in lib.glob("*/pipewire-0.3/jack")]
        paths.append(str(lib))
        if current := os.environ.get("LD_LIBRARY_PATH"):
            paths.append(current)
        env["LD_LIBRARY_PATH"] = os.pathsep.join(paths)
        options.update(
            executable=str(executable),
            ugen_plugins_path=str(lib / "SuperCollider" / "plugins"),
        )
    old_env = {key: os.environ.get(key) for key in env}
    os.environ.update(env)
    try:
        server.boot(**options)
    finally:
        for key, old_value in old_env.items():
            if old_value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old_value


def _quit(server):
    try:
        server.quit()
    except InvalidStateError:
        # A terminal interrupt may hit scsynth too. Supriya can already be
        # shutting it down in the lifecycle thread while it still says ONLINE.
        server.exit_future.result()


@dataclass(frozen=True)
class _Clock:
    timestamp: float
    position: float
    period: float
    scale: tuple
    root: int
    progression: tuple = ()

    def position_at(self, timestamp):
        return self.position + (timestamp - self.timestamp) / self.period

    def time_at(self, position):
        return self.timestamp + (position - self.position) * self.period


def _occurrences(events, clock, cursor, position, now):
    """Find occurrences in (cursor, position] and the next monotonic deadline."""
    cycle = max(0, int(position / STEPS))
    # The preceding cycle can contain a hit just before wraparound. Older
    # events are never replayed after a suspension or transport stall.
    recent = now - min(MAX_EVENT_LATENESS, STEPS * clock.period)
    due = {}
    next_deadline = math.inf
    for event, published in events.items():
        offset = event[0]
        current = cycle * STEPS + offset
        for onset in ((cycle - 1) * STEPS + offset, current):
            if onset < 0 or not cursor < onset <= position:
                continue
            deadline = clock.time_at(onset)
            if recent < deadline and published <= deadline:
                due.setdefault(onset, []).append(event)
        next_onset = current if position < current else (cycle + 1) * STEPS + offset
        next_deadline = min(next_deadline, clock.time_at(next_onset))
    return sorted(due.items()), next_deadline


class Engine:
    """Run two polyphonic pitched voices and four drum voices on one transport."""

    def __init__(self, bpm, scale, root):
        self._controls = self._validated_controls(bpm, scale, root)
        self._progression = ()
        self._voices = [
            {"sequence": (), "bends": (), "wave": DEFAULT_WAVE, "adsr": DEFAULT_ADSR}
            for _ in range(2)
        ]
        self._drums = ()
        self._event_times = {}
        self._bends = {}
        self._pending_waves = set()
        self._stop = threading.Event()
        self._changed = threading.Condition()
        self._server = None
        self._thread = None
        self._clock = None
        self._prior_clocks = []

    @staticmethod
    def _validated_controls(bpm, scale, root):
        scale = tuple(scale)
        if not math.isfinite(bpm) or bpm <= 0 or not scale:
            raise ValueError(
                "The transport requires a positive BPM and a non-empty scale"
            )
        return (15.0 / bpm, scale, root)

    def set_controls(self, bpm, scale, root):
        """Set live controls without restarting or jumping the four-beat loop."""
        controls = self._validated_controls(bpm, scale, root)
        with self._changed:
            if controls == self._controls:
                return
            self._controls = controls
            self._refresh_clock()

    def set_progression(self, progression):
        """Set the chord roots as (normalized loop position, MIDI pitch class)."""
        markers = {}
        for onset, pitch_class in progression:
            if not 0 <= onset < 1 or pitch_class not in range(12):
                raise ValueError(
                    "Chord markers require phase in [0, 1) and pitch class 0..11"
                )
            markers[float(onset)] = int(pitch_class)
        markers = tuple(sorted(markers.items()))
        with self._changed:
            if markers != self._progression:
                self._progression = markers
                self._refresh_clock()

    def _refresh_clock(self):
        if self._clock is not None:
            now = time.monotonic()
            position = self._clock.position_at(now)
            # Keep the rate/pitch for deadlines crossed before this edit
            # even if the audio thread hasn't dispatched those notes yet.
            self._prior_clocks.append((position, self._clock))
            self._clock = _Clock(now, position, *self._controls, self._progression)
        self._changed.notify()

    @property
    def phase(self):
        """Current fractional position in the four-beat loop, in [0, 1)."""
        with self._changed:
            if self._clock is None:
                return 0.0
            position = self._clock.position_at(time.monotonic())
        return (position % STEPS) / STEPS

    @property
    def step(self):
        return int(self.phase * STEPS)

    def start(self):
        if self._server is not None:
            return
        server = Server()
        try:
            _boot(server)
            synthdef = _note_synthdef()
            server.add_synthdefs(synthdef)
            drums = _drum_synthdefs()
            for definition in drums.values():
                server.add_synthdefs(definition)
            buffers = [
                server.add_buffer(frame_count=WAVE_SIZE, channel_count=1)
                for _ in self._voices
            ]
            server.sync()
            with self._changed:
                for voice, buffer in zip(self._voices, buffers):
                    server.set_buffer_range(buffer, 0, voice["wave"])
                self._pending_waves.clear()
            server.sync()
        except BaseException:
            _quit(server)
            raise
        self._server = server
        self._stop.clear()
        with self._changed:
            self._clock = _Clock(
                time.monotonic(), 0.0, *self._controls, self._progression
            )
        self._thread = threading.Thread(
            target=self._play,
            args=(server, synthdef, buffers, drums),
            daemon=True,
            name="whiteboard-transport",
        )
        self._thread.start()

    def update(self, voice, kind, value):
        """Publish an immutable recognition result without blocking on the audio server."""
        if voice not in (0, 1) or kind not in {"sequence", "wave", "adsr"}:
            raise ValueError("Expected a voice 0/1 and sequence, wave or adsr")
        if kind == "sequence":
            self.update_sequence(voice, value)
            return
        values = tuple(value)
        if kind == "wave" and len(values) != WAVE_SIZE:
            raise ValueError(f"A wavetable must contain {WAVE_SIZE} samples")
        if kind == "adsr" and len(values) != 4:
            raise ValueError("ADSR must contain attack, decay, sustain and release")
        with self._changed:
            if self._voices[voice][kind] != values:
                self._voices[voice][kind] = values
                if kind == "wave":
                    self._pending_waves.add(voice)
                self._changed.notify()

    def update_sequence(self, voice, notes, bends=None):
        """Publish notes and their pitch contours together. None is flat."""
        if voice not in (0, 1):
            raise ValueError("Expected voice 0 or 1")
        notes = tuple(tuple(note) for note in notes)
        for onset, duration, degree in notes:
            if not (
                0 <= onset < STEPS and math.isfinite(duration) and math.isfinite(degree)
            ):
                raise ValueError(
                    "Notes require onset in [0, 16), finite duration and degree"
                )
        if bends is None:
            bends = (FLAT_BEND,) * len(notes)
        else:
            bends = tuple(FLAT_BEND if bend is None else tuple(bend) for bend in bends)
            if len(bends) != len(notes) or any(
                len(bend) not in (8, BEND_SAMPLES) or not all(map(math.isfinite, bend))
                for bend in bends
            ):
                raise ValueError("Supply 8 or 64 finite bend offsets per note")
            bends = tuple(
                (
                    bend
                    if len(bend) == BEND_SAMPLES
                    else tuple(
                        np.interp(
                            np.linspace(0, len(bend) - 1, BEND_SAMPLES),
                            range(len(bend)),
                            bend,
                        )
                    )
                )
                for bend in bends
            )
        with self._changed:
            state = self._voices[voice]
            if notes != state["sequence"] or bends != state["bends"]:
                state["sequence"], state["bends"] = notes, bends
                self._rebuild_schedule()
                self._changed.notify()

    def update_drums(self, events):
        """Replace the drum pattern with (fractional onset, instrument) hits."""
        pattern = set()
        for onset, instrument in events:
            if not 0 <= onset < STEPS or instrument not in DRUMS:
                raise ValueError(
                    f"Unknown drum onset or instrument: {(onset, instrument)!r}"
                )
            pattern.add((onset, instrument))
        pattern = tuple(sorted(pattern))
        with self._changed:
            if pattern != self._drums:
                self._drums = pattern
                self._rebuild_schedule()
                self._changed.notify()

    def _rebuild_schedule(self):
        # Preserve when unchanged events were published. Added or moved events
        # are never played retroactively, even if the transport is between waits.
        published = time.monotonic()
        self._bends = {
            (onset, voice, duration, degree): bend
            for voice, state in enumerate(self._voices)
            for (onset, duration, degree), bend in zip(
                state["sequence"], state["bends"]
            )
            if duration > 0
        }
        events = list(self._bends)
        events.extend((onset, 2, instrument, None) for onset, instrument in self._drums)
        self._event_times = {
            event: self._event_times.get(event, published) for event in events
        }

    def _due_events(self, cursor, now):
        # The cursor is in musical time, so every onset belongs to exactly
        # one segment even across multiple changes between two audio wakeups.
        clock = self._clock
        position = clock.position_at(now)
        due = []
        for end, prior in self._prior_clocks:
            if cursor < end:
                hits, _ = _occurrences(self._event_times, prior, cursor, end, now)
                due.extend((prior, events) for _, events in hits)
                cursor = end
        self._prior_clocks.clear()
        hits, deadline = _occurrences(self._event_times, clock, cursor, position, now)
        due.extend((clock, events) for _, events in hits)
        return due, deadline, position

    def _play(self, server, synthdef, buffers, drums):
        cursor = -math.inf
        while True:
            with self._changed:
                if self._stop.is_set():
                    return
                now = time.monotonic()
                due, deadline, cursor = self._due_events(cursor, now)
                if not due and not self._pending_waves:
                    remaining = deadline - time.monotonic()
                    if remaining > 0:
                        self._changed.wait(None if math.isinf(deadline) else remaining)
                    continue
                waves = {
                    voice: self._voices[voice]["wave"] for voice in self._pending_waves
                }
                self._pending_waves.clear()
                envelopes = [voice["adsr"] for voice in self._voices]
                bends = self._bends
            if waves:
                with server.at():
                    for voice, wave in waves.items():
                        server.set_buffer_range(buffers[voice], 0, wave)
            for clock, events in due:
                with server.at():
                    for event in events:
                        onset, voice, duration, degree = event
                        if voice == 2:
                            server.add_synth(drums[duration])
                            continue
                        attack, decay, sustain, release = envelopes[voice]
                        midi = note_midi(
                            degree, onset, clock.scale, clock.root, clock.progression
                        )
                        bend = bends[event]
                        pitch_controls = {}
                        if any(bend):
                            pitch_controls["bend"] = tuple(
                                bend_midi(degree, offset, clock.scale)
                                for offset in bend
                            )
                        server.add_synth(
                            synthdef,
                            waveform=float(buffers[voice]),
                            frequency=440.0 * 2 ** ((midi - 69) / 12),
                            hold=duration * clock.period,
                            attack=max(0.001, attack),
                            decay=max(0.001, decay),
                            sustain=min(1.0, max(0.0, sustain)),
                            release=max(0.002, release),
                            pan=(-0.3, 0.3)[voice],
                            **pitch_controls,
                        )

    def close(self):
        with self._changed:
            self._stop.set()
            self._clock = None
            self._prior_clocks.clear()
            self._changed.notify()
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        server, self._server = self._server, None
        if server is not None:
            _quit(server)
