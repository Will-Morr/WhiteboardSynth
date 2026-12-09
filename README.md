# Whiteboard Synth

Run `./play` on the performance laptop. It returns immediately and runs the instrument as a background user service. Use `./play status`, `./play stop`, or `./play restart` to manage it. It opens the Basler acA2040-35gc, starts a private SuperCollider server, and shows the camera above the processed board in a resizable window. The two melodic voices and percussion share a continuous four-beat loop. Raise the output volume on the laptop to hear them. Press **Q** in the preview to quit.

```sh
./play --demo                          # hear and see a pre-drawn example
./play --bpm 105 --scale minor --root 50  # D minor, 105 BPM
./play --silent                       # camera and recognition only
```

## Tape and draw

The performance board has three full-width lanes above two rows of controls. Use blue tape between the rows and columns. Keep each handwritten label near the top-left edge of its cell.

```text
┌─────────────────────────────────────────────┐
│ Seq 1                                       │
├─────────────────────────────────────────────┤
│ Seq 2                                       │
├─────────────────────────────────────────────┤
│ Drums                                       │
├──────────────┬───────────────┬──────────────┤
│ Wave 1       │ Wave 2        │ BPM          │
├──────────────┼───────────────┼──────────────┤
│ ADSR 1       │ ADSR 2        │ Scale        │
└──────────────┴───────────────┴──────────────┘
```

The earlier layout with a 10% header and two rows of sequencer, wave and ADSR panels also works, including its optional full-width percussion footer.

The names above identify the sections. Put physical labels outside the reading areas. Use dark marker, leave a finger-width margin inside each panel, and draw against the plain white background.

- **Sequencer.** Draw horizontal strokes. The left endpoint starts the note, the right endpoint releases it, and height sets pitch. The whole width is the loop. Horizontal timing follows the ink, and height selects one of 15 scale degrees with the lowest pitch at the bottom. Stack separate strokes at different heights to play a chord. Slope or curve a stroke to bend that note during its gate. The left edge sets the starting pitch. A stroke must move at least one scale degree up or down from its start to trigger a bend. Once it does, the whole curve plays, including smaller movements. The processed board overlays accepted note gates on the original ink and shows pitches under a continuous playhead. Leave gaps between separate notes at the same pitch. Erase the sequencer to silence that voice.
- **Wavetable.** Draw one continuous cycle from left to right. The vertical midpoint is zero. A larger vertical excursion makes a louder waveform. Erase it to restore a sine wave.
- **ADSR.** Start near the bottom, climb to a peak, descend to a level shelf, then slope back to the bottom. Horizontal distances set attack, decay, and release times. The shelf height sets sustain level. The sequencer line determines how long the gate stays open. The overlay traces accepted ink at its board coordinates. The numeric ADSR values are the four-parameter fit sent to the synth. Erase the envelope to restore the default.
- **Percussion.** Draw a hollow circle for kick, an X for snare, an outline triangle for triangle, or a small filled dot for hi-hat. Place each symbol wherever the hit should land in the loop. For simultaneous hits, stack separate symbols at the same horizontal position. The processed view marks accepted hits and shows the continuous playhead. Erase the strip to silence the drums.
- **Scale and BPM.** Write a tempo from 20 to 400 in the BPM cell, and a tonic and mode such as `C Mix` or `D minor` in the scale cell. The reader confirms each cell on two camera observations before applying it. Tempo changes preserve loop phase, and scale changes apply to subsequent notes on both voices. Erased, covered or unrecognized text holds the last confirmed setting. The `--bpm`, `--root` and `--scale` flags supply startup settings. A new tonic stays in the starting root’s octave. To draw a chord progression, space root letters from left to right in the scale cell and connect them with guide lines. The first chord starts the loop. Later letters change the chord at their horizontal positions. New notes on both voices use the nearest chord tone in the last confirmed scale. A held note finishes its own pitch curve. Write a tonic and mode again to return to ordinary scale playback.

## Live calibration

Frame the whole taped perimeter, ideally centered and filling most of the camera image. Keep the camera fixed once the green outline locks. Each section holds its last accepted value while a musician obscures it or a drawing is incomplete. Check the panel status and blue decoded note overlays to see what the synth is playing.

| Key | Action |
| --- | --- |
| C | Click top left, top right, bottom right, then bottom left of the board in the camera view. Use this if the tape layout differs or automatic lock misses. |
| 1–6 | Set a panel's reading area by clicking two opposite corners **inside the tape** on the rectified view. The order is sequencer, wavetable, ADSR for voice 1, then voice 2. This also excludes handwritten labels. |
| P | Click two opposite interior corners of the percussion strip in the lower view to set it manually. |
| B / K | Set the BPM / scale reading area on the lower feed. Include the heading and value inside the cell. |
| R | Discard saved camera corners and search again. |
| V | Rotate the camera image 180° and search again. The live default matches this rig's inverted mount. Pass `--rotation 0` for an upright camera. |
| S | Save the current frame to `.runtime/camera.jpg` and the rectified board to `.runtime/board.jpg` when locked. |
| Q / Esc | Close the camera and audio server. |

Manual calibration saves in `.whiteboard-corners.json` and reloads for matching frame size and rotation. Demo mode uses separate, temporary calibration.

Click **Share frame** to save the displayed camera frame, processed overlay (when locked), and stacked preview under `.runtime/captures`. When launched from this T3 chat, the button sends this chat a message with the capture paths. A Wayland clipboard copy is also available with `wl-copy` installed.

Significant frames are saved automatically under `logs/frames/live/<session>/`. A board lock or realignment, an accepted musical edit, or a panel becoming blocked or clear triggers a capture. Related changes within one second share a capture. Each folder holds a camera image, a board image when available, and `events.json` with the decoded settings and loop phase. Console output goes to `.runtime/live.log`. Manual shares are stored separately.

## Setup

This checkout has a repo-local Python environment and SuperCollider runtime. To rebuild on Ubuntu 24.04 amd64 with desktop PipeWire running, execute `./setup.sh`. It installs the Python packages into `.venv` and extracts Ubuntu's SuperCollider server, UGens, and PipeWire JACK library under `.runtime` if a system scsynth is unavailable. The synth definition runs on scsynth. Supriya sends its buffers, notes and envelope controls over local OSC.

The Basler capture path comes from ScanMaxxxing's acA2040-35gc pypylon example and full-frame driver settings. Defaults are 192.168.31.8, 2048 × 1536 BayerRG8, 15 FPS, 5 ms exposure and continuous gain capped at 24 dB. Keep the camera Ethernet interface on the same subnet. Packet size defaults to 1500 for ordinary Ethernet. On the rig's jumbo-frame link, `--packet-size 8192` selects the ScanMaxxxing setting. Use `--exposure 10000` if the board is dim.

Run the recognition checks with `.venv/bin/python -m unittest discover -v`. For a short end-to-end run, use `./play --demo --headless --seconds 5`.
