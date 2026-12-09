"""Save an operator-selected frame and deliver its path to the current T3 chat."""

from datetime import datetime
import os
from pathlib import Path
import shutil
import subprocess

import cv2


def share_frame(camera, processed, preview):
    root = Path(__file__).resolve().parent
    folder = (
        root / ".runtime" / "captures" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )
    folder.mkdir(parents=True)
    images = {"camera.jpg": camera, "preview.png": preview}
    if processed is not None:
        images["processed.png"] = processed
    for name, image in images.items():
        if not cv2.imwrite(str(folder / name), image):
            raise OSError(f"Could not save {name}")

    clipboard = shutil.which("wl-copy")
    if not clipboard and (root / ".runtime/usr/bin/wl-copy").exists():
        clipboard = str(root / ".runtime/usr/bin/wl-copy")
    copied = False
    if clipboard and os.getenv("WAYLAND_DISPLAY"):
        try:
            with (folder / "preview.png").open("rb") as png:
                # wl-copy forks an owner for the selection. Do not inherit output pipes.
                result = subprocess.run(
                    [clipboard, "--type", "image/png"],
                    stdin=png,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=3,
                )
                copied = result.returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            pass

    thread = os.getenv("T3CODE_THREAD_ID")
    cli = shutil.which("t3")
    if thread and cli:
        message = (
            "I shared this Whiteboard Synth frame. Inspect the saved images and "
            "tell me what the board reader sees.\n"
            + "\n".join(str(folder / name) for name in images)
        )
        result = subprocess.run(
            [cli, "thread", "send", thread, message],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if result.returncode == 0:
            return "Frame sent to chat"
        print(f"Chat delivery failed: {result.stderr.strip()}", flush=True)
    print(f"Capture saved at {folder}", flush=True)
    return (
        "Saved and copied - paste into chat"
        if copied
        else f"Saved in .runtime/captures/{folder.name}"
    )
