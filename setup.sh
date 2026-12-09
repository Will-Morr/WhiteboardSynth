#!/usr/bin/env bash
# Bootstrap on the Ubuntu 24.04 amd64 performance laptop.
set -euo pipefail
cd "$(dirname "$0")"
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
if ! command -v scsynth >/dev/null && [[ ! -x .runtime/usr/bin/scsynth ]]; then
    mkdir -p .runtime/debs
    (
        cd .runtime/debs
        apt-get download supercollider-server libscsynth1t64 pipewire-jack
        for package in *.deb; do dpkg-deb -x "$package" ..; done
    )
fi
