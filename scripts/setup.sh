#!/usr/bin/env bash
# Install ffmpeg, create a virtualenv, install the package, and download Kokoro.
set -euo pipefail
cd "$(dirname "$0")/.."

python3 - << 'PY'
import sys

if sys.version_info < (3, 10) or sys.version_info >= (3, 13):
    found = sys.version.split()[0]
    sys.stderr.write(
        "error: audio-overview needs Python 3.10, 3.11, or 3.12 "
        f"(this interpreter is {found}). "
        "Python 3.13 removes the audioop module that audio encoding imports.\n"
    )
    raise SystemExit(1)
PY

if command -v apt-get >/dev/null 2>&1; then
  if [[ "$(id -u)" -ne 0 ]] && command -v sudo >/dev/null 2>&1; then
    sudo apt-get update
    sudo apt-get install -y ffmpeg espeak-ng python3-venv
  else
    apt-get update
    apt-get install -y ffmpeg espeak-ng python3-venv
  fi
fi

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "error: ffmpeg was not found on PATH. Install ffmpeg, then run scripts/setup.sh again." >&2
  echo "Debian or Ubuntu: sudo apt install ffmpeg" >&2
  exit 1
fi

python3 -m venv .venv
# shellcheck disable=SC1091
. .venv/bin/activate
python -m pip install -U pip
python -m pip install -e ".[kokoro]"
audio-overview download-models

cat << 'EOF'
Ready. From this environment:
  source .venv/bin/activate
  audio-overview samples/paper-boat-workshop.md \
    -o episode.mp3 --backend fake \
    --replay samples/paper-boat-workshop.script.jsonl
EOF
