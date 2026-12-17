#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
app="$HOME/Library/Application Support/Com-Mute"
if [ "${1:-}" = "--remove" ]; then
    exec python3 native/install.py --remove
fi
./scripts/setup-model.sh
./scripts/setup-filter.sh
if [ ! -x "$app/venv/bin/python" ]; then
    python3 -m venv "$app/venv"
fi
"$app/venv/bin/python" -m pip install --disable-pip-version-check --only-binary=:all: -r native/requirements.txt
"$app/venv/bin/python" native/install.py
