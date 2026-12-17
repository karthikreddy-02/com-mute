#!/bin/sh
# Optional English speech model for whisper-cli. No audio leaves the device.
set -eu
cd "$(dirname "$0")/.."
command -v whisper-cli >/dev/null || { echo "Install whisper.cpp first." >&2; exit 1; }
mkdir -p native/models
cd native/models
file=ggml-base.en.bin
sha=a03779c86df3323075f5e796cb2ce5029f00ec8869eee3fdfb897afe36c6d002
url=https://huggingface.co/ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1
check() {
    printf '%s  %s\n' "$sha" "$1" | shasum -a 256 -c -
}
if [ -f "$file" ] && check "$file"; then exit 0; fi
temp=$(mktemp "./$file.XXXXXXXX")
trap 'rm -f "$temp"' EXIT
curl --proto '=https' --proto-redir '=https' -fLSs --retry 2 "$url/$file" -o "$temp"
check "$temp"
mv "$temp" "$file"
