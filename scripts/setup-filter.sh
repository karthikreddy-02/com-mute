#!/bin/sh
# Download data files only. Never run code from the model repository.
set -eu
cd "$(dirname "$0")/.."
mkdir -p native/models
cd native/models
base=https://huggingface.co/arbazsiddiqui/voxlock/resolve/1df3074af3359070ec1c08d9627f3a28d711b9b9/onnx/v2
fetch_model() {
    name="$1"
    sha="$2"
    if [ -f "$name" ] && printf '%s  %s\n' "$sha" "$name" | shasum -a 256 -c -; then return; fi
    temp=$(mktemp "./$name.XXXXXXXX")
    trap 'rm -f "$temp"' EXIT
    curl --proto '=https' --proto-redir '=https' -fLSs --retry 2 "$base/$name" -o "$temp"
    printf '%s  %s\n' "$sha" "$temp" | shasum -a 256 -c -
    mv "$temp" "$name"
    trap - EXIT
}
fetch_model enroll.onnx 81f305c9b7a32f13d1401f53bb4c6301826a607c9e807e60912f36ef1b9fae29
fetch_model chunk_int8.onnx c50ffdc8d723fd4f91cb08889f3d0143491f95967b705f35c444a0b4afe88172
