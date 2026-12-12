#!/bin/sh
set -eu
cd "$(dirname "$0")/../extension/models"
file=redimnet_b2_vox2.onnx
sha=a7586b34c8db1bbf32c64efc2b269be54f66787e50320c4472614bbe95218a81
url=https://huggingface.co/OpenVoiceOS/redimnet-b2-vox2-onnx/resolve/5127cc45350579cafea037f82634c2be04ca712d
check() {
    printf '%s  %s\n' "$sha" "$1" | shasum -a 256 -c -
}
if [ -f "$file" ] && check "$file"; then exit 0; fi
temp=$(mktemp "./$file.XXXXXXXX")
trap 'rm -f "$temp"' EXIT
curl --proto '=https' -fLSs --retry 2 "$url/$file" -o "$temp"
check "$temp"
mv "$temp" "$file"
