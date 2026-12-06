#!/bin/sh
# Download the library and the 49 MB brain from Hugging Face next to makima.mjs.
set -e
cd "$(dirname "$0")"
B=https://huggingface.co/Redhanuman/makima/resolve/main
curl -fL --retry 3 -o library.wasm "$B/kit/library.wasm"
curl -fL --retry 3 -o makima-v1.gguf "$B/makima-v1.gguf"
echo "Done. Start the brain:  llama-server -m makima-v1.gguf --port 8080 -c 4096"
echo "Then ask:              node makima.mjs \"How tall is the Saturn V?\""
