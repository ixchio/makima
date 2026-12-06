#!/bin/sh
# Download what the page needs that is not kept in git: the brain (4 pieces), the library, the engine and pdf.js.
# They come from the demo Space on Hugging Face. Then serve this folder with any static web server.
set -e
cd "$(dirname "$0")"
B=https://huggingface.co/spaces/Redhanuman/makima/resolve/main
for f in makima-v1-0.wasm makima-v1-1.wasm makima-v1-2.wasm makima-v1-3.wasm library.wasm esm/index.js \
         engine/wllama.wasm engine/wllama-compat.wasm pdf/pdf.min.js pdf/pdf.worker.min.js pdf/LICENSE.txt; do
  mkdir -p "$(dirname "$f")"
  echo "$f"; curl -fsSL --retry 3 -o "$f" "$B/$f"
done
echo "Done. Serve this folder, for example: npx http-server . -p 8080   then open http://localhost:8080"
