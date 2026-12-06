# Assemble the Makima page for publishing: split the brain into pieces, write the manifest into index.html.
# usage: python3 build_page.py BRAIN.gguf OUTDIR [label]
import os, sys, json, shutil
src, out = sys.argv[1], sys.argv[2]
label = sys.argv[3] if len(sys.argv) > 3 else "v1"
web = "/home/user/web/makima"
os.makedirs(out + "/esm", exist_ok=True); os.makedirs(out + "/engine", exist_ok=True)
os.makedirs(out + "/pdf", exist_ok=True)
for f in ["app.js", "tools.js", "retr.js", "lib-worker.js", "library.wasm", "esm/index.js", "engine/wllama.wasm", "engine/wllama-compat.wasm",
          "pdf/pdf.min.js", "pdf/pdf.worker.min.js", "pdf/LICENSE.txt"]:
    shutil.copy(f"{web}/{f}", f"{out}/{f}")
data = open(src, "rb").read()
n = 4; size = (len(data) + n - 1) // n
for old in os.listdir(out):
    if old.startswith("makima-") and old.endswith(".wasm"): os.remove(f"{out}/{old}")
pieces = []
for i in range(n):
    p = data[i * size:(i + 1) * size]
    name = f"makima-{label}-{i}.wasm"
    open(f"{out}/{name}", "wb").write(p); pieces.append([name, len(p)])
man = {"engine": ["engine/wllama.wasm", os.path.getsize(f"{out}/engine/wllama.wasm")],
       "compat": ["engine/wllama-compat.wasm", os.path.getsize(f"{out}/engine/wllama-compat.wasm")],
       "brain": pieces, "library": ["library.wasm", os.path.getsize(f"{out}/library.wasm")]}
html = open(f"{web}/index.html").read().replace("/*MANIFEST*/null", json.dumps(man))
open(f"{out}/index.html", "w").write(html)
tot = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(out) for f in fs)
print(json.dumps(man), "\ntotal", tot)
