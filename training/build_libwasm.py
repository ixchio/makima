# Pack the library for the page: gzip JSON named .wasm (static hosts serve it as plain bytes).
# usage: python3 build_libwasm.py [CHUNKS_DIR] [OUT]
import json, gzip, sys
src = sys.argv[1] if len(sys.argv) > 1 else "/home/user/data/libout"
out = sys.argv[2] if len(sys.argv) > 2 else "/home/user/web/makima/library.wasm"
arts = json.load(open(f"{src}/articles.json"))
secs, sid, chunks = [], {}, []
for l in open(f"{src}/chunks.jsonl"):
    c = json.loads(l)
    if c["s"] not in sid: sid[c["s"]] = len(secs); secs.append(c["s"])
    row = [c["a"], sid[c["s"]], c["x"]]
    if c.get("f"): row.append(1)
    chunks.append(row)
L = {"v": 1, "date": "2025-08", "license": "Text from English Wikipedia (FineWiki, August 2025 snapshot), CC BY-SA 4.0",
     "arts": [[a["t"], a["u"], a["m"]] for a in arts], "secs": secs, "chunks": chunks}
raw = json.dumps(L, ensure_ascii=False, separators=(",", ":")).encode()
open(out, "wb").write(gzip.compress(raw, 9, mtime=0))
print(len(arts), "articles", len(chunks), "chunks", len(raw), "bytes raw", len(gzip.compress(raw, 9, mtime=0)), "gz")
