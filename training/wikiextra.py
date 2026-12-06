import json, sys
from huggingface_hub import HfFileSystem
import pyarrow.parquet as pq
WANT = set(l.strip() for l in open(sys.argv[1]) if l.strip())
fs = HfFileSystem()
files = sorted(fs.ls("datasets/HuggingFaceFW/finewiki/data/enwiki", detail=False))
out = open("/home/user/data/lib/part_extra.jsonl", "w"); n = 0
for f in files:
    pf = pq.ParquetFile(fs.open(f, block_size=8 << 20))
    for rg in range(pf.metadata.num_row_groups):
        titles = pf.read_row_group(rg, columns=["title"]).column(0).to_pylist()
        hit = [i for i, t in enumerate(titles) if t in WANT]
        if not hit: continue
        t = pf.read_row_group(rg, columns=["title", "text", "url", "infoboxes", "bytes_html", "date_modified"]).to_pylist()
        for i in hit:
            d = t[i]; d["score"] = 60; d["extra"] = 1
            out.write(json.dumps(d) + "\n"); n += 1
    print(f, n, flush=True)
print("DONE", n)
