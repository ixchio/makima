# Parallel pass: fetch the named Wikipedia pages (exact titles) from FineWiki enwiki.
import json, sys
from concurrent.futures import ProcessPoolExecutor, as_completed
def scan(args):
    f, want = args
    from huggingface_hub import HfFileSystem
    import pyarrow.parquet as pq
    fs = HfFileSystem(); res = []
    pf = pq.ParquetFile(fs.open(f, block_size=4 << 20))
    for rg in range(pf.metadata.num_row_groups):
        titles = pf.read_row_group(rg, columns=["title"]).column(0).to_pylist()
        hit = [i for i, t in enumerate(titles) if t in want]
        if not hit: continue
        t = pf.read_row_group(rg, columns=["title", "text", "url", "infoboxes", "bytes_html", "date_modified"]).to_pylist()
        for i in hit:
            d = t[i]; d["score"] = 60; d["extra"] = 1; res.append(d)
    return f, res
if __name__ == "__main__":
    from huggingface_hub import HfFileSystem
    want = set(l.strip() for l in open(sys.argv[1]) if l.strip())
    seen = set()
    for p in sys.argv[3:]:
        for l in open(p):
            try: seen.add(json.loads(l)["title"])
            except Exception: pass
    want -= seen
    print("looking for", len(want), flush=True)
    files = sorted(HfFileSystem().ls("datasets/HuggingFaceFW/finewiki/data/enwiki", detail=False))
    print("files", len(files), flush=True)
    out = open(sys.argv[2], "w"); n = 0
    with ProcessPoolExecutor(8) as ex:
        futs = [ex.submit(scan, (f, want)) for f in files]
        for k, fu in enumerate(as_completed(futs)):
            f, res = fu.result()
            for d in res: out.write(json.dumps(d) + "\n"); n += 1
            out.flush()
            print(k + 1, "/", len(files), "found", n, flush=True)
    print("DONE", n)
