# Fine-tune Falcon-H1-Tiny-90M-Instruct into Makima on CPU. Restartable: saves state every few minutes.
import json, math, os, random, sys, time, argparse
import torch
sys.path.insert(0, "/home/user/mk")
import fastscan; fastscan.patch()
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="/home/user/data/train.jsonl")
ap.add_argument("--dev", default="/home/user/data/dev.jsonl")
ap.add_argument("--base", default="/home/user/base/falcon90i")
ap.add_argument("--out", default="/home/user/run")
ap.add_argument("--lr", type=float, default=8e-5)
ap.add_argument("--tokens_per_batch", type=int, default=6144)
ap.add_argument("--epochs", type=float, default=1.0)
ap.add_argument("--max_len", type=int, default=896)
ap.add_argument("--wall", type=float, default=105, help="minutes before a clean pause")
ap.add_argument("--save_every", type=float, default=8, help="minutes")
ap.add_argument("--bf16", type=int, default=1)
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--log_every", type=int, default=20)
ap.add_argument("--compile", type=int, default=1)
ap.add_argument("--max_gb", type=float, default=10.5, help="save and restart when RSS passes this (the box kills at ~14 GB)")
ap.add_argument("--dev_n", type=int, default=100)
ap.add_argument("--eval_every", type=int, default=300)
args = ap.parse_args()
torch.set_num_threads(args.threads)
os.makedirs(args.out, exist_ok=True)
tok = AutoTokenizer.from_pretrained(args.base)

def encode(msgs):
    """Token ids and labels; loss only on assistant replies (content + '\\n<|im_end|>')."""
    ids, lab = [], []
    full = tok.apply_chat_template(msgs, tokenize=False)
    pos = 0
    for i, m in enumerate(msgs):
        if m["role"] != "assistant": continue
        prefix = tok.apply_chat_template(msgs[:i], tokenize=False, add_generation_prompt=True)
        assert full.startswith(prefix[:len(prefix)]), "template mismatch"
        tgt = m["content"] + "\n<|im_end|>"
        assert full[len(prefix):len(prefix) + len(tgt)] == tgt, (full[len(prefix):len(prefix) + len(tgt) + 20], tgt)
        a = tok(full[pos:len(prefix)], add_special_tokens=False)["input_ids"]
        b = tok(tgt, add_special_tokens=False)["input_ids"]
        ids += a; lab += [-100] * len(a); ids += b; lab += b
        pos = len(prefix) + len(tgt)
    rest = tok(full[pos:], add_special_tokens=False)["input_ids"]
    ids += rest; lab += [-100] * len(rest)
    return ids, lab

def load(path):
    out = []
    for l in open(path):
        e = json.loads(l)
        ids, lab = encode(e["messages"])
        if len(ids) > args.max_len or not any(x != -100 for x in lab): continue
        out.append((ids, lab))
    return out

cache = args.data + ".tok.pt"
if os.path.exists(cache): data = torch.load(cache)
else: data = load(args.data); torch.save(data, cache)
dev = load(args.dev)[:args.dev_n] if os.path.exists(args.dev) else []
print(f"train {len(data)} examples, {sum(len(x[0]) for x in data)/1e6:.2f}M tokens, dev {len(dev)}", flush=True)

def blen(L): return ((L + 127) // 128) * 128
def bsize(BL): return max(1, args.tokens_per_batch // BL)
def batches(items, seed):
    """Fixed shapes for the compiled model: lengths padded to a multiple of 128, a fixed batch size per length."""
    rnd = random.Random(seed)
    buckets = {}
    for i, (ids, _) in enumerate(items): buckets.setdefault(blen(len(ids)), []).append(i)
    out = []
    for BL in sorted(buckets):
        idx = buckets[BL]; rnd.shuffle(idx); B = bsize(BL)
        for k in range(0, len(idx), B): out.append(idx[k:k + B])
    rnd.shuffle(out)
    return out

def collate(items, b, fixed=True):
    L = blen(max(len(items[i][0]) for i in b)); B = bsize(L) if (fixed and args.compile) else len(b)
    x = torch.full((B, L), tok.pad_token_id, dtype=torch.long); y = torch.full((B, L), -100, dtype=torch.long)
    for r, i in enumerate(b):
        ids, lab = items[i]
        x[r, :len(ids)] = torch.tensor(ids); y[r, :len(lab)] = torch.tensor(lab)
    return x, y

def loss_fn(m, x, y):
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bool(args.bf16)):
        logits = m(input_ids=x).logits
    logits = logits[:, :-1].float(); tgt = y[:, 1:]
    return torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=-100)

model = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.float32)
model.train()
import torch._dynamo
torch._dynamo.config.automatic_dynamic_shapes = False   # one static graph per padded length, never a slow dynamic one
for k in ("recompile_limit", "cache_size_limit", "accumulated_recompile_limit", "accumulated_cache_size_limit"):
    if hasattr(torch._dynamo.config, k): setattr(torch._dynamo.config, k, 256)
cmodel = torch.compile(model) if args.compile else model
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
all_batches = []
ep = 0
while len(all_batches) < 1 or ep < math.ceil(args.epochs):
    all_batches += batches(data, 1234 + ep); ep += 1
total = int(len(batches(data, 1234)) * args.epochs)
all_batches = all_batches[:total]
step = 0
state_path = f"{args.out}/state.pt"
if os.path.exists(state_path):
    st = torch.load(state_path, weights_only=False)
    model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); step = st["step"]
    print(f"resumed at step {step}/{total}", flush=True)
warm = min(100, total // 20)
def lr_at(s):
    if s < warm: return args.lr * (s + 1) / warm
    p = (s - warm) / max(1, total - warm)
    return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))

@torch.no_grad()
def evaluate():
    model.eval(); tl, tn = 0.0, 0
    for b in batches(dev, 99):
        x, y = collate(dev, b, fixed=False)
        n = (y[:, 1:] != -100).sum().item()
        tl += loss_fn(model, x, y).item() * n; tn += n
    model.train()
    return tl / max(1, tn)

def save(final=False):
    tmp = state_path + ".tmp"
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step}, tmp)
    os.replace(tmp, state_path)
    if final:
        model.save_pretrained(f"{args.out}/final", safe_serialization=True)
        tok.save_pretrained(f"{args.out}/final")

t0 = time.time(); last_save = t0; ntok = 0; ema = None
log = open(f"{args.out}/log.jsonl", "a")
if step == 0 and dev:
    d = evaluate(); print(f"dev loss at start {d:.4f}", flush=True); log.write(json.dumps({"step": 0, "dev": d}) + "\n")
while step < total:
    b = all_batches[step]
    x, y = collate(data, b)
    for g in opt.param_groups: g["lr"] = lr_at(step)
    loss = loss_fn(cmodel, x, y)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); opt.zero_grad(set_to_none=True)
    step += 1; ntok += x.numel()
    ema = loss.item() if ema is None else 0.98 * ema + 0.02 * loss.item()
    if step % args.log_every == 0:
        el = time.time() - t0
        rec = {"step": step, "total": total, "loss": round(ema, 4), "lr": lr_at(step), "tok_s": round(ntok / el), "min": round(el / 60, 1)}
        if dev and step % args.eval_every == 0: rec["dev"] = round(evaluate(), 4)
        print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
    rss = int(open("/proc/self/statm").read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1e9
    if rss > args.max_gb:
        save(); print(f"memory {rss:.1f} GB, restarting to give it back", flush=True); sys.exit(3)
    if time.time() - last_save > args.save_every * 60:
        save(); last_save = time.time()
    if time.time() - t0 > args.wall * 60:
        save(); print("pausing for restart", flush=True); sys.exit(3)
save(final=True)
if dev:
    d = evaluate(); print(f"dev loss final {d:.4f}", flush=True); log.write(json.dumps({"step": step, "dev": d, "final": 1}) + "\n")
print("DONE", flush=True)
