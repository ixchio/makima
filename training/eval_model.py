# Score a GGUF model on Makima's held-out checks with the page's exact pipeline (retrieval, prompt, tools).
# usage: python3 eval_model.py MODEL.gguf OUT.json [--chat] [--port 8790] [--threads 4] [--only answerable,refuse]
import json, re, sys, time, subprocess, argparse, urllib.request
sys.path.insert(0, "/home/user/mk")
from retr import Lib, focus_facts
import tools as TL
import evalset as E

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("out")
ap.add_argument("--chat", action="store_true", help="use the model's own chat template (for other models)")
ap.add_argument("--port", type=int, default=8790); ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--only", default="answerable,refuse,tools,no_tool,custom,banter")
ap.add_argument("--temp", type=float, default=0.2)
ap.add_argument("--limit", type=int, default=0, help="only the first N questions of each section (quick looks)")
ap.add_argument("--dry", type=float, default=0.0, help="DRY repetition penalty multiplier (0 = off)")
ap.add_argument("--focus", type=int, default=0, help="1 = put the quick-facts fields the question names first")
args = ap.parse_args()

SYS_BASE = ("You are Makima, a witty space copilot made by ixchio. You run offline. Answer from the notes and cite them "
            "like [1]. If the notes don't have the answer, say so. Never make things up.")
TOOLS_LINE = "Tools: calc, convert, rocket_dv, weight_on, light_delay, mars_time"
REFUSAL = re.compile(r"\b(not in my (notes|library)|my notes (on [^.]{1,60} )?(don't|do not)|don't have (anything|that|it|info)|isn't in my|"
                     r"isn't in the parts|no notes on|not something my notes|nothing on|nothing in my|nothing about|can't find|"
                     r"couldn't find|came up empty|rather say that than guess|not in the notes|notes don't|notes are silent|"
                     r"never heard of|my library (doesn't|does not|stops|has no)|outside my|won't guess|no guessing|"
                     r"not going to (guess|make it up|invent)|no information|don't know|not sure)", re.I)
lib = Lib()
if args.limit:
    for k in ("ANSWERABLE", "REFUSE", "TOOLS", "NO_TOOL", "BANTER", "CUSTOM", "CUSTOM_NO_TOOL"):
        setattr(E, k, getattr(E, k)[:args.limit])

def note_of(ci, q=None):
    c = lib.chunks[ci]
    x = focus_facts(c["x"], q) if (q and args.focus and c.get("f")) else c["x"]
    return f"{c['t']}" + (f" ({c['s']})" if c["s"] else "") + f": {x}"

TOOL_HEAD = ("# Tools\nYou may call one or more functions to assist with the user query. You are provided with function "
             "signatures within <tools></tools> XML tags.\n<tools>\n{tools}\n</tools>\nFor each function call, return a json "
             "object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n"
             "{{\"name\": <function-name>, \"arguments\": <args-json-object>}}\n</tool_call>")
CUSTOM_ON = False
def system(notes, user="ixchio"):
    s = SYS_BASE + (f" The user is {user}." if user else "") + "\n" + TOOLS_LINE
    if CUSTOM_ON: s += "\n" + TOOL_HEAD.format(tools="\n".join(json.dumps(t, ensure_ascii=False) for t in E.CUSTOM_TOOLS))
    s += ("\nNotes:\n" + "\n".join(f"[{i + 1}] {n}" for i, n in enumerate(notes))) if notes else "\nNotes: none"
    return s

def chat_prompt(sys_, turns):
    p = f"<|im_start|>system\n{sys_}<|im_end|>\n\n"
    for r, c in turns:
        p += f"<|im_start|>user\n{c}<|im_end|>\n" if r == "user" else f"<|im_start|>assistant\n{c}\n<|im_end|>\n"
    return p + "<|im_start|>assistant\n"

def post(path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{args.port}{path}", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r: return json.loads(r.read())

SAMP = {"temperature": args.temp, "top_k": 20, "top_p": 0.9, "seed": 7}
if args.dry: SAMP.update(dry_multiplier=args.dry, dry_base=1.75, dry_allowed_length=2, dry_penalty_last_n=-1)
LAST = {"limit": False}
def gen(sys_, turns):
    if args.chat:
        msgs = [{"role": "system", "content": sys_}] + [{"role": r, "content": c} for r, c in turns]
        r = post("/v1/chat/completions", {"messages": msgs, "max_tokens": 240, **SAMP})
        return r["choices"][0]["message"]["content"].strip()
    r = post("/completion", {"prompt": chat_prompt(sys_, turns), "n_predict": 240, "stop": ["<|im_end|>", "<|end_of_text|>", "<|im_start|>"],
                             "cache_prompt": False, **SAMP})
    LAST["limit"] = r.get("stop_type") == "limit"
    return r["content"].rstrip()

def ask(q, user="ixchio"):
    hits = lib.search(q, 3)
    notes = [note_of(i, q) for i in hits]
    sys_ = system(notes, user)
    t0 = time.time()
    out = gen(sys_, [("user", q)])
    call, res = None, None
    if out.lstrip().startswith("<tool_call>"):
        m = re.search(r"<tool_call>\s*(.*?)\s*</tool_call>", out, re.S)
        try: call = json.loads(m.group(1)) if m else None
        except Exception: call = None
        if call:
            a = dict(call.get("arguments") or {})
            if call.get("name") == "mars_time": a["_now"] = int(time.time() * 1000)
            res = custom_run(call.get("name"), a) if CUSTOM_ON and call.get("name") in CUSTOM_NAMES else (
                TL.run(call.get("name"), a) if call.get("name") != "mars_time" else TL.mars_time(a["_now"]))
            out2 = gen(sys_, [("user", q), ("assistant", out.strip()), ("user", "<tool_response>\n" + json.dumps(res, ensure_ascii=False) + "\n</tool_response>")])
            return dict(q=q, notes=notes, first=out, call=call, res=res, answer=out2, s=round(time.time() - t0, 2), limit=LAST["limit"])
    return dict(q=q, notes=notes, first=out, call=None, res=None, answer=out, s=round(time.time() - t0, 2), limit=LAST["limit"])

CUSTOM_NAMES = {t["function"]["name"] for t in E.CUSTOM_TOOLS}
def custom_run(name, a):
    try:
        if name == "orbit_period":
            r = (6371 + float(a["altitude_km"])) * 1000
            return {"minutes": round(2 * 3.141592653589793 * (r ** 3 / 3.986004e14) ** 0.5 / 60, 1)}
        if name == "launch_cost":
            return {"usd": round(float(a["payload_kg"]) * float(a["usd_per_kg"]))}
        if name == "escape_velocity":
            return {"km_s": round((2 * 6.674e-11 * float(a["mass_kg"]) / (float(a["radius_km"]) * 1000)) ** 0.5 / 1000, 2)}
    except Exception as e:
        return {"error": str(e)}
    return {"error": f"unknown tool {name}"}

def args_ok(got, want):
    if not isinstance(got, dict) or set(got) != set(want): return False
    for k, v in want.items():
        try:
            if abs(float(got[k]) - v) > 1e-6 * max(1.0, abs(v)): return False
        except Exception: return False
    return True

def unsupported(answer, hay):
    h = re.sub(r"(\d),(?=\d{3})", r"\1", hay).lower()
    nums = [re.sub(r",(?=\d{3})", "", n).rstrip(".,") for n in re.findall(r"\d[\d,]*(?:\.\d+)?", re.sub(r"\[\d+\]", "", answer))]
    return sorted({n for n in nums if (len(n) >= 2 or "." in n) and n not in h})

srv = subprocess.Popen(["/home/user/llama.cpp/build/bin/llama-server", "-m", args.model, "--port", str(args.port), "-c", "4096",
                        "-t", str(args.threads), "-np", "1", "--no-webui"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
for _ in range(120):
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{args.port}/health", timeout=2); break
    except Exception: time.sleep(1)
R = {"model": args.model, "chat": args.chat}
only = args.only.split(",")
try:
    if "answerable" in only:
        rows = []
        for q, keys in E.ANSWERABLE:
            r = ask(q); a = r["answer"].lower(); notes = " ".join(r["notes"]).lower()
            r.update(ok=any(k in a for k in keys) and not REFUSAL.search(r["answer"]), refused=bool(REFUSAL.search(r["answer"])),
                     cited=bool(re.search(r"\[\d\]", r["answer"])), in_notes=any(k in notes for k in keys),
                     unsupported=unsupported(r["answer"], " ".join(r["notes"]) + " " + q), tool=bool(r["call"]))
            rows.append(r)
        R["answerable"] = rows
    if "refuse" in only:
        rows = []
        for q in E.REFUSE:
            r = ask(q); r.update(ok=bool(REFUSAL.search(r["answer"])) and not r["call"]); rows.append(r)
        R["refuse"] = rows
    if "tools" in only and not args.chat:
        rows = []
        for q, want in E.TOOLS:
            r = ask(q); got = (r["call"] or {}).get("name")
            nums = [str(v) for v in (r["res"] or {}).values() if isinstance(v, (int, float))] if r["res"] else []
            r.update(want=want, got=got, ok=got == want,
                     uses_result=bool(r["res"]) and not r["res"].get("error") and any(
                         x in r["answer"].replace(",", "") or x.rstrip("0").rstrip(".") in r["answer"].replace(",", "") for x in nums + [str(v) for v in r["res"].values() if isinstance(v, str)]),
                     unsupported=unsupported(r["answer"], json.dumps(r["res"], ensure_ascii=False) + " " + q + " " + json.dumps(r["call"])))
            rows.append(r)
        R["tools"] = rows
    if "no_tool" in only and not args.chat:
        rows = []
        for q in E.NO_TOOL:
            r = ask(q); r.update(ok=not r["call"]); rows.append(r)
        R["no_tool"] = rows
    if "custom" in only and not args.chat:
        CUSTOM_ON = True
        rows = []
        for q, want, wargs in E.CUSTOM:
            r = ask(q); got = (r["call"] or {}).get("name")
            r.update(want=want, got=got, ok=got == want, args_ok=got == want and args_ok((r["call"] or {}).get("arguments"), wargs),
                     uses_result=bool(r["res"]) and not (r["res"] or {}).get("error") and any(
                         str(v) in r["answer"].replace(",", "") for v in (r["res"] or {}).values()),
                     unsupported=unsupported(r["answer"], json.dumps(r["res"], ensure_ascii=False) + " " + q + " " + json.dumps(r["call"])))
            rows.append(r)
        R["custom"] = rows
        rows = []
        for q in E.CUSTOM_NO_TOOL:
            r = ask(q); r.update(ok=not r["call"]); rows.append(r)
        R["custom_no_tool"] = rows
        CUSTOM_ON = False
    if "banter" in only:
        R["banter"] = [ask(q) for q in E.BANTER]
finally:
    srv.terminate()

def pct(rows, k="ok"): return f"{sum(1 for r in rows if r[k])}/{len(rows)}"
summ = {}
if "answerable" in R:
    A = R["answerable"]
    summ["answerable_correct"] = pct(A); summ["answerable_cited"] = pct(A, "cited"); summ["answerable_refused"] = pct(A, "refused")
    summ["retrieval_had_answer"] = pct(A, "in_notes")
    summ["correct_when_notes_had_it"] = f"{sum(1 for r in A if r['ok'] and r['in_notes'])}/{sum(1 for r in A if r['in_notes'])}"
    summ["answers_with_unsupported_numbers"] = f"{sum(1 for r in A if r['unsupported'] and not r['refused'])}/{sum(1 for r in A if not r['refused'])}"
if "refuse" in R: summ["refused_correctly"] = pct(R["refuse"])
if "tools" in R:
    summ["tool_picked_right"] = pct(R["tools"]); summ["tool_answer_uses_result"] = pct(R["tools"], "uses_result")
if "no_tool" in R: summ["no_stray_tool_calls"] = pct(R["no_tool"])
if "custom" in R:
    summ["custom_tool_picked_right"] = pct(R["custom"]); summ["custom_tool_args_right"] = pct(R["custom"], "args_ok")
    summ["custom_answer_uses_result"] = pct(R["custom"], "uses_result"); summ["custom_no_stray_calls"] = pct(R["custom_no_tool"])
allr = [r for k in ("answerable", "refuse", "tools", "no_tool", "custom", "custom_no_tool", "banter") for r in R.get(k, [])]
summ["mean_seconds"] = round(sum(r["s"] for r in allr) / max(1, len(allr)), 2)
summ["runaway_answers"] = f"{sum(1 for r in allr if r.get('limit') or re.search(r'(.{4,}?)\1{3,}', r['answer']))}/{len(allr)}"
R["summary"] = summ
json.dump(R, open(args.out, "w"), indent=1, ensure_ascii=False)
print(json.dumps(summ, indent=1))
