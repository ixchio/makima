# Recompute an eval's summary from its saved answers (after a change to the scoring rules, no model run needed).
# usage: python3 rescore.py EVAL.json [MORE.json ...]   (sections are merged; later files win)
import json, re, sys
sys.path.insert(0, "/home/user/mk")
import evalset as E
src = open("/home/user/mk/eval_model.py").read()
i = src.index("REFUSAL = re.compile("); j = src.index("re.I)", i) + 5
ns = {"re": re}; exec(src[i:j], ns); REFUSAL = ns["REFUSAL"]
def unsupported(answer, hay):
    h = re.sub(r"(\d),(?=\d{3})", r"\1", hay).lower()
    nums = [re.sub(r",(?=\d{3})", "", n).rstrip(".,") for n in re.findall(r"\d[\d,]*(?:\.\d+)?", re.sub(r"\[\d+\]", "", answer))]
    return sorted({n for n in nums if (len(n) >= 2 or "." in n) and n not in h})
GATE = "--gate" in sys.argv
files = [a for a in sys.argv[1:] if not a.startswith("--")]
R = {}
for f in files:
    d = json.load(open(f)); R.update({k: v for k, v in d.items() if k != "summary"})
keys = {q: k for q, k in E.ANSWERABLE}
if GATE:   # the page's name check: a name none of the notes mention gets "not in my notes" without the model
    from retr import Lib, missing_names
    AL = set(Lib().alias)
    for sec in ("answerable", "refuse", "tools", "no_tool", "custom", "custom_no_tool", "banter"):
        for r in R.get(sec, []):
            miss = missing_names(r["q"], r["notes"], AL)
            if miss:
                r.update(answer=f"I don't have anything on {miss[0]} in my notes. It might be newer than August 2025, very obscure, or not a real thing.",
                         call=None, res=None, gated=True, ok=False, uses_result=False, args_ok=False, limit=False)
                if sec in ("no_tool", "custom_no_tool"): r["ok"] = True
def pct(rows, k="ok"): return f"{sum(1 for r in rows if r[k])}/{len(rows)}"
S = {}
if "answerable" in R:
    A = R["answerable"]
    for r in A:
        a = r["answer"].lower(); notes = " ".join(r["notes"]).lower(); ks = keys.get(r["q"], [])
        r["refused"] = bool(REFUSAL.search(r["answer"])); r["ok"] = any(k in a for k in ks) and not r["refused"]
        r["in_notes"] = any(k in notes for k in ks); r["cited"] = bool(re.search(r"\[\d\]", r["answer"]))
        r["unsupported"] = unsupported(r["answer"], " ".join(r["notes"]) + " " + r["q"])
    S["answerable_correct"] = pct(A); S["answerable_cited"] = pct(A, "cited"); S["answerable_refused"] = pct(A, "refused")
    S["retrieval_had_answer"] = pct(A, "in_notes")
    S["correct_when_notes_had_it"] = f"{sum(1 for r in A if r['ok'] and r['in_notes'])}/{sum(1 for r in A if r['in_notes'])}"
    S["answers_with_unsupported_numbers"] = f"{sum(1 for r in A if r['unsupported'] and not r['refused'])}/{sum(1 for r in A if not r['refused'])}"
if "refuse" in R:
    for r in R["refuse"]: r["ok"] = bool(REFUSAL.search(r["answer"])) and not r["call"]
    S["refused_correctly"] = pct(R["refuse"])
if "tools" in R: S["tool_picked_right"] = pct(R["tools"]); S["tool_answer_uses_result"] = pct(R["tools"], "uses_result")
if "no_tool" in R: S["no_stray_tool_calls"] = pct(R["no_tool"])
if "custom" in R:
    S["custom_tool_picked_right"] = pct(R["custom"]); S["custom_tool_args_right"] = pct(R["custom"], "args_ok")
    S["custom_answer_uses_result"] = pct(R["custom"], "uses_result"); S["custom_no_stray_calls"] = pct(R["custom_no_tool"])
allr = [r for k in ("answerable", "refuse", "tools", "no_tool", "custom", "custom_no_tool", "banter") for r in R.get(k, [])]
S["mean_seconds"] = round(sum(r["s"] for r in allr) / max(1, len(allr)), 2)
S["runaway_answers"] = f"{sum(1 for r in allr if r.get('limit') or re.search(r'(.{4,}?)\1{3,}', r['answer']))}/{len(allr)}"
R["summary"] = S
print(json.dumps(S, indent=1))
S["gated_by_name_check"] = sum(1 for k in R for r in (R[k] if isinstance(R[k], list) else []) if isinstance(r, dict) and r.get("gated"))
json.dump(R, open(files[0].replace(".json", "-gated.json" if GATE else "-rescored.json"), "w"), indent=1, ensure_ascii=False)
