"""Write the test scores table into the page's About pane.
python3 scores_html.py MAKIMA_PAGE_EVAL.json BASE_PAGE_EVAL.json [BRAIN_LABEL]"""
import json, re, sys
M = json.load(open(sys.argv[1]))["summary"]; B = json.load(open(sys.argv[2]))["summary"]
P = "/home/user/web/makima/index.html"
def f(v):
    a, b = v.split("/"); return f"{a} of {b}"
rows = [
    ("Library questions answered right", "answerable_correct"),
    ("Answers that cite a note", "answerable_cited"),
    ("Slips: answers with a number not in her sources", "answers_with_unsupported_numbers"),
    ("Questions her library can't answer, refused", "refused_correctly"),
    ("Refused although the answer was in her notes", "answerable_refused"),
    ("Built-in tool picked right", "tool_picked_right"),
    ("Tools you add (3 she never saw): picked right", "custom_tool_picked_right"),
    ("Tools you add: arguments right too", "custom_tool_args_right"),
]
tr = "".join(f"<tr><td>{l}</td><td>{f(M[k])}</td><td>{f(B[k])}</td></tr>" for l, k in rows)
html = ('<div id="scores"><p class="muted">Questions she never saw in training, run through this page\'s own steps (library search, '
        'name check, tools) with this exact brain. "Before" is the same 90M model before her training. Lower is better for slips and '
        'for wrong refusals.</p><table class="scoretab"><thead><tr><th>Check</th><th>Makima</th><th>Before</th></tr></thead><tbody>'
        + tr + '</tbody></table><p class="muted">Full method and every miss: see the README that comes with her files.</p></div>')
s = open(P).read()
s2 = re.sub(r'<div id="scores">.*?</div>(?=\s*<h3>Limits</h3>)', html, s, flags=re.S)
assert s2 != s or html in s
if ".scoretab" not in s2:
    s2 = s2.replace(".muted{color:var(--soft);font-size:14px}",
        ".muted{color:var(--soft);font-size:14px}\n.scoretab{width:100%;border-collapse:collapse;font-size:13.5px;margin:6px 0 4px}"
        ".scoretab th,.scoretab td{padding:7px 4px;border-bottom:1px solid var(--line);text-align:right;vertical-align:top}"
        ".scoretab th:first-child,.scoretab td:first-child{text-align:left}.scoretab th{color:var(--soft);font-weight:600}"
        ".scoretab td:nth-child(2){font-weight:700;white-space:nowrap}.scoretab td:nth-child(3){white-space:nowrap;color:var(--soft)}")
open(P, "w").write(s2)
print("scores written")
