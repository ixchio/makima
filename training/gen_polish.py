"""Polish set for a short second pass, if the first fine-tune refuses too often when the answer IS in the notes.
More human-written answerable questions with wording that differs from the notes (SQuAD, HotpotQA), gold note at a random
spot; no SQuAD 'unanswerable' rows (they look answerable and teach her to refuse when unsure); fewer refusals overall,
kept as fake names, off-domain and missing-field cases; replay of tools, banter and follow-ups so nothing is forgotten.
python3 gen_polish.py SEED OUT.jsonl
"""
import sys, json, collections
seed, out = sys.argv[1], sys.argv[2]
sys.argv = ["gen_data.py", seed, "1.0"]
sys.path.insert(0, "/home/user/mk")
import gen_data as G
G.gen_squad(800, 0); G.gen_hotpot(250)
G.gen_facts(350); G.gen_definitions(250)
G.gen_missing(70); G.gen_fake(110); G.gen_offdomain(80)
G.gen_banter(120); G.gen_tools(240); G.gen_generic_tools(80)
G.gen_replay(60, 20, 20); G.gen_followups(80); G.gen_greet_then_q(40)
G.R.shuffle(G.EXAMPLES)
print(collections.Counter(e["kind"] for e in G.EXAMPLES), len(G.EXAMPLES))
with open(out, "w") as w:
    for e in G.EXAMPLES: w.write(json.dumps(e, ensure_ascii=False) + "\n")
