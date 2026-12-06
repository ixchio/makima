#!/bin/bash
# After training: HF weights -> GGUF f16 (no BOS) -> imatrix -> mixed 4/3-bit quant under 50 MB -> perplexity check.
set -e
F=${1:-/home/user/run/final}
OUT=/home/user/gguf
LC=/home/user/llama.cpp
python3 - "$F" <<'PY'
import json, sys
p = sys.argv[1] + "/tokenizer_config.json"
c = json.load(open(p)); c["add_bos_token"] = False; c["add_eos_token"] = False
json.dump(c, open(p, "w"), indent=1)
print("tokenizer_config: add_bos_token false")
PY
python3 $LC/convert_hf_to_gguf.py "$F" --outfile $OUT/makima-f16.gguf --outtype f16 2>&1 | tail -2
python3 /home/user/mk/fix_tokens.py $OUT/makima-f16.gguf
python3 - <<'PY'
import json, random, sys
sys.path.insert(0, "/home/user/mk")
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("/home/user/base/falcon90i")
ex = [json.loads(l) for l in open("/home/user/data/train.jsonl")]
random.Random(5).shuffle(ex)
with open("/home/user/gguf/calib.txt", "w") as w:
    for e in ex[:400]: w.write(tok.apply_chat_template(e["messages"], tokenize=False) + "\n")
dev = [json.loads(l) for l in open("/home/user/data/dev.jsonl")]
with open("/home/user/gguf/devtext.txt", "w") as w:
    for e in dev[:200]: w.write(tok.apply_chat_template(e["messages"], tokenize=False) + "\n")
print("calib and dev text written")
PY
$LC/build/bin/llama-imatrix -m $OUT/makima-f16.gguf -f $OUT/calib.txt -o $OUT/imat.dat -c 512 --chunks 150 -t 4 2>&1 | tail -2
$LC/build/bin/llama-quantize --imatrix $OUT/imat.dat --pure --token-embedding-type q4_K --tensor-type ffn_up=q3_K --tensor-type ffn_gate=q3_K --tensor-type ffn_down=q3_K $OUT/makima-f16.gguf $OUT/makima-mix.gguf Q4_K 2>&1 | tail -2
ls -l $OUT/makima-mix.gguf
for m in makima-f16 makima-mix; do echo $m; $LC/build/bin/llama-perplexity -m $OUT/$m.gguf -f $OUT/devtext.txt -c 512 -t 4 2>&1 | grep -i "estimated PPL\|Final estimate"; done
