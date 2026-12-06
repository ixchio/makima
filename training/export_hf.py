# Copy the fine-tuned weights as bf16 safetensors in shards small enough for the shared folder (~90 MB each).
# usage: python3 export_hf.py SRC_DIR OUT_DIR
import sys, torch, shutil, os
from transformers import AutoModelForCausalLM, AutoTokenizer
src, out = sys.argv[1], sys.argv[2]
m = AutoModelForCausalLM.from_pretrained(src, torch_dtype=torch.bfloat16)
m.save_pretrained(out, safe_serialization=True, max_shard_size="90MB")
AutoTokenizer.from_pretrained(src).save_pretrained(out)
for f in os.listdir(src):
    if f.endswith(".jinja") or f == "generation_config.json":
        shutil.copy(os.path.join(src, f), out)
print(sorted((f, os.path.getsize(os.path.join(out, f))) for f in os.listdir(out)))
