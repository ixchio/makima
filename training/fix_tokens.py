# Make the tool tags print as text: in the GGUF they are "control" tokens, which llama.cpp (and wllama) leave out of
# the generated text, so a reply that starts with <tool_call> came out as a bare "\n{...}". As "user-defined" tokens
# they still tokenize as one token from text, and they show up in the output.
# usage: python3 fix_tokens.py MODEL.gguf   (edits the file in place)
import sys
sys.path.insert(0, "/home/user/llama.cpp/gguf-py")
from gguf import GGUFReader
TAGS = {"<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>", "<think>", "</think>"}
r = GGUFReader(sys.argv[1], "r+")
toks = r.fields["tokenizer.ggml.tokens"]; types = r.fields["tokenizer.ggml.token_type"]
done = []
for i, di in enumerate(toks.data):
    name = bytes(toks.parts[di]).decode("utf-8", "replace")
    if name in TAGS:
        types.parts[types.data[i]][0] = 4   # USER_DEFINED
        done.append((i, name))
r.data.flush() if hasattr(r.data, "flush") else None
print("user-defined now:", done)
