# Training and test scripts

These are the scripts that built Makima, as they ran on the build machine (4 CPU cores, no GPU). Paths point to that machine (`/home/user/...`); change them to yours. Python needs `torch`, `transformers` (5.x, with Falcon-H1), `huggingface_hub` and `pyarrow`; packing needs a llama.cpp build.

1. **Library**
   - `wikifilter.py`, `wikifilter2.py`: stream English Wikipedia from [FineWiki](https://huggingface.co/datasets/HuggingFaceFW/finewiki) (August 2025) and keep spaceflight, rocket, astronomy and physics pages.
   - `wikiextra.py`, `wikiextra2.py` with `extra_titles.txt` and `extra_titles2.txt`: add named pages the filters missed.
   - `build_lib.py`: cut the articles into passages of about 45 to 85 words and keep their quick-facts boxes (7,501 articles, 42,317 passages).
   - `retr.py`: the library search (BM25 with title, acronym and quick-facts boosts) and the name check. `web/retr.js` is its twin for the page and gives the same results.
   - `build_libwasm.py`: pack the library for the page as `library.wasm` (gzip JSON).
2. **Training data**
   - `gen_data.py SEED SCALE OUT.jsonl`: builds the chats: library questions, SQuAD v2 and HotpotQA reading, refusals, built-in tool calls, custom tool calls from SmolTalk2's xLAM and Hermes traces, banter, follow-ups. It reads parquet files downloaded from Hugging Face into `data/ds/` (SmolTalk2 subsets, SQuAD v2, HotpotQA). `makima_lines.py` holds her voice; `tools.py` is the Python twin of the page's built-in tools.
   - `gen_polish.py`: a second, shorter pass with fewer refusals. It was tried and not kept (it refused more).
3. **Fine-tune**
   - `train.py`: full fine-tune with AdamW, bf16 and `torch.compile`; it saves every few minutes and resumes where it stopped. `fastscan.py` is a faster Mamba2 chunk scan for CPU, checked against the original. `run4.sh` restarts the trainer until the run is done.
4. **Packing**
   - `finish.sh`: GGUF at 16 bits without a BOS token, `fix_tokens.py` (marks the tool tags as user-defined tokens so llama.cpp prints them), an importance matrix, the 49 MB mixed 4-bit/3-bit quant, and a perplexity check.
   - `export_hf.py`: bf16 safetensors for Hugging Face.
5. **Tests**
   - `evalset.py` holds the questions. `eval_model.py` runs them through llama-server with the page's search, prompt and tools; `rescore.py --gate` adds the page's name check.
6. **Page**
   - `build_page.py` splits the brain into 4 pieces and writes the page's file list; `scores_html.py` writes the score table into the page.
