# Makima

A witty space and rocket copilot in **49 MB** that runs fully offline, in a phone or laptop browser tab or in a terminal. She answers from a built-in library of **7,501 English Wikipedia articles**, cites the passage she used, and says so when her library doesn't have the answer. She has six built-in tools, and anyone can add their own files (RAG) and their own tools (function calling).

Made by [ixchio](https://github.com/ixchio). Built using artificial intelligence technology from the Technology Innovation Institute: Makima is a fine-tune of [Falcon-H1-Tiny-90M-Instruct](https://huggingface.co/tiiuae/Falcon-H1-Tiny-90M-Instruct).

![The demo page. Asked "When was Sputnik 1 launched?", Makima answers "Sputnik 1 launched on 4 October 1957, 19:28:34 UTC [1]." with three source cards under the answer.](https://huggingface.co/Redhanuman/makima/resolve/main/screenshot.png)

On questions she never saw in training she gets **48 of 70** library questions right and cites a source in 58 of them. Only **2** of her answers contained a number that is not in her sources; the same model before her training did that in 42 of 70 answers. She picks the right built-in tool for **30 of 32** tool questions. Her weak spot: she still refuses some questions she could answer. The full table is under [How good is she](#how-good-is-she).

## Try her

- **In your browser:** the [demo Space](https://huggingface.co/spaces/Redhanuman/makima). The page downloads about 67 MB once, then works with no internet.
- **Model, weights and every test answer:** [Redhanuman/makima on Hugging Face](https://huggingface.co/Redhanuman/makima). The model card also shows how to run her in Python with `transformers`.

## Run her yourself

**The page** (any static web server; the brain, library and engine come from the Space):

```
bash web/get-assets.sh
npx http-server web -p 8080      # then open http://localhost:8080
```

**In a terminal** (needs [llama.cpp](https://github.com/ggml-org/llama.cpp) and Node 18 or newer). Same library search, prompt, name check and tools as the page:

```
bash kit/get-assets.sh
llama-server -m kit/makima-v1.gguf --port 8080 -c 4096 &
node kit/makima.mjs "How tall is the Saturn V?"
node kit/makima.mjs --docs ./my-notes "what did I write about the launch window?"
node kit/makima.mjs --tools kit/my-tools.example.mjs "What is the orbital period at 420 km?"
```

**Train her again:** the scripts in [`training/`](training/) built the library, the training data, the fine-tune, the 49 MB packing and the tests. [`training/README.md`](training/README.md) lists them in order.

## What she does

- **Answers from her library.** Every question first searches 42,317 passages (BM25 with title, acronym and quick-facts boosts). The top 3 go to her as numbered notes, and she cites them as [1], [2], [3]. Source cards under each answer show the passage and link to the Wikipedia article.
- **Says when she doesn't know.** She was trained to say "not in my notes" instead of guessing.
- **Name check.** Before she answers, the page looks for the names in the question (capitalised words and codes like "Zorblax-7") in the notes it found. If one appears in none of them, she says she has nothing on it, and the model is not run at all.
- **Number check.** Every number in her answer is looked up in the notes, the question and the tool results. If one isn't there, the page warns.
- **Your own files.** Drop text, Markdown, PDF, JSON, CSV or HTML files into the page. They are cut into passages and searched together with her library, on your device. Nothing is uploaded.
- **Tools.** Six built in: `calc`, `convert`, `rocket_dv` (rocket equation), `weight_on` (weight on other worlds), `light_delay` and `mars_time`. Add your own in the page (a name, a description, the parameters as JSON and a few lines of JavaScript that run in a sandboxed worker) or in the kit. One round of tool calls per question, up to 3 calls.
- **Follow-ups.** She keeps the last 2 exchanges, and a short follow-up ("how tall is it?") reuses the previous question for the search.

## How good is she

All numbers come from questions she never saw in training, run through the same search, prompt and tools as the page, with greedy sampling (as the page uses) and the 49 MB brain. "Base" is Falcon-H1-Tiny-90M-Instruct before her training, packed the same way. "On the page" includes the name check; "model alone" leaves it out.

| Check | Makima on the page | Makima, model alone | Base on the page | Base, model alone |
|---|---|---|---|---|
| Correct (70 questions her library can answer) | 48 of 70 | 48 of 70 | 54 of 70 | 54 of 70 |
| Cited a note | 58 of 70 | 58 of 70 | 2 of 70 | 2 of 70 |
| Refused although the answer was in her notes | 10 of 70 | 10 of 70 | 0 of 70 | 0 of 70 |
| Slips: answers with a number not in her sources | 2 of 60 | 2 of 60 | 42 of 70 | 42 of 70 |
| Refused correctly (30 questions her library can't answer) | 17 of 30 | 15 of 30 | 8 of 30 | 0 of 30 |
| Built-in tool picked right (32 tool questions) | 30 of 32 | 30 of 32 | 0 of 32 | 0 of 32 |
| Answer used the tool's result | 21 of 32 | 21 of 32 | 0 of 32 | 0 of 32 |
| No stray tool calls (8 plain questions) | 7 of 8 | 7 of 8 | 8 of 8 | 8 of 8 |
| Custom tool picked right (12 questions, 3 tools she never saw) | 5 of 12 | 5 of 12 | 0 of 12 | 0 of 12 |
| Custom tool arguments right | 4 of 12 | 4 of 12 | 0 of 12 | 0 of 12 |
| No stray custom tool calls (4 questions) | 4 of 4 | 4 of 4 | 4 of 4 | 4 of 4 |
| Runaway answers (kept going until the 240-token cap) | 1 of 166 | 1 of 166 | 111 of 166 | 115 of 166 |

- **Correct:** the answer contains the right fact for a question whose answer is in her library (70 questions).
- **Slips:** answers that contain a number that is in none of her notes, the question or a tool result. This is the measure of made-up details.
- **Refused correctly:** 30 questions her library can't answer (future events, made-up things, events after August 2025, off-topic questions).

**Honesty is the gain, not raw recall.** The base model gets more library questions right (54 against 48 of 70) because it never refuses, but 42 of its 70 answers contain a number that is in none of its sources, it cites a source in only 2 of 70, and with greedy sampling it keeps writing until the 240-token cap in two thirds of its answers.

**Her main weakness is refusing too often.** She refused 10 of the 70 library questions although the answer was in her notes, usually when the wording differs ("fuel" against "propellant") or a real name reads to her like a made-up one ("How tall is Starship?" with a capital S; lowercase works). On the 30 questions her library can't answer she refused 17 with the name check (15 without). Most of the other 13 got a line lifted from a loosely related note, sometimes garbled ("Who won the 2018 World Cup?" got a sentence about Nintendo), and the source card shows where it came from. One of the 13 is a polite refusal the checker didn't recognise.

**The name check** settles 8 of those 30 (made-up names) before the model runs. It was written after these test results were seen, which is why the table also shows the model alone. On a fresh set written afterwards it caught 20 of 20 made-up names and blocked 0 of 20 real ones.

**Tools.** In 21 of 32 tool questions her final answer carries the tool's result. The misses are mostly wrong arguments (a unit mix-up, a multiplication sent to the unit converter) plus a few where she quoted the rounded text instead of the raw number. With 3 tools she never saw in training she picked the right one for 5 of 12 questions, got every argument right in 4 of 12, and never called one when it wasn't needed.

**Packing** cost two answers: the unpacked 16-bit weights got 50 of 70 library questions right. A second, shorter training pass with fewer refusals in its data made her refuse more (14 of 70) and was not kept.

Every answer behind these numbers is in [`evals/`](https://huggingface.co/Redhanuman/makima/tree/main/evals).

## Prompt format

She was trained on one prompt shape. Keep it and she stays honest. System prompt:

    You are Makima, a witty space copilot made by ixchio. You run offline. Answer from the notes and cite them like [1]. If the notes don't have the answer, say so. Never make things up. The user is NAME.
    Tools: calc, convert, rocket_dv, weight_on, light_delay, mars_time
    Notes:
    [1] Title (Section): passage text
    [2] Title: passage text
    [3] Title (Quick facts): Height: 121 m; Stages: 2

Leave out " The user is NAME." when you don't know the name. Keep 3 notes of about 45 to 85 words each. With no notes, the last line is `Notes: none`. With custom tools, put this block between the Tools line and the Notes:

    # Tools
    You may call one or more functions to assist with the user query. You are provided with function signatures within <tools></tools> XML tags.
    <tools>
    {"type": "function", "function": {"name": "orbit_period", "description": "...", "parameters": {"altitude_km": {"description": "...", "type": "float"}}}}
    </tools>
    For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
    <tool_call>
    {"name": <function-name>, "arguments": <args-json-object>}
    </tool_call>

Chat format (ChatML-style; the chat template in this repository builds it, and `llama-server --jinja` builds the same from OpenAI-style messages):

    <|im_start|>system
    {system prompt}<|im_end|>

    <|im_start|>user
    {question}<|im_end|>
    <|im_start|>assistant

When her reply starts with `<tool_call>`, run the call(s) and send each result back as a user turn, then let her answer:

    <|im_start|>user
    <tool_response>
    {"result": 4}
    </tool_response><|im_end|>

Sampling: greedy (temperature 0), stop at `<|im_end|>`, no BOS token. For earlier turns keep the last 2 exchanges, with the [n] markers removed from her old answers.

In the GGUF file, `<tool_call>`, `</tool_call>`, `<tool_response>` and `</tool_response>` are marked as user-defined tokens instead of control tokens, so llama.cpp prints them. If you convert the weights yourself, do the same, or tool calls come out without their tags.

## How she was made

- **Base:** Falcon-H1-Tiny-90M-Instruct (TII), 91.1M parameters, hybrid attention plus Mamba2.
- **Training:** full fine-tune on 4 CPU cores, about 4 hours: 1,938 steps of 4,096-token batches (about 6.6M tokens, one pass), AdamW, learning rate 8e-5 with warmup and cosine decay to 8e-6, bf16. The data was rewritten twice during the run when tests showed shortcuts: real names written as "the X rocket" had come to mean "made up", and the note with the answer was nearly always [1], so later data placed it at a random position.
- **Data (13,989 chats in the final version):** questions from her library's quick-facts boxes (3,000) and article openings (2,475), SQuAD v2 reading questions (1,500) and its unanswerable ones (300), HotpotQA two-passage questions (900), refusals for made-up names (525), missing details (415) and off-topic questions (375), built-in tool calls (1,050), custom tool calls in the standard format from xLAM and Hermes function-calling data (450), Makima's own voice and identity (1,425), SmolTalk2 everyday chats, summaries and rewrites, partly written by Qwen3-32B (974), follow-up questions (375) and greeting-then-question chats (225).
- **Packing:** llama.cpp GGUF, 4-bit (q4_K) with 3-bit (q3_K) feed-forward layers, calibrated with an importance matrix: 49,095,552 bytes. Perplexity on 200 held-out chats went from 105.6 (16-bit) to 110.5 (packed).
- **Library:** 7,501 articles and 42,317 passages from English Wikipedia ([FineWiki](https://huggingface.co/datasets/HuggingFaceFW/finewiki), August 2025 snapshot), picked for spaceflight, rockets, astronomy and physics, with their quick-facts boxes. It ships as `library.wasm` (gzip JSON), downloaded by the `get-assets.sh` scripts.
- **Page:** [wllama](https://github.com/ngxson/wllama) 4.0 (llama.cpp in WebAssembly), library search in a web worker, your files and tools kept in the browser.

## Limits

- She only knows her library: 7,501 English Wikipedia articles as of August 2025. Newer events, and topics outside spaceflight, astronomy and physics, get "not in my notes".
- Search is keyword-based. Oddly worded questions can miss the right passage; naming the thing ("Saturn V", "JWST") helps.
- She is a 90M-parameter model. She can pick the wrong field from a note, mix up two similar numbers, refuse when the answer is in a note (10 of 70 in the test), or answer from a loosely related note when she should refuse (13 of 30). Every answer shows its sources, and the page flags numbers that aren't in them.
- The browser engine computes slightly differently from native llama.cpp, so a few answers on the page differ from the scores above (one seen in testing: "11 m" instead of "111 m").
- One round of tool calls per question, no chaining. Custom tools work best with 1 to 3 clearly named parameters.
- English only. Each answer is computed on your own CPU: about 1 to 2 seconds natively on 4 cores, several seconds in a browser, slower on phones.

## Repository layout

- `web/`: the page (`index.html`, `app.js`, library search in `retr.js` and `lib-worker.js`, built-in tools in `tools.js`). `get-assets.sh` downloads the brain, library, engine and pdf.js.
- `kit/`: the terminal version (`makima.mjs`), with the same `retr.js` and `tools.js`, an example custom tool, and `get-assets.sh` for the library and the brain.
- `training/`: library build, training data, fine-tune, packing, page build and tests.
- The weights (bf16 safetensors), the packed `makima-v1.gguf` and the test answers live on [Hugging Face](https://huggingface.co/Redhanuman/makima).

## License and credits

- **Code in this repository:** MIT (see [LICENSE](LICENSE)). The model weights, the library and the training data keep their own licenses, below.
- **Model:** a derivative of Falcon-H1-Tiny-90M-Instruct, released under the [Falcon-LLM License](https://falconllm.tii.ae/falcon-terms-and-conditions.html) of the Technology Innovation Institute. Built using artificial intelligence technology from the Technology Innovation Institute. The license's Acceptable Use Policy applies to every use of this model and anything built from it.
- **Library text** (`library.wasm` and the notes in the test answers): English Wikipedia via FineWiki, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The source cards link each article.
- **Training data:** [SmolTalk2](https://huggingface.co/datasets/HuggingFaceTB/smoltalk2) (Apache 2.0), including its xLAM traces (from [Salesforce xlam-function-calling-60k](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k), CC BY 4.0, which Salesforce describes as meant for research) and [Hermes function calling v1](https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1) (Apache 2.0); [SQuAD v2](https://huggingface.co/datasets/rajpurkar/squad_v2) and [HotpotQA](https://huggingface.co/datasets/hotpotqa/hotpot_qa) (CC BY-SA 4.0); answers built from the Wikipedia library above.
- **Engine:** wllama and llama.cpp (MIT). PDF reading in the page: pdf.js (Apache 2.0).
- Makima's style is witty on purpose. She is not affiliated with xAI, Grok, NASA, SpaceX or any organisation in her library.
