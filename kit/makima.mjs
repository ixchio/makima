#!/usr/bin/env node
// Makima in your terminal. Same library search, prompt shape and tools as the phone page, talking to llama.cpp.
//
//   1) start the brain:   llama-server -m makima-v1.gguf --port 8080 -c 4096
//   2) ask:               node makima.mjs "how tall is starship?"
//      your own files:    node makima.mjs --docs ./my-notes "what did I write about the launch window?"
//      only your files:   node makima.mjs --docs ./my-notes --mode files "summarise the launch plan"
//      your own tools:    node makima.mjs --tools ./my-tools.mjs "orbital period at 420 km?"
//      chat:              node makima.mjs
//
// Needs Node 18 or newer. No packages to install. Files: makima.mjs, retr.js, tools.js, library.wasm (the
// gzip-packed Wikipedia library; CC BY-SA 4.0 text).
import fs from 'fs';
import path from 'path';
import zlib from 'zlib';
import readline from 'readline';
import { fileURLToPath } from 'url';
import { Index, search, focusFacts, missingNames } from './retr.js';
import { run as runBuiltin, pyDumps, BUILTIN } from './tools.js';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const SYS_BASE = "You are Makima, a witty space copilot made by ixchio. You run offline. Answer from the notes and cite them like [1]. If the notes don't have the answer, say so. Never make things up.";
const TOOLS_LINE = 'Tools: calc, convert, rocket_dv, weight_on, light_delay, mars_time';
const TOOL_HEAD = (t) => '# Tools\nYou may call one or more functions to assist with the user query. You are provided with function signatures within <tools></tools> XML tags.\n<tools>\n' + t + '\n</tools>\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>';
const SAMPLING = { temperature: 0, top_k: 20, top_p: 0.9 };   // greedy, as in testing
const FOCUS = false;   // same switch as the page: quick-facts fields the question names go first
const STOPS = ['<|im_end|>', '<|end_of_text|>', '<|im_start|>'];

// ---------- arguments
const opt = { server: 'http://127.0.0.1:8080', name: 'ixchio', docs: [], mode: 'both', tools: null, json: false, showPrompt: false, q: [] };
const argv = process.argv.slice(2);
for (let i = 0; i < argv.length; i++) {
  const a = argv[i];
  if (a === '--server') opt.server = argv[++i];
  else if (a === '--name') opt.name = argv[++i];
  else if (a === '--docs') opt.docs.push(argv[++i]);
  else if (a === '--mode') opt.mode = argv[++i];
  else if (a === '--tools') opt.tools = argv[++i];
  else if (a === '--json') opt.json = true;
  else if (a === '--show-prompt') opt.showPrompt = true;
  else if (a === '-h' || a === '--help') { console.log(fs.readFileSync(fileURLToPath(import.meta.url), 'utf8').split('\n').slice(1, 12).map((l) => l.replace(/^\/\/ ?/, '')).join('\n')); process.exit(0); }
  else opt.q.push(a);
}
if (!['both', 'files', 'library'].includes(opt.mode)) { console.error('--mode is both, files or library'); process.exit(2); }

// ---------- library and your files
const L = JSON.parse(zlib.gunzipSync(fs.readFileSync(path.join(HERE, 'library.wasm'))).toString('utf8'));
const libDocs = L.chunks.map((c) => ({ a: c[0], t: L.arts[c[0]][0], s: L.secs[c[1]], x: c[2], f: c[3] === 1 }));
const lib = new Index(libDocs, null, { lib: true });

function chunkText(text) {   // same cutting as the page: paragraphs packed into 45 to 85 word passages, # headings become sections
  const out = []; let sec = '', cur = [];
  const paras = text.replace(/\r/g, '').split(/\n\s*\n/).map((p) => p.trim()).filter(Boolean);
  const flush = () => { if (cur.length) { out.push({ s: sec, x: cur.join(' ') }); cur = []; } };
  for (const p of paras) {
    const h = p.match(/^#{1,6}\s+(.+)$/m);
    if (h && p.split('\n').length === 1) { flush(); sec = h[1].trim().slice(0, 80); continue; }
    const words = p.replace(/\s+/g, ' ').split(' ');
    for (let i = 0; i < words.length; i += 85) {
      const piece = words.slice(i, i + 85);
      if (cur.length && cur.join(' ').split(' ').length + piece.length > 85) flush();
      cur.push(piece.join(' '));
      if (cur.join(' ').split(' ').length >= 45) flush();
    }
  }
  flush();
  return out;
}
function jsonToText(v) {
  if (Array.isArray(v)) return v.map(jsonToText).join('\n\n');
  if (v && typeof v === 'object') {
    const flat = Object.entries(v).filter(([, x]) => x === null || typeof x !== 'object').map(([k, x]) => `${k}: ${x}`).join('; ');
    const deep = Object.entries(v).filter(([, x]) => x && typeof x === 'object').map(([, x]) => jsonToText(x)).join('\n\n');
    return [flat, deep].filter(Boolean).join('\n\n');
  }
  return String(v);
}
function csvToText(raw, sep) {
  const rows = raw.split(/\r?\n/).filter((l) => l.trim()).map((l) => l.split(sep).map((c) => c.replace(/^"|"$/g, '').trim()));
  if (rows.length < 2) return raw;
  return rows.slice(1).map((r) => r.map((c, i) => `${rows[0][i] || 'col' + (i + 1)}: ${c}`).join('; ')).join('\n\n');
}
function fileToText(f) {
  const raw = fs.readFileSync(f, 'utf8'), n = f.toLowerCase();
  if (/\.(html?|xml)$/.test(n)) return raw.replace(/<(script|style)[\s\S]*?<\/\1>/gi, ' ').replace(/<\/(p|div|h\d|li|tr|br)>/gi, '\n\n').replace(/<[^>]+>/g, ' ').replace(/[ \t]+/g, ' ');
  if (n.endsWith('.json')) { try { return jsonToText(JSON.parse(raw)); } catch { return raw; } }
  if (/\.(csv|tsv)$/.test(n)) return csvToText(raw, n.endsWith('.tsv') ? '\t' : ',');
  return raw;
}
const TEXT = /\.(txt|md|markdown|json|csv|tsv|html?|xml|log|rst)$/i;
function walk(p) {
  const st = fs.statSync(p);
  if (st.isFile()) return [p];
  return fs.readdirSync(p).flatMap((n) => (n.startsWith('.') ? [] : walk(path.join(p, n)))).filter((f) => TEXT.test(f));
}
const userDocs = [];
for (const d of opt.docs) {
  for (const f of walk(d)) {
    const name = path.basename(f).replace(/\.[^.]+$/, '');
    for (const c of chunkText(fileToText(f))) userDocs.push({ a: 'u' + f, t: name, s: c.s, x: c.x, file: f });
  }
}
const user = userDocs.length ? new Index(userDocs, lib) : null;
if (opt.docs.length && !opt.json) console.error(`Read ${userDocs.length} passages from your files.`);

function describe(src, i) {
  if (src === 0) { const d = libDocs[i], a = L.arts[d.a]; return { kind: 'lib', t: d.t, s: d.s, x: d.x, url: a[1], date: a[2], facts: d.f }; }
  const d = user.docs[i]; return { kind: 'file', t: d.t, s: d.s, x: d.x, file: d.file };
}
function findNotes(q) {
  const idx = opt.mode === 'files' ? [null, user] : opt.mode === 'library' ? [lib, null] : [lib, user];
  return search(idx, q, 3, 2).map((h) => { const d = describe(h.src, h.i); if (FOCUS && d.facts) d.x = focusFacts(d.x, q); return d; });
}

// ---------- your tools: a module that exports `tools`, a list of
//   { name, description, parameters: { arg: { type: 'float' | 'int' | 'str' | 'bool', description } }, run: async (args) => result }
let myTools = [];
if (opt.tools) myTools = (await import(path.resolve(opt.tools))).tools || [];

// ---------- prompt (must stay exactly like this: she was trained on this shape)
const noteText = (h) => `${h.t}${h.s ? ` (${h.s})` : ''}: ${h.x}`;
const stripCites = (s) => s.replace(/\s?\[\d+\]/g, '').trim();
function systemPrompt(notes) {
  let s = SYS_BASE;
  if (opt.name) s += ` The user is ${opt.name}.`;
  s += '\n' + TOOLS_LINE;
  if (myTools.length) s += '\n' + TOOL_HEAD(myTools.map((t) => pyDumps({ type: 'function', function: { name: t.name, description: t.description, parameters: t.parameters || {} } })).join('\n'));
  s += notes.length ? '\nNotes:\n' + notes.map((n, i) => `[${i + 1}] ${n}`).join('\n') : '\nNotes: none';
  return s;
}
function chatPrompt(sys, turns) {
  let p = `<|im_start|>system\n${sys}<|im_end|>\n\n`;
  for (const t of turns) p += t.role === 'user' ? `<|im_start|>user\n${t.content}<|im_end|>\n` : `<|im_start|>assistant\n${t.content}\n<|im_end|>\n`;
  return p + '<|im_start|>assistant\n';
}
async function gen(prompt) {
  const r = await fetch(opt.server.replace(/\/$/, '') + '/completion', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ prompt, n_predict: 240, stop: STOPS, cache_prompt: true, ...SAMPLING }),
  });
  if (!r.ok) throw new Error(`llama-server said HTTP ${r.status}`);
  let out = (await r.json()).content.replace(/\s+$/, '');
  const m = out.match(/(.{4,}?)\1{3,}/s);   // cut a runaway repeat ("2222...") the way the page does
  if (m) out = out.slice(0, m.index + m[1].length).replace(/\s+$/, '') + ' …';
  return out;
}
function unsupported(answer, hay) {   // numbers in the answer that are not in the notes, the tool results or the question
  const h = hay.replace(/(\d),(?=\d{3})/g, '$1').toLowerCase();
  const nums = (stripCites(answer).match(/\d[\d,]*(?:\.\d+)?/g) || []).map((n) => n.replace(/,(?=\d{3})/g, '').replace(/[.,]$/, ''));
  return [...new Set(nums.filter((n) => (n.length >= 2 || n.includes('.')) && !h.includes(n)))];
}
async function runTool(name, args) {
  if (BUILTIN.includes(name)) return runBuiltin(name, args || {}, Date.now());
  const t = myTools.find((x) => x.name === name);
  if (!t) return { error: `unknown tool ${name}` };
  try { const r = await t.run(args || {}); return r === undefined ? null : JSON.parse(JSON.stringify(r)); } catch (e) { return { error: String(e && e.message || e) }; }
}

// ---------- one question
const FOLLOW = /^(and|also|what about|how about|why|so)\b|\b(it|its|it's|they|them|their|that|this|he|she|his|her|there|those|these)\b/i;
let turns = [], lastUser = '';
async function ask(text) {
  const rq = (lastUser && text.split(/\s+/).length < 14 && FOLLOW.test(text)) ? text + ' ' + lastUser : text;
  const hits = findNotes(rq);
  const sys = systemPrompt(hits.map(noteText));
  const conv = turns.slice(-4).concat([{ role: 'user', content: text }]);
  if (opt.showPrompt) console.error(chatPrompt(sys, conv));
  // A name none of her notes mention ("the Valtara-4 rocket") gets an honest "not in my notes" without asking the model.
  const known = { has: (k) => lib.alias.has(k) || (user && user.alias.has(k)) };
  const missing = missingNames(text, hits.map(noteText), known);
  let out = missing.length
    ? `I don't have anything on ${missing[0]} in my notes. It might be newer than August 2025, very obscure, or not a real thing.`
    : await gen(chatPrompt(sys, conv));
  let calls = [], hay = hits.map((h) => h.x).join(' ') + ' ' + text + ' 49 MB 90 million 7,500 7,501 August 2025';   // her own facts
  if (/^\s*<tool_call>/.test(out)) {
    calls = [...out.matchAll(/<tool_call>\s*([\s\S]*?)\s*<\/tool_call>/g)].map((m) => { try { return JSON.parse(m[1]); } catch { return null; } }).filter(Boolean).slice(0, 3);
    const extra = [{ role: 'assistant', content: out.trim() }];
    for (const c of calls) {
      c.result = await runTool(c.name, c.arguments || {});
      const dump = pyDumps(c.result);
      extra.push({ role: 'user', content: '<tool_response>\n' + dump + '\n</tool_response>' });
      hay += ' ' + dump + ' ' + JSON.stringify(c.arguments || {});
    }
    out = calls.length ? await gen(chatPrompt(sys, conv.concat(extra))) : "I wrote a tool call I couldn't read. Try asking again.";
    if (/<tool_call>/.test(out)) out = 'I tried to chain two tools there, and I only do one round per question. Ask me one thing at a time.';
  }
  turns.push({ role: 'user', content: text }, { role: 'assistant', content: stripCites(out) || out });
  lastUser = text;
  return { answer: out, sources: hits, tools: calls, unsupported: unsupported(out, hay) };
}
function show(r) {
  if (opt.json) { console.log(JSON.stringify(r)); return; }
  for (const c of r.tools) console.log(`  [tool] ${c.name}(${JSON.stringify(c.arguments || {})}) -> ${pyDumps(c.result)}`);
  console.log('\n' + r.answer + '\n');
  if (/\[\d+\]/.test(r.answer)) r.sources.forEach((h, i) => console.log(`  [${i + 1}] ${h.t}${h.s ? ' (' + h.s + ')' : ''}  ${h.kind === 'lib' ? h.url : h.file}`));
  if (r.unsupported.length) console.log(`  Not found in her sources: ${r.unsupported.slice(0, 4).join(', ')}. Double-check before you rely on it.`);
}

try {
  if (opt.q.length) show(await ask(opt.q.join(' ')));
  else {
    const rl = readline.createInterface({ input: process.stdin, output: process.stdout, prompt: 'you> ' });
    console.log(`Makima here${opt.name ? ', ' + opt.name : ''}. ${L.arts.length.toLocaleString('en-US')} articles loaded. Ask away (Ctrl+D to quit).`);
    rl.prompt();
    for await (const line of rl) { if (line.trim()) show(await ask(line.trim())); rl.prompt(); }
  }
} catch (e) {
  console.error(/fetch failed|ECONNREFUSED/.test(String(e && (e.cause || e.message))) ? `Can't reach llama-server at ${opt.server}. Start it with: llama-server -m makima-v1.gguf --port 8080 -c 4096` : String(e && e.message || e));
  process.exit(1);
}
