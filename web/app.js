// Makima page: loads the engine, brain and library, then chats with sources, tools and your own files.
import { Wllama } from './esm/index.js';
import { run as runBuiltin, pyDumps, BUILTIN } from './tools.js';

const MAN = window.MAKIMA_FILES || {
  engine: ['engine/wllama.wasm', 10838652], compat: ['engine/wllama-compat.wasm', 17641894],
  brain: [], library: ['library.wasm', 6644656],
};
const SYS_BASE = "You are Makima, a witty space copilot made by ixchio. You run offline. Answer from the notes and cite them like [1]. If the notes don't have the answer, say so. Never make things up.";
const TOOLS_LINE = 'Tools: calc, convert, rocket_dv, weight_on, light_delay, mars_time';
const TOOL_HEAD = (t) => '# Tools\nYou may call one or more functions to assist with the user query. You are provided with function signatures within <tools></tools> XML tags.\n<tools>\n' + t + '\n</tools>\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>';
const SAMPLING = { temperature: 0, top_k: 20, top_p: 0.9 };   // greedy: the same question gets the same answer, as in testing
const FOCUS = false;   // put the quick-facts fields a question names first (set from the scores)
const BUILTIN_INFO = {
  calc: ['Calculator', 'What is 2^20?'], convert: ['Unit converter', 'Convert 7.8 km/s to mph'],
  rocket_dv: ['Rocket equation (delta-v)', 'Delta-v with isp 350 s, 10 t wet, 2 t dry?'],
  weight_on: ['Your weight on other worlds', 'What would I weigh on Mars if I am 70 kg?'],
  light_delay: ['Light and radio delay', 'How long does light take to reach Jupiter?'],
  mars_time: ['Clock on Mars', 'What time is it on Mars?'],
};
const EXAMPLE_TOOL = {
  name: 'orbit_period', on: false,
  desc: 'Orbital period of a circular orbit around Earth at a given altitude',
  params: '{\n  "altitude_km": {"description": "Height above the surface in km", "type": "float"}\n}',
  code: 'const r = (6371 + Number(args.altitude_km)) * 1000;\nconst t = 2 * Math.PI * Math.sqrt(r ** 3 / 3.986004e14);\nreturn { minutes: Math.round(t / 6) / 10 };',
  test: '{"altitude_km": 420}',
};

// ---------- small helpers
const $ = (s, r = document) => r.querySelector(s);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const mb = (b) => (b / 1e6).toFixed(b < 1e7 ? 1 : 0) + ' MB';
const store = {
  get(k, d) { try { const v = localStorage.getItem(k); return v === null ? d : JSON.parse(v); } catch { return d; } },
  set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch {} },
};
const S = {
  name: store.get('mk.name', ''), mode: store.get('mk.mode', 'both'), tools: store.get('mk.tools', [EXAMPLE_TOOL]),
  turns: [], busy: false, ctrl: null, ready: false, files: [], w: null, lastUser: '',
};

// ---------- downloads with progress
async function fetchBlob(url, total, onBytes) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  const reader = res.body.getReader(), parts = [];
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value); onBytes(value.byteLength);
  }
  return new Blob(parts);
}
function meter(id, total) {
  let got = 0;
  const bar = $('#p' + id), txt = $('#t' + id);
  const show = () => { bar.style.width = Math.min(100, got / total * 100).toFixed(1) + '%'; txt.textContent = `${mb(got)} / ${mb(total)}`; };
  show();
  return { add(n) { got += n; show(); }, set(n) { got = n; show(); }, done() { got = total; show(); } };
}
function relaxedSimd() {
  try { return WebAssembly.validate(new Uint8Array([0,97,115,109,1,0,0,0,1,5,1,96,0,1,123,3,2,1,0,10,15,1,13,0,65,0,253,15,65,0,253,15,253,128,2,11])); } catch { return false; }
}
const needCompat = () => !WebAssembly.Suspending || !relaxedSimd();

// ---------- library worker
let worker, reqId = 0;
const pending = new Map();
function lib(msg) {
  return new Promise((resolve, reject) => { const id = ++reqId; pending.set(id, { resolve, reject }); worker.postMessage({ ...msg, id }); });
}
function startLibrary() {
  return new Promise((resolve, reject) => {
    worker = new Worker(new URL('lib-worker.js', import.meta.url), { type: 'module' });
    const m = meter('Lib', MAN.library[1]);
    worker.onmessage = (e) => {
      const d = e.data;
      if (d.type === 'progress' && d.tag === 'library') m.set(d.got);
      else if (d.type === 'progress' && d.tag === 'index') { m.done(); step('Indexing 7,501 articles'); }
      else if (d.type === 'ready') resolve(d);
      else if (d.type === 'result' && pending.has(d.id)) { pending.get(d.id).resolve(d); pending.delete(d.id); }
      else if (d.type === 'error') { if (pending.has(d.id)) { pending.get(d.id).reject(new Error(d.message)); pending.delete(d.id); } else reject(new Error(d.message)); }
    };
    worker.onerror = (e) => reject(new Error(e.message || 'library worker failed'));
    worker.postMessage({ type: 'init', url: new URL(MAN.library[0], location.href).href, bytes: MAN.library[1] });
  });
}

// ---------- loading
const step = (s) => { $('#loadStep').textContent = s; };
function status(text, cls) { $('#statusText').textContent = text; $('#dot').className = 'dot ' + (cls || ''); }
async function boot() {
  status('Loading', 'busy');
  const compat = needCompat();
  const eng = compat ? MAN.compat : MAN.engine;
  const total = eng[1] + MAN.brain.reduce((s, p) => s + p[1], 0) + MAN.library[1];
  $('#loadNote').textContent = `First visit downloads about ${Math.round(total / 1e6)} MB. Everything then runs on this device: once she's loaded you can switch to airplane mode and keep chatting.`;
  const me = meter('Engine', eng[1]), mbn = meter('Brain', MAN.brain.reduce((s, p) => s + p[1], 0));
  const libP = startLibrary();
  const engP = fetchBlob(eng[0], eng[1], me.add);
  const parts = new Array(MAN.brain.length);
  let next = 0;
  const lane = async () => { while (next < MAN.brain.length) { const i = next++; parts[i] = await fetchBlob(MAN.brain[i][0], MAN.brain[i][1], mbn.add); } };
  await Promise.all([lane(), lane()]);
  const engBlob = await engP;
  step('Starting the engine' + (compat ? ' (compatibility build for this browser)' : ''));
  const engUrl = URL.createObjectURL(new Blob([engBlob], { type: 'application/wasm' }));
  const w = new Wllama({ default: engUrl }, { suppressNativeLog: true });
  w.setCompat(compat ? { wasm: engUrl } : null);
  step('Loading the brain');
  await w.loadModel([new Blob(parts)], { n_ctx: 2048, n_batch: 512, n_gpu_layers: 0 });
  S.w = w;
  step('Opening the library');
  const info = await libP;
  S.ready = true;
  $('#loadCard').remove();
  status('On device', 'on');
  $('#sugg').hidden = false;
  $('#q').disabled = false; $('#send').disabled = false;
  hello(info);
  await restoreFiles();
}
function hello(info) {
  const n = S.name ? `, ${S.name}` : '';
  addHer(`Online${n}. I'm Makima, your offline space copilot: ${info.articles.toLocaleString('en-US')} Wikipedia articles on rockets, missions, planets, stars and physics, all on this device. Ask me something. If it's not in my library, I'll tell you instead of making it up.`);
}

// ---------- prompt
function systemPrompt(notes) {
  let s = SYS_BASE;
  if (S.name) s += ` The user is ${S.name}.`;
  s += '\n' + TOOLS_LINE;
  const mine = S.tools.filter((t) => t.on);
  if (mine.length) s += '\n' + TOOL_HEAD(mine.map(toolSchema).join('\n'));
  s += notes.length ? '\nNotes:\n' + notes.map((n, i) => `[${i + 1}] ${n}`).join('\n') : '\nNotes: none';
  return s;
}
function toolSchema(t) {
  let params = {};
  try { params = JSON.parse(t.params || '{}'); } catch {}
  return pyDumps({ type: 'function', function: { name: t.name, description: t.desc, parameters: params } });
}
function chatPrompt(sys, turns) {
  let p = `<|im_start|>system\n${sys}<|im_end|>\n\n`;
  for (const t of turns) p += t.role === 'user' ? `<|im_start|>user\n${t.content}<|im_end|>\n` : `<|im_start|>assistant\n${t.content}\n<|im_end|>\n`;
  return p + '<|im_start|>assistant\n';
}
const noteText = (h) => `${h.t}${h.s ? ` (${h.s})` : ''}: ${h.x}`;
const stripCites = (s) => s.replace(/\s?\[\d+\]/g, '').trim();
const FOLLOW = /^(and|also|what about|how about|why|so)\b|\b(it|its|it's|they|them|their|that|this|he|she|his|her|there|those|these)\b/i;

// While you type, she reads the notes your question will likely need, so pressing Send only has the question left to read.
async function notesFor(text) {
  const rq = (S.lastUser && text.split(/\s+/).length < 14 && FOLLOW.test(text)) ? text + ' ' + S.lastUser : text;
  return lib({ type: 'search', q: rq, name: text, k: 3, mode: S.mode, focus: FOCUS });   // { hits, missing }
}
function prefixPrompt(hits) {
  const p = chatPrompt(systemPrompt(hits.map(noteText)), S.turns.slice(-4).concat([{ role: 'user', content: '\u0000' }]));
  return p.slice(0, p.indexOf('\u0000'));
}
let warmTimer = null, warmedKey = '';
function scheduleWarm() {
  clearTimeout(warmTimer);
  warmTimer = setTimeout(async () => {
    const text = q.value.trim();
    if (!S.ready || S.busy || S.warm || text.length < 6) return;
    const { hits } = await notesFor(text);
    const prefix = prefixPrompt(hits);
    if (prefix === warmedKey) return;
    warmedKey = prefix;
    S.warm = S.w.createCompletion({ prompt: prefix, max_tokens: 0, ...SAMPLING }).catch(() => { warmedKey = ''; }).finally(() => { S.warm = null; });
  }, 550);
}

// A small model can get stuck repeating itself ("2222...", "cent-cent-cent"). Cut that off instead of streaming it.
const LOOP = /(.{4,}?)\1{3,}$/s;
async function gen(prompt, onText) {
  let out = '', cut = false;
  S.ctrl = new AbortController();
  try {
    await S.w.createCompletion({
      prompt, stream: true, max_tokens: 240, ...SAMPLING, stop: ['<|im_end|>', '<|end_of_text|>', '<|im_start|>'],
      abortSignal: S.ctrl.signal,
      onData: (ch) => {
        const t = ch.choices && ch.choices[0] && ch.choices[0].text;
        if (!t || cut) return;
        out += t;
        const m = out.slice(-240).match(LOOP);
        if (m) { out = out.slice(0, out.length - m[0].length + m[1].length).replace(/\s+$/, '') + ' …'; cut = true; S.ctrl.abort(); }
        onText(out);
      },
    });
  } catch (err) { if (!cut) throw err; }
  return out.replace(/\s+$/, '');
}

// ---------- tools
async function runTool(name, args) {
  if (BUILTIN.includes(name)) return runBuiltin(name, args || {}, Date.now());
  const t = S.tools.find((x) => x.on && x.name === name);
  if (!t) return { error: `unknown tool ${name}` };
  return runCustom(t, args || {});
}
function runCustom(t, args) {
  return new Promise((resolve) => {
    const src = `self.onmessage = async (e) => { try { const r = await (async (args) => {\n${t.code}\n})(e.data); postMessage({ ok: true, r: r === undefined ? null : JSON.parse(JSON.stringify(r)) }); } catch (err) { postMessage({ ok: false, e: String(err && err.message || err) }); } };`;
    let url, wk, tm;
    const done = (v) => { clearTimeout(tm); try { wk && wk.terminate(); } catch {} if (url) URL.revokeObjectURL(url); resolve(v); };
    try {
      url = URL.createObjectURL(new Blob([src], { type: 'text/javascript' }));
      wk = new Worker(url);
    } catch (err) { return done({ error: 'could not start the tool: ' + err.message }); }
    tm = setTimeout(() => done({ error: 'tool timed out after 5 s' }), 5000);
    wk.onmessage = (e) => done(e.data.ok ? e.data.r : { error: e.data.e });
    wk.onerror = (e) => { e.preventDefault(); done({ error: e.message || 'tool crashed' }); };
    wk.postMessage(args);
  });
}
const parseCalls = (s) => [...s.matchAll(/<tool_call>\s*([\s\S]*?)\s*<\/tool_call>/g)].map((m) => { try { return JSON.parse(m[1]); } catch { return null; } }).filter(Boolean);

// ---------- answer check: every number in the answer should be in the sources, the tool result or the question
function unsupported(answer, hay) {
  const h = hay.replace(/(\d),(?=\d{3})/g, '$1').toLowerCase();
  const nums = (stripCites(answer).match(/\d[\d,]*(?:\.\d+)?/g) || []).map((n) => n.replace(/,(?=\d{3})/g, '').replace(/[.,]$/, ''));
  return [...new Set(nums.filter((n) => (n.length >= 2 || n.includes('.')) && !h.includes(n)))];
}

// ---------- rendering
const log = $('#log'), thread = $('#thread');
const AV = '<svg viewBox="0 0 40 40" width="22" height="22" aria-hidden="true"><path d="M20 4 l4.5 12 h-9z" fill="#22120d"/><rect x="16" y="15" width="8" height="11" rx="1.5" fill="#22120d"/><path d="M17.5 26 Q20 36 22.5 26" fill="#2f5fd0"/></svg>';
function scrollDown() { log.scrollTop = log.scrollHeight; }
function addMe(text) {
  const d = document.createElement('div'); d.className = 'msg me';
  d.innerHTML = `<div class="b">${esc(text)}</div>`; thread.appendChild(d); scrollDown();
}
function addHer(text) {
  const d = document.createElement('div'); d.className = 'msg her';
  d.innerHTML = `<div class="av">${AV}</div><div><div class="t"></div></div>`;
  thread.appendChild(d);
  if (text) $('.t', d).textContent = text;
  scrollDown();
  return d;
}
function renderAnswer(el, text, nNotes) {
  const t = $('.t', el);
  t.classList.remove('wait');
  t.innerHTML = esc(text).replace(/\[(\d+)\]/g, (m, n) => (+n >= 1 && +n <= nNotes ? `<button class="cite" type="button" data-n="${n}">${n}</button>` : m));
}
function renderSources(el, hits, refused) {
  if (!hits.length) return;
  const box = document.createElement('div'); box.className = 'srcs';
  box.innerHTML = (refused ? '<div class="meta">Where she looked:</div>' : '') + hits.map((h, i) => {
    const where = h.kind === 'file' ? 'your file' : (h.s ? h.s : 'intro');
    const link = h.kind === 'lib' ? `<p><a href="${esc(h.url)}" target="_blank" rel="noopener">Read on Wikipedia</a> <span class="muted">(CC BY-SA 4.0, text as of ${esc(h.date || '2025')})</span></p>` : '';
    return `<details class="src" data-n="${i + 1}"><summary><b>${i + 1}</b><span>${esc(h.t)} <em>· ${esc(where)}</em></span></summary><div class="x"><p>${esc(h.x)}</p>${link}</div></details>`;
  }).join('');
  el.lastElementChild.appendChild(box);
}
thread.addEventListener('click', (e) => {
  const b = e.target.closest('.cite');
  if (!b) return;
  const d = b.closest('.msg').querySelector(`details.src[data-n="${b.dataset.n}"]`);
  if (d) { d.open = true; d.scrollIntoView({ block: 'nearest', behavior: 'smooth' }); }
});
const REFUSAL = /\b(not in my (notes|library)|my notes (on [^.]{1,60} )?(don't|do not)|don't have (anything|that|it)|isn't in my|isn't in the parts|no notes on|not something my notes|nothing on|nothing in my|nothing about|can't find|couldn't find|came up empty|rather say that than guess|notes are silent|never heard of|my library (doesn't|does not|has no)|outside my library|won't guess|no guessing|not going to (guess|make it up|invent))/i;

// ---------- one question
async function ask(text, quiet) {
  if (!S.ready || S.busy) return null;
  S.busy = true; setBusy(true);
  if (!quiet) addMe(text);
  const el = quiet ? null : addHer('');
  const t = el && $('.t', el);
  if (t) { t.classList.add('wait'); t.textContent = 'Checking my notes'; }
  let result = { answer: '', sources: [], tool: null };
  const t0 = performance.now();
  try {
    const { hits, missing } = await notesFor(text);
    result.sources = hits;
    const sys = systemPrompt(hits.map(noteText));
    const turns = S.turns.slice(-4).concat([{ role: 'user', content: text }]);
    if (S.warm) { try { await S.warm; } catch {} }
    if (t) t.textContent = hits.length ? `Reading ${hits.length} note${hits.length > 1 ? 's' : ''}: ${hits.map((h) => h.t).join(', ')}` : 'Thinking';
    // Her own facts (size, parameters, library) are not in the notes; don't flag them as unsupported.
    let toolNote = '', hay = hits.map((h) => h.x).join(' ') + ' ' + text + ' 49 MB 90 million 7,500 7,501 August 2025';
    const show = (s) => { if (t && !/^\s*<tool/.test(s)) renderAnswer(el, s, hits.length); else if (t) t.textContent = 'Running a tool'; scrollDown(); };
    // A name none of her notes mention ("the Valtara-4 rocket") gets an honest "not in my notes" without asking the model.
    let out = missing && missing.length
      ? `I don't have anything on ${missing[0]} in my notes. It might be newer than August 2025, very obscure, or not a real thing.`
      : await gen(chatPrompt(sys, turns), show);
    if (missing && missing.length) result.nameCheck = missing;
    if (/^\s*<tool_call>/.test(out)) {
      const calls = parseCalls(out).slice(0, 3);
      if (!calls.length) throw new Error('she wrote a tool call I could not read');
      const extra = [{ role: 'assistant', content: out.trim() }];
      const lines = [];
      for (const c of calls) {
        const res = await runTool(c.name, c.arguments || {});
        const dump = pyDumps(res);
        extra.push({ role: 'user', content: '<tool_response>\n' + dump + '\n</tool_response>' });
        lines.push(`${c.name}(${esc(JSON.stringify(c.arguments || {}))}) → ${esc(dump)}`);
        hay += ' ' + dump + ' ' + JSON.stringify(c.arguments || {});
      }
      toolNote = lines.join('<br>');
      result.tool = calls;
      if (t) t.textContent = 'Got the numbers, writing it up';
      out = await gen(chatPrompt(sys, turns.concat(extra)), show);
      if (/<tool_call>/.test(out)) out = "I tried to chain two tools there, and I only do one round per question. Ask me one thing at a time.";
    }
    result.answer = out;
    S.turns.push({ role: 'user', content: text }, { role: 'assistant', content: stripCites(out) || out });
    S.lastUser = text;
    if (el) {
      renderAnswer(el, out || '...', hits.length);
      const refused = REFUSAL.test(out);
      if (toolNote) { const d = document.createElement('div'); d.className = 'tool'; d.innerHTML = toolNote; el.lastElementChild.appendChild(d); }
      const cited = /\[\d+\]/.test(out);
      if (cited || refused) renderSources(el, hits, refused && !cited);
      const miss = unsupported(out, hay);
      if (miss.length && !refused) {
        const d = document.createElement('div'); d.className = 'warn';
        d.textContent = `Not found in her sources: ${miss.slice(0, 4).join(', ')}. Double-check before you rely on it.`;
        el.lastElementChild.appendChild(d);
      }
      result.unsupported = refused ? [] : miss;
      const m = document.createElement('div'); m.className = 'meta took';
      m.textContent = `${((performance.now() - t0) / 1000).toFixed(1)} s on this device` + (result.tool ? ` · used ${result.tool.map((c) => c.name).join(', ')}` : '');
      el.lastElementChild.appendChild(m);
    }
    result.seconds = (performance.now() - t0) / 1000;
  } catch (err) {
    if (err && (err.name === 'WllamaAbortError' || /abort/i.test(err.message || ''))) { if (t) t.textContent = (t.textContent || '') + ' [stopped]'; }
    else { console.error(err); if (t) t.textContent = 'Something broke on my side: ' + (err.message || err); result.error = String(err.message || err); }
  } finally {
    S.busy = false; setBusy(false); S.ctrl = null; scrollDown();
  }
  return result;
}
function setBusy(b) {
  status(b ? 'Thinking' : 'On device', b ? 'busy' : 'on');
  $('#send').textContent = b ? 'Stop' : 'Send';
  $('#send').classList.toggle('pri', !b);
}

// ---------- composer
const q = $('#q');
q.addEventListener('input', () => { q.style.height = 'auto'; q.style.height = Math.min(160, q.scrollHeight) + 'px'; scheduleWarm(); });
q.addEventListener('keydown', (e) => { if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); $('#ask').requestSubmit(); } });
$('#ask').addEventListener('submit', (e) => {
  e.preventDefault();
  if (S.busy) { if (S.ctrl) S.ctrl.abort(); return; }
  const v = q.value.trim();
  if (!v) return;
  q.value = ''; q.style.height = 'auto';
  $('#sugg').hidden = true;
  ask(v);
});
$('#sugg').addEventListener('click', (e) => { const b = e.target.closest('button'); if (b && S.ready && !S.busy) { $('#sugg').hidden = true; ask(b.textContent); } });

// ---------- panel and tabs
const panel = $('#panel'), scrim = $('#scrim');
function openPanel(o) { panel.classList.toggle('open', o); scrim.hidden = !o; $('#panelBtn').setAttribute('aria-expanded', String(o)); }
$('#panelBtn').addEventListener('click', () => openPanel(!panel.classList.contains('open')));
$('#closePanel').addEventListener('click', () => openPanel(false));
scrim.addEventListener('click', () => openPanel(false));
document.querySelectorAll('[role=tab]').forEach((b) => b.addEventListener('click', () => {
  document.querySelectorAll('[role=tab]').forEach((x) => x.setAttribute('aria-selected', String(x === b)));
  document.querySelectorAll('.pane').forEach((p) => { p.hidden = p.dataset.pane !== b.dataset.tab; });
}));

// ---------- settings
$('#name').value = S.name;
$('#name').addEventListener('change', () => { S.name = $('#name').value.trim().replace(/[^\p{L}\p{N} ._-]/gu, '').slice(0, 40); $('#name').value = S.name; store.set('mk.name', S.name); });
function setMode(m) { S.mode = m; store.set('mk.mode', m); document.querySelectorAll('#mode button').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.mode === m))); }
document.querySelectorAll('#mode button').forEach((b) => b.addEventListener('click', () => setMode(b.dataset.mode)));
setMode(S.mode);
$('#reset').addEventListener('click', () => { S.turns = []; S.lastUser = ''; thread.querySelectorAll('.msg').forEach((m) => m.remove()); $('#sugg').hidden = !S.ready; openPanel(false); });

// ---------- your files (kept in IndexedDB when the browser allows it)
const DB = {
  open() { return new Promise((res, rej) => { const r = indexedDB.open('makima', 1); r.onupgradeneeded = () => r.result.createObjectStore('files', { keyPath: 'id' }); r.onsuccess = () => res(r.result); r.onerror = () => rej(r.error); }); },
  async all() { try { const db = await this.open(); return await new Promise((res) => { const q = db.transaction('files').objectStore('files').getAll(); q.onsuccess = () => res(q.result || []); q.onerror = () => res([]); }); } catch { return []; } },
  async put(f) { try { const db = await this.open(); db.transaction('files', 'readwrite').objectStore('files').put(f); return true; } catch { return false; } },
  async del(id) { try { const db = await this.open(); db.transaction('files', 'readwrite').objectStore('files').delete(id); } catch {} },
};
function chunkText(text) {
  const out = []; let sec = '';
  const paras = text.replace(/\r/g, '').split(/\n\s*\n/).map((p) => p.trim()).filter(Boolean);
  let cur = [];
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
async function pdfText(file) {
  if (!window.pdfjsLib) {
    await new Promise((res, rej) => { const s = document.createElement('script'); s.src = new URL('pdf/pdf.min.js', import.meta.url).href; s.onload = res; s.onerror = () => rej(new Error('PDF reader did not load')); document.head.appendChild(s); });
    window.pdfjsLib.GlobalWorkerOptions.workerSrc = new URL('pdf/pdf.worker.min.js', import.meta.url).href;
  }
  const doc = await window.pdfjsLib.getDocument({ data: new Uint8Array(await file.arrayBuffer()) }).promise;
  const pages = [];
  for (let i = 1; i <= Math.min(doc.numPages, 300); i++) {
    const c = await (await doc.getPage(i)).getTextContent();
    pages.push(c.items.map((it) => it.str + (it.hasEOL ? '\n' : ' ')).join(''));
  }
  return pages.join('\n\n');
}
async function fileToText(file) {
  const n = file.name.toLowerCase();
  if (n.endsWith('.pdf')) return pdfText(file);
  const raw = await file.text();
  if (/\.(html?|xml)$/.test(n)) { const d = new DOMParser().parseFromString(raw, 'text/html'); d.querySelectorAll('script,style,nav,footer').forEach((x) => x.remove()); return (d.body ? d.body.innerText || d.body.textContent : raw).replace(/\n{3,}/g, '\n\n'); }
  if (n.endsWith('.json')) { try { return jsonToText(JSON.parse(raw)); } catch { return raw; } }
  if (/\.(csv|tsv)$/.test(n)) return csvToText(raw, n.endsWith('.tsv') ? '\t' : ',');
  return raw;
}
function jsonToText(v, path = '') {
  if (Array.isArray(v)) return v.map((x) => jsonToText(x, path)).join('\n\n');
  if (v && typeof v === 'object') {
    const flat = Object.entries(v).filter(([, x]) => x === null || typeof x !== 'object').map(([k, x]) => `${k}: ${x}`).join('; ');
    const deep = Object.entries(v).filter(([, x]) => x && typeof x === 'object').map(([k, x]) => jsonToText(x, k)).join('\n\n');
    return [flat, deep].filter(Boolean).join('\n\n');
  }
  return String(v);
}
function csvToText(raw, sep) {
  const rows = raw.split(/\r?\n/).filter((l) => l.trim()).map((l) => l.split(sep).map((c) => c.replace(/^"|"$/g, '').trim()));
  if (rows.length < 2) return raw;
  const head = rows[0];
  return rows.slice(1).map((r) => r.map((c, i) => `${head[i] || 'col' + (i + 1)}: ${c}`).join('; ')).join('\n\n');
}
async function addFiles(list) {
  for (const file of list) {
    const row = document.createElement('div'); row.className = 'item'; row.innerHTML = `<div><b>${esc(file.name)}</b><small>Reading</small></div>`;
    $('#fileList').appendChild(row);
    try {
      if (file.size > 30e6) throw new Error('bigger than 30 MB');
      const text = (await fileToText(file)).trim();
      if (!text) throw new Error('no text found in it');
      const name = file.name.replace(/\.[^.]+$/, '');
      const f = { id: Date.now().toString(36) + Math.random().toString(36).slice(2, 6), name, chunks: chunkText(text), size: text.length };
      S.files.push(f);
      const saved = await DB.put(f);
      f.saved = saved;
    } catch (err) {
      row.querySelector('small').textContent = 'Could not read it: ' + err.message;
      continue;
    }
    row.remove();
  }
  await syncFiles();
}
async function syncFiles() {
  if (worker && S.ready) await lib({ type: 'files', files: S.files.map((f) => ({ id: f.id, name: f.name, chunks: f.chunks })) });
  $('#fileList').innerHTML = S.files.map((f) => `<div class="item"><div><b>${esc(f.name)}</b><small>${f.chunks.length} passage${f.chunks.length === 1 ? '' : 's'}${f.saved === false ? ', kept until you close the page' : ''}</small></div><div class="acts"><button class="btn" type="button" data-del="${esc(f.id)}">Remove</button></div></div>`).join('') || '<p class="muted">No files yet.</p>';
}
async function restoreFiles() { S.files = (await DB.all()).map((f) => ({ ...f, saved: true })); await syncFiles(); }
$('#fileList').addEventListener('click', async (e) => {
  const b = e.target.closest('[data-del]'); if (!b) return;
  S.files = S.files.filter((f) => f.id !== b.dataset.del); await DB.del(b.dataset.del); await syncFiles();
});
$('#fileIn').addEventListener('change', (e) => { addFiles([...e.target.files]); e.target.value = ''; });
const drop = $('#drop');
['dragenter', 'dragover'].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add('over'); }));
['dragleave', 'drop'].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove('over'); }));
drop.addEventListener('drop', (e) => { if (e.dataTransfer && e.dataTransfer.files.length) addFiles([...e.dataTransfer.files]); });
drop.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); $('#fileIn').click(); } });
drop.tabIndex = 0;

// ---------- tools tab
$('#builtinList').innerHTML = BUILTIN.map((n) => `<div class="item"><div><b>${BUILTIN_INFO[n][0]}</b><small><code>${n}</code></small></div><div class="acts"><button class="btn" type="button" data-try="${esc(BUILTIN_INFO[n][1])}">Try</button></div></div>`).join('');
$('#builtinList').addEventListener('click', (e) => { const b = e.target.closest('[data-try]'); if (b && S.ready && !S.busy) { openPanel(false); $('#sugg').hidden = true; ask(b.dataset.try); } });
function drawTools() {
  $('#toolList').innerHTML = S.tools.map((t, i) => `<div class="item"><div><b><code>${esc(t.name)}</code></b><small>${esc(t.desc)}</small></div><div class="acts"><button class="btn" type="button" data-on="${i}" aria-pressed="${t.on}">${t.on ? 'On' : 'Off'}</button><button class="btn" type="button" data-edit="${i}">Edit</button><button class="btn" type="button" data-rm="${i}">Delete</button></div></div>`).join('') || '<p class="muted">No tools of your own yet.</p>';
}
function editTool(t) { $('#tName').value = t.name; $('#tDesc').value = t.desc; $('#tParams').value = t.params; $('#tCode').value = t.code; $('#tTest').value = t.test || '{}'; }
function formTool() {
  const name = $('#tName').value.trim();
  if (!/^[a-zA-Z_][a-zA-Z0-9_]{0,40}$/.test(name)) throw new Error('Name: letters, digits and _ only, like orbit_period');
  if (BUILTIN.includes(name)) throw new Error('That name belongs to a built-in tool');
  JSON.parse($('#tParams').value || '{}');
  return { name, desc: $('#tDesc').value.trim() || name, params: $('#tParams').value.trim() || '{}', code: $('#tCode').value, test: $('#tTest').value.trim(), on: true };
}
function out(s) { const o = $('#tOut'); o.hidden = false; o.textContent = s; }
$('#toolList').addEventListener('click', (e) => {
  const b = e.target.closest('button'); if (!b) return;
  if (b.dataset.on) { const t = S.tools[+b.dataset.on]; t.on = !t.on; }
  if (b.dataset.edit) editTool(S.tools[+b.dataset.edit]);
  if (b.dataset.rm) S.tools.splice(+b.dataset.rm, 1);
  store.set('mk.tools', S.tools); drawTools();
});
$('#tRun').addEventListener('click', async () => {
  try { const t = formTool(); const r = await runCustom(t, JSON.parse(t.test || '{}')); out('Result: ' + pyDumps(r)); } catch (err) { out('Error: ' + err.message); }
});
$('#tSave').addEventListener('click', () => {
  try { const t = formTool(); const i = S.tools.findIndex((x) => x.name === t.name); if (i >= 0) S.tools[i] = t; else S.tools.push(t); store.set('mk.tools', S.tools); drawTools(); out(`Saved. ${t.name} is on: she sees it in every question now.`); } catch (err) { out('Error: ' + err.message); }
});
drawTools(); editTool(S.tools[0] || EXAMPLE_TOOL);

// ---------- build tab text
const sysShape = SYS_BASE + ' The user is NAME.\n' + TOOLS_LINE + '\nNotes:\n[1] Title (Section): passage text\n[2] Title: passage text\n[3] Title (Quick facts): Height: 121 m; Stages: 2';
const chatShape = '<|im_start|>system\n{system}<|im_end|>\n\n<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n{answer}\n<|im_end|>\n';
const toolShape = TOOLS_LINE + '\n' + TOOL_HEAD('{"type": "function", "function": {"name": "orbit_period", "description": "...", "parameters": {"altitude_km": {"description": "...", "type": "float"}}}}') + '\nNotes:\n...';
$('#fmtSys').textContent = sysShape; $('#fmtChat').textContent = chatShape; $('#fmtTools').textContent = toolShape;
$('#copyFmt').addEventListener('click', async () => { try { await navigator.clipboard.writeText(sysShape + '\n\n' + chatShape + '\n\n' + toolShape); $('#copyFmt').textContent = 'Copied'; } catch { $('#copyFmt').textContent = 'Copy blocked here: select the text instead'; } });

// ---------- stars for the night sky
{
  const g = document.getElementById('stars'); let s = 7, h = '';
  for (let i = 0; i < 70; i++) { s = s * 16807 % 2147483647; const x = s % 1200; s = s * 16807 % 2147483647; const y = s % 230; s = s * 16807 % 2147483647; h += `<circle cx="${x}" cy="${y}" r="${(s % 3 + 2) / 3}"/>`; }
  g.innerHTML = h;
  const dark = () => { const t = document.documentElement.dataset.theme; return t ? t === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches; };
  const paint = () => g.setAttribute('opacity', dark() ? '.85' : '0');
  paint(); matchMedia('(prefers-color-scheme: dark)').addEventListener('change', paint);
  new MutationObserver(paint).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
}

// ---------- console API for builders
window.makima = {
  ask: (text) => ask(text, false),
  search: async (q, k = 3) => (await lib({ type: 'search', q, k, mode: S.mode })).hits,
  prompt: (notes = []) => systemPrompt(notes),
};

boot().catch((err) => {
  console.error(err);
  status('Failed', '');
  step('She could not start: ' + (err && err.message || err) + '. Reload to try again; a recent Chrome, Safari or Firefox is needed.');
});
