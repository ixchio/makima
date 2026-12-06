// Makima's library worker: downloads the space library, builds the search index, answers searches.
import { Index, search, focusFacts, missingNames } from './retr.js';
let lib = null, user = null, libDocs = [], arts = [], userFiles = [];

async function fetchGz(url, total, tag) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  const reader = res.body.getReader(), parts = [];
  let got = 0, last = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value); got += value.byteLength;
    if (got - last > 200000) { last = got; postMessage({ type: 'progress', tag, got, total }); }
  }
  postMessage({ type: 'progress', tag, got: total, total });
  const blob = new Blob(parts);
  const text = await new Response(blob.stream().pipeThrough(new DecompressionStream('gzip'))).text();
  return JSON.parse(text);
}

function buildUser() {
  const docs = [];
  for (const f of userFiles) for (const c of f.chunks) docs.push({ a: 'u' + f.id, t: f.name, s: c.s, x: c.x, file: f.id });
  user = docs.length ? new Index(docs, lib) : null;
}

function describe(src, i) {
  if (src === 0) {
    const d = libDocs[i], a = arts[d.a];
    return { kind: 'lib', t: d.t, s: d.s, x: d.x, url: a[1], date: a[2], facts: !!d.f };
  }
  const d = user.docs[i];
  return { kind: 'file', t: d.t, s: d.s, x: d.x, file: d.file };
}

onmessage = async (e) => {
  const m = e.data;
  try {
    if (m.type === 'init') {
      const L = await fetchGz(m.url, m.bytes, 'library');
      postMessage({ type: 'progress', tag: 'index', got: 0, total: 1 });
      arts = L.arts;
      libDocs = L.chunks.map((c) => ({ a: c[0], t: L.arts[c[0]][0], s: L.secs[c[1]], x: c[2], f: c[3] === 1 }));
      lib = new Index(libDocs, null, { lib: true });
      postMessage({ type: 'ready', articles: arts.length, chunks: libDocs.length, license: L.license, date: L.date });
    } else if (m.type === 'search') {
      const idx = m.mode === 'files' ? [null, user] : m.mode === 'library' ? [lib, null] : [lib, user];
      const hits = search(idx, m.q, m.k || 3, 2).map((h) => {
        const d = describe(h.src, h.i);
        if (m.focus && d.facts) d.x = focusFacts(d.x, m.q);   // the fields the question names go first
        return d;
      });
      const known = { has: (k) => (lib && lib.alias.has(k)) || (user && user.alias.has(k)) };
      const missing = missingNames(m.name || m.q, hits.map((h) => `${h.t}${h.s ? ` (${h.s})` : ''}: ${h.x}`), known);
      postMessage({ type: 'result', id: m.id, hits, missing });
    } else if (m.type === 'files') {
      userFiles = m.files; buildUser();
      postMessage({ type: 'result', id: m.id, chunks: user ? user.docs.length : 0 });
    }
  } catch (err) {
    postMessage({ type: 'error', id: m.id, message: String(err && err.message || err) });
  }
};
