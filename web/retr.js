// BM25 search over Makima's library. JS twin of mk/retr.py: same tokens, synonyms, title and acronym
// aliases, opening-passage and quick-facts bonuses, popularity prior, word-pair rerank, per-article cap.
const STOP = new Set(`a an the of in on at to for from by with and or is are was were be been being it its this that these those
what which who whom whose when where why how do does did can could would should will shall may might must has have had
i you he she we they me my your our their his her them us about into than then there here as also not no yes so if but
just very much many more most some any all each other such only own same too s t don tell please makima explain know
give list hey hi ok okay like get got thing things whats im youre wanna gonna let lets say said one ever really stand`.split(/\s+/));
const SYN = { tall: ['height'], high: ['height', 'altitude'], height: ['tall'], heavy: ['mass'], weigh: ['mass'],
  weight: ['mass'], big: ['diameter', 'radius', 'size', 'mass'], large: ['diameter', 'radius', 'size'],
  size: ['diameter', 'radius'], wide: ['diameter'], far: ['distance'], distance: ['far'], hot: ['temperature'],
  cold: ['temperature'], fast: ['speed', 'velocity'], speed: ['velocity'], velocity: ['speed'], built: ['manufacturer'],
  build: ['manufacturer'], made: ['manufacturer'], make: ['manufacturer'], manufactured: ['manufacturer'],
  cost: ['price'], expensive: ['cost'], price: ['cost'], old: ['age'], die: ['died'], death: ['died'], dead: ['died'],
  long: ['length', 'duration'], moons: ['satellites'], moon: ['satellite'], crew: ['members'], fuel: ['propellant'],
  founded: ['founder'], founder: ['founded'], spin: ['rotation'], day: ['rotation'], year: ['orbital', 'period'],
  thrust: ['thrust'], engines: ['engine', 'powered'], engine: ['powered'], gravity: ['gravity'],
  discovered: ['discovery'], discover: ['discovered', 'discovery'], launched: ['launch'], launch: ['launch'],
  spacewalk: ['eva'], spacewalks: ['eva', 'evas'], isp: ['impulse', 'specific'], radius: ['radius'],
  human: ['person'], humans: ['people'], closest: ['nearest'], nearest: ['closest'], biggest: ['largest'],
  largest: ['biggest'], created: ['established', 'formed', 'founded'], invented: ['developed', 'first'],
  hottest: ['hot'], smallest: ['small'] };
const TITLE3 = new Set(['sun', 'iss', 'esa', 'mir', 'jpl', 'sls', 'eva', 'ula', 'hst', 'leo', 'geo', 'gto', 'rtg', 'cmb', 'ksc', 'mro', 'lro', 'hls', 'bfr']);
const ACRO = { iss: 'International Space Station', jwst: 'James Webb Space Telescope', hst: 'Hubble Space Telescope',
  sls: 'Space Launch System', esa: 'European Space Agency', cnsa: 'China National Space Administration',
  leo: 'Low Earth orbit', geo: 'Geostationary orbit', gto: 'Geostationary transfer orbit',
  eva: 'Extravehicular activity', rtg: 'Radioisotope thermoelectric generator',
  seti: 'Search for extraterrestrial intelligence', cmb: 'Cosmic microwave background',
  dart: 'Double Asteroid Redirection Test', jpl: 'Jet Propulsion Laboratory', ula: 'United Launch Alliance',
  ksc: 'Kennedy Space Center', mro: 'Mars Reconnaissance Orbiter', lro: 'Lunar Reconnaissance Orbiter',
  tess: 'Transiting Exoplanet Survey Satellite', hls: 'Starship HLS', bfr: 'SpaceX Starship',
  xai: 'XAI (company)', tiangong: 'Tiangong space station' };
const has = (o, k) => Object.prototype.hasOwnProperty.call(o, k);
export function stem(w) {
  if (w.length > 6 && w.endsWith('ing')) return w.slice(0, -3);
  if (w.length > 5 && w.endsWith('ed')) return w.slice(0, -2);
  if (w.length > 4 && w.endsWith('ies')) return w.slice(0, -3) + 'y';
  if (w.length > 4 && w.endsWith('s') && !w.endsWith('ss') && !w.endsWith('us')) return w.slice(0, -1);
  return w;
}
const words = (s) => String(s).toLowerCase().match(/[a-z0-9]+/g) || [];
const madeOf = (s) => String(s).toLowerCase().replace(/\bmade of\b/g, 'composition');
export const toks = (s) => words(s).filter((w) => !STOP.has(w)).map(stem);
export function qtoks(s) {
  const raw = words(madeOf(s)).filter((w) => !STOP.has(w)), out = raw.map(stem);
  for (const w of raw) for (const x of (has(SYN, w) ? SYN[w] : [])) out.push(stem(x));
  return out;
}
export function normTitle(t) { return words(String(t).replace(/\s*\(.*?\)\s*/g, ' ')).join(' '); }

// One BM25 index. Several can share collection stats (user files use the library's df and length norm).
// opts.lib: the built-in library (acronyms, unique title-ending aliases, popularity prior by article rank).
export class Index {
  constructor(docs, base, opts = {}) {   // docs: [{t, s, x, a, f}] ; base: optional Index whose stats to share
    this.docs = docs; const N = docs.length;
    const vocab = base ? base.vocab : new Map(), dfL = [], dl = new Float32Array(N), per = [];
    let nPost = 0;
    for (let i = 0; i < N; i++) {
      const d = docs[i], tt = toks(d.x).concat(toks(d.t), toks(d.t), toks(d.s));
      dl[i] = tt.length;
      const cnt = new Map();
      for (const w of tt) cnt.set(w, (cnt.get(w) || 0) + 1);
      const row = [];
      for (const [w, n] of cnt) {
        let j = vocab.get(w);
        if (j === undefined) { j = vocab.size; vocab.set(w, j); }
        row.push(j, n); dfL[j] = (dfL[j] || 0) + 1; nPost++;
      }
      per.push(row);
    }
    this.vocab = vocab;
    const V = vocab.size;
    let idf;
    if (base) {   // shared stats: N and df add up, average length from the library
      const Nt = base.N + N; idf = new Float32Array(V);
      for (let j = 0; j < V; j++) { const df = (base.df[j] || 0) + (dfL[j] || 0); idf[j] = Math.log(1 + (Nt - df + 0.5) / (df + 0.5)); }
      this.avg = base.avg;
    } else {
      idf = new Float32Array(V);
      for (let j = 0; j < V; j++) { const df = dfL[j] || 0; idf[j] = Math.log(1 + (N - df + 0.5) / (df + 0.5)); }
      let s = 0; for (let i = 0; i < N; i++) s += dl[i]; this.avg = s / Math.max(1, N);
    }
    this.N = N; this.df = Int32Array.from({ length: V }, (_, j) => dfL[j] || 0); this.idf = idf;
    // postings by term (CSR)
    const start = new Int32Array(V + 1);
    for (const row of per) for (let k = 0; k < row.length; k += 2) start[row[k] + 1]++;
    for (let j = 0; j < V; j++) start[j + 1] += start[j];
    const fill = start.slice(0, V), pd = new Int32Array(nPost), pw = new Float32Array(nPost);
    const k1 = 1.2, b = 0.75;
    for (let i = 0; i < N; i++) {
      const row = per[i], norm = k1 * (1 - b + b * dl[i] / this.avg);
      for (let k = 0; k < row.length; k += 2) {
        const j = row[k], tf = row[k + 1], p = fill[j]++;
        pd[p] = i; pw[p] = idf[j] * tf * (k1 + 1) / (tf + norm);
      }
    }
    this.start = start; this.pd = pd; this.pw = pw;
    // title aliases -> article ids; chunks per article; opening passage; quick-facts field names; prior
    this.alias = new Map(); this.artChunks = new Map(); this.first = new Map(); this.fkeys = new Map();
    const add = (k, a) => { if (!this.alias.has(k)) this.alias.set(k, []); if (!this.alias.get(k).includes(a)) this.alias.get(k).push(a); };
    const titles = [];
    for (let i = 0; i < N; i++) {
      const d = docs[i], a = d.a;
      if (!this.artChunks.has(a)) {
        this.artChunks.set(a, []); titles.push([a, d.t]);
        const nt = normTitle(d.t);
        if (nt) add(nt, a);
        for (const pre of ['spacex ', 'nasa ', 'esa ', 'isro ', 'jaxa ']) if (nt.startsWith(pre) && nt.length > pre.length + 2) add(nt.slice(pre.length), a);
      }
      this.artChunks.get(a).push(i);
      if (!d.f && !this.first.has(a)) this.first.set(a, i);
      if (d.f) {
        const ks = new Set();
        for (const part of d.x.split('; ')) { const c = part.indexOf(': '); if (c >= 0) for (const w of toks(part.slice(0, c))) ks.add(w); }
        this.fkeys.set(i, ks);
      }
    }
    this.pop = new Float32Array(N);
    if (opts.lib) {
      const byt = new Map(titles.map(([a, t]) => [t, a]));
      for (const k of Object.keys(ACRO)) if (byt.has(ACRO[k])) add(k, byt.get(ACRO[k]));
      const full = new Set(this.alias.keys()), suf = new Map();
      for (const [a, t] of titles) {
        const ws = normTitle(t).split(' ');
        for (let n = 2; n < ws.length; n++) {
          const g = ws.slice(-n).join(' ');
          if (!suf.has(g)) suf.set(g, new Set());
          suf.get(g).add(a);
        }
      }
      for (const [g, s] of suf) if (s.size === 1 && !full.has(g)) this.alias.set(g, [...s]);
      for (let i = 0; i < N; i++) this.pop[i] = 2 * Math.max(0, 1 - docs[i].a / 3000);
    }
    this.sc = new Float32Array(N);
  }
  titleHits(q) {
    const ws = words(q), hits = new Map();
    for (let n = Math.min(6, ws.length); n > 0; n--) {
      for (let s = 0; s + n <= ws.length; s++) {
        const g = ws.slice(s, s + n).join(' ');
        if (n === 1 && (STOP.has(g) || (g.length < 4 && !TITLE3.has(g)))) continue;
        for (const a of this.alias.get(g) || []) hits.set(a, Math.max(hits.get(a) || 0, n));
      }
    }
    return hits;
  }
  // [[score, doc], ...] for docs that match, best first (top 100 after the word-pair rerank)
  scores(q, exclude) {
    const sc = this.sc; sc.fill(0);
    const qt = qtoks(q);
    for (const w of qt) {
      const j = this.vocab.get(w);
      if (j === undefined || j >= this.start.length - 1) continue;
      for (let p = this.start[j]; p < this.start[j + 1]; p++) sc[this.pd[p]] += this.pw[p];
    }
    const qs = new Set(qt);
    for (const [a, n] of this.titleHits(q)) {
      for (const i of this.artChunks.get(a) || []) {
        sc[i] += 4 + 2 * n;
        if (this.first.get(a) === i) sc[i] += 2;
        const ks = this.fkeys.get(i);
        if (ks && [...qs].some((w) => ks.has(w))) sc[i] += 12;
      }
    }
    for (let i = 0; i < sc.length; i++) if (sc[i] > 0) sc[i] += this.pop[i];
    if (exclude) for (const i of exclude) if (i < sc.length) sc[i] = -1;
    let top = [];
    for (let i = 0; i < sc.length; i++) if (sc[i] > 0) top.push(i);
    top.sort((x, y) => sc[y] - sc[x] || x - y);
    top = top.slice(0, 100);
    const rw = words(madeOf(q)).filter((w) => !STOP.has(w)).map(stem), pairs = new Set();
    for (let k = 0; k + 1 < rw.length; k++) pairs.add(rw[k] + ' ' + rw[k + 1]);
    if (pairs.size) {
      for (const i of top) {
        const tt = toks(this.docs[i].t + ' ' + this.docs[i].x), seen = new Set();
        for (let k = 0; k + 1 < tt.length; k++) { const p = tt[k] + ' ' + tt[k + 1]; if (pairs.has(p)) seen.add(p); }
        sc[i] += 1.5 * seen.size;
      }
      top.sort((x, y) => sc[y] - sc[x]);   // stable: ties keep the earlier order
    }
    return top.map((i) => [sc[i], i]);
  }
}
// Merge library and user-file results, best first, at most perArticle chunks from one article.
export function search(indexes, q, k = 3, perArticle = 2) {
  const all = [];
  indexes.forEach((ix, n) => { if (ix) for (const [s, i] of ix.scores(q)) all.push([s, n, i]); });
  all.sort((x, y) => y[0] - x[0] || x[1] - y[1]);   // stable inside one index
  const out = [], per = new Map();
  for (const [s, n, i] of all) {
    const key = n + ':' + indexes[n].docs[i].a;
    if ((per.get(key) || 0) >= perArticle) continue;
    per.set(key, (per.get(key) || 0) + 1); out.push({ src: n, i, score: s });
    if (out.length === k) break;
  }
  return out;
}

// Put the quick-facts fields the question asks about first ("How tall..." -> "Height: ..." leads the note). Twin of retr.py.
const FACT_KEYS = new Set(["Function", "Manufacturer", "Country of origin", "Height", "Diameter", "Mass", "Stages", "Total launches", "Success(es)", "Failure(s)", "Landings", "First flight", "Last flight", "Status", "Launch sites", "Cost per launch", "Powered by", "Maximum thrust", "Thrust", "Specific impulse", "Burn time", "Propellant", "Engine", "Mission type", "Operator", "Launch date", "Rocket", "Launch site", "Launch mass", "Dry mass", "Power", "Mission duration", "Landing date", "Landing site", "Crew size", "Members", "Crew", "Spacecraft", "Born", "Died", "Nationality", "Occupation", "Time in space", "Missions", "Total EVAs", "Total EVA time", "Selection", "Rank", "Alma mater", "Known for", "Fields", "Institutions", "Awards", "Discovered by", "Discovery date", "Named after", "Mean radius", "Equatorial radius", "Surface gravity", "Escape velocity", "Orbital period (sidereal)", "Orbital period", "Sidereal rotation period", "Synodic rotation period", "Rotation period", "Axial tilt", "Semi-major axis", "Average orbital speed", "Known satellites", "Satellite of", "Surface pressure", "Composition by volume", "Temperature", "Mean surface temperature", "Surface temp.", "Mean density", "Volume", "Surface area", "Age", "Distance", "Constellation", "Spectral type", "Luminosity", "Radius", "Apparent magnitude (V)", "Founded", "Founder", "Founders", "Headquarters", "Key people", "Employees", "Website", "Type", "Owner(s)", "Industry", "Products", "Services", "Revenue", "Parent", "Perigee altitude", "Apogee altitude", "Period", "Inclination", "Regime", "Decay date", "Location", "Altitude", "Wavelength", "Telescope style", "Diameter", "Collecting area", "Focal length", "Built", "First light", "Area", "Established", "Coordinates", "Orbit", "Speed", "Orbital speed", "Applications", "Design life", "Payload to LEO", "Capacity", "Formed", "Administrator", "Director General", "Annual budget", "Budget", "Primary spaceports", "Preceding agency", "Owner"]);
export function focusFacts(x, q) {
  const fields = [];
  for (const p of x.split('; ')) {
    const c = p.indexOf(': '), k = c >= 0 ? p.slice(0, c) : null;
    if ((k !== null && FACT_KEYS.has(k)) || !fields.length) fields.push([k, p]);
    else fields[fields.length - 1][1] += '; ' + p;
  }
  const qs = new Set(qtoks(q));
  const hit = [];
  fields.forEach((f, i) => { if (f[0] && toks(f[0]).some((w) => qs.has(w))) hit.push(i); });
  if (!hit.length) return x;
  return hit.map((i) => fields[i][1]).concat(fields.filter((_, i) => !hit.includes(i)).map((f) => f[1])).join('; ');
}

// Names in the question that none of the notes mention ("the Valtara-4 rocket"). The page answers those with
// "not in my notes" without asking the model: a small model is easily talked into describing things that don't exist.
// Twin of missing_names in retr.py.
const ASK = new Set(`what who whom whose when where why how which is are was were do does did can could would should will tell
explain describe give list show name please hey hi okay ok so and but if i im i'm my me you your makima the a an
in on of for to from at by with about into`.split(/\s+/));
const fold = (s) => String(s).normalize('NFKD').replace(/\p{M}/gu, '').toLowerCase();
export function missingNames(q, notes, alias) {
  const hayT = ' ' + fold(notes.join(' ')).replace(/[^a-z0-9]+/g, ' ') + ' ';
  const out = [];
  for (const m of String(q).matchAll(/[A-Za-z0-9][A-Za-z0-9'\-]*/g)) {
    const w = m[0].replace(/'s$/, '');
    if (/^[\d.]+(e[+-]?\d+)?$/i.test(w) || /^\d+e\d+$/i.test(w)) continue;
    if (!(/^[A-Z]/.test(w) || /[A-Za-z]-?\d|\d-?[A-Za-z]/.test(w))) continue;
    if (ASK.has(w.toLowerCase()) || w.length < 3) continue;
    const f = fold(w).replace(/[^a-z0-9]+/g, ' ').trim();
    if (!f || (alias && alias.has(f)) || has(ACRO, f)) continue;
    if (!hayT.includes(' ' + f + ' ')) out.push(w);
  }
  return out;
}
