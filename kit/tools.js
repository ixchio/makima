// Makima's built-in tools. JS twin of tools.py: results must print exactly like Python's json.dumps.
export class F { constructor(v) { this.v = v; } }           // a value Python would print as a float
const f = (v) => new F(v);

function pyFloat(x) {
  if (!isFinite(x)) return x > 0 ? 'Infinity' : (x < 0 ? '-Infinity' : 'NaN');
  const a = Math.abs(x);
  if (a !== 0 && (a < 1e-4 || a >= 1e16)) {
    let [m, e] = x.toExponential().split('e');
    const sign = e[0] === '-' ? '-' : '+'; e = e.replace(/^[+-]/, '');
    return m + 'e' + sign + (e.length < 2 ? '0' + e : e);
  }
  if (Number.isInteger(x)) return x.toFixed(1);
  return String(x);
}
function pyStr(s) {
  return '"' + String(s).replace(/[\\"\u0000-\u001f]/g, (c) => ({ '\\': '\\\\', '"': '\\"', '\n': '\\n', '\r': '\\r', '\t': '\\t', '\b': '\\b', '\f': '\\f' }[c] || '\\u' + c.charCodeAt(0).toString(16).padStart(4, '0'))) + '"';
}
export function pyDumps(o) {
  if (o instanceof F) return pyFloat(o.v);
  if (o === null || o === undefined) return 'null';
  if (typeof o === 'boolean') return o ? 'true' : 'false';
  if (typeof o === 'number') return Number.isInteger(o) ? String(o) : pyFloat(o);
  if (typeof o === 'string') return pyStr(o);
  if (Array.isArray(o)) return '[' + o.map(pyDumps).join(', ') + ']';
  return '{' + Object.entries(o).map(([k, v]) => pyStr(k) + ': ' + pyDumps(v)).join(', ') + '}';
}

const G = { Mercury: 3.70, Venus: 8.87, Earth: 9.81, Moon: 1.62, Mars: 3.72, Jupiter: 24.79, Saturn: 10.44,
  Uranus: 8.69, Neptune: 11.15, Pluto: 0.62, Sun: 274.0, Titan: 1.352, Europa: 1.315, Ganymede: 1.428, Io: 1.796,
  Callisto: 1.235, Ceres: 0.28, Enceladus: 0.113, Phobos: 0.0057 };
const DIST = { Moon: [356500, 406700], Sun: [147.1e6, 152.1e6], Mercury: [77e6, 222e6], Venus: [38e6, 261e6],
  Mars: [54.6e6, 401e6], Jupiter: [588e6, 968e6], Saturn: [1.2e9, 1.66e9], Uranus: [2.58e9, 3.15e9],
  Neptune: [4.3e9, 4.69e9], Pluto: [4.28e9, 7.5e9], 'Proxima Centauri': [4.0e13, 4.0e13], ISS: [370, 460],
  'geostationary orbit': [35786, 35786] };
const C = 299792.458;

const fx = (x, d) => x.toFixed(d);
function fmtDur(s) {
  if (s < 1) return s < 0.1 ? `${fx(s * 1000, 0)} ms` : `${fx(s, 2)} s`;
  if (s < 60) return `${fx(s, 1)} s`;
  if (s < 3600) return `${Math.floor(s / 60)} min ${Math.round(s % 60)} s`;
  if (s < 86400 * 2) return `${Math.floor(s / 3600)} h ${Math.round((s % 3600) / 60)} min`;
  if (s < 86400 * 365 * 2) return `${fx(s / 86400, 1)} days`;
  return `${fx(s / (86400 * 365.25), 2)} years`;
}
const commas = (s) => s.replace(/\B(?=(\d{3})+(?!\d))/g, ',');
function num(x) {
  if (Math.abs(x) >= 100) { const s = fx(x, 0); return s[0] === '-' ? '-' + commas(s.slice(1)) : commas(s); }
  if (Math.abs(x) >= 10) return fx(x, 1);
  return fx(x, 2);
}
const UNITS = { m: ['len', 1], km: ['len', 1000], cm: ['len', 0.01], mm: ['len', 0.001], mi: ['len', 1609.344],
  ft: ['len', 0.3048], in: ['len', 0.0254], yd: ['len', 0.9144], au: ['len', 1.495978707e11], ly: ['len', 9.4607e15],
  pc: ['len', 3.0857e16], nmi: ['len', 1852], kg: ['mass', 1], g: ['mass', 0.001], t: ['mass', 1000],
  lb: ['mass', 0.45359237], oz: ['mass', 0.028349523], 'm/s': ['speed', 1], 'km/s': ['speed', 1000],
  'km/h': ['speed', 1 / 3.6], mph: ['speed', 0.44704], kn: ['speed', 0.514444], mach: ['speed', 343],
  n: ['force', 1], kn_force: ['force', 1000], mn: ['force', 1e6], lbf: ['force', 4.448222], pa: ['press', 1],
  kpa: ['press', 1000], bar: ['press', 1e5], atm: ['press', 101325], psi: ['press', 6894.757], s: ['time', 1],
  min: ['time', 60], h: ['time', 3600], day: ['time', 86400], yr: ['time', 31557600] };
const ALIAS = { meter: 'm', meters: 'm', metres: 'm', kilometers: 'km', kilometres: 'km', kilometer: 'km', miles: 'mi',
  mile: 'mi', feet: 'ft', foot: 'ft', inches: 'in', inch: 'in', yards: 'yd', 'light-years': 'ly', 'light years': 'ly',
  lightyears: 'ly', 'light-year': 'ly', parsecs: 'pc', kilograms: 'kg', kilogram: 'kg', grams: 'g', tonnes: 't',
  tons: 't', ton: 't', tonne: 't', pounds: 'lb', pound: 'lb', lbs: 'lb', ounces: 'oz', kph: 'km/h', kmh: 'km/h',
  newtons: 'n', kilonewtons: 'kn_force', kN: 'kn_force', meganewtons: 'mn', MN: 'mn', 'pounds-force': 'lbf',
  'pound-force': 'lbf', psi: 'psi', atmospheres: 'atm', seconds: 's', minutes: 'min', hours: 'h', days: 'day',
  years: 'yr', 'astronomical units': 'au', AU: 'au', knots: 'kn', '°c': 'c', celsius: 'c', '°f': 'f',
  fahrenheit: 'f', kelvin: 'k' };
const has = (o, k) => Object.prototype.hasOwnProperty.call(o, k);
function unit(u) {
  const u0 = String(u).trim();
  if (u0 === 'kN' || u0 === 'MN') return ALIAS[u0];
  const u1 = u0.toLowerCase();
  return has(ALIAS, u1) ? ALIAS[u1] : (has(ALIAS, u0) ? ALIAS[u0] : u1);
}
const round = (x, d) => { const p = 10 ** d; return Math.round(x * p) / p; };
const sig = (x, d) => Number(x.toPrecision(d));
function expo(x, d) { let [m, e] = x.toExponential(d).split('e'); const s = e[0] === '-' ? '-' : '+'; e = e.replace(/^[+-]/, ''); return m + 'e' + s + e.padStart(2, '0'); }

export function convert(value, frm, to) {
  const a = unit(frm), b = unit(to), temps = ['c', 'f', 'k'];
  if (temps.includes(a) && temps.includes(b)) {
    const k = a === 'c' ? value + 273.15 : a === 'f' ? (value - 32) * 5 / 9 + 273.15 : value;
    const r = b === 'c' ? k - 273.15 : b === 'f' ? (k - 273.15) * 9 / 5 + 32 : k;
    const names = { c: '°C', f: '°F', k: 'K' };
    return { text: `${num(value)} ${names[a]} = ${num(r)} ${names[b]}`, result: f(round(r, 4)) };
  }
  if (!has(UNITS, a) || !has(UNITS, b)) return { error: `unknown unit ${!has(UNITS, a) ? frm : to}` };
  if (UNITS[a][0] !== UNITS[b][0]) return { error: `can't convert ${frm} to ${to}` };
  const r = value * UNITS[a][1] / UNITS[b][1];
  const show = { kn_force: 'kN', mn: 'MN', n: 'N', pa: 'Pa', kpa: 'kPa', kn: 'knots', au: 'AU' };
  return { text: `${num(value)} ${show[a] || a} = ${Math.abs(r) < 1e7 ? num(r) : expo(r, 3)} ${show[b] || b}`, result: f(sig(r, 6)) };
}
export function weight_on(body, kg) {
  const b = Object.keys(G).find((k) => k.toLowerCase() === String(body).toLowerCase());
  if (!b) return { error: `no gravity data for ${body}` };
  const g = G[b];
  return { body: b, earth_kg: kg, feels_like_kg: f(round(kg * g / 9.81, 1)), gravity: `${pyFloat(g)} m/s² (${fx(g / 9.81, 2)} g)` };
}
export function light_delay(target, km) {
  if (km !== undefined && km !== null) return { km, one_way: fmtDur(Number(km) / C) };
  const t = Object.keys(DIST).find((k) => k.toLowerCase() === String(target).toLowerCase());
  if (!t) return { error: `no distance data for ${target}` };
  const [lo, hi] = DIST[t];
  if (lo === hi) return { target: t, one_way: fmtDur(lo / C) };
  return { target: t, min: fmtDur(lo / C), max: fmtDur(hi / C), note: 'varies with orbital positions' };
}
export function rocket_dv(isp, wet, dry) {
  if (dry <= 0 || wet <= dry) return { error: 'wet mass must be bigger than dry mass' };
  const dv = isp * 9.80665 * Math.log(wet / dry);
  return { delta_v_m_s: Math.round(dv), mass_ratio: f(round(wet / dry, 2)) };
}
export function mars_time(ms) {
  const jd = ms / 86400000 + 2440587.5, jdtt = jd + 69.184 / 86400;
  const msd = (jdtt - 2405522.0028779) / 1.0274912517, h = (msd % 1) * 24;
  const p2 = (n) => String(Math.floor(n)).padStart(2, '0');
  return { mtc: `${p2(h)}:${p2((h % 1) * 60)}`, mars_sol_date: Math.floor(msd) };
}

// calc: a small parser (no eval). Grammar like Python: ** binds tighter than unary minus, right-assoc.
const FN = { sqrt: Math.sqrt, log: Math.log, ln: Math.log, log10: Math.log10, sin: Math.sin, cos: Math.cos, tan: Math.tan, exp: Math.exp };
const CONST = { pi: Math.PI, e: Math.E };
export function calc(expr) {
  const e = String(expr).toLowerCase().replace(/\^/g, '**').replace(/×/g, '*').replace(/÷/g, '/').replace(/,/g, '');
  if (!/^[0-9+\-*/^().\s a-z]*$/.test(e)) return { error: 'unsupported expression' };
  const tk = e.match(/\d+\.?\d*(?:e[+-]?\d+)?|\.\d+|\*\*|[a-z_]+|[+\-*/()]/g) || [];
  let i = 0;
  const peek = () => tk[i], next = () => tk[i++];
  function prim() {
    const t = next();
    if (t === undefined) throw 0;
    if (t === '(') { const v = add(); if (next() !== ')') throw 0; return v; }
    if (/^[\d.]/.test(t)) return parseFloat(t);
    if (has(CONST, t)) return CONST[t];
    if (has(FN, t)) { if (next() !== '(') throw 0; const v = add(); if (next() !== ')') throw 0; return FN[t](v); }
    throw 0;
  }
  function pow() { const b = prim(); if (peek() === '**') { next(); return b ** unary(); } return b; }
  function unary() { if (peek() === '-') { next(); return -unary(); } if (peek() === '+') { next(); return unary(); } return pow(); }
  function mul() { let v = unary(); while (peek() === '*' || peek() === '/') { const o = next(), r = unary(); if (o === '/' && r === 0) throw 0; v = o === '*' ? v * r : v / r; } return v; }
  function add() { let v = mul(); while (peek() === '+' || peek() === '-') { const o = next(), r = mul(); v = o === '+' ? v + r : v - r; } return v; }
  let r;
  try { r = add(); if (i !== tk.length || !isFinite(r)) throw 0; } catch (x) { return { error: "couldn't compute that" }; }
  return { result: Number.isInteger(r) && Math.abs(r) < 1e15 ? r : f(sig(r, 8)) };
}
export const BUILTIN = ['calc', 'convert', 'rocket_dv', 'weight_on', 'light_delay', 'mars_time'];
export function run(name, args, now) {
  try {
    if (name === 'calc') return calc(args.expr ?? '');
    if (name === 'convert') return convert(Number(args.value), args.from, args.to);
    if (name === 'weight_on') return weight_on(args.body, Number(args.kg ?? 70));
    if (name === 'light_delay') return light_delay(args.target, args.km);
    if (name === 'rocket_dv') return rocket_dv(Number(args.isp_s), Number(args.wet), Number(args.dry));
    if (name === 'mars_time') return mars_time(now ?? Date.now());
  } catch (ex) { return { error: String(ex.message || ex) }; }
  return { error: `unknown tool ${name}` };
}
