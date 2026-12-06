# BM25 retrieval over Makima's library. The page's JS (retr.js) mirrors this exactly.
import json, re, math, numpy as np
from scipy import sparse

STOP = set("""a an the of in on at to for from by with and or is are was were be been being it its this that these those
what which who whom whose when where why how do does did can could would should will shall may might must has have had
i you he she we they me my your our their his her them us about into than then there here as also not no yes so if but
just very much many more most some any all each other such only own same too s t don tell please makima explain know
give list hey hi ok okay like get got thing things whats im youre wanna gonna let lets say said one ever really stand""".split())
SYN = {"tall": ["height"], "high": ["height", "altitude"], "height": ["tall"], "heavy": ["mass"], "weigh": ["mass"],
       "weight": ["mass"], "big": ["diameter", "radius", "size", "mass"], "large": ["diameter", "radius", "size"],
       "size": ["diameter", "radius"], "wide": ["diameter"], "far": ["distance"], "distance": ["far"],
       "hot": ["temperature"], "cold": ["temperature"], "fast": ["speed", "velocity"], "speed": ["velocity"],
       "velocity": ["speed"], "built": ["manufacturer"], "build": ["manufacturer"], "made": ["manufacturer"],
       "make": ["manufacturer"], "manufactured": ["manufacturer"], "cost": ["price"], "expensive": ["cost"],
       "price": ["cost"], "old": ["age"], "die": ["died"], "death": ["died"], "dead": ["died"], "long": ["length", "duration"],
       "moons": ["satellites"], "moon": ["satellite"], "crew": ["members"], "fuel": ["propellant"], "founded": ["founder"],
       "founder": ["founded"], "spin": ["rotation"], "day": ["rotation"], "year": ["orbital", "period"],
       "thrust": ["thrust"], "engines": ["engine", "powered"], "engine": ["powered"], "gravity": ["gravity"],
       "discovered": ["discovery"], "discover": ["discovered", "discovery"], "launched": ["launch"], "launch": ["launch"],
       "spacewalk": ["eva"], "spacewalks": ["eva", "evas"], "isp": ["impulse", "specific"], "radius": ["radius"],
       "human": ["person"], "humans": ["people"], "closest": ["nearest"], "nearest": ["closest"], "biggest": ["largest"],
       "largest": ["biggest"], "created": ["established", "formed", "founded"], "invented": ["developed", "first"],
       "hottest": ["hot"], "smallest": ["small"]}
TITLE3 = {"sun", "iss", "esa", "mir", "jpl", "sls", "eva", "ula", "hst", "leo", "geo", "gto", "rtg", "cmb", "ksc", "mro", "lro", "hls", "bfr"}
ACRO = {"iss": "International Space Station", "jwst": "James Webb Space Telescope", "hst": "Hubble Space Telescope",
        "sls": "Space Launch System", "esa": "European Space Agency", "cnsa": "China National Space Administration",
        "leo": "Low Earth orbit", "geo": "Geostationary orbit", "gto": "Geostationary transfer orbit",
        "eva": "Extravehicular activity", "rtg": "Radioisotope thermoelectric generator",
        "seti": "Search for extraterrestrial intelligence", "cmb": "Cosmic microwave background",
        "dart": "Double Asteroid Redirection Test", "jpl": "Jet Propulsion Laboratory", "ula": "United Launch Alliance",
        "ksc": "Kennedy Space Center", "mro": "Mars Reconnaissance Orbiter", "lro": "Lunar Reconnaissance Orbiter",
        "tess": "Transiting Exoplanet Survey Satellite", "hls": "Starship HLS", "bfr": "SpaceX Starship",
        "xai": "XAI (company)", "tiangong": "Tiangong space station"}

def stem(w):
    if len(w) > 6 and w.endswith("ing"): return w[:-3]
    if len(w) > 5 and w.endswith("ed"): return w[:-2]
    if len(w) > 4 and w.endswith("ies"): return w[:-3] + "y"
    if len(w) > 4 and w.endswith("s") and not w.endswith("ss") and not w.endswith("us"): return w[:-1]
    return w

def toks(s):
    return [stem(w) for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP]

def qtoks(s):
    s = re.sub(r"\bmade of\b", "composition", s.lower())
    raw = [w for w in re.findall(r"[a-z0-9]+", s) if w not in STOP]
    out = [stem(w) for w in raw]
    for w in raw:
        for x in SYN.get(w, []): out.append(stem(x))
    return out

def norm_title(t):
    t = re.sub(r"\s*\(.*?\)\s*", " ", t)
    return " ".join(re.findall(r"[a-z0-9]+", t.lower()))

class Lib:
    def __init__(self, path="/home/user/data/libout"):
        self.chunks = [json.loads(l) for l in open(f"{path}/chunks.jsonl")]
        self.arts = json.load(open(f"{path}/articles.json"))
        vocab = {}; rows, cols, vals = [], [], []
        dl = np.zeros(len(self.chunks))
        for i, c in enumerate(self.chunks):
            tt = toks(c["x"]) + toks(c["t"]) * 2 + toks(c["s"])
            dl[i] = len(tt)
            cnt = {}
            for w in tt: cnt[w] = cnt.get(w, 0) + 1
            for w, n in cnt.items():
                j = vocab.setdefault(w, len(vocab)); rows.append(i); cols.append(j); vals.append(n)
        self.vocab = vocab
        tf = sparse.csr_matrix((vals, (rows, cols)), shape=(len(self.chunks), len(vocab)), dtype=np.float32)
        N = len(self.chunks); df = np.bincount(cols, minlength=len(vocab))
        self.idf = np.log(1 + (N - df + 0.5) / (df + 0.5)).astype(np.float32)
        k1, b = 1.2, 0.75; avg = dl.mean()
        tf = tf.tocoo()
        denom = tf.data + k1 * (1 - b + b * dl[tf.row] / avg)
        w = self.idf[tf.col] * tf.data * (k1 + 1) / denom
        self.W = sparse.csc_matrix((w.astype(np.float32), (tf.row, tf.col)), shape=tf.shape)
        # title aliases -> article ids
        self.alias = {}
        for ai, a in enumerate(self.arts):
            nt = norm_title(a["t"])
            if nt: self.alias.setdefault(nt, []).append(ai)
            for pre in ("spacex ", "nasa ", "esa ", "isro ", "jaxa "):
                if nt.startswith(pre) and len(nt) > len(pre) + 2: self.alias.setdefault(nt[len(pre):], []).append(ai)
        byt = {a["t"]: ai for ai, a in enumerate(self.arts)}
        for k, t in ACRO.items():
            if t in byt: self.alias.setdefault(k, []).append(byt[t])
        full = set(self.alias)
        suf = {}
        for ai, a in enumerate(self.arts):
            ws = norm_title(a["t"]).split()
            for n in range(2, len(ws)):
                suf.setdefault(" ".join(ws[-n:]), set()).add(ai)
        for g, s_ in suf.items():
            if len(s_) == 1 and g not in full: self.alias[g] = list(s_)
        self.art_chunks = {}
        for i, c in enumerate(self.chunks): self.art_chunks.setdefault(c["a"], []).append(i)
        self.first = {}
        for i, c in enumerate(self.chunks):
            if not c.get("f") and c["a"] not in self.first: self.first[c["a"]] = i
        self.fkeys = {}
        for i, c in enumerate(self.chunks):
            if c.get("f"):
                ks = set()
                for part in c["x"].split("; "):
                    if ": " in part: ks.update(toks(part.split(": ", 1)[0]))
                self.fkeys[i] = ks
        self.pop = np.array([2.0 * max(0.0, 1.0 - c["a"] / 3000.0) for c in self.chunks], dtype=np.float32)

    def title_hits(self, q):
        ws = re.findall(r"[a-z0-9]+", q.lower()); hits = {}
        for n in range(min(6, len(ws)), 0, -1):
            for s in range(0, len(ws) - n + 1):
                g = " ".join(ws[s:s + n])
                if n == 1 and (g in STOP or (len(g) < 4 and g not in TITLE3)): continue
                for ai in self.alias.get(g, []):
                    hits[ai] = max(hits.get(ai, 0), n)
        return hits

    def search(self, q, k=3, per_article=2, exclude_articles=(), exclude_chunks=()):
        qt = [self.vocab[w] for w in qtoks(q) if w in self.vocab]
        if not qt:
            return []
        sc = np.asarray(self.W[:, qt].sum(axis=1)).ravel()
        qs = set(qtoks(q))
        for ai, n in self.title_hits(q).items():
            for ci in self.art_chunks.get(ai, []):
                sc[ci] += 4.0 + 2.0 * n
                c = self.chunks[ci]
                if ci == self.first.get(ai): sc[ci] += 2.0          # the article's opening passage answers "what is X"
                if c.get("f") and qs & self.fkeys[ci]: sc[ci] += 12.0  # quick facts whose field names match the question
        sc = np.where(sc > 0, sc + self.pop, sc).astype(np.float32)  # small prior for well-known articles (matches only)
        for ai in exclude_articles:
            for ci in self.art_chunks.get(ai, []): sc[ci] = -1
        for ci in exclude_chunks: sc[ci] = -1
        top = np.argsort(-sc, kind="stable")[:100]                  # ties: lower chunk id first (same as retr.js)
        # rerank: question word pairs found side by side in the passage
        rw = [stem(w) for w in re.findall(r"[a-z0-9]+", re.sub(r"\bmade of\b", "composition", q.lower())) if w not in STOP]
        pairs = {(a, b) for a, b in zip(rw, rw[1:])}
        if pairs:
            for ci in top:
                if sc[ci] <= 0: continue
                tt = self.seq(ci)
                sc[ci] += 1.5 * len(pairs & set(zip(tt, tt[1:])))
            top = top[np.argsort(-sc[top], kind="stable")]
        out, per = [], {}
        for ci in top:
            if sc[ci] <= 0: break
            a = self.chunks[ci]["a"]
            if per.get(a, 0) >= per_article: continue
            per[a] = per.get(a, 0) + 1; out.append(int(ci))
            if len(out) == k: break
        return out

    def seq(self, ci):
        c = self.chunks[ci]
        return toks(c["t"] + " " + c["x"])


# Put the quick-facts fields the question asks about first ("How tall..." -> "Height: ..." leads the note).
FACT_KEYS = set(["Function", "Manufacturer", "Country of origin", "Height", "Diameter", "Mass", "Stages", "Total launches", "Success(es)", "Failure(s)", "Landings", "First flight", "Last flight", "Status", "Launch sites", "Cost per launch", "Powered by", "Maximum thrust", "Thrust", "Specific impulse", "Burn time", "Propellant", "Engine", "Mission type", "Operator", "Launch date", "Rocket", "Launch site", "Launch mass", "Dry mass", "Power", "Mission duration", "Landing date", "Landing site", "Crew size", "Members", "Crew", "Spacecraft", "Born", "Died", "Nationality", "Occupation", "Time in space", "Missions", "Total EVAs", "Total EVA time", "Selection", "Rank", "Alma mater", "Known for", "Fields", "Institutions", "Awards", "Discovered by", "Discovery date", "Named after", "Mean radius", "Equatorial radius", "Surface gravity", "Escape velocity", "Orbital period (sidereal)", "Orbital period", "Sidereal rotation period", "Synodic rotation period", "Rotation period", "Axial tilt", "Semi-major axis", "Average orbital speed", "Known satellites", "Satellite of", "Surface pressure", "Composition by volume", "Temperature", "Mean surface temperature", "Surface temp.", "Mean density", "Volume", "Surface area", "Age", "Distance", "Constellation", "Spectral type", "Luminosity", "Radius", "Apparent magnitude (V)", "Founded", "Founder", "Founders", "Headquarters", "Key people", "Employees", "Website", "Type", "Owner(s)", "Industry", "Products", "Services", "Revenue", "Parent", "Perigee altitude", "Apogee altitude", "Period", "Inclination", "Regime", "Decay date", "Location", "Altitude", "Wavelength", "Telescope style", "Diameter", "Collecting area", "Focal length", "Built", "First light", "Area", "Established", "Coordinates", "Orbit", "Speed", "Orbital speed", "Applications", "Design life", "Payload to LEO", "Capacity", "Formed", "Administrator", "Director General", "Annual budget", "Budget", "Primary spaceports", "Preceding agency", "Owner"])
def focus_facts(x, q):
    fields = []
    for p in x.split("; "):
        k = p.split(": ", 1)[0] if ": " in p else None
        if (k in FACT_KEYS) or not fields: fields.append([k, p])
        else: fields[-1][1] += "; " + p
    qs = set(qtoks(q))
    hit = [i for i, f in enumerate(fields) if f[0] and qs & set(toks(f[0]))]
    if not hit: return x
    return "; ".join([fields[i][1] for i in hit] + [f[1] for i, f in enumerate(fields) if i not in hit])


# Names in the question that none of the notes mention ("the Valtara-4 rocket", "astronaut Elena Varga-Kincaid").
# The page answers those with "not in my library" without asking the model: a small model is easily talked into
# describing things that don't exist.
import unicodedata
ASK = set("what who whom whose when where why how which is are was were do does did can could would should will tell "
          "explain describe give list show name please hey hi okay ok so and but if i im i'm my me you your makima the a an "
          "in on of for to from at by with about into".split())
def _fold(s):
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c)).lower()
def missing_names(q, notes, alias=()):
    hay = _fold(" ".join(notes))
    hay_t = " " + re.sub(r"[^a-z0-9]+", " ", hay) + " "
    out = []
    for m in re.finditer(r"[A-Za-z0-9][A-Za-z0-9'\-]*", q):
        w = re.sub(r"'s$", "", m.group(0))
        if re.fullmatch(r"[\d.]+(e[+-]?\d+)?", w, re.I) or re.fullmatch(r"\d+e\d+", w, re.I): continue   # plain numbers
        if not (w[0].isupper() or re.search(r"[A-Za-z]-?\d|\d-?[A-Za-z]", w)): continue
        if w.lower() in ASK or len(w) < 3: continue
        f = re.sub(r"[^a-z0-9]+", " ", _fold(w)).strip()
        if not f or f in alias or f in ACRO: continue      # a thing her library knows by name
        if f" {f} " not in hay_t: out.append(w)
    return out
