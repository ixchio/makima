# Build Makima's offline space library from the filtered FineWiki pages.
# Output: lib/chunks.jsonl  {i, a (article idx), t title, s section, x text}
#         lib/articles.json [{t, u (url), m (modified), r (rank)}]
import json, glob, re, math, sys, collections

SRC = "/home/user/data/lib/part_*.jsonl"
OUT = "/home/user/data/libout"
import os; os.makedirs(OUT, exist_ok=True)

ENT_KEYS = {"Starring", "Directed by", "Genre", "Genre(s)", "Mode(s)", "Label", "Studio albums", "Running time", "Music by",
            "Cinematography", "Distributed by", "Original release", "No. of episodes", "No. of seasons", "Recorded",
            "Breed", "Sire", "Batting", "Bowling", "Produced by", "Edited by", "Screenplay by", "Box office",
            "Players", "Playing time", "Setup time", "Cover artist", "Illustrator", "Media type", "ISBN", "Network",
            "Presented by", "Created by", "Voiced by", "Portrayed by", "First appearance", "Last appearance",
            "Lyricist", "Composer(s)", "Composer", "Based on", "Language"}
BAD_TITLE = re.compile(r"\((film|album|song|TV series|band|novel|video game|comics|play|magazine|newspaper|horse|ship|"
                       r"musician|singer|rapper|footballer|politician|racehorse|EP|soundtrack|opera|manga|anime|"
                       r"character|wrestler|cricketer|boxer|disambiguation|board game|roller coaster|restaurant|"
                       r"\d{4} film|TV programme|radio|game show|web series|book|poem|painting)\)|^(HMS|USS|HMAS|SS|RMS|MV|USNS) ", re.I)
MINOR = re.compile(r"^(\(\d+\)|\d{3,}\s|\d+[A-Z]/|[CP]/\d|S/\d{4}|NGC \d|IC \d|HD \d|HIP \d|Gliese|GJ \d|K2-|WASP-|OGLE|"
                   r"2MASS|TOI-|COROT|CoRoT|PSR|SN \d|LHS|Wolf \d|Ross \d|LP \d|BD[+-]|UScoCTIO|V\d+ [A-Z]|HAT-P|XO-|TrES|"
                   r"Kepler-\d|KOI|Solar eclipse of|Lunar eclipse of|Transit of|\d{4} in |List of|Timeline of|Kosmos \d|"
                   r"\w+ \d{4} (lunar|solar) eclipse$|Solar Saros|Lunar Saros|USA-\d|Starlink|Gonets|Molniya|Meteor-|Yaogan|Shijian|Tianlian|Beidou|BeiDou|Iridium|Globalstar|OneWeb)")
SKIP_SEC = re.compile(r"^(references|external links|see also|notes|further reading|bibliography|sources|gallery|citations|"
                      r"footnotes|works cited|explanatory notes|general references|cited sources|notes and references|"
                      r"selected publications|publications|filmography|discography|awards and honors|honors and awards|"
                      r"honours|awards|in popular culture|popular culture|in fiction|media|legacy and honors)$", re.I)
KEEP_KEYS = ["Function", "Manufacturer", "Country of origin", "Height", "Diameter", "Mass", "Stages", "Total launches",
             "Success(es)", "Failure(s)", "Landings", "First flight", "Last flight", "Status", "Launch sites", "Cost per launch",
             "Powered by", "Maximum thrust", "Thrust", "Specific impulse", "Burn time", "Propellant", "Engine",
             "Mission type", "Operator", "Launch date", "Rocket", "Launch site", "Launch mass", "Dry mass", "Power",
             "Mission duration", "Landing date", "Landing site", "Crew size", "Members", "Crew", "Spacecraft",
             "Born", "Died", "Nationality", "Occupation", "Time in space", "Missions", "Total EVAs", "Total EVA time",
             "Selection", "Rank", "Alma mater", "Known for", "Fields", "Institutions", "Awards",
             "Discovered by", "Discovery date", "Named after", "Mean radius", "Equatorial radius", "Surface gravity",
             "Escape velocity", "Orbital period (sidereal)", "Orbital period", "Sidereal rotation period",
             "Synodic rotation period", "Rotation period", "Axial tilt", "Semi-major axis", "Average orbital speed",
             "Known satellites", "Satellite of", "Surface pressure", "Composition by volume", "Temperature",
             "Mean surface temperature", "Surface temp.", "Mean density", "Volume", "Surface area", "Age",
             "Distance", "Constellation", "Spectral type", "Luminosity", "Radius", "Apparent magnitude (V)",
             "Founded", "Founder", "Founders", "Headquarters", "Key people", "Employees", "Website", "Type",
             "Owner(s)", "Industry", "Products", "Services", "Revenue", "Parent",
             "Perigee altitude", "Apogee altitude", "Period", "Inclination", "Regime", "Decay date",
             "Location", "Altitude", "Wavelength", "Telescope style", "Diameter", "Collecting area", "Focal length",
             "Built", "First light", "Area", "Established", "Coordinates", "Orbit", "Speed", "Orbital speed",
             "Applications", "Design life", "Payload to LEO", "Capacity",
             "Formed", "Administrator", "Director General", "Annual budget", "Budget", "Primary spaceports",
             "Preceding agency", "Owner"]
KEEP = set(KEEP_KEYS)

def clean(s):
    s = re.sub(r"\[(\d+|[a-z]|citation needed|note \d+|nb \d+|N \d+|clarification needed|when\?|who\?|update)\]", "", s)
    s = re.sub(r"\s*\(\s*/[^/()]{1,60}/\s*[^()]{0,40}\)", "", s)   # pronunciations
    s = s.replace("ⓘ", "").replace("​", "").replace("\xa0", " ")
    s = re.sub(r"\s*\(\s*;\s*", " (", s); s = re.sub(r"\(\s*\)", "", s)
    s = re.sub(r"[ \t]+", " ", s)
    return s.strip()

SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
def sentences(p):
    return [x.strip() for x in SENT.split(p) if x.strip()]

def sections(text):
    cur, buf, out = "", [], []
    for line in text.split("\n"):
        if line.startswith("#"):
            if buf: out.append((cur, buf))
            lvl = len(line) - len(line.lstrip("#"))
            cur = line.lstrip("#").strip() if lvl > 1 else ""
            buf = []
        else:
            if line.strip(): buf.append(line.strip())
    if buf: out.append((cur, buf))
    return out

def para_text(lines):
    paras, items = [], []
    for l in lines:
        if l.startswith("- ") or l.startswith("* "):
            items.append(l[2:].strip().rstrip(";."))
        else:
            if items: paras.append("; ".join(items) + "."); items = []
            if "|" in l and l.count("|") > 3: continue   # tables
            paras.append(l)
    if items: paras.append("; ".join(items) + ".")
    return [clean(p) for p in paras if len(p) > 30]

def chunk_paras(paras, lo=45, hi=85):
    chunks, cur, n = [], [], 0
    for p in paras:
        for s in sentences(p):
            w = len(s.split())
            if w > hi:   # very long sentence: cut
                s = " ".join(s.split()[:hi]) + " ..."; w = hi
            if n + w > hi and n >= lo:
                chunks.append(" ".join(cur)); cur, n = [], 0
            cur.append(s); n += w
        if n >= lo:
            chunks.append(" ".join(cur)); cur, n = [], 0
    if cur:
        if chunks and n < 30: chunks[-1] += " " + " ".join(cur)
        else: chunks.append(" ".join(cur))
    return chunks

def ib_value(v):
    if isinstance(v, list): v = "; ".join(map(str, v))
    v = clean(str(v))
    v = re.sub(r"^\s*-\s*", "", v); v = re.sub(r"\s+-\s+(?=[A-Z0-9])", "; ", v); v = v.replace(" · ", ", ")
    v = re.sub(r"\s+", " ", v).strip(" ;,")
    if len(v) > 110: v = v[:110].rsplit(" ", 1)[0] + " ..."
    return v

def infobox_facts(ibjson):
    try: boxes = json.loads(ibjson or "[]")
    except Exception: return {}, False
    facts, ent = {}, False
    for box in boxes:
        bt = box.get("title") or ""
        for k, v in (box.get("data") or {}).items():
            if k in ENT_KEYS: ent = True
            kk = k
            if k == "Mass" and bt.startswith("Payload to"): kk = bt   # "Payload to LEO"
            if k == "Height" and bt == "First stage": continue
            if kk in KEEP or bt.startswith("Payload to"):
                val = ib_value(v)
                if val and kk not in facts and val.lower() not in ("data", "none"): facts[kk] = val
    return facts, ent

SPACE = re.compile(r"\b(space|spacecraft|spaceflight|rockets?|orbits?|orbital|orbiter|planets?|planetary|stars?|stellar|galax(y|ies)|astronom\w*|astrophys\w*|cosmolog\w*|satellites?|launch(es|ed)?|NASA|ESA|telescopes?|moons?|lunar|solar|Mars|Martian|Jupiter|Saturn|Venus|Mercury|Neptune|Uranus|Pluto|comets?|asteroids?|meteor\w*|nebula\w*|universe|cosmic|gravity|gravitational|astronauts?|cosmonauts?|physics|physicist|quantum|relativity|light-years?|parsecs?|exoplanets?|black holes?|supernova\w*|missiles?|propellant|thrust|aerospace|constellation|eclipse|spectr\w+|photons?|particles?|energy|mission)\b", re.I)
def on_topic(text):
    m = SPACE.findall(text[:1500])
    return len(m) >= 5 and len(set(x[0].lower() for x in m)) >= 3
NEG = re.compile(r"\b(smartphones?|basketball|football|soccer|baseball|ice hockey|album|single by|song by|film directed|television series|TV series|sitcom|liqueur|brand of|video game|rock band|rapper|singer|footballer|novel by|comic book|wrestler|restaurant|beverage|perfume|automobile|car model|racehorse|board game|anime series|manga series)\b", re.I)
NEGT = re.compile(r"Samsung|Galaxy (S|Note|Z|Tab|A|J|M)\d|Rockets$|Rocket League|F\.C\.|\bFC\b|Astros|Comets$|Suns$|Stars$|\(astrology\)|astrology", re.I)
LISTY = re.compile(r"^(List of|Lists of|Timeline of|\d{4} in |[A-Z][a-z]+(–|-)[A-Z][a-z]+ \d{4} in |[A-Z][a-z]+ \d{4} in |Meanings of|Comparison of|Glossary of|Outline of|Index of)")
def main():
    pages = {}
    files = sorted(glob.glob(SRC), key=lambda f: (0 if "extra" in f else 1, f))
    for f in files:
        for l in open(f):
            try: d = json.loads(l)
            except Exception: continue
            t = d["title"]
            if t in pages: continue
            facts, ent = infobox_facts(d.get("infoboxes"))
            imp = d.get("bytes_html") or 0
            if not d.get("extra"):
                if BAD_TITLE.search(t): continue
                if ent: continue
                if MINOR.search(t) and imp < 150000: continue
                if NEG.search(d["text"][:400]) or NEGT.search(t): continue
                if not on_topic(d["text"]): continue
            d["facts"] = facts
            pages[t] = d
    print("candidates", len(pages))
    ranked = sorted(pages.values(), key=lambda d: -(d.get("bytes_html") or 0) * (1 + min(d["score"], 120) / 60) * (1.5 if d.get("extra") else 1) * (0.25 if LISTY.search(d["title"]) else 1) * (0.3 if MINOR.search(d["title"]) else 1))
    BUD = [(600, 7000), (2600, 2600), (7500, 900)]
    arts, chunks, tot = [], [], 0
    for r, d in enumerate(ranked):
        cap = next((c for lim, c in BUD if r < lim), 0)
        if d.get("extra"): cap = max(cap, 2600)
        if cap == 0: continue
        if (LISTY.search(d["title"]) or MINOR.search(d["title"])) and not d.get("extra"): cap = min(cap, 900)
        ai = len(arts)
        arts.append({"t": d["title"], "u": d["url"], "m": (d.get("date_modified") or "")[:10]})
        used = 0
        if d["facts"]:
            pri = {k: i for i, k in enumerate(KEEP_KEYS)}
            items = sorted(d["facts"].items(), key=lambda kv: pri.get(kv[0], 999))[:22]
            fx = "; ".join(f"{k}: {v}" for k, v in items)
            chunks.append({"a": ai, "t": d["title"], "s": "Quick facts", "x": fx, "f": 1, "kv": items}); tot += len(fx)
        for sec, lines in sections(d["text"]):
            if SKIP_SEC.match(sec.strip()): continue
            for c in chunk_paras(para_text(lines)):
                if used >= cap: break
                chunks.append({"a": ai, "t": d["title"], "s": sec, "x": c}); used += len(c); tot += len(c)
            if used >= cap: break
    for i, c in enumerate(chunks): c["i"] = i
    with open(f"{OUT}/chunks.jsonl", "w") as w:
        for c in chunks: w.write(json.dumps(c, ensure_ascii=False) + "\n")
    json.dump(arts, open(f"{OUT}/articles.json", "w"), ensure_ascii=False)
    print("articles", len(arts), "chunks", len(chunks), "chars", tot)

if __name__ == "__main__":
    main()
