# Build Makima's fine-tuning set. Output: /home/user/data/train.jsonl and dev.jsonl, each line {"messages": [...], "kind": ...}
import json, random, re, sys, ast, math
import pyarrow.parquet as pq
sys.path.insert(0, "/home/user/mk")
from retr import Lib, norm_title
import makima_lines as ML
import tools as TL

R = random.Random(int(sys.argv[1]) if len(sys.argv) > 1 else 7)
SCALE = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
DS = "/home/user/data/ds"
lib = Lib()
FACTS = ML.FACTS

SYS_BASE = ("You are Makima, a witty space copilot made by ixchio. You run offline. Answer from the notes and cite them "
            "like [1]. If the notes don't have the answer, say so. Never make things up.")
TOOLS_LINE = "Tools: calc, convert, rocket_dv, weight_on, light_delay, mars_time"
NAMES = ["Alex", "Priya", "Sam", "Kenji", "Maria", "Omar", "Lena", "Diego", "Aisha", "Tom", "Wei", "Zara", "Noah", "Ines",
         "Ravi", "Chloe", "Mateo", "Yuki", "Fatima", "Leo"]

def fill(s, name=""):
    return s.format(name=name, **FACTS)

def pick_user():
    r = R.random()
    return "ixchio" if r < 0.45 else (None if r < 0.75 else R.choice(NAMES))

_POOL = []
def tool_pool():
    """Tool schema blocks from open function-calling data, used as 'custom tools' a page user might add."""
    if not _POOL:
        rows = pq.read_table(f"{DS}/st2_xlam_traces_no_think.parquet").to_pylist()[6000:9000]
        for r in rows:
            xt = r["chat_template_kwargs"].get("xml_tools") or []
            if not xt: continue
            raw = re.sub(r"^<tools>\s*|\s*</tools>$", "", xt[0].strip())
            try: tl = json.loads(raw); tl = tl if isinstance(tl, list) else [tl]
            except Exception: continue
            txt = "\n".join(json.dumps(t, ensure_ascii=False) for t in tl[:3])
            if len(txt) < 1200: _POOL.append(txt)
    return R.choice(_POOL)

def make_system(notes, user=None, tools=True):
    s = SYS_BASE
    if user: s += f" The user is {user}."
    if tools: s += "\n" + TOOLS_LINE
    if tools and R.random() < 0.1: s += "\n" + TOOL_HEAD.format(tools=tool_pool())
    if notes: s += "\nNotes:\n" + "\n".join(f"[{i + 1}] {n}" for i, n in enumerate(notes))
    else: s += "\nNotes: none"
    return s

def note_of(ci):
    c = lib.chunks[ci]
    return f"{c['t']}" + (f" ({c['s']})" if c["s"] else "") + f": {c['x']}"

def casual(q):
    r = R.random()
    if r < 0.35: q = q.lower()
    if R.random() < 0.4: q = q.rstrip("?")
    elif not q.endswith("?") and R.random() < 0.5: q += "?"
    if R.random() < 0.06: q = "makima, " + q
    if R.random() < 0.05:
        ws = q.split(); i = R.randrange(len(ws))
        if len(ws[i]) > 4:
            w = ws[i]; j = R.randrange(1, len(w) - 2); ws[i] = w[:j] + w[j + 1] + w[j] + w[j + 2:]; q = " ".join(ws)
    return q

TOPICS = [("black hole", ["black hole"]), ("mars", ["mars", "martian"]), ("moon", ["moon", "lunar", "apollo"]),
          ("spacex", ["spacex", "falcon", "starship", "dragon"]), ("rocket", ["rocket", "launch vehicle", "booster", "engine"]),
          ("jupiter", ["jupiter", "jovian"]), ("saturn", ["saturn"]), ("venus", ["venus"]), ("pluto", ["pluto"]),
          ("sun", [" sun", "solar"]), ("space station", ["space station", "iss", "tiangong", "mir"]),
          ("telescope", ["telescope", "observatory"]), ("comet", ["comet"]), ("asteroid", ["asteroid"]),
          ("galaxy", ["galaxy", "galaxies"]), ("star", ["star", "stellar"]), ("gravity", ["gravity", "gravitation"]),
          ("quantum", ["quantum"]), ("light", ["light", "photon"]), ("astronaut", ["astronaut", "cosmonaut"]),
          ("orbit", ["orbit"]), ("satellite", ["satellite"])]

def topic_of(text):
    t = " " + text.lower()
    for k, kws in TOPICS:
        if any(w in t for w in kws): return k
    return None

def dress(body, ctx):
    o = R.random() < 0.42; c = R.random() < 0.33
    out = body
    if o: out = R.choice(ML.OPENERS) + " " + out
    if c:
        tp = topic_of(ctx)
        if tp and R.random() < 0.65: out += " " + R.choice(ML.TOPIC_CLOSERS[tp])
        else: out += " " + R.choice(ML.CLOSERS)
    return out

def cite(text, n):
    text = text.strip()
    if text.endswith((".", "!", "?")): return text[:-1] + f" [{n}]" + text[-1]
    return text + f" [{n}]."

def strip_paren(s):
    s = re.sub(r"\s*\([^()]*\)", "", s); s = re.sub(r"\s*\([^()]*\)", "", s)
    return re.sub(r"\s+([,.;])", r"\1", s).strip()

def first_sents(text, maxw=55, maxn=2):
    ss = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])", text)
    out, n = [], 0
    for s in ss[:maxn]:
        w = len(s.split())
        if out and n + w > maxw: break
        out.append(s); n += w
    return " ".join(out)

def place(notes_ci, gold_ci):
    """Return list of chunk ids with gold included at a random spot, and gold's 1-based index.
    (Search usually ranks the answer first; a random spot teaches her to read all three notes.)"""
    ids = [i for i in notes_ci if i != gold_ci][:2]
    ids.insert(R.randrange(len(ids) + 1), gold_ci)
    return ids, ids.index(gold_ci) + 1

def topics_hint(titles):
    ts = list(dict.fromkeys(titles))[:2]
    if not ts: return ""
    tp = ts[0] if len(ts) == 1 else f"{ts[0]} and {ts[1]}"
    return R.choice(ML.REFUSE_HINT).format(topics=tp)

def refuse(titles):
    return R.choice(ML.REFUSE).format(hint=topics_hint(titles), **FACTS).replace("  ", " ").strip()

EXAMPLES = []
def add(kind, msgs):
    EXAMPLES.append({"kind": kind, "messages": msgs})

def conv(system, pairs):
    m = [{"role": "system", "content": system}]
    for u, a in pairs:
        m.append({"role": "user", "content": u}); m.append({"role": "assistant", "content": a})
    return m

# ---------------------------------------------------------------- library: definitions
arts_by_lead = {}
for i, c in enumerate(lib.chunks):
    if not c.get("f") and c["s"] == "" and c["a"] not in arts_by_lead: arts_by_lead[c["a"]] = i
facts_of = {c["a"]: i for i, c in enumerate(lib.chunks) if c.get("f")}
PERSON = re.compile(r"\((born |\w+ \d{1,2}, \d{4} – |\d{1,2} \w+ \d{4} – |c\. \d{4})")

def short_title(t):
    return re.sub(r"\s*\(.*?\)", "", t).strip()

def ent_type(ai):
    """What kind of thing an article is, from its quick facts (None if unclear)."""
    kv = dict(lib.chunks[facts_of[ai]]["kv"]) if ai in facts_of else {}
    tl = lib.arts[ai]["t"].lower(); fn = kv.get("Function", "").lower(); mt = kv.get("Mission type", "").lower()
    if "Stages" in kv or "launch vehicle" in fn or "rocket" in fn: return "rocket"
    if ("Specific impulse" in kv or "Thrust" in kv or "Burn time" in kv) and "Stages" not in kv: return "engine"
    if "Telescope style" in kv or "telescope" in tl: return "telescope"
    if "Born" in kv and ("Time in space" in kv or "Selection" in kv or "Total EVAs" in kv): return "astronaut"
    if "rover" in mt or "rover" in tl: return "rover"
    if "lander" in mt: return "lander"
    if "orbiter" in mt or "flyby" in mt or "probe" in tl: return "probe"
    if "Launch date" in kv or "Mission type" in kv: return R.choice(["mission", "spacecraft"])
    if "Satellite of" in kv: return "moon"
    return None

def typed(T, ai, p=0.4):
    """Sometimes name a real thing with its kind ("the Saturn V rocket", "astronaut Sunita Williams"), like people do.
    Fake things get the same treatment, so the kind word alone never tells her whether something is real."""
    ty = ent_type(ai)
    if not ty or R.random() > p or ty in T.lower(): return T
    if ty == "astronaut": return f"astronaut {T}"
    if ty == "moon": return f"the moon {T}"
    return f"the {T} {ty}"

def def_questions(t, person, ai=None):
    T = short_title(t)
    if ai is not None: T = typed(T, ai)
    qs = [f"What is {T}?", f"Tell me about {T}", f"Explain {T}", f"What's {T}?", f"What do you know about {T}?",
          f"Give me the rundown on {T}", f"Describe {T}", f"{T}?", f"what even is {T}", f"Quick summary of {T} please"]
    if person: qs = [f"Who was {T}?", f"Who is {T}?", f"Tell me about {T}", f"Who's {T}?", f"What did {T} do?",
                     f"What is {T} known for?"]
    return qs

def gen_definitions(n):
    keys = list(arts_by_lead.keys())
    R.shuffle(keys)
    made = 0
    for ai in keys:
        if made >= n: break
        a = lib.arts[ai]; gold = arts_by_lead[ai]; lead = lib.chunks[gold]["x"]
        person = bool(PERSON.search(lead[:200])) or ("Born" in dict(lib.chunks[facts_of[ai]].get("kv", [])) if ai in facts_of else False)
        q = casual(R.choice(def_questions(a["t"], person, ai)))
        body = strip_paren(first_sents(lead))
        if len(body.split()) < 8: continue
        ret = lib.search(q, 3)
        ids, pos = place(ret, gold)
        ans = dress(cite(body, pos), q + " " + a["t"])
        add("lib_def", conv(make_system([note_of(i) for i in ids], pick_user()), [(q, ans)]))
        made += 1

# ---------------------------------------------------------------- library: quick facts
KT = {  # key: (questions, natural answer or None)
 "Height": (["How tall is {T}?", "What's the height of {T}?", "how tall was {T}", "{T} height?"], "{T} is {v} tall."),
 "Mass": (["How heavy is {T}?", "What's the mass of {T}?", "How much does {T} weigh?"], "{T} has a mass of {v}."),
 "Diameter": (["How wide is {T}?", "What's the diameter of {T}?"], "{T} is {v} in diameter."),
 "Manufacturer": (["Who makes {T}?", "Who built {T}?", "Who manufactured {T}?"], "{T} was built by {v}."),
 "Country of origin": (["Where is {T} from?", "Which country made {T}?"], "{T} comes from {v}."),
 "Stages": (["How many stages does {T} have?", "how many stages on {T}"], "{T} has {v} stages."),
 "First flight": (["When did {T} first fly?", "When was the first flight of {T}?", "{T} first launch date?"], "{T} first flew on {v}."),
 "Last flight": (["When was the last flight of {T}?", "When did {T} last fly?"], "The last flight of {T} was on {v}."),
 "Total launches": (["How many times has {T} launched?", "How many launches has {T} had?"], "{T} has {v} total launches on record."),
 "Success(es)": (["How many successful launches has {T} had?"], "{T} has {v} successful launches on record."),
 "Status": (["Is {T} still active?", "What's the status of {T}?"], "Status of {T}: {v}."),
 "Cost per launch": (["How much does a {T} launch cost?", "What's the cost per launch of {T}?"], "A {T} launch costs {v}."),
 "Landings": (["How many landings has {T} done?", "How many times has {T} landed?"], "{T} landings: {v}."),
 "Powered by": (["What engines does {T} use?", "What powers {T}?"], "{T} is powered by {v}."),
 "Maximum thrust": (["How much thrust does {T} have?", "What's the max thrust of {T}?"], "{T} produces up to {v} of thrust."),
 "Thrust": (["How much thrust does {T} make?", "What's the thrust of {T}?"], "{T} produces {v} of thrust."),
 "Specific impulse": (["What's the specific impulse of {T}?", "isp of {T}?"], "{T} has a specific impulse of {v}."),
 "Propellant": (["What fuel does {T} use?", "What propellant does {T} burn?"], "{T} runs on {v}."),
 "Mission type": (["What was {T}'s mission?", "What is {T} for?", "What kind of mission is {T}?"], "{T} is a {v} mission."),
 "Operator": (["Who operates {T}?", "Who runs {T}?"], "{T} is operated by {v}."),
 "Launch date": (["When was {T} launched?", "When did {T} launch?"], "{T} launched on {v}."),
 "Rocket": (["What rocket launched {T}?", "Which rocket carried {T}?"], "{T} launched on {v}."),
 "Launch site": (["Where did {T} launch from?"], "{T} launched from {v}."),
 "Launch mass": (["How heavy was {T} at launch?", "What's the launch mass of {T}?"], "{T} had a launch mass of {v}."),
 "Mission duration": (["How long did the {T} mission last?", "How long has {T} been operating?"], "Mission duration of {T}: {v}."),
 "Landing date": (["When did {T} land?"], "{T} landed on {v}."),
 "Members": (["Who was on {T}?", "Who flew on {T}?", "Who was the crew of {T}?"], "The {T} crew: {v}."),
 "Crew size": (["How many people flew on {T}?", "What was the crew size of {T}?"], "{T} had a crew of {v}."),
 "Born": (["When was {T} born?", "Where was {T} born?"], "{T} was born: {v}."),
 "Died": (["When did {T} die?"], "{T} died {v}."),
 "Nationality": (["What nationality is {T}?", "Where is {T} from?"], "{T} is {v}."),
 "Time in space": (["How long was {T} in space?", "How much time did {T} spend in space?"], "{T} spent {v} in space."),
 "Missions": (["What missions did {T} fly?", "Which missions was {T} on?"], "{T} flew on {v}."),
 "Total EVAs": (["How many spacewalks did {T} do?"], "{T} did {v} spacewalks."),
 "Discovered by": (["Who discovered {T}?"], "{T} was discovered by {v}."),
 "Discovery date": (["When was {T} discovered?"], "{T} was discovered on {v}."),
 "Named after": (["What is {T} named after?", "Who is {T} named after?"], "{T} is named after {v}."),
 "Mean radius": (["What's the radius of {T}?", "How big is {T}?"], "{T} has a mean radius of {v}."),
 "Equatorial radius": (["What's the equatorial radius of {T}?"], "{T} has an equatorial radius of {v}."),
 "Surface gravity": (["What's the gravity on {T}?", "How strong is gravity on {T}?", "surface gravity of {T}?"], "Surface gravity on {T} is {v}."),
 "Escape velocity": (["What's the escape velocity of {T}?", "How fast do you need to go to escape {T}?"], "The escape velocity of {T} is {v}."),
 "Orbital period (sidereal)": (["How long is a year on {T}?", "How long does {T} take to orbit?", "What's the orbital period of {T}?"], None),
 "Orbital period": (["What's the orbital period of {T}?", "How long does {T} take to go around once?"], None),
 "Sidereal rotation period": (["How long is a day on {T}?", "How fast does {T} spin?"], "One rotation of {T} takes {v}."),
 "Rotation period": (["How long does {T} take to rotate?"], "One rotation of {T} takes {v}."),
 "Axial tilt": (["What's the axial tilt of {T}?", "How tilted is {T}?"], "{T} has an axial tilt of {v}."),
 "Semi-major axis": (["What's the semi-major axis of {T}?", "How big is {T}'s orbit?"], None),
 "Average orbital speed": (["How fast does {T} orbit?", "What's the orbital speed of {T}?"], "{T} orbits at an average {v}."),
 "Known satellites": (["How many moons does {T} have?", "How many satellites does {T} have?"], "{T} has {v} known moons."),
 "Composition by volume": (["What is {T}'s atmosphere made of?", "What's in the atmosphere of {T}?"], None),
 "Surface pressure": (["What's the surface pressure on {T}?", "How thick is the air on {T}?"], "Surface pressure on {T}: {v}."),
 "Temperature": (["How hot is {T}?", "What's the temperature of {T}?"], "Temperature of {T}: {v}."),
 "Mean density": (["What's the density of {T}?"], "{T} has a mean density of {v}."),
 "Age": (["How old is {T}?"], "{T} is about {v} old."),
 "Distance": (["How far away is {T}?", "How far is {T} from Earth?"], "{T} is about {v} away."),
 "Constellation": (["What constellation is {T} in?", "Where in the sky is {T}?"], "{T} is in the constellation {v}."),
 "Spectral type": (["What type of star is {T}?", "What's the spectral type of {T}?"], "{T} has spectral type {v}."),
 "Founded": (["When was {T} founded?"], "{T} was founded {v}."),
 "Founder": (["Who founded {T}?"], "{T} was founded by {v}."),
 "Founders": (["Who founded {T}?"], "{T} was founded by {v}."),
 "Headquarters": (["Where is {T} headquartered?", "Where is {T} based?"], "{T} is headquartered in {v}."),
 "Key people": (["Who runs {T}?", "Who are the key people at {T}?"], None),
 "Employees": (["How many employees does {T} have?", "How many people work at {T}?"], "{T} has about {v} employees."),
 "Perigee altitude": (["How high does {T} orbit?", "What's the orbit altitude of {T}?"], None),
 "Period": (["How long does one orbit of {T} take?"], "One orbit of {T} takes {v}."),
 "Inclination": (["What's the inclination of {T}'s orbit?"], "{T}'s orbit is inclined {v}."),
 "Location": (["Where is {T}?", "Where is {T} located?"], "{T} is located at {v}."),
 "First light": (["When did {T} see first light?"], "{T} saw first light on {v}."),
 "Payload to LEO": (["How much can {T} carry to orbit?", "What's the payload to LEO of {T}?"], "{T} can lift {v} to low Earth orbit."),
 "Design life": (["How long is {T} designed to last?"], "{T} has a design life of {v}."),
 "Alma mater": (["Where did {T} study?", "What school did {T} go to?"], "{T} studied at {v}."),
 "Known for": (["What is {T} famous for?"], "{T} is known for {v}."),
 "Applications": (["What is {T} used for?"], "{T} is used for {v}."),
 "Status": (["Is {T} still active?", "What's the status of {T}?"], "Status of {T}: {v}."),
}
LABEL = {"Orbital period (sidereal)": "orbital period", "Success(es)": "successful launches", "Members": "crew",
         "Composition by volume": "atmosphere composition", "Perigee altitude": "lowest orbit altitude (perigee)"}

def facts_answer(T, k, v, n):
    nat = KT[k][1]
    if nat and ";" not in v and len(v) < 60 and not v.endswith("..."):
        if k == "Stages" and not v.strip().isdigit(): nat = None
        if k == "Known satellites" and not re.match(r"^\d", v): nat = None
    if nat and ";" not in v and len(v) < 60 and not v.endswith("..."):
        body = nat.format(T=T, v=v)
        if v.strip() == "1":
            for a, b in (("1 successful launches", "1 successful launch"), ("1 total launches", "1 launch"), ("1 stages", "1 stage"),
                         ("1 spacewalks", "1 spacewalk"), ("1 known moons", "1 known moon"), ("about 1 employees", "1 employee")):
                body = body.replace(a, b)
    else:
        lab = LABEL.get(k, k.lower())
        body = R.choice([f"The {lab} of {T}: {v}.", f"{T}, {lab}: {v}.", f"Here's the {lab} for {T}: {v}."])
    return cite(body, n)

def gen_facts(n):
    items = []
    for ai, ci in facts_of.items():
        for k, v in lib.chunks[ci]["kv"]:
            if k in KT: items.append((ai, ci, k, v))
    R.shuffle(items); made = 0; per = {}
    for ai, ci, k, v in items:
        if made >= n: break
        if per.get(ai, 0) >= 3: continue
        T = short_title(lib.arts[ai]["t"])
        tpl = R.choice(KT[k][0])
        Tq = T if re.search(r"\b(a|the) \{T\}|\{T\}'s", tpl) else typed(T, ai)
        q = casual(tpl.format(T=Tq))
        ret = lib.search(q, 3)
        ids, pos = place(ret, ci)
        ans = dress(facts_answer(T, k, v, pos), q)
        add("lib_fact", conv(make_system([note_of(i) for i in ids], pick_user()), [(q, ans)]))
        per[ai] = per.get(ai, 0) + 1; made += 1

MISSING = {  # category test -> keys we may ask for when absent, with phrase and keywords that would reveal it
 "rocket": (lambda kv: "Stages" in kv or "launch vehicle" in kv.get("Function", "").lower(),
            {"Height": ("its height", ["height", "tall"]), "Mass": ("its mass", ["mass", "weigh", " kg", "tonne"]),
             "Cost per launch": ("the launch cost", ["cost", "price", "$", "million"]),
             "Manufacturer": ("who built it", ["manufactur", "built by", "developed by", "designed"]),
             "Stages": ("how many stages it has", ["stage"])}),
 "body": (lambda kv: "Mean radius" in kv or "Surface gravity" in kv or "Semi-major axis" in kv,
          {"Surface gravity": ("its surface gravity", ["gravity", "m/s"]), "Escape velocity": ("its escape velocity", ["escape"]),
           "Known satellites": ("how many moons it has", ["moon", "satellite"]),
           "Discovered by": ("who discovered it", ["discover"]), "Mean radius": ("its radius", ["radius", "diameter", " km"])}),
 "person": (lambda kv: "Born" in kv and ("Time in space" in kv or "Missions" in kv or "Selection" in kv or "Rank" in kv),
            {"Time in space": ("how long they spent in space", ["in space", "days", "hours"]),
             "Missions": ("which missions they flew", ["mission", "flight", "flew"]),
             "Total EVAs": ("how many spacewalks they did", ["spacewalk", "eva", "extravehicular"])}),
 "craft": (lambda kv: "Launch date" in kv or "Mission type" in kv,
           {"Launch mass": ("its launch mass", ["mass", "kg", "weigh"]), "Rocket": ("which rocket launched it", ["rocket", "launch vehicle", "aboard"]),
            "Operator": ("who operates it", ["operat", "nasa", "agency"]), "Mission duration": ("how long the mission lasted", ["duration", "lasted", "years", "months"])}),
}

def gen_missing(n):
    keys = list(facts_of.keys()); R.shuffle(keys); made = 0
    for ai in keys:
        if made >= n: break
        kv = dict(lib.chunks[facts_of[ai]]["kv"])
        for cat, (test, opts) in MISSING.items():
            if not test(kv): continue
            absent = [k for k in opts if k not in kv]
            if not absent: break
            k = R.choice(absent); what, kws = opts[k]
            T = short_title(lib.arts[ai]["t"])
            q = casual(R.choice(KT[k][0]).format(T=T))
            ret = lib.search(q, 3)
            if not any(lib.chunks[i]["a"] == ai for i in ret):
                ret, _ = place(ret, facts_of[ai])
            txt = " ".join(lib.chunks[i]["x"].lower() for i in ret)
            if any(w in txt for w in kws): break
            ans = R.choice(ML.REFUSE_MISSING).format(t=T, what=what)
            if R.random() < 0.4:
                ans += " " + R.choice(["Want what I do have on it?", "Ask me something else about it?", "Tap the source to dig deeper."])
            add("refuse_missing", conv(make_system([note_of(i) for i in ret], pick_user()), [(q, ans)]))
            made += 1
            break

# ---------------------------------------------------------------- fake things and off-domain
FAKE_A = ["Zephyr", "Kestrel", "Aurora", "Halcyon", "Valkyrie", "Odyssey", "Polaris", "Draco", "Lyra", "Nebulon", "Quasarix",
          "Stellaris", "Titanis", "Corvus", "Helion", "Arcturion", "Vespera", "Orinth", "Calyx", "Thalassa", "Ember", "Sable",
          "Nimbus", "Zenith", "Obsidian", "Meridian", "Tempest", "Solace", "Paragon", "Vireo"]
FAKE_B = ["-7 rocket", " Heavy rocket", "-3 lander", " space station", " probe", " Explorer mission", " telescope",
          " rover", " engine", "-X spaceplane", " Prime booster", " orbital habitat", "-9 capsule", " moon base"]
FAKE_P = ["the planet {a}ia", "the moon {a}ix", "the dwarf planet {a}on", "astronaut {f} {l}", "the {a} Nebula",
          "the {a} galaxy", "comet {a}-{n}"]
FIRST = ["Mira", "Joran", "Tessa", "Kael", "Ilya", "Brenna", "Dorian", "Selene", "Rowan", "Anika", "Corin", "Liora"]
LAST = ["Kalden", "Voss", "Arden", "Mercer", "Halvorsen", "Quill", "Okonkwo-Reyes", "Tamsin", "Draven", "Solberg"]

def gen_fake(n):
    made = 0; tries = 0
    while made < n and tries < n * 20:
        tries += 1
        if R.random() < 0.65: x = R.choice(FAKE_A) + R.choice(FAKE_B)
        else: x = R.choice(FAKE_P).format(a=R.choice(FAKE_A), f=R.choice(FIRST), l=R.choice(LAST), n=R.randint(2, 99))
        if R.random() < 0.4:   # bare names too: "Zephyr-7", "Mira Kalden", "Kestrel Prime"
            x2 = re.sub(r"\s+(rocket|lander|probe|telescope|rover|engine|mission|spaceplane|booster|habitat|capsule|base|station)$", "", x)
            x2 = re.sub(r"^(astronaut|the planet|the moon|the dwarf planet) ", "", x2)
            if len(x2) >= 4: x = x2
        core = re.findall(r"[A-Za-z]+", x)[0] if not x.startswith(("the ", "astronaut ", "comet ")) else x.split()[1].strip("-")
        if norm_title(x) in lib.alias: continue
        qt = R.choice(["Tell me about {x}", "What is {x}?", "When did {x} launch?", "Who built {x}?", "How big is {x}?",
                       "What did {x} discover?", "Is {x} still active?", "Who was {x}?", "Where is {x}?", "how tall is {x}"])
        q = casual(qt.format(x=x))
        ret = lib.search(q, 3)
        if any(core.lower() in lib.chunks[i]["t"].lower() or core.lower() in lib.chunks[i]["x"].lower() for i in ret): continue
        xs = re.sub(r"^the ", "", x)
        ans = R.choice(ML.FAKE_REFUSE).format(x=xs, libdate=FACTS["libdate"])
        ans = ans[0].upper() + ans[1:]
        add("refuse_fake", conv(make_system([note_of(i) for i in ret], pick_user()), [(q, ans)]))
        made += 1

SPACE_WORDS = re.compile(r"space|rocket|orbit|planet|star|moon|mars|nasa|astronaut|satellite|galaxy|telescope|solar|sun\b|comet|"
                         r"asteroid|physic|gravity|light|atom|energy|universe|launch|engine|fuel|nuclear|quantum", re.I)

def squad_rows():
    t = pq.read_table(f"{DS}/squad_train.parquet").to_pylist(); R.shuffle(t); return t

SQ = squad_rows()
LIB_TITLES = set(norm_title(a["t"]) for a in lib.arts)

def gen_offdomain(n):
    made = 0
    for r in SQ:
        if made >= n: break
        if SPACE_WORDS.search(r["question"] + " " + r["title"]) or norm_title(r["title"].replace("_", " ")) in LIB_TITLES: continue
        if not r["answers"]["text"]: continue
        q = casual(r["question"])
        ret = lib.search(q, 3)
        ans_text = r["answers"]["text"][0].lower()
        if any(ans_text in lib.chunks[i]["x"].lower() for i in ret): continue
        ans = refuse([lib.chunks[i]["t"] for i in ret])
        add("refuse_off", conv(make_system([note_of(i) for i in ret] if ret else [], pick_user()), [(q, ans)]))
        made += 1

# ---------------------------------------------------------------- generic reading: SQuAD and HotpotQA
import importlib
BL = importlib.import_module("build_lib")

def squad_chunks(ctx):
    return BL.chunk_paras([ctx], lo=45, hi=85)

def sent_with(text, a):
    for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])", text):
        if a in s: return s
    return None

by_title = {}
for r in SQ: by_title.setdefault(r["title"], []).append(r)

def gen_squad(n_ans, n_unans):
    made_a = made_u = 0
    for r in SQ:
        if made_a >= n_ans and made_u >= n_unans: break
        title = r["title"].replace("_", " ")
        chs = squad_chunks(r["context"])
        others = [c for rr in R.sample(by_title[r["title"]], min(4, len(by_title[r["title"]]))) if rr["context"] != r["context"]
                  for c in squad_chunks(rr["context"])]
        if r["answers"]["text"]:
            if made_a >= n_ans: continue
            a = r["answers"]["text"][0]
            gold = next((c for c in chs if a in c), None)
            if not gold: continue
            s = sent_with(gold, a)
            if not s or len(s.split()) > 60: continue
            pool = [c for c in chs if c != gold] + others
            dis = R.sample(pool, min(2, len(pool)))
            notes = dis[:]; pos = R.randrange(len(notes) + 1); notes.insert(pos, gold)
            v = R.random()
            if len(a.split()) <= 6 and v < 0.45:
                body = f"{a[0].upper() + a[1:]}. " + cite(s, pos + 1)
            elif len(a.split()) <= 6 and v < 0.65:
                body = f"Short answer: {a}. " + cite(s, pos + 1)
            else:
                body = cite(s, pos + 1)
            q = casual(r["question"])
            add("squad", conv(make_system([f"{title}: {c}" for c in notes], pick_user()), [(q, dress(body, q))]))
            made_a += 1
        else:
            if made_u >= n_unans: continue
            pool = chs + others
            notes = R.sample(pool, min(3, len(pool)))
            q = casual(r["question"])
            add("squad_unans", conv(make_system([f"{title}: {c}" for c in notes], pick_user()), [(q, refuse([title]))]))
            made_u += 1

def gen_hotpot(n):
    t = pq.read_table(f"{DS}/hotpot_train0.parquet").to_pylist(); R.shuffle(t); made = 0
    for r in t:
        if made >= n: break
        ctx = dict(zip(r["context"]["title"], r["context"]["sentences"]))
        sf = list(zip(r["supporting_facts"]["title"], r["supporting_facts"]["sent_id"]))
        gold_titles = list(dict.fromkeys(x for x, _ in sf))
        if len(gold_titles) != 2 or any(x not in ctx for x in gold_titles): continue
        paras = {}
        ok = True
        for gt in gold_titles:
            ss = ctx[gt]; ids = [i for x, i in sf if x == gt]
            if any(i >= len(ss) for i in ids): ok = False; break
            keep = sorted(set(list(range(min(3, len(ss)))) + ids))
            txt = " ".join(ss[i].strip() for i in keep)
            if len(txt.split()) > 95: ok = False; break
            paras[gt] = (txt, [ss[i].strip() for i in ids])
        if not ok: continue
        dis = [x for x in ctx if x not in gold_titles]
        if not dis: continue
        d = R.choice(dis); dtxt = " ".join(s.strip() for s in ctx[d][:3])
        order = gold_titles + [d]; R.shuffle(order)
        notes = [f"{x}: {paras[x][0] if x in paras else dtxt}" for x in order]
        parts = []
        for gt in gold_titles:
            for s in paras[gt][1]: parts.append(cite(s, order.index(gt) + 1))
        a = r["answer"]
        lead = ("Yes." if a.lower() == "yes" else "No." if a.lower() == "no" else f"{a[0].upper() + a[1:]}.")
        body = lead + " " + " ".join(parts)
        if len(body.split()) > 90: continue
        q = casual(r["question"])
        add("hotpot", conv(make_system(notes, pick_user()), [(q, dress(body, q))]))
        made += 1

# ---------------------------------------------------------------- banter
def banter_reply(cat, user):
    nm = f", {user}" if user and R.random() < 0.6 else ""
    return fill(R.choice(ML.CHAT[cat][1]), nm)

WHOAMI_NONE = ["You haven't told me your name yet. I'm good with rockets, not mind reading.",
               "No idea yet. Tell me your name and I'll remember it for this chat."]
def gen_banter(n):
    cats = list(ML.CHAT.keys()); made = 0
    while made < n:
        cat = R.choice(cats)
        user = pick_user()
        if cat == "creator_self":
            if user != "ixchio":
                q = casual(R.choice(["who am i", "what's my name", "do you know me", "do you know who i am"]))
                a = f"You're {user}. At least, that's what my settings say." if user else R.choice(WHOAMI_NONE)
                ret = lib.search(q, 3) if R.random() < 0.6 else []
                add("banter", conv(make_system([note_of(i) for i in ret], user), [(q, a)])); made += 1
                continue
        if cat == "creator" and user == "ixchio" and R.random() < 0.7: cat = "creator_self"
        if cat == "ixchio" and user == "ixchio":
            q = casual(R.choice(ML.CHAT[cat][0]))
            a = R.choice(["That's you! The person who built me.", "You, ixchio. My creator. Hi."])
            add("banter", conv(make_system([], user), [(q, a)])); made += 1; continue
        q = casual(R.choice(ML.CHAT[cat][0]))
        a = banter_reply(cat, user)
        ret = lib.search(q, 3) if R.random() < 0.6 else []
        add("banter", conv(make_system([note_of(i) for i in ret], user, tools=R.random() < 0.85), [(q, a)]))
        made += 1

# ---------------------------------------------------------------- tools
BODIES = list(TL.G.keys()); BODIES.remove("Earth")
TARGETS = [k for k in TL.DIST]

def tool_msg(name, args):
    return "<tool_call>\n" + json.dumps({"name": name, "arguments": args}) + "\n</tool_call>"

def tool_resp(res):
    return "<tool_response>\n" + json.dumps(res, ensure_ascii=False) + "\n</tool_response>"

def gen_tools(n):
    made = 0
    while made < n:
        kind = R.choices(["weight", "light", "dv", "convert", "calc", "mars"], [3, 3, 2, 3, 2, 1])[0]
        if kind == "weight":
            b = R.choice(BODIES); kg = R.choice([45, 50, 55, 60, 62, 65, 68, 70, 72, 75, 80, 85, 90, 95, 100, 110])
            given = R.random() < 0.7
            q = R.choice(["How much would I weigh on {b}?", "If I weigh {kg} kg, what would I weigh on {b}?",
                          "I'm {kg} kg. How heavy would I feel on {b}?", "what's my weight on {b} if im {kg}kg",
                          "how heavy would a {kg} kg person be on {b}", "weight on {b} for {kg} kg?"]) if given else \
                R.choice(["How much would I weigh on {b}?", "what would i weigh on {b}", "How heavy would I be on {b}?"])
            if not given: kg = 70
            q = casual(q.format(b=b, kg=kg))
            if "{kg}" not in q and not given: pass
            args = {"body": b, "kg": kg}; res = TL.weight_on(b, kg)
            assume = "" if given else "Assuming you're 70 kg on Earth: "
            ans = assume + R.choice([
                "On {body} you'd feel like {fk} kg instead of {ek} kg. Gravity there is {g}.",
                "You'd weigh like {fk} kg on {body}. Surface gravity is {g}, so your {ek} kg turns into {fk} kg.",
                "{fk} kg. That's what {ek} kg feels like on {body}, where gravity is {g}."]).format(
                body=res["body"], fk=res["feels_like_kg"], ek=res["earth_kg"], g=res["gravity"])
            ctx = b
        elif kind == "light":
            t = R.choice(TARGETS)
            if R.random() < 0.15:
                km = R.choice([1000, 384400, 1e6, 5e7, 1.5e8, 1e9, 3e9]); args = {"km": km}; res = TL.light_delay(km=km)
                q = casual(R.choice(["How long does light take to travel {km} km?", "light delay for {km} km?",
                                     "how long would a radio signal take to go {km} km"]).format(km=f"{km:,.0f}"))
                ans = R.choice(["Light covers {km} km in {t}.", "A signal needs {t} to cross {km} km."]).format(km=f"{km:,.0f}", t=res["one_way"])
                ctx = "light"
            else:
                args = {"target": t}; res = TL.light_delay(t)
                q = casual(R.choice(["How long does a message take to reach {t}?", "What's the light delay to {t}?",
                                     "How long does light take from {t} to Earth?", "If I call someone on {t}, what's the delay?",
                                     "how long for a radio signal to get to {t}", "signal delay earth to {t}?"]).format(t=t))
                if "min" in res:
                    ans = R.choice(["Between {mn} and {mx}, one way. It depends on where Earth and {t} are in their orbits.",
                                    "A signal to {t} takes {mn} at the closest and {mx} at the farthest. So no live video calls.",
                                    "{mn} to {mx} one way, depending on orbital positions. Round trip, double it."]).format(mn=res["min"], mx=res["max"], t=res["target"])
                else:
                    ans = "One way, it takes {o}.".format(o=res["one_way"])
                ctx = t
        elif kind == "dv":
            isp = R.choice([250, 280, 300, 311, 320, 330, 340, 350, 360, 380, 420, 450, 465])
            dry = R.choice([1, 2, 5, 10, 20, 25, 40, 100]); wet = round(dry * R.uniform(1.8, 12), 1)
            unit = R.choice(["t", "kg", "tons"])
            q = casual(R.choice(["What's the delta-v of a rocket with {isp} s isp, {wet} {u} wet mass and {dry} {u} dry mass?",
                                 "delta v if isp is {isp} seconds, full mass {wet} {u}, empty mass {dry} {u}",
                                 "My rocket weighs {wet} {u} fueled and {dry} {u} empty with an isp of {isp}. How much delta-v?",
                                 "calculate delta-v: isp {isp}, wet {wet}, dry {dry}"]).format(isp=isp, wet=wet, dry=dry, u=unit))
            args = {"isp_s": isp, "wet": wet, "dry": dry}; res = TL.rocket_dv(isp, wet, dry)
            ans = R.choice(["About {dv:,} m/s of delta-v (mass ratio {mr}). That's the Tsiolkovsky rocket equation doing its thing.",
                            "{dv:,} m/s. Mass ratio {mr}, isp {isp} s. For scale, low Earth orbit needs roughly 9,400 m/s, so plan accordingly.",
                            "You get {dv:,} m/s of delta-v from a mass ratio of {mr}."]).format(dv=res["delta_v_m_s"], mr=res["mass_ratio"], isp=isp)
            ctx = "rocket"
        elif kind == "convert":
            pairs = [("km", "mi"), ("mi", "km"), ("m", "ft"), ("ft", "m"), ("kg", "lb"), ("lb", "kg"), ("km/s", "mph"),
                     ("km/h", "mph"), ("mph", "km/h"), ("au", "km"), ("ly", "km"), ("pc", "ly"), ("kN", "lbf"),
                     ("lbf", "kN"), ("c", "f"), ("f", "c"), ("k", "c"), ("t", "lb"), ("atm", "kPa"), ("psi", "bar")]
            f, t = R.choice(pairs)
            v = R.choice([1, 2, 3.5, 7.8, 11.2, 42, 100, 384400, 1000, 9.81, 28000, 7600, 120, -40, 0, 460, 5778, 300, 15, 250])
            nice = {"c": "celsius", "f": "fahrenheit", "k": "kelvin", "au": "AU", "ly": "light-years", "pc": "parsecs",
                    "t": "tonnes", "kN": "kN", "lbf": "pounds-force", "mi": R.choice(["miles", "mi"]), "km": R.choice(["km", "kilometers"])}
            q = casual(R.choice(["Convert {v} {f} to {t}", "How many {t} is {v} {f}?", "{v} {f} in {t}?", "what is {v} {f} in {t}"]).format(
                v=f"{v:,}" if isinstance(v, int) else v, f=nice.get(f, f), t=nice.get(t, t)))
            args = {"value": v, "from": f, "to": t}; res = TL.convert(v, f, t)
            if "error" in res: continue
            ans = R.choice(["{x}.", "That's {x}.", "{x}. Unit conversion: solved."]).format(x=res["text"])
            ctx = ""
        elif kind == "calc":
            a, b = R.randint(2, 999), R.randint(2, 99)
            ex = R.choice([f"{a} * {b}", f"{a} + {b} * {R.randint(2, 9)}", f"{a} / {b}", f"2^{R.randint(5, 40)}",
                           f"sqrt({a})", f"{a}^2", f"({a} - {b}) * {R.randint(2, 12)}", f"{a} * 9.81", f"ln({a})"])
            q = casual(R.choice(["What is {e}?", "calculate {e}", "compute {e}", "what's {e}", "{e} = ?"]).format(e=ex))
            args = {"expr": ex}; res = TL.calc(ex)
            if "error" in res: continue
            r = res["result"]; rs = f"{r:,}" if isinstance(r, int) else f"{r:,.6g}"
            ans = R.choice(["{e} = {r}.", "That's {r}.", "{r}. Calculator says so, and calculators don't hallucinate."]).format(e=ex, r=rs)
            ctx = ""
        else:
            now = R.randint(1600000000000, 1950000000000); res = TL.mars_time(now); args = {}
            q = casual(R.choice(["What time is it on Mars?", "mars time now", "What's the time on Mars right now?",
                                 "what sol is it on mars", "Tell me the Mars time"]))
            ans = R.choice(["It's {m} on Mars right now (Coordinated Mars Time), Mars Sol Date {s}.",
                            "Right now on Mars: {m} MTC, sol {s}. Probably dusty.",
                            "Mars clock says {m}, Mars Sol Date {s}."]).format(m=res["mtc"], s=f"{res['mars_sol_date']:,}")
            ctx = "mars"
        user = pick_user()
        if R.random() < 0.3:
            ans = dress(ans, ctx) if R.random() < 0.5 else ans
        ret = lib.search(q, 3) if R.random() < 0.7 else []
        system = make_system([note_of(i) for i in ret], user)
        m = [{"role": "system", "content": system}, {"role": "user", "content": q},
             {"role": "assistant", "content": tool_msg(kind_name(kind), args)},
             {"role": "user", "content": tool_resp(res)}, {"role": "assistant", "content": ans}]
        add("tool", m); made += 1

def kind_name(k):
    return {"weight": "weight_on", "light": "light_delay", "dv": "rocket_dv", "convert": "convert", "calc": "calc", "mars": "mars_time"}[k]

# ---------------------------------------------------------------- generic tool use and replay (open data)
TOOL_HEAD = ("# Tools\nYou may call one or more functions to assist with the user query. You are provided with function "
             "signatures within <tools></tools> XML tags.\n<tools>\n{tools}\n</tools>\nFor each function call, return a json "
             "object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n"
             "{{\"name\": <function-name>, \"arguments\": <args-json-object>}}\n</tool_call>")

def fix_calls(s):
    def rep(m):
        body = m.group(1).strip()
        try: obj = json.loads(body)
        except Exception:
            try: obj = ast.literal_eval(body)
            except Exception: return m.group(0)
        if isinstance(obj, dict) and "name" in obj:
            obj = {"name": obj["name"], "arguments": obj.get("arguments", {})}
        return "<tool_call>\n" + json.dumps(obj, ensure_ascii=False) + "\n</tool_call>"
    return re.sub(r"<tool_call>(.*?)</tool_call>", rep, s, flags=re.S)

def gen_generic_tools(n):
    rows = pq.read_table(f"{DS}/st2_xlam_traces_no_think.parquet").to_pylist()[:6000] + \
           pq.read_table(f"{DS}/st2_hermes_function_calling_v1_no_think.parquet").to_pylist()
    R.shuffle(rows); made = 0
    for r in rows:
        if made >= n: break
        xt = r["chat_template_kwargs"].get("xml_tools") or []
        if not xt: continue
        raw = xt[0].strip()
        raw = re.sub(r"^<tools>\s*|\s*</tools>$", "", raw)
        try:
            tl = json.loads(raw); tl = tl if isinstance(tl, list) else [tl]
        except Exception:
            continue
        tools_txt = "\n".join(json.dumps(t, ensure_ascii=False) for t in tl)
        if len(tools_txt) > 2200: continue
        sysp = (SYS_BASE.split(" Answer from")[0] + " Use the tools when they help.\n" if R.random() < 0.5 else "") + TOOL_HEAD.format(tools=tools_txt)
        if R.random() < 0.3:   # tools living next to library notes, the way the page builds it
            u0 = next((m["content"] for m in r["messages"] if m["role"] == "user"), "")
            ids = lib.search(u0[:300], 3)
            sysp = SYS_BASE + "\n" + TOOLS_LINE + "\n" + TOOL_HEAD.format(tools=tools_txt) + "\nNotes:\n" + "\n".join(f"[{i + 1}] {note_of(c)}" for i, c in enumerate(ids))
        msgs = [{"role": "system", "content": sysp}]
        okm = True
        for m in r["messages"]:
            if m["role"] == "system": continue
            c = fix_calls(m["content"]) if m["role"] == "assistant" else m["content"]
            if m["role"] == "tool": msgs.append({"role": "user", "content": "<tool_response>\n" + c + "\n</tool_response>"}); continue
            msgs.append({"role": m["role"], "content": c})
        if msgs[-1]["role"] != "assistant": continue
        add("generic_tool", msgs); made += 1

def strip_think(s):
    return re.sub(r"<think>.*?</think>\s*", "", s, flags=re.S).strip()

def gen_replay(n_conv, n_sum, n_rew):
    def take(f, n, kind, sys_from_kwargs=True):
        rows = pq.read_table(f"{DS}/{f}").to_pylist(); R.shuffle(rows); made = 0
        for r in rows:
            if made >= n: break
            ci = (r["chat_template_kwargs"] or {}).get("custom_instructions") or ""
            msgs = ([{"role": "system", "content": ci}] if ci else [])
            for m in r["messages"]:
                if m["role"] == "system": continue
                msgs.append({"role": m["role"], "content": strip_think(m["content"]) if m["role"] == "assistant" else m["content"]})
            tot = sum(len(m["content"]) for m in msgs)
            if tot > 3500 or msgs[-1]["role"] != "assistant": continue
            add(kind, msgs); made += 1
    take("st2_smoltalk_everyday_convs_reasoning_Qwen3_32B_think.parquet", n_conv // 2, "replay_conv")
    take("st2_smoltalk_smollm3_everyday_conversations_no_think.parquet", n_conv // 2, "replay_conv")
    take("st2_smoltalk_smollm3_smol_summarize_no_think.parquet", n_sum, "replay_sum")
    take("st2_smoltalk_smollm3_smol_rewrite_no_think.parquet", n_rew, "replay_rew")

# ---------------------------------------------------------------- multi-turn: follow-ups on the same thing
def gen_followups(n):
    made = 0; keys = list(facts_of.keys()); R.shuffle(keys)
    for ai in keys:
        if made >= n: break
        if ai not in arts_by_lead: continue
        kv = [(k, v) for k, v in lib.chunks[facts_of[ai]]["kv"] if k in KT]
        if not kv: continue
        T = short_title(lib.arts[ai]["t"]); lead = lib.chunks[arts_by_lead[ai]]["x"]
        body1 = strip_paren(first_sents(lead))
        if len(body1.split()) < 8: continue
        q1 = casual(R.choice(def_questions(lib.arts[ai]["t"], False)))
        k, v = R.choice(kv)
        q2 = R.choice(KT[k][0]).format(T="it")
        q2 = casual(q2.replace("it's", "its"))
        ret = lib.search(q2 + " " + T, 3)
        ids, pos = place(ret, facts_of[ai])
        a1 = dress(body1, q1)   # history answers carry no citation markers
        a2 = dress(facts_answer(T, k, v, pos), q2)
        add("followup", conv(make_system([note_of(i) for i in ids], pick_user()), [(q1, a1), (q2, a2)]))
        made += 1

def gen_greet_then_q(n):
    base = [e for e in EXAMPLES if e["kind"] in ("lib_def", "lib_fact")]
    for e in R.sample(base, min(n, len(base))):
        m = e["messages"]; user = re.search(r"The user is (\w+)\.", m[0]["content"])
        user = user.group(1) if user else None
        g = casual(R.choice(ML.CHAT["greet"][0])); ga = banter_reply("greet", user)
        add("greet_q", [m[0], {"role": "user", "content": g}, {"role": "assistant", "content": ga}] + m[1:])

if __name__ == "__main__":
    S = lambda x: int(x * SCALE)
    gen_definitions(S(3300)); print("defs", len(EXAMPLES), flush=True)
    gen_facts(S(4000)); print("facts", len(EXAMPLES), flush=True)
    gen_missing(S(650)); print("missing", len(EXAMPLES), flush=True)
    gen_fake(S(700)); print("fake", len(EXAMPLES), flush=True)
    gen_offdomain(S(500)); print("off", len(EXAMPLES), flush=True)
    gen_squad(S(2000), S(400)); print("squad", len(EXAMPLES), flush=True)
    gen_hotpot(S(1200)); print("hotpot", len(EXAMPLES), flush=True)
    gen_banter(S(1900)); print("banter", len(EXAMPLES), flush=True)
    gen_tools(S(1400)); print("tools", len(EXAMPLES), flush=True)
    gen_generic_tools(S(600)); print("gtools", len(EXAMPLES), flush=True)
    gen_replay(S(800), S(250), S(250)); print("replay", len(EXAMPLES), flush=True)
    gen_followups(S(500)); gen_greet_then_q(S(300)); print("multi", len(EXAMPLES), flush=True)
    R.shuffle(EXAMPLES)
    import collections
    print(collections.Counter(e["kind"] for e in EXAMPLES))
    out = sys.argv[3] if len(sys.argv) > 3 else "/home/user/data/train.jsonl"
    with open(out, "w") as w:
        for e in EXAMPLES: w.write(json.dumps(e, ensure_ascii=False) + "\n")
