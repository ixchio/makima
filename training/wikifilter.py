# Stream FineWiki English (Aug 2025) and keep space / rocket / astronomy / physics pages.
import re, json, sys, os
from huggingface_hub import HfFileSystem
import pyarrow.parquet as pq
fs = HfFileSystem()
files = sorted(fs.ls("datasets/HuggingFaceFW/finewiki/data/enwiki", detail=False))
STRONG = r"spacecraft|spaceflight|space flight|rocket|launch vehicle|orbit|satellite|astronaut|cosmonaut|taikonaut|NASA|SpaceX|Roscosmos|ISRO|JAXA|CNSA|European Space Agency|Blue Origin|Starship|Falcon 9|Falcon Heavy|Apollo program|Artemis program|space station|space probe|lander|rover|planet|exoplanet|asteroid|comet|galaxy|galaxies|nebula|black hole|neutron star|white dwarf|supernova|telescope|astronom|astrophysic|cosmolog|Big Bang|Solar System|Mars|Martian|Jupiter|Saturn|Venus|Uranus|Neptune|Pluto|lunar|the Moon|Kuiper|light-year|parsec|propellant|rocket engine|specific impulse|thrust|Starlink|interstellar|interplanetary|extraterrestrial|space telescope|launch pad|spaceport|reentry|re-entry|heat shield|space suit|spacesuit|Kármán line|gravitational|space race|spacewalk|space exploration|space debris|space weather|solar wind|sunspot|eclipse|meteor|moons of|natural satellite|habitable zone|dark matter|dark energy|redshift|quasar|pulsar|constellation"
PHYS = r"\b(physics|physical quantity|newton's|relativity|quantum|thermodynamic|electromagnet|momentum|kinetic energy|potential energy|gravity|gravitation|acceleration|velocity|inertia|friction|wavelength|photon|electron|proton|neutron|nuclear fusion|nuclear fission|plasma|radiation|speed of light|conservation of|entropy|magnetic field|electric field)\b"
TITLE = re.compile(r"(Elon Musk|SpaceX|Tesla, Inc|xAI|Grok \(chatbot\)|Starlink|Neuralink|Boring Company|Starship|Raptor|Merlin \(rocket|Falcon|Dragon|Apollo|Artemis|Gemini program|Mercury program|Voyager|Pioneer|Hubble|James Webb|International Space Station|Mir|Skylab|Tiangong|Chandrayaan|Gaganyaan|New Glenn|New Shepard|Saturn V|Space Shuttle|Soyuz|Sputnik|Vostok|Curiosity|Perseverance|Ingenuity|Opportunity|Spirit \(rover|Cassini|Juno|New Horizons|Rosetta|Parker Solar|Kepler|TESS|Gaia)", re.I)
rs, rp = re.compile(STRONG, re.I), re.compile(PHYS, re.I)
out = open("/home/user/data/lib/space_raw.jsonl", "a")
done = set(open("/home/user/data/lib/done.txt").read().split()) if os.path.exists("/home/user/data/lib/done.txt") else set()
kept = 0
for f in files:
    if f in done: continue
    pf = pq.ParquetFile(fs.open(f, block_size=64 << 20))
    for rg in range(pf.metadata.num_row_groups):
        t = pf.read_row_group(rg, columns=["title", "text", "url", "infoboxes", "bytes_html", "date_modified"]).to_pylist()
        for d in t:
            title, text = d["title"] or "", d["text"] or ""
            if len(text) < 400 or title.startswith("List of") and len(text) > 200000: pass
            head = text[:2500]
            s = len(rs.findall(head)) * 3 + len(rp.findall(head))
            first = text[:600]
            s1 = len(rs.findall(first))
            t_hit = bool(TITLE.search(title))
            if (s >= 18 and s1 >= 2) or (t_hit and s >= 6):
                d["score"] = s
                out.write(json.dumps(d) + "\n"); kept += 1
        out.flush()
    open("/home/user/data/lib/done.txt", "a").write(f + "\n")
    print(f, "kept so far", kept, flush=True)
print("DONE", kept)
