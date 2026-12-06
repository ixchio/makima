# Makima's built-in tools (Python twin of tools.js in the page). Results are plain JSON the model copies from.
import math, re, json

G = {"Mercury": 3.70, "Venus": 8.87, "Earth": 9.81, "Moon": 1.62, "Mars": 3.72, "Jupiter": 24.79, "Saturn": 10.44,
     "Uranus": 8.69, "Neptune": 11.15, "Pluto": 0.62, "Sun": 274.0, "Titan": 1.352, "Europa": 1.315,
     "Ganymede": 1.428, "Io": 1.796, "Callisto": 1.235, "Ceres": 0.28, "Enceladus": 0.113, "Phobos": 0.0057}
DIST = {  # km from Earth: min, max
    "Moon": (356500, 406700), "Sun": (147.1e6, 152.1e6), "Mercury": (77e6, 222e6), "Venus": (38e6, 261e6),
    "Mars": (54.6e6, 401e6), "Jupiter": (588e6, 968e6), "Saturn": (1.2e9, 1.66e9), "Uranus": (2.58e9, 3.15e9),
    "Neptune": (4.3e9, 4.69e9), "Pluto": (4.28e9, 7.5e9), "Proxima Centauri": (4.0e13, 4.0e13),
    "ISS": (370, 460), "geostationary orbit": (35786, 35786)}
C = 299792.458  # km/s

def fmt_dur(s):
    if s < 1: return f"{s * 1000:.0f} ms" if s < 0.1 else f"{s:.2f} s"
    if s < 60: return f"{s:.1f} s"
    if s < 3600: return f"{int(s // 60)} min {int(round(s % 60))} s"
    if s < 86400 * 2: return f"{int(s // 3600)} h {int(round((s % 3600) / 60))} min"
    if s < 86400 * 365 * 2: return f"{s / 86400:.1f} days"
    return f"{s / (86400 * 365.25):.2f} years"

def num(x):
    if abs(x) >= 100: return f"{x:,.0f}"
    if abs(x) >= 10: return f"{x:.1f}"
    return f"{x:.2f}"

UNITS = {  # to SI base
    "m": ("len", 1), "km": ("len", 1000), "cm": ("len", 0.01), "mm": ("len", 0.001), "mi": ("len", 1609.344),
    "ft": ("len", 0.3048), "in": ("len", 0.0254), "yd": ("len", 0.9144), "au": ("len", 1.495978707e11),
    "ly": ("len", 9.4607e15), "pc": ("len", 3.0857e16), "nmi": ("len", 1852),
    "kg": ("mass", 1), "g": ("mass", 0.001), "t": ("mass", 1000), "lb": ("mass", 0.45359237), "oz": ("mass", 0.028349523),
    "m/s": ("speed", 1), "km/s": ("speed", 1000), "km/h": ("speed", 1 / 3.6), "mph": ("speed", 0.44704),
    "kn": ("speed", 0.514444), "mach": ("speed", 343),
    "n": ("force", 1), "kn_force": ("force", 1000), "mn": ("force", 1e6), "lbf": ("force", 4.448222),
    "pa": ("press", 1), "kpa": ("press", 1000), "bar": ("press", 1e5), "atm": ("press", 101325), "psi": ("press", 6894.757),
    "s": ("time", 1), "min": ("time", 60), "h": ("time", 3600), "day": ("time", 86400), "yr": ("time", 31557600),
}
ALIAS = {"meter": "m", "meters": "m", "metres": "m", "kilometers": "km", "kilometres": "km", "kilometer": "km",
         "miles": "mi", "mile": "mi", "feet": "ft", "foot": "ft", "inches": "in", "inch": "in", "yards": "yd",
         "light-years": "ly", "light years": "ly", "lightyears": "ly", "light-year": "ly", "parsecs": "pc",
         "kilograms": "kg", "kilogram": "kg", "grams": "g", "tonnes": "t", "tons": "t", "ton": "t", "tonne": "t",
         "pounds": "lb", "pound": "lb", "lbs": "lb", "ounces": "oz", "kph": "km/h", "kmh": "km/h",
         "newtons": "n", "kilonewtons": "kn_force", "kN": "kn_force", "meganewtons": "mn", "MN": "mn",
         "pounds-force": "lbf", "pound-force": "lbf", "psi": "psi", "atmospheres": "atm", "seconds": "s",
         "minutes": "min", "hours": "h", "days": "day", "years": "yr", "astronomical units": "au", "AU": "au",
         "knots": "kn", "°c": "c", "celsius": "c", "°f": "f", "fahrenheit": "f", "kelvin": "k"}

def unit(u):
    u0 = u.strip()
    if u0 in ("kN", "MN"): return ALIAS[u0]
    u1 = u0.lower()
    return ALIAS.get(u1, ALIAS.get(u0, u1))

def convert(value, frm, to):
    f, t = unit(frm), unit(to)
    temps = {"c", "f", "k"}
    if f in temps and t in temps:
        k = value + 273.15 if f == "c" else (value - 32) * 5 / 9 + 273.15 if f == "f" else value
        r = k - 273.15 if t == "c" else (k - 273.15) * 9 / 5 + 32 if t == "f" else k
        names = {"c": "°C", "f": "°F", "k": "K"}
        return {"text": f"{num(value)} {names[f]} = {num(r)} {names[t]}", "result": round(r, 4)}
    if f not in UNITS or t not in UNITS: return {"error": f"unknown unit {frm if f not in UNITS else to}"}
    if UNITS[f][0] != UNITS[t][0]: return {"error": f"can't convert {frm} to {to}"}
    r = value * UNITS[f][1] / UNITS[t][1]
    show = {"kn_force": "kN", "mn": "MN", "n": "N", "pa": "Pa", "kpa": "kPa", "kn": "knots", "au": "AU"}
    return {"text": f"{num(value)} {show.get(f, f)} = {num(r) if abs(r) < 1e7 else f'{r:.3e}'} {show.get(t, t)}", "result": float(f"{r:.6g}")}

def weight_on(body, kg):
    b = next((k for k in G if k.lower() == str(body).lower()), None)
    if not b: return {"error": f"no gravity data for {body}"}
    g = G[b]
    return {"body": b, "earth_kg": kg, "feels_like_kg": round(kg * g / 9.81, 1), "gravity": f"{g} m/s² ({g / 9.81:.2f} g)"}

def light_delay(target=None, km=None):
    if km is not None:
        s = float(km) / C
        return {"km": km, "one_way": fmt_dur(s)}
    t = next((k for k in DIST if k.lower() == str(target).lower()), None)
    if not t: return {"error": f"no distance data for {target}"}
    lo, hi = DIST[t]
    if lo == hi: return {"target": t, "one_way": fmt_dur(lo / C)}
    return {"target": t, "min": fmt_dur(lo / C), "max": fmt_dur(hi / C), "note": "varies with orbital positions"}

def rocket_dv(isp_s, wet, dry):
    if dry <= 0 or wet <= dry: return {"error": "wet mass must be bigger than dry mass"}
    dv = isp_s * 9.80665 * math.log(wet / dry)
    return {"delta_v_m_s": round(dv), "mass_ratio": round(wet / dry, 2)}

def mars_time(unix_ms):
    jd = unix_ms / 86400000 + 2440587.5
    jd_tt = jd + 69.184 / 86400
    msd = (jd_tt - 2405522.0028779) / 1.0274912517
    h = (msd % 1) * 24
    return {"mtc": f"{int(h):02d}:{int((h % 1) * 60):02d}", "mars_sol_date": int(msd)}

SAFE = re.compile(r"^[0-9+\-*/^().,\s a-z]*$")
def calc(expr):
    e = str(expr).lower().replace("^", "**").replace("×", "*").replace("÷", "/").replace(",", "")
    if not SAFE.match(e): return {"error": "unsupported expression"}
    env = {k: getattr(math, k) for k in ("sqrt", "log", "log10", "sin", "cos", "tan", "exp", "pi", "e")}
    env["ln"] = math.log
    try:
        r = eval(e, {"__builtins__": {}}, env)
    except Exception:
        return {"error": "couldn't compute that"}
    r = float(r)
    return {"result": int(r) if r.is_integer() and abs(r) < 1e15 else float(f"{r:.8g}")}

def run(name, args):
    try:
        if name == "calc": return calc(args.get("expr", ""))
        if name == "convert": return convert(float(args["value"]), args["from"], args["to"])
        if name == "weight_on": return weight_on(args.get("body"), float(args.get("kg", 70)))
        if name == "light_delay": return light_delay(args.get("target"), args.get("km"))
        if name == "rocket_dv": return rocket_dv(float(args["isp_s"]), float(args["wet"]), float(args["dry"]))
        if name == "mars_time": return mars_time(args["_now"])
    except Exception as ex:
        return {"error": str(ex)}
    return {"error": f"unknown tool {name}"}
