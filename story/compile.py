"""Story compiler: storyboard JSON (written by an LLM from any script) -> director shot list JSON (scenes/shots/*.json).

    python story/compile.py story/x.story.json --out scenes/shots/x.json [--tts] [--report story/x.report.json]

The storyboard only DESCRIBES (cast, things, locations, actions, shots, narration, time of day). This compiler does the work:
  * resolves every word -> library clip / CC0 catalog asset / terrain location (fuzzy, never silent: unknown -> hard error with closest names)
  * scales things to real-world size, scatters them on the terrain avoiding paths, grounds them, lights them at night
  * turns "walk from A to B" into travel with the clip's measured ground speed (no foot sliding), falls into ballistic physics
  * times every shot from the narration (measured with Kokoro when --tts, else estimated) so picture and voice stay aligned
  * plans the camera (framing relative to the subject's real size, facing, sun direction) for every beat
Hard-fails with the full list of problems; the n8n interpreter feeds that list back to the LLM for one automatic repair round."""
import argparse, difflib, heapq, json, math, os, random, re, sys
from collections import deque

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "scenes"))
sys.path.insert(0, os.path.join(HERE, ".."))
import vocab as V
import cast as CAST
import terrain_core
import skyfx
import motion as MO
from stage import Stage
import cues

TERRAIN_KEYS = ("kind", "seed", "size", "res", "valley_r", "wall_w", "rim", "cliff_deg", "cliff_w", "roughness", "snow", "floor_noise")
MAX_PROPS = 130
NATURAL = {"pine", "tree", "dead tree", "palm", "bush", "grass", "flowers", "mushroom", "boulder", "pebble", "log", "cactus", "crop", "haybale"}   # soft props: may overlap each other
WORDS_PER_SEC = 2.45


class StoryError(Exception):
    def __init__(self, errs):
        self.errs = errs
        super().__init__("Storyboard rejected:\n  " + "\n  ".join(errs))


def tok(s):
    return [t for t in re.split(r"[^a-z0-9]+", str(s).lower()) if t]


def est_speech(text):
    w = len(re.findall(r"[\w'’-]+", text))
    return w / WORDS_PER_SEC + 0.25 * len(re.findall(r"[,;:—–]", text)) + 0.35 * len(re.findall(r"[.!?]", text))


def open_vocab():
    """Unknown verbs / things are handed to the designers (story/motion_design.py, story/prop_design.py) instead of failing - only when the agent is reachable."""
    try:
        import agent
        return agent.enabled() and os.environ.get("OPEN_VOCAB", "1") != "0"
    except Exception:
        return False


def split_narration(text, n):
    """Cut narration into n consecutive pieces (sentence ends, then clause boundaries, then conjunctions),
    choosing the cuts that make the pieces' word counts as even as possible."""
    import itertools
    text = " ".join(text.split())
    if n <= 1:
        return [text]
    q = r'["”’\']?'
    units = [u for u in re.split(r"(?<=[.!?])" + q + r"\s+", text) if u]
    # re.split drops the quote when it matches; rebuild units by position instead
    def cut(units, pat):
        out = []
        for u in units:
            out += [c for c in re.split(pat, u) if c]
        return out
    units = _keep_quotes(text, r"(?:(?<=[.!?])|(?<=[.!?][\"”]))\s+")
    if len(units) < n:
        units = [c for u in units for c in _keep_quotes(u, r"(?:(?<=[,;:—–])|(?<=[,;:—–][\"”]))\s+")]
    if len(units) < n:
        units = [c for u in units for c in re.split(r"\s+(?=(?:and|but|where|while|so|because|then|who|which)\s)", u) if c]
    if len(units) < n:
        return [text]
    w = [max(1, len(u.split())) for u in units]
    best, bm = None, 1e9
    for cuts in itertools.combinations(range(1, len(units)), n - 1):
        edges = (0,) + cuts + (len(units),)
        m = max(sum(w[edges[i]:edges[i + 1]]) for i in range(n))
        if m < bm:
            best, bm = edges, m
    return [" ".join(units[best[i]:best[i + 1]]) for i in range(n)]


def _keep_quotes(text, pat):
    return [u for u in re.split(pat, text) if u]


class Compiler(Stage):
    def __init__(self, sb, tts=None, fps=24, tts_pieces=None):
        self.sb, self.tts, self.fps, self.tts_pieces = sb, tts, fps, tts_pieces
        self.errs, self.warns = [], []
        self.open_verbs, self._dconcepts, self.platforms, self.designed_props, self._relaxed = [], {}, [], [], set()
        self.sun_over = {}
        self.rng_seed = int(sb.get("seed", 7))
        self.things, self.chars, self.groups, self.order, self.props, self.lights = {}, {}, {}, [], [], []

    # ------------------------------------------------------------------------------------------------ helpers
    def err(self, m):
        self.errs.append(m)

    def warn(self, m):
        self.warns.append(m)

    def G(self, x, y):
        return float(self.T.h(x, y))

    def slope(self, x, y):
        return float(self.T.slope(x, y))

    def speech(self, text, voice):
        if not text:
            return 0.0
        if self.tts:
            return float(self.tts(text, voice))
        return est_speech(text) * 1.06

    # ------------------------------------------------------------------------------------------------ world
    def build_world(self):
        w = dict(self.sb.get("world") or {})
        spec = {k: w[k] for k in TERRAIN_KEYS if k in w}
        if "terrain" in w:
            spec["kind"] = w["terrain"]
        spec.setdefault("kind", "hills")
        spec.setdefault("seed", self.rng_seed)
        try:
            self.T = terrain_core.Terrain(spec)
        except Exception as e:
            raise StoryError([f"world.terrain {spec.get('kind')!r} rejected: {e} (kinds: flat, hills, mountain, valley, cliff_valley)"])
        self.terrain_spec = spec
        self.anchors = {k: (float(v[0]), float(v[1])) for k, v in self.T.anchors().items()}
        self.half = float(self.T.spec().get("size", 820)) / 2 - 25

    # ------------------------------------------------------------------------------------------------ locations
    def _name(self, name):
        """-> (x, y) of a named thing: character (current), group (centroid), thing (centroid / name[i]), terrain anchor."""
        name = name.strip()
        m = re.match(r"^(.+?)\[(\d+)\]$", name)
        if m and self.things.get(m.group(1)):
            items = self.things[m.group(1)]
            return items[int(m.group(2)) % len(items)]["pos"]
        if name in self.chars:
            return tuple(self.chars[name]["pos"])
        if name in self.groups:
            ms = [self.chars[i]["pos"] for i in self.groups[name]]
            return (sum(p[0] for p in ms) / len(ms), sum(p[1] for p in ms) / len(ms))
        if name in self.things and self.things[name]:
            it = self.things[name]
            return (sum(i["pos"][0] for i in it) / len(it), sum(i["pos"][1] for i in it) / len(it))
        if name in self.anchors:
            return self.anchors[name]
        return None

    def loc(self, ref, ctx):
        """Location grammar: "name" | "name[i]" | "name+[dx,dy]" | [x,y] | {"at":ref,"dx":..,"dy":..} | {"near":ref,"dist":m,"az":deg}
        | {"between":[a,b],"t":0..1} | {"toward":ref,"from":ref,"dist":m} | {"scatter":ref,"r":m,"seed":n}."""
        if isinstance(ref, (list, tuple)) and len(ref) >= 2 and all(isinstance(v, (int, float)) for v in ref[:2]):
            return (float(ref[0]), float(ref[1]))
        if isinstance(ref, str):
            m = re.match(r"^(.+?)\s*\+\s*\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\]$", ref)
            if m:
                b = self.loc(m.group(1), ctx)
                return (b[0] + float(m.group(2)), b[1] + float(m.group(3))) if b else None
            p = self._name(ref)
            if p is None:
                pool = list(self.anchors) + list(self.chars) + list(self.groups) + list(self.things)
                near = difflib.get_close_matches(ref, pool, n=4)
                self.err(f"{ctx}: location {ref!r} unknown (closest: {near}; terrain anchors: {sorted(self.anchors)})")
                return None
            return (float(p[0]), float(p[1]))
        if isinstance(ref, dict):
            if "at" in ref:
                b = self.loc(ref["at"], ctx)
                off = ref.get("offset", [ref.get("dx", 0), ref.get("dy", 0)])
                return (b[0] + off[0], b[1] + off[1]) if b else None
            if "near" in ref:
                b = self.loc(ref["near"], ctx)
                if not b:
                    return None
                a = math.radians(ref.get("az", 90)); d = ref.get("dist", 2.5)
                return (b[0] + d * math.sin(a), b[1] + d * math.cos(a))          # compass bearing: 0 = +Y, 90 = +X
            if "between" in ref:
                a, b = self.loc(ref["between"][0], ctx), self.loc(ref["between"][1], ctx)
                if not (a and b):
                    return None
                t = ref.get("t", 0.5)
                return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
            if "toward" in ref:
                a, b = self.loc(ref["from"], ctx), self.loc(ref["toward"], ctx)
                if not (a and b):
                    return None
                d = math.hypot(b[0] - a[0], b[1] - a[1]) or 1.0
                k = ref.get("dist", 3.0) / d
                return (a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k)
            if "scatter" in ref:
                b = self.loc(ref["scatter"], ctx)
                if not b:
                    return None
                r = random.Random(ref.get("seed", 1))
                a, d = r.uniform(0, 2 * math.pi), ref.get("r", 5.0) * math.sqrt(r.random())
                return (b[0] + d * math.sin(a), b[1] + d * math.cos(a))
        self.err(f"{ctx}: cannot read location {ref!r}")
        return None

    def check_pos(self, p, ctx, standing=True):
        if p is None:
            return
        if abs(p[0]) > self.half or abs(p[1]) > self.half:
            self.err(f"{ctx}: location ({p[0]:.0f},{p[1]:.0f}) is outside the terrain (+-{self.half:.0f} m)")
        elif standing and self.slope(*p) > 1.6:
            self.warn(f"{ctx}: ({p[0]:.0f},{p[1]:.0f}) is a very steep spot (slope {self.slope(*p):.1f})")

    # ------------------------------------------------------------------------------------------------ cast
    def color_of(self, v, default=None):
        if v is None:
            return default
        if isinstance(v, str) and v.startswith("#") and len(v) == 7:
            return tuple(round((int(v[i:i + 2], 16) / 255.0) ** 2.2, 4) for i in (1, 3, 5))
        if isinstance(v, (list, tuple)) and len(v) == 3:
            return tuple(float(x) for x in v)
        if isinstance(v, str) and v.lower() in V.COLORS:
            return V.COLORS[v.lower()]
        self.err(f"colour {v!r} unknown (names: {sorted(V.COLORS)} or #rrggbb)")
        return default

    def make_look(self, c, gender, lrng, ctx, outfit=None):
        """Realistic look (outfit, hair, skin, ...) for one person from the storyboard's optional fields; errors name the allowed values."""
        d = {k: c[k] for k in ("hair", "hair_color", "skin", "beard", "aura") if k in c}
        d["gender"] = gender
        d["outfit"] = outfit or c.get("outfit")
        if d["outfit"] is None:
            d.pop("outfit")
        if c.get("hero") and "aura" not in d and d.get("outfit") == "arcane":
            d["aura"] = "cyan"
        try:
            return CAST.resolve_look(d, lrng)
        except ValueError as e:
            self.err(f"{ctx}: {e}")
            return None

    def build_cast(self):
        self.chars, self.groups, self.order = {}, {}, []
        rng = random.Random(self.rng_seed + 11)
        lrng = random.Random(self.rng_seed + 77)
        for c in self.sb.get("cast", []):
            cid = c.get("id")
            if not cid or not re.match(r"^[A-Za-z0-9_]+$", cid) or cid in self.chars or cid in self.groups:
                self.err(f"cast: bad or duplicate id {cid!r} (letters/digits/underscore only)")
                continue
            if c.get("crowd"):
                n = int(c["crowd"])
                if not 2 <= n <= 40:
                    self.err(f"cast {cid}: crowd size {n} outside 2..40")
                    continue
                centre = self.loc(c.get("at", "center"), f"cast {cid}.at") or (0.0, 0.0)
                spread = float(c.get("spread", 8.0))
                form = c.get("formation", "cluster")
                look = self.loc(c["face"], f"cast {cid}.face") if c.get("face") else None
                pal = c.get("palette") or V.CROWD_PALETTE
                pts = []
                if form == "ring":
                    pts = [(centre[0] + spread * math.sin(2 * math.pi * i / n), centre[1] + spread * math.cos(2 * math.pi * i / n)) for i in range(n)]
                elif form == "line":
                    a = math.radians(c.get("az", 90))
                    pts = [(centre[0] + (i - (n - 1) / 2) * spread / max(n - 1, 1) * 2 * math.sin(a),
                            centre[1] + (i - (n - 1) / 2) * spread / max(n - 1, 1) * 2 * math.cos(a)) for i in range(n)]
                elif form == "grid":
                    cols = max(2, int(math.ceil(math.sqrt(n))))
                    pts = [(centre[0] + (i % cols - (cols - 1) / 2) * 1.6, centre[1] + (i // cols - (cols - 1) / 2) * 1.6) for i in range(n)]
                else:
                    tries = 0
                    while len(pts) < n and tries < 4000:
                        tries += 1
                        a, d = rng.uniform(0, 2 * math.pi), spread * math.sqrt(rng.random())
                        p = (centre[0] + d * math.sin(a), centre[1] + d * math.cos(a))
                        if all(math.hypot(p[0] - q[0], p[1] - q[1]) > 1.2 for q in pts):
                            pts.append(p)
                    if len(pts) < n:
                        self.err(f"cast {cid}: could not fit {n} people in spread {spread} m")
                        continue
                self.groups[cid] = []
                for i, p in enumerate(pts):
                    mid = f"{cid}_{i + 1}"
                    g = c.get("gender", "mixed")
                    gender = ("female" if i % 2 else "male") if g == "mixed" else g
                    yaw = math.atan2(look[0] - p[0], -(look[1] - p[1])) if look else math.atan2(centre[0] - p[0], -(centre[1] - p[1])) if form == "ring" else rng.uniform(-math.pi, math.pi)
                    outf = c.get("outfit")
                    outf = lrng.choice(outf) if isinstance(outf, list) and outf else outf
                    lk = self.make_look(c, "female" if gender == "female" else "male", lrng, f"cast {cid}", outf)
                    self.chars[mid] = dict(id=mid, look=lk, rgb=None, pos=p, yaw=yaw, model="female" if gender == "female" else "male",
                                           scale=round(float(c.get("scale", 1.0)) * rng.uniform(0.93, 1.06), 3),
                                           color=self.color_of(rng.choice(pal)), group=cid, hidden=set(), seen=False,
                                           delay=rng.uniform(0.0, 0.9), vary=rng.uniform(0.9, 1.1), phase=rng.random(), anatomy=False, hero=False)
                    if c.get("palette") and self.chars[mid]["color"]:
                        self.chars[mid]["rgb"] = {"main": [round(v, 4) for v in self.chars[mid]["color"]]}
                    self.groups[cid].append(mid)
                    self.order.append(mid)
                continue
            g = c.get("gender", "male")
            if g not in ("male", "female"):
                self.err(f"cast {cid}: gender must be male|female")
                g = "male"
            p = self.loc(c.get("at", "center"), f"cast {cid}.at") or (0.0, 0.0)
            yaw = math.radians(float(c.get("rot", 0.0)))
            if c.get("face"):
                f = self.loc(c["face"], f"cast {cid}.face")
                if f:
                    yaw = math.atan2(f[0] - p[0], -(f[1] - p[1]))
            lk = None if c.get("anatomy") else self.make_look(c, g, lrng, f"cast {cid}")
            self.chars[cid] = dict(id=cid, look=lk, rgb=None, pos=p, yaw=yaw, model=g, scale=float(c.get("scale", 1.0)), color=self.color_of(c.get("color")),
                                   group=None, hidden=set(), seen=False, delay=0.0, vary=1.0, phase=0.0, anatomy=bool(c.get("anatomy")),
                                   hero=bool(c.get("hero")))
            if c.get("color") and self.chars[cid]["color"]:
                self.chars[cid]["rgb"] = {"main": [round(v, 4) for v in self.chars[cid]["color"]]}
            self.order.append(cid)
        if not self.chars:
            self.err("cast: need at least one character")
        elif not any(c["hero"] for c in self.chars.values()):      # the lead (the only one with sound effects) defaults to the first individual
            lead = next((c for c in self.chars.values() if not c.get("group")), next(iter(self.chars.values())))
            lead["hero"] = True


    # ------------------------------------------------------------------------------------------------ things
    def concept(self, what, ctx):
        q = tok(what)
        best, bs = None, 0.0
        for name, c in V.CONCEPTS.items():
            words = set(c["words"]) | set(tok(name))
            s = sum(2.0 for t in q if t in words)
            s += sum(1.0 for t in q for w in words if len(t) > 3 and (w.startswith(t) or t.startswith(w)) and t not in words)
            s += 0.5 * sum(1 for t in q for w in words if difflib.SequenceMatcher(None, t, w).ratio() > 0.84 and t not in words)
            if tok(name) == q:
                s += 3
            if s > bs:
                best, bs = name, s
        if best is not None and open_vocab():                  # a thing the catalogue only resembles (a ship is not a canoe) is designed, not approximated
            cw = set(V.CONCEPTS[best]["words"]) | set(tok(best))
            if not any(t in cw for t in q):
                best = None
        if best is None and open_vocab():
            return self.design_concept(what, ctx)
        if best is None:
            near = difflib.get_close_matches(str(what).lower(), list(V.CONCEPTS) + [w for c in V.CONCEPTS.values() for w in c["words"]], n=5)
            self.err(f"{ctx}: no known concept for {what!r} (closest: {near}). Known: {sorted(V.CONCEPTS)}. "
                     f"Unknown things need the asset generator: add the word to story/vocab.py CONCEPTS or request a generated model")
        return best

    def check_standin(self, tid, what, cname, ctx):
        """A thing named for one object but described as another ("cauldron" built as a "chest", "spoon" as a "signpost") is a library stand-in, not the thing the
        script talks about. Its `what` must describe the thing itself so the prop designer builds it. Only ids that are not vocabulary words and share nothing with
        `what` are refused; the repair loop of the interpreter hands the message back to the storyboard writer."""
        if not open_vocab() or str(cname).startswith("~"):
            return
        def stem(w):                                           # huts -> hut, boxes -> box
            return w[:-2] if w.endswith("es") and len(w) > 4 else (w[:-1] if w.endswith("s") and len(w) > 3 else w)
        idt = [x for x in tok(tid) if len(x) > 2 and not x.isdigit()]
        if not idt:
            return
        cw = {stem(w) for w in set(V.CONCEPTS[cname]["words"]) | set(tok(cname)) | set(tok(what))}
        if any(stem(x) in cw or any(len(w) > 3 and (w.startswith(stem(x)) or stem(x).startswith(w)) for w in cw) for x in idt):
            return
        known = {stem(w) for c in V.CONCEPTS.values() for w in c["words"]} | {stem(w) for n in V.CONCEPTS for w in tok(n)}
        unknown = [x for x in idt if stem(x) not in known]
        if unknown:
            self.err(f"{ctx}: `what` {what!r} is a stand-in ({cname}) for the {' '.join(idt)}: describe the {' '.join(idt)} ITSELF in `what` "
                     f"(for example 'large black iron {idt[-1]}') and a prop designer builds it; never substitute a different object from the library")

    def design_concept(self, what, ctx):
        """A thing the vocabulary has no word for: the prop designer (agent) writes a Blender builder for it; if that fails the closest CC0 catalogue model stands in (reported)."""
        key = "~" + re.sub(r"[^a-z0-9]+", "_", str(what).lower()).strip("_")
        if key in self._dconcepts:
            return key
        import prop_design
        try:
            dsg = prop_design.design(str(what), context=str(self.sb.get("title") or ""))
            h = dsg.get("height_m") or dsg["length_m"] * 0.35
            self._dconcepts[key] = dict(words=[], picks=[], h=h, r=dsg["footprint_r"], slope=dsg["slope"], design=dsg)
            self.designed_props.append(dict(what=str(what), name=dsg["name"], model=dsg.get("model"), anchors=sorted(dsg.get("anchors_doc", {}))))
            return key
        except Exception as e:                                  # PropDesignError / AgentError: the backup is the catalogue
            fb = None
            try:
                fb = prop_design.catalog_fallback(str(what))
            except Exception:
                fb = None
            if not fb:
                self.err(f"{ctx}: no catalogue model for {what!r} and the prop designer failed: {str(e)[:300]}")
                return None
            a = fb["asset"]
            self.warn(f"{ctx}: prop designer failed for {what!r} ({str(e)[:120]}); using catalogue model {fb['label']}")
            self._dconcepts[key] = dict(words=[], picks=[(a["kit"], "^" + re.escape(a["n"]) + "$")], h=1.5, r=1.0, slope=0.4)
            return key

    def catalog_items(self, c, ctx):
        if c.get("design"):
            return [None]
        import props
        cat = props.catalog()["items"]
        out = []
        for kit, pat in c["picks"]:
            rx = re.compile(pat)
            out += [i for i in cat if i["kit"] == kit and rx.search(i["n"]) and i["p"].lower().endswith((".glb", ".gltf"))]
        seen, uniq = set(), []
        for i in out:
            k = (i["kit"], i["n"])
            if k not in seen:
                seen.add(k); uniq.append(i)
        if not uniq:
            self.err(f"{ctx}: catalog has no asset matching {c['picks']}")
        return uniq

    def scatter_things(self, keep):
        """Place every storyboard thing on the terrain. keep: list of (x, y, r) no-go discs (cast, paths, camera subjects)."""
        self.things, self.props, self.lights, self.platforms = {}, [], [], []
        rng = random.Random(self.rng_seed + 101)
        placed = []                                           # (x, y, r) of everything placed (spacing)
        for t in sorted(self.sb.get("things", []), key=lambda t: (int(t.get("count", 1)) > 1)):      # single hero things first
            tid = t.get("id")
            ctx = f"thing {tid}"
            if not tid or tid in self.things or tid in self.chars or tid in self.groups or tid in self.anchors:
                self.err(f"{ctx}: bad or duplicate id")
                continue
            cname = self.concept(t.get("what", ""), ctx)
            if not cname:
                continue
            self.check_standin(tid, t.get("what", ""), cname, ctx)
            c = V.CONCEPTS.get(cname) or self._dconcepts[cname]
            items = self.catalog_items(c, ctx)
            if not items:
                continue
            n = int(t.get("count", 1))
            at = self.loc(t.get("at", "center"), f"{ctx}.at") or (0.0, 0.0)
            sp = t.get("spread", 0.0)
            r_in, r_out = (sp if isinstance(sp, (list, tuple)) else [0.0, sp])
            h = float(t.get("height", c["h"]))
            rad = c["r"] * h / c["h"]
            self.things[tid] = []
            tries = 0
            at_ = t.get("at")
            ref = (at_.get("near") or at_.get("at")) if isinstance(at_, dict) else None      # "the mast at the ship": it belongs to that thing, so it may overlap it
            while len(self.things[tid]) < n and tries < 300 * n:
                tries += 1
                relax = bool(c.get("design")) and tries > 100 * n      # a designed thing is never dropped for lack of room: clearances are relaxed (and reported)
                if r_out <= 0 and n == 1:                         # a single named spot: exact point first, then nudge outward
                    if tries == 1 or relax:
                        p = at
                    else:
                        a, d = rng.uniform(0, 2 * math.pi), min(8.0, 0.05 * tries)
                        p = (at[0] + d * math.sin(a), at[1] + d * math.cos(a))
                else:
                    a = rng.uniform(0, 2 * math.pi)
                    d = math.sqrt(rng.uniform(r_in ** 2, max(r_out, r_in + 0.01) ** 2))
                    p = (at[0] + d * math.sin(a), at[1] + d * math.cos(a))
                if abs(p[0]) > self.half or abs(p[1]) > self.half:
                    continue
                if not relax:
                    ms = max(self.slope(p[0] + dx, p[1] + dy) for dx, dy in ((0, 0), (rad * .6, 0), (-rad * .6, 0), (0, rad * .6), (0, -rad * .6)))
                    if ms > c["slope"]:
                        continue
                    if any(math.hypot(p[0] - k[0], p[1] - k[1]) < rad + k[2] + 0.4 for k in keep):
                        continue
                    if any(math.hypot(p[0] - q[0], p[1] - q[1]) < rad + q[2] + 0.5 for q in placed if q[3] != ref):
                        continue
                elif ctx not in self._relaxed:
                    self._relaxed.add(ctx)
                    self.warn(f"{ctx}: no clear spot for the designed {cname}: placed at {at_} ignoring clearances")
                it = items[rng.randrange(len(items))]
                yaw = float(t["rot"]) if "rot" in t else (rng.choice([0, 90, 180, 270]) + rng.uniform(-12, 12) if cname in ("house", "hut", "tower", "stall") else rng.uniform(0, 360))
                self.things[tid].append(dict(pos=p, r=rad, h=h))
                placed.append((p[0], p[1], rad, tid))
                i = len(self.things[tid]) - 1
                if c.get("design"):
                    import prop_design
                    ps = prop_design.to_prop_spec(c["design"], f"{tid}_{i}", [round(p[0], 3), round(p[1], 3)], round(yaw, 1))
                    k_ = (h / c["h"]) if "height" in t else 1.0              # the storyboard may resize the designed thing
                    for kk in ("height", "length"):
                        if kk in ps:
                            ps[kk] = round(ps[kk] * k_, 3)
                    try:
                        fbk = prop_design.catalog_fallback(str(c["design"].get("name") or cname))
                    except Exception:
                        fbk = None
                    if fbk:
                        ps["fallback"] = {"asset": fbk["asset"]}       # props.place switches to it (loudly) if the designed builder fails inside Blender
                    sa = c["design"].get("stand_anchor")
                    if sa:
                        self.platforms.append({"prop": f"{tid}_{i}", "anchor": sa, "r": round(0.8 * rad * k_, 3), "pos": [round(p[0], 3), round(p[1], 3)]})
                    self.props.append(ps)
                else:
                    self.props.append({"id": f"{tid}_{i}", "asset": {"kit": it["kit"], "n": it["n"]}, "pos": [round(p[0], 3), round(p[1], 3)],
                                       "rot_z": round(yaw, 1), "height": round(h * rng.uniform(0.92, 1.08) if n > 1 else h, 3),
                                       "max_w": round(2.3 * rad, 3), "what": str(t.get("what") or cname)[:80],
                                       **({"soft": True} if cname in NATURAL else {})})
                lt = c.get("lit")
                if lt and t.get("lit", True):
                    self.lights.append({"pos": [round(p[0], 3), round(p[1], 3), round(self.G(*p) + lt["dz"] * h / c["h"], 3)], "color": list(lt["color"]),
                                        "energy": lt["energy"], "radius": 0.3, "times": list(lt["times"])})
            if len(self.things[tid]) < n:
                (self.err if len(self.things[tid]) == 0 else self.warn)(f"{ctx}: only {len(self.things[tid])}/{n} {cname} fit (slope/space) around {t.get('at')}")
        if len(self.props) > MAX_PROPS:
            self.err(f"too many props ({len(self.props)} > {MAX_PROPS}); reduce counts")
        if len(self.lights) > 14:
            self.lights = self.lights[:14]

    # ------------------------------------------------------------------------------------------------ clips
    def clip_of(self, phrase, ctx):
        """Exact clip name, else verb table (first known word), else fuzzy over clip names; unknown -> error with suggestions."""
        raw = str(phrase).strip()
        by_low = {c.lower(): c for c in V.CLIPS}
        if raw.lower() in by_low:
            return by_low[raw.lower()]
        words = tok(raw.replace("-", "_"))
        joined = "_".join(words)
        if joined in V.VERBS:
            return V.VERBS[joined]
        for w in words:
            if w in V.VERBS:
                return V.VERBS[w]
        near = difflib.get_close_matches(raw, V.CLIPS, n=3, cutoff=0.55)
        if near:
            self.warn(f"{ctx}: action {phrase!r} read as clip {near[0]} (closest match)")
            return near[0]
        if open_vocab():
            fb = self.fallback_clip(raw)
            self.warn(f"{ctx}: no library animation for {phrase!r}: the motion designer will make one (library stand-in {fb})")
            self.open_verbs.append(raw)
            return fb
        self.err(f"{ctx}: no animation for {phrase!r}. Verbs: {sorted(V.VERBS)[:60]}...; clips: {V.CLIPS}")
        return None

    def fallback_clip(self, raw):
        """The library clip that stands in for a verb nobody has a clip for (used only if its designed motion fails): nearest verb by spelling, else a plain gesture."""
        near = difflib.get_close_matches(raw.lower().split()[0] if raw.split() else raw.lower(), list(V.VERBS), n=1, cutoff=0.6)
        return V.VERBS[near[0]] if near else "Interact"

    # ------------------------------------------------------------------------------------------------ beats
    def members(self, who, ctx):
        out = []
        for w in (who if isinstance(who, list) else [who]):
            if w in self.groups:
                out += self.groups[w]
            elif w in self.chars:
                out.append(w)
            else:
                self.err(f"{ctx}: unknown character {w!r} (cast: {sorted(set(list(self.chars) + list(self.groups)))})")
        return out

    def path_ok(self, a, b, ctx, climb=False):
        n = max(2, int(math.hypot(b[0] - a[0], b[1] - a[1]) / 2.0))
        lim = 1.9 if climb else 1.0
        for i in range(n + 1):
            p = (a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n)
            s = self.slope(*p)
            if s > lim:
                self.err(f"{ctx}: route ({a[0]:.0f},{a[1]:.0f})->({b[0]:.0f},{b[1]:.0f}) crosses terrain too steep to walk (slope {s:.1f} at ({p[0]:.0f},{p[1]:.0f})). "
                         f"Use a 'fall' action, choose a walkable route via intermediate locations, or 'climb' on a gentler line")
                return False
        return True

    # ------------------------------------------------------------------------------------------------ routes on foot
    # A model that writes "walk from the valley to the plateau" does not know where the cliff is. Instead of bouncing the storyboard back until it
    # guesses, the compiler finds the walkable route itself (slope-limited A* over the real terrain), scrambles when only a steeper line exists,
    # and - when the place cannot be reached sensibly at all - goes to the reachable named place that is closest to what the story wants.
    GRID = 4.0
    WALK_LIM, CLIMB_LIM = 1.0, 1.9

    def _slopes(self):
        if getattr(self, "_sg", None) is None:
            n = int(2 * self.half / self.GRID) + 1
            xs = np.linspace(-self.half, self.half, n)
            X, Y = np.meshgrid(xs, xs, indexing="ij")
            self._sg = (xs, np.asarray(self.T.slope(X, Y), dtype=float))
        return self._sg

    def _cell(self, p):
        xs, S = self._slopes()
        n = len(xs)
        return (min(n - 1, max(0, int(round((p[0] - xs[0]) / self.GRID)))), min(n - 1, max(0, int(round((p[1] - xs[0]) / self.GRID)))))

    def _line_bad(self, a, b, lim):
        """None when the straight line a->b is walkable at this slope limit, else (slope, point) of the first bad spot."""
        n = max(2, int(math.hypot(b[0] - a[0], b[1] - a[1]) / 2.0))
        for i in range(n + 1):
            p = (a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n)
            sl = self.slope(*p)
            if sl > lim:
                return sl, p
        return None

    def _gline_ok(self, a, b, lim):
        """Same test the path search used (grid cells), so a straightened hop is always one the search itself considered walkable."""
        xs, S = self._slopes()
        n = max(2, int(math.hypot(b[0] - a[0], b[1] - a[1]) / (self.GRID / 2)))
        for i in range(n + 1):
            c = self._cell((a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n))
            if S[c] > lim and i not in (0, n):
                return False
        return True

    def _astar(self, a, b, lim):
        """Cell-centre path a->b over cells walkable at `lim` (8-neighbour A*), or None when b cannot be reached."""
        xs, S = self._slopes()
        n, h = len(xs), self.GRID
        ok = S <= lim
        ca, cb = self._cell(a), self._cell(b)
        ok = ok.copy(); ok[ca] = True; ok[cb] = True
        g, came = {ca: 0.0}, {}
        heap = [(0.0, 0.0, ca)]
        while heap:
            _, gc, c = heapq.heappop(heap)
            if c == cb:
                break
            if gc > g.get(c, 1e18):
                continue
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    nx, ny = c[0] + dx, c[1] + dy
                    if (dx or dy) and 0 <= nx < n and 0 <= ny < n and ok[nx, ny]:
                        ng = gc + h * (1.4142 if dx and dy else 1.0) * (1.0 + S[nx, ny] / lim)
                        if ng < g.get((nx, ny), 1e18):
                            g[(nx, ny)] = ng; came[(nx, ny)] = c
                            heapq.heappush(heap, (ng + h * math.hypot(cb[0] - nx, cb[1] - ny), ng, (nx, ny)))
        else:
            return None
        path, c = [cb], cb
        while c != ca:
            c = came[c]; path.append(c)
        return [(float(xs[i]), float(xs[j])) for i, j in reversed(path)]

    def _reach(self, a, lim):
        xs, S = self._slopes()
        n = len(xs)
        ok = (S <= lim).copy()
        ca = self._cell(a); ok[ca] = True
        seen = np.zeros(ok.shape, dtype=bool); seen[ca] = True
        q = deque([ca])
        while q:
            x, y = q.popleft()
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    nx, ny = x + dx, y + dy
                    if (dx or dy) and 0 <= nx < n and 0 <= ny < n and ok[nx, ny] and not seen[nx, ny]:
                        seen[nx, ny] = True; q.append((nx, ny))
        return seen

    def _pull(self, a, b, path, lim):
        """Straighten a cell path into the fewest waypoints (every hop re-checked on the fine terrain); ends exactly at b."""
        pts = [a] + path[1:-1] + [b]
        out, i = [], 0
        while i < len(pts) - 1:
            j = len(pts) - 1
            while j > i + 1 and not self._gline_ok(pts[i], pts[j], lim):
                j -= 1
            out.append(pts[j]); i = j
        return [tuple(p) for p in out]

    @staticmethod
    def _plen(a, pts):
        d, prev = 0.0, a
        for p in pts:
            d += math.hypot(p[0] - prev[0], p[1] - prev[1]); prev = p
        return d

    def clear_spot(self, p, ctx, r=2.4, lim=0.35):
        """Somewhere to land or lie down: a body on the ground is ~2 m long, so stay clear of slopes (cliff foot, wall). Nearest gentle spot within 10 m."""
        ring = ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (.7, .7), (-.7, .7), (.7, -.7), (-.7, -.7))
        worst = lambda q: max(self.slope(q[0] + dx * r, q[1] + dy * r) for dx, dy in ring)
        if worst(p) <= lim:
            return tuple(p)
        for rad in (1.5, 3.0, 4.5, 6.0, 8.0, 10.0):
            cands = []
            for k in range(16):
                a = 2 * math.pi * k / 16
                q = (p[0] + rad * math.sin(a), p[1] + rad * math.cos(a))
                if abs(q[0]) < self.half and abs(q[1]) < self.half:
                    w = worst(q)
                    if w <= lim:
                        cands.append((w, q))
            if cands:
                q = min(cands, key=lambda c: c[0])[1]
                self.warn(f"{ctx}: ({p[0]:.0f},{p[1]:.0f}) is on or beside a steep slope; using ({q[0]:.0f},{q[1]:.0f}) so the body lies on level ground")
                return (round(q[0], 3), round(q[1], 3))
        return tuple(p)

    @staticmethod
    def _trim(a, route, max_len):
        """The part of the route within max_len metres of its start."""
        out, prev, used = [], tuple(a), 0.0
        for w in route:
            d = math.hypot(w[0] - prev[0], w[1] - prev[1])
            if used + d >= max_len:
                f = (max_len - used) / d if d > 1e-9 else 0.0
                out.append((prev[0] + (w[0] - prev[0]) * f, prev[1] + (w[1] - prev[1]) * f))
                return out
            out.append(tuple(w)); used += d; prev = tuple(w)
        return out

    def walk_legs(self, a, b, ctx, climb=False):
        """-> (waypoints ending at the place to stand, slope limit used) or (None, None) after reporting an error.
        Straight line when it is walkable; else the walkable route around; else a scramble (climb) on a steeper line; and when the place is out of
        sensible reach (route more than ~2x the straight distance), the reachable named place closest to what the story wants."""
        direct = math.hypot(b[0] - a[0], b[1] - a[1])
        lims = (self.CLIMB_LIM,) if climb else (self.WALK_LIM, self.CLIMB_LIM)
        for lim in lims:
            if self._line_bad(a, b, lim) is None:
                return [tuple(b)], lim
            path = self._astar(a, b, lim)
            if path:
                pts = self._pull(a, b, path, lim)
                if self._plen(a, pts) <= 2.2 * direct + 25.0:
                    self.warn(f"{ctx}: the straight line is too steep; routed around it ({len(pts)} legs, {self._plen(a, pts):.0f} m instead of {direct:.0f} m)")
                    return pts, lim
        lim = lims[-1]
        za, zb = self.G(*a), self.G(*b)
        reach = self._reach(a, lim)
        cands = []
        for name, p in self.anchors.items():
            if not reach[self._cell(p)]:
                continue
            path = self._astar(a, p, lim)
            if not path:
                continue
            pts = self._pull(a, p, path, lim)
            if self._plen(a, pts) > 2.2 * math.hypot(p[0] - a[0], p[1] - a[1]) + 25.0:
                continue
            zp = self.G(*p)
            cands.append((max(0.0, zb - zp) + max(0.0, zp - zb) * 0.5 + 0.1 * math.hypot(b[0] - p[0], b[1] - p[1]), name, pts))
        if cands and zb >= za - 8.0:
            cands.sort(key=lambda c: c[0])
            _, name, pts = cands[0]
            self.warn(f"{ctx}: ({b[0]:.0f},{b[1]:.0f}) cannot be reached on foot from ({a[0]:.0f},{a[1]:.0f}); going to the nearest reachable place, {name}")
            return pts, lim
        near = sorted({n for _, n, _ in cands})
        self.err(f"{ctx}: ({b[0]:.0f},{b[1]:.0f}) cannot be reached on foot from ({a[0]:.0f},{a[1]:.0f}): the terrain between is too steep. "
                 f"Use a 'fall' action to go down, or choose a place reachable on foot{(' (from here: ' + ', '.join(near) + ')') if near else ''}")
        return None, None

    def emit_legs(self, seq, pts, cid, act, clip, v0, start, route, s):
        """Append every leg but the last of `route` to seq as its own action; the last leg is left in `act` (dur/speed/move). Returns where it starts."""
        t, prev, move0 = act["at"], tuple(start), act.pop("move", {})
        yaw = (self.chars.get(cid) or {}).get("yaw")                 # the body turns on the spot before a leg that points far away from where it faces (motion.py): that time is added, so the stride keeps its pace
        for w in route[:-1]:
            d = math.hypot(w[0] - prev[0], w[1] - prev[1])
            ld = d / (v0 * s) if d > 0.01 else 0.5
            ld += self._turn_lead(yaw, prev, w, prev == tuple(start))
            yaw = MO.heading(w[0] - prev[0], w[1] - prev[1]) if d > 0.01 else yaw
            seq.append(dict(char=cid, clip=clip, at=round(t, 3), dur=round(ld, 3), speed=round(s, 3), move=dict(move0, to=[round(w[0], 3), round(w[1], 3)])))
            move0 = {}
            m = max(1, int(d / 2.5))
            pts += [(prev[0] + (w[0] - prev[0]) * i / m, prev[1] + (w[1] - prev[1]) * i / m) for i in range(m + 1)]
            t += ld; prev = tuple(w)
        w = route[-1]
        d = math.hypot(w[0] - prev[0], w[1] - prev[1])
        act["at"] = round(t, 3)
        act["dur"] = round((d / (v0 * s) if d > 0.01 else 0.5) + self._turn_lead(yaw, prev, w, prev == tuple(start)), 3)
        act["speed"] = round(s, 3)
        act["move"] = dict(move0, to=[round(w[0], 3), round(w[1], 3)])
        m = max(1, int(d / 2.5))
        pts += [(prev[0] + (w[0] - prev[0]) * i / m, prev[1] + (w[1] - prev[1]) * i / m) for i in range(m + 1)]
        return prev

    @staticmethod
    def _turn_lead(yaw, a, b, first):
        """Seconds of turning on the spot before the leg a->b (0 when the body can swing round while walking: see motion.py)."""
        if yaw is None or math.hypot(b[0] - a[0], b[1] - a[1]) < 0.01:
            return 0.0
        d = abs(MO.wrap(MO.heading(b[0] - a[0], b[1] - a[1]) - yaw))
        return min(MO.TURN_MAX, MO.TURN_MIN + MO.TURN_PER_RAD * d) if d > (MO.MOVING_TURN if first else MO.STOP_TURN) else 0.0

    def hero_point(self, beat):
        """Where the lead is (or is heading) in this beat: the point the people around him react to."""
        hero = next((c for c in self.chars.values() if c.get("hero")), None)
        if hero is None:
            return None
        pt = tuple(hero["pos"])
        for a in beat.get("do", []):
            who = a.get("who"); who = who if isinstance(who, list) else [who]
            if hero["id"] in who and a.get("to") is not None:
                to = a["to"]
                q = self._name(to) if isinstance(to, str) else (tuple(to[:2]) if isinstance(to, (list, tuple)) and len(to) >= 2 and all(isinstance(v, (int, float)) for v in to[:2]) else None)
                if q:
                    pt = (float(q[0]), float(q[1]))
        return pt

    def reactors(self, a, clip, members, hero_pt, ctx):
        """-> {member: "lead"|"echo"} for a group action that only some of the group should perform, or None when everyone does.
        The lead is the member nearest the hero (the person he is facing); on talking/gesturing clips a few more join in a moment later."""
        spec = a.get("react")
        if a.get("sync") or spec in ("all", True):
            return None
        if spec is not None and (isinstance(spec, bool) or not isinstance(spec, int) or spec < 1):
            self.err(f"{ctx}: react must be a whole number >= 1 or \"all\" (how many of the group perform the action; default: only the one nearest the lead)")
            return None
        n = len(members)
        ref = hero_pt or (sum(self.chars[m]["pos"][0] for m in members) / n, sum(self.chars[m]["pos"][1] for m in members) / n)
        order = sorted(members, key=lambda m: math.hypot(self.chars[m]["pos"][0] - ref[0], self.chars[m]["pos"][1] - ref[1]))
        lead_n = min(n, spec) if spec else 1
        echo_n = min(4, max(0, round(0.2 * n))) if (clip in V.TALK and not spec) else 0
        roles = {m: "lead" for m in order[:lead_n]}
        roles.update({m: "echo" for m in order[lead_n:lead_n + echo_n]})
        return roles

    def persona(self, cid):
        """Own resting pose / walk / tempo / posture seed of a character (stable for a seed). The lead keeps the plain idle and walk; everybody else differs."""
        ch = self.chars[cid]
        if "_persona" not in ch:
            r = random.Random(f"{self.rng_seed}:{cid}:persona")
            if ch.get("hero"):
                ch["_persona"] = dict(idle="Idle_Loop", gait="Walk_Loop", quirk=0)
            else:
                ch["_persona"] = dict(idle=r.choices([c for c, _ in V.PERSONA_IDLE], [w for _, w in V.PERSONA_IDLE])[0],
                                      gait=r.choices([c for c, _ in V.PERSONA_WALK], [w for _, w in V.PERSONA_WALK])[0], quirk=r.randrange(1, 10 ** 6))
                if ch["group"] is None:                          # crowd members already have their own tempo/phase; named supporting characters get one too
                    ch["vary"] = round(r.uniform(0.92, 1.08), 3); ch["phase"] = r.random()
        return ch["_persona"]

    def ambient_clip(self, cid, ctx, listen):
        """A calm background behaviour for a crowd member that does not take part in the action, chosen per person (stable for a given seed)."""
        r = random.Random(f"{self.rng_seed}:{cid}:{ctx}")
        pool = V.AMBIENT_LISTEN if listen else V.AMBIENT
        return r.choices([c for c, _ in pool], [w for _, w in pool])[0]

    def plan_actions(self, beat, bi, ctx, t_start_idx):
        """-> {char: [action dict with relative 'at'/'dur']}, beat_min_dur, falls[], sample points (for keep-out)."""
        per, pts, falls = {}, [], []
        hero_pt = self.hero_point(beat)
        for ai, a0 in enumerate(beat.get("do", [])):
            a = a0
            actx = f"{ctx}.do[{ai}]"
            who = self.members(a.get("who"), actx)
            phrase = a.get("action") or a.get("clip")
            if not phrase:
                self.err(f"{actx}: needs an action")
                continue
            clip = self.clip_of(phrase, actx)
            if not clip:
                continue
            is_fall = (a.get("mode") == "fall") or bool(re.match(r"^(fall|tumble|plunge)", str(phrase).strip().lower()))
            base_clip = clip
            gnames = [w for w in (a.get("who") if isinstance(a.get("who"), list) else [a.get("who")]) if w in self.groups]
            roles = None                                       # a crowd addressed as a whole does NOT all do a reaction/gesture at once
            if gnames and not is_fall and "to" not in a and (clip in V.SOLO or clip in V.TALK):
                roles = self.reactors(a, clip, [m for m in who if self.chars[m]["group"] in gnames], hero_pt, actx)
            for ci, cid in enumerate(who):
                ch = self.chars[cid]
                a, clip = a0, base_clip
                pe = self.persona(cid)
                if clip == "Walk_Loop":
                    clip = pe["gait"]                              # an own way of walking (the lead always walks plainly)
                extra = 0.0
                if roles is not None and ch["group"] in gnames:
                    role = roles.get(cid)
                    if role is None:                           # background person: own calm behaviour, no exaggeration, no turning to the lead
                        clip = self.ambient_clip(cid, actx, listen=base_clip in V.TALK)
                        a = {k: v for k, v in a0.items() if k not in ("energy", "face", "face_at", "speed", "sfx", "react", "sync")}
                    else:
                        if role == "echo":
                            extra = random.Random(f"{self.rng_seed}:{cid}:{actx}:echo").uniform(0.5, 1.8)
                        if hero_pt and not (a0.get("face") or a0.get("face_at")) and tuple(ch["pos"]) != tuple(hero_pt):
                            a = dict(a0, face_at=[round(hero_pt[0], 3), round(hero_pt[1], 3)])
                seq = per.setdefault(cid, [])
                t_at = a.get("at", seq[-1]["at"] + seq[-1]["dur"] if seq else 0.0)
                grp = ch["group"] is not None
                if grp:
                    lag = ch["delay"] + extra                    # a member's own start delay: in a narrated beat it may not eat the beat (the picture must not outlast the voice)
                    if beat.get("_cap"):
                        lag = min(lag, 0.22 * float(beat["_cap"]))
                    t_at += lag
                act = dict(char=cid, clip=clip, at=round(t_at, 3))
                if not (roles is not None and ch["group"] in gnames and roles.get(cid) is None):
                    act["says"] = str(phrase)                      # the storyboard's own words for this action: the motion designer (story/perform.py) animates from them
                if "energy" in a:
                    try:
                        en = float(a["energy"])
                    except (TypeError, ValueError):
                        en = -1.0
                    if not 0.0 <= en <= 2.5:
                        self.err(f"{actx}: energy must be a number 0..2.5 (1 = normal, 1.6 = dramatic, 0 = no exaggeration)")
                    else:
                        act["energy"] = round(en, 2)
                    if "sfx" in a:
                        act["sfx"] = bool(a["sfx"])
                if ch.get("_place") and not seq:                  # the cut after a long journey: appear at the arrival
                    act["move"] = {"place": [round(ch["pos"][0], 3), round(ch["pos"][1], 3)], "to": [round(ch["pos"][0], 3), round(ch["pos"][1], 3)]}
                    ch["_place"] = False
                start = ch["pos"]
                if "from" in a:
                    fp = self.loc(a["from"], actx + ".from")
                    if fp is None:
                        continue
                    if grp and not a.get("abs"):                  # keep the formation: offset relative to the group's centroid (staging gives exact places: abs)
                        cen = self._name(ch["group"]); fp = (fp[0] + ch["pos"][0] - cen[0], fp[1] + ch["pos"][1] - cen[1]) if cen else fp
                    if math.hypot(fp[0] - start[0], fp[1] - start[1]) > 0.4:
                        if seq:
                            self.err(f"{actx}: 'from' would teleport {cid} in the middle of a beat; start where the previous action ended, or put the cut in its own beat")
                            continue
                        place = [round(fp[0], 3), round(fp[1], 3)]
                        if t_at > 0.05:                           # staggered start (crowd): appear at the CUT, stand there until this member's own start
                            mv_ = {"place": place, "to": place}
                            ft_ = a.get("face_at") or a.get("face")        # ... already facing where the member will face: no pop when the own start comes
                            fq_ = self.loc(ft_, actx + ".face") if ft_ is not None else None
                            if fq_:
                                mv_["face_at"] = [round(fq_[0], 3), round(fq_[1], 3)]
                            seq.append(dict(char=cid, clip="Idle_Loop", at=0.0, dur=round(t_at, 3), move=mv_))
                            if "move" in act:                         # the explicit `from` wins over the arrival cut of an earlier journey: one cut per beat, at the shot cut
                                act["move"].pop("place", None)
                                if not act["move"]:
                                    act.pop("move")
                        else:
                            act.setdefault("move", {})["place"] = place
                    start = fp
                dest = None
                if "to" in a:
                    dest = self.loc(a["to"], actx + ".to")
                    if dest is None:
                        continue
                    if grp and not a.get("abs"):
                        cen = self._name(ch["group"])
                        base_c = cen if cen else start
                        dest = (dest[0] + (start[0] - base_c[0]) * 0.8, dest[1] + (start[1] - base_c[1]) * 0.8)
                    self.check_pos(dest, actx + ".to", standing=not is_fall)
                if dest is not None and not is_fall and str(clip).startswith(("Death", "Lie", "Sleep")):
                    dest = self.clear_spot(dest, actx)
                if dest is not None and not is_fall and clip not in V.LOCO and clip != "Idle_Loop":
                    # "cast a spell / wave / talk ... to X": a clip that cannot travel was given a destination. The obvious reading is
                    # walk there, then do it in place - do that here instead of bouncing the storyboard back to the model.
                    dd = math.hypot(dest[0] - start[0], dest[1] - start[1])
                    if dd > 0.4:
                        route, lim = self.walk_legs(start, dest, actx)
                        if route is None:
                            continue
                        wclip = "Walk_Loop" if lim <= self.WALK_LIM else "Crouch_Fwd_Loop"
                        ws = max(V.SPEED_RANGE[0], min(V.SPEED_RANGE[1], float(a.get("speed", 1.0)) * ch["vary"]))
                        wantw = a.get("secs")                                  # the walk to the place of the action is a journey like any other: it may not outlast the beat
                        budw = max(V.PACE_BUDGET_X * float(wantw), V.PACE_BUDGET_MIN) if wantw else V.PACE_BUDGET_NONE
                        if beat.get("_cap"):
                            budw = min(budw, max(1.2, float(beat["_cap"]) - 0.35 - float(act.get("at", 0.0)) - min(1.0, V.CLIP_LEN.get(clip, 1.0))))   # (the action itself follows the walk)
                        distw = self._plen(start, route)
                        if distw / (V.LOCO[wclip] * V.SPEED_RANGE[1]) > budw:          # too far for the story: show the first part, then cut to the arrival
                            capw = V.LOCO[wclip] * V.SPEED_RANGE[1] * budw
                            self.warn(f"{actx}: the walk to the place is {distw:.0f} m; showing {capw:.0f} m ({budw:.0f} s), then cutting to the arrival")
                            ch["_jump"] = tuple(route[-1])
                            route = self._trim(start, route, capw)
                            ch["_shown"] = tuple(route[-1][:2])                  # (the camera frames what is SHOWN, not the arrival that only appears after the cut)
                        wact = dict(char=cid, clip=wclip, at=act["at"])
                        if "move" in act:
                            wact["move"] = act.pop("move")
                        prev = self.emit_legs(seq, pts, cid, wact, wclip, V.LOCO[wclip], start, route, ws)
                        seq.append(wact)
                        end = route[-1]
                        ch["pos"] = tuple(end)
                        ch["yaw"] = math.atan2(end[0] - prev[0], -(end[1] - prev[1]))
                        act["at"] = round(wact["at"] + wact["dur"], 3)
                        start = tuple(end)
                    self.warn(f"{actx}: {clip} cannot travel; walking to the destination first, then doing it in place")
                    dest = None
                if is_fall:
                    if dest is None:
                        self.err(f"{actx}: fall needs a 'to' landing location")
                        continue
                    dest = self.clear_spot(dest, actx)
                    lip = self.lip(start, dest)
                    slip = seq.pop() if seq and seq[-1]["clip"] == "Slide_Start" else None          # "slips, then falls": the slip is the last moment before the tumble
                    if slip is not None:
                        act["at"] = slip["at"]
                    if lip is not None and math.hypot(lip[0] - start[0], lip[1] - start[1]) > 0.3:      # nobody falls from the middle of a plateau: stagger to the edge first
                        da = math.hypot(lip[0] - start[0], lip[1] - start[1])
                        aclip = "Zombie_Walk_Fwd_Loop" if "Zombie_Walk_Fwd_Loop" in V.LOCO else "Walk_Loop"
                        sa = max(V.SPEED_RANGE[0], min(V.SPEED_RANGE[1], da / (V.LOCO[aclip] * 2.2)))
                        dura = da / (V.LOCO[aclip] * sa)
                        seq.append(dict(char=cid, clip=aclip, at=act["at"], dur=round(dura, 3), speed=round(sa, 3),
                                        move={"to": [round(lip[0], 3), round(lip[1], 3)]}))
                        pts += [(start[0] + (lip[0] - start[0]) * i / 4, start[1] + (lip[1] - start[1]) * i / 4) for i in range(5)]
                        act["at"] = round(act["at"] + dura, 3)
                        start = lip
                        ch["pos"] = tuple(lip)
                    if slip is not None:
                        slip.update(at=act["at"], dur=V.SLIP_LEAD)
                        slip.pop("_open", None); slip.pop("_min", None); slip.pop("speed", None)
                        seq.append(slip)
                        act["at"] = round(act["at"] + V.SLIP_LEAD, 3)
                    dz = self.G(*start) - self.G(*dest)
                    if dz < 1.5:
                        self.warn(f"{actx}: fall height only {dz:.1f} m")
                    dur = max(1.0, math.sqrt(2 * max(dz, 0.0) / V.GRAVITY) * 1.1)
                    act["dur"] = round(dur, 3)
                    act["move"] = dict(act.get("move", {}), to=[round(dest[0], 3), round(dest[1], 3)], mode="fall", turns=float(max(1, round(float(a.get("turns", 1.0 if dz < 30 else 2.0))))))
                    falls.append(dict(char=cid, frm=start, to=dest, dz=dz, at=act["at"], dur=dur))
                    pts += [start, dest]
                elif dest is not None:
                    v0 = V.LOCO.get(clip)
                    if v0 is None:
                        loc_clip = {"Idle_Loop": "Walk_Loop"}.get(clip)
                        if not loc_clip:
                            self.err(f"{actx}: {clip} cannot travel to a location; use walk/run/sneak/climb/stumble/swim")
                            continue
                        clip = act["clip"] = loc_clip; v0 = V.LOCO[clip]
                    climbing = bool(re.match(r"^(climb|scramble|ascend)", str(phrase).strip().lower()))
                    route, lim = self.walk_legs(start, dest, actx, climb=climbing)
                    if route is None:
                        continue
                    if lim > self.WALK_LIM and not climbing and clip in ("Walk_Loop", "Walk_Formal_Loop", "Jog_Fwd_Loop", "Sprint_Loop", "Zombie_Walk_Fwd_Loop", "Walk_Carry_Loop"):
                        self.warn(f"{actx}: the ground is too steep to walk; scrambling instead")
                        clip = act["clip"] = "Crouch_Fwd_Loop"; v0 = V.LOCO[clip]
                    want = a.get("secs")
                    if want and (len(route) > 1 or tuple(route[-1]) != tuple(dest)):          # a detour the story did not plan for must not stretch the beat:
                        cap = v0 * V.SPEED_RANGE[1] * float(want)                                # show as much of the journey as the beat's time allows
                        if self._plen(start, route) > cap * 1.15:
                            self.warn(f"{actx}: the route is {self._plen(start, route):.0f} m but the beat lasts {float(want):.0f} s; showing the first {cap:.0f} m of it")
                            route = self._trim(start, route, cap)
                    dest = route[-1]
                    dist = self._plen(start, route)
                    gait = (V.SPEED_RANGE[0], V.SPEED_RANGE[1])
                    if dist > 0.01:
                        if not climbing and clip in V.PACE_UP:               # a long walk is not fast-forwarded: take the gait that really covers the distance
                            for alt, lo_s, hi_s in V.PACE_TIERS:
                                if (want and dist / (V.LOCO[alt] * hi_s) <= float(want) * 1.25) or (not want and dist / V.LOCO[alt] <= V.PACE_FREE):
                                    break
                            else:
                                alt, lo_s, hi_s = V.PACE_TIERS[-1]
                            if alt != clip and not (alt == "Walk_Loop" and clip == "Walk_Formal_Loop"):       # (a formal walk is a walk: the character's own gait stays)
                                self.warn(f"{actx}: {dist:.0f} m in {float(want) if want else dist / v0:.0f} s is too far for a {clip}; {alt} instead")
                                clip = act["clip"] = alt; v0 = V.LOCO[alt]
                            gait = (lo_s, hi_s)
                        budget = max(V.PACE_BUDGET_X * float(want), V.PACE_BUDGET_MIN) if want else V.PACE_BUDGET_NONE
                        if beat.get("_cap"):                                  # a narrated scene: the picture may not outlast the voice by much
                            room = max(1.2, float(beat["_cap"]) - 0.35 - float(act.get("at", 0.0)))
                            lead0 = self._turn_lead((self.chars.get(cid) or {}).get("yaw"), start, route[0], True)      # (the turn on the spot comes out of the same time)
                            budget = min(budget, max(0.8, room - lead0))
                            if want:
                                want = min(float(want), budget)
                        if dist / (v0 * gait[1]) > budget:                    # longer than the story can afford: show the first part, then cut to the arrival
                            cap = v0 * gait[1] * budget
                            self.warn(f"{actx}: the journey is {dist:.0f} m; showing {cap:.0f} m ({budget:.0f} s), then cutting to the arrival")
                            ch["_jump"] = tuple(dest)
                            route = self._trim(start, route, cap)
                            dest = route[-1]; dist = self._plen(start, route)
                            ch["_shown"] = tuple(dest[:2])
                    s = float(a.get("speed", 1.0)) * ch["vary"]
                    if want:
                        s = dist / (v0 * float(want)) if dist > 0.01 else 1.0
                    s = max(gait[0], min(gait[1], s))
                    start = self.emit_legs(seq, pts, cid, act, clip, v0, start, route, s)
                else:                                              # stays on the spot
                    if a.get("face") or a.get("face_at"):
                        fp = self.loc(a.get("face") or a.get("face_at"), actx + ".face")
                        if fp:
                            act["move"] = dict(act.get("move", {}), to=[round(start[0], 3), round(start[1], 3)], face_at=[round(fp[0], 3), round(fp[1], 3)])
                    elif "move" in act:
                        act["move"]["to"] = [round(start[0], 3), round(start[1], 3)]
                    ln = V.CLIP_LEN.get(clip, 2.0)
                    looped = clip.endswith("_Loop") or clip in ("Idle_Rail_Call", "Yes", "Interact")
                    if a.get("secs"):
                        act["dur"] = float(a["secs"])
                    elif not looped:
                        act["dur"] = ln / 0.8; act["speed"] = 0.8
                    act["_open"] = "dur" not in act                 # loops with no duration fill the rest of the beat
                    if a.get("speed"):
                        act["speed"] = float(a["speed"])
                    pts.append(start)
                if "dur" in act:
                    act["dur"] = round(act["dur"], 3)
                    if clip in V.HOLDS:                            # hold the final pose (lying/sitting) until the beat ends - a stated duration is only the minimum,
                        act["_open"] = True                        # because dropping to the idle pose mid-beat stands a lying body up through the floor
                        act.pop("dur", None)
                        act["_min"] = max(float(a.get("secs") or 0.0), V.CLIP_LEN.get(clip, 1.5) / act.get("speed", 1.0))
                seq.append(act)
                if "move" in act and "to" in act["move"]:
                    ch["pos"] = tuple(act["move"]["to"])
                    if dest is not None and math.hypot(dest[0] - start[0], dest[1] - start[1]) > 0.05:
                        ch["yaw"] = math.atan2(dest[0] - start[0], -(dest[1] - start[1]))
                    if act["move"].get("face_at"):
                        fa = act["move"]["face_at"]; ch["yaw"] = math.atan2(fa[0] - ch["pos"][0], -(fa[1] - ch["pos"][1]))
                elif "move" in act and "place" in act["move"]:
                    ch["pos"] = tuple(act["move"]["place"])
                ch["seen"] = True
                if "dur" not in act:
                    act["dur"] = act.get("_min", 1.0)
        for cid, ch in self.chars.items():                     # a journey was cut short: from the next beat on the traveller stands at the arrival
            if ch.get("_place") and cid not in per:               # (no action of its own there: a still pose at the arrival, placed by the cut)
                x, y = ch["pos"][:2]
                per[cid] = [dict(char=cid, clip="Idle_Loop", at=0.0, dur=1.0, move={"place": [round(x, 3), round(y, 3)], "to": [round(x, 3), round(y, 3)]}, _open=True)]
                ch["_place"] = False; ch["seen"] = True
            if ch.get("_jump"):
                ch["pos"] = ch.pop("_jump"); ch["_place"] = True
            else:
                ch.pop("_shown", None)
        self.hold_places(per)
        self.body_pass(per, falls)
        self.social_pass(per)
        for cid, seq in per.items():                           # every crowd member runs their own copy of a shared motion: own phase, own speed
            ch = self.chars[cid]
            if ch["group"] is None and (ch.get("hero") or "_persona" not in ch):
                continue
            for act in seq:
                if act["clip"].endswith("_Loop"):
                    act.setdefault("phase", round(ch["phase"], 3))
                    if "speed" not in act and "move" not in act:
                        act["speed"] = round(ch["vary"], 3)
        return per, pts, falls

    @staticmethod
    def hold_places(per):
        """A cut (`place`) may only happen at the shot cut. If a member's first action of the beat starts late (a crowd member's own start delay, a
        turn lead) and carries the cut, he would stand at his old spot and pop to the new one in the middle of the shot. The cut moves to the start of
        the beat: an idle pose holds the new spot until his own start, and the late action simply continues from there."""
        for cid, seq in per.items():
            if not seq:
                continue
            first = min(seq, key=lambda a: a["at"])
            mv = first.get("move") or {}
            if "place" in mv and first["at"] > 0.05:
                hold = dict(char=cid, clip="Idle_Loop", at=0.0, dur=round(first["at"], 3), move={"place": list(mv["place"]), "to": list(mv["place"])})
                if "yaw" in mv:
                    hold["move"]["yaw"] = mv["yaw"]
                mv.pop("place")
                mv.pop("yaw", None)
                seq.insert(0, hold)

    FACE_RADIUS = 6.5                      # people this close to the lead are "with" him
    FACE_OFF = math.radians(100)           # more than this away from facing him = back turned
    HERO_OFF = math.radians(110)

    def social_pass(self, per):
        """Nobody stands with his back to the person he is with. At the cut that starts the beat, an idle person within earshot of the lead who faces away
        from him is turned to face him, and the lead himself faces the people around him when he talks or listens with his back to them. (A cut hides the
        turn: it uses the same instant `place` + `face_at` the staging uses.) People who walk, lie, sit or have a facing of their own in this beat are left alone."""
        hero = next((c for c in self.chars.values() if c.get("hero")), None)
        if hero is None:
            return
        H = (float(hero["pos"][0]), float(hero["pos"][1]))

        def idle_only(cid):
            return all(a["clip"] not in V.LOCO and not (a.get("move") or {}).get("face_at") and not (a.get("move") or {}).get("mode") for a in per.get(cid, []))

        def ends_idle(cid):                                    # walked in this beat and then stands: the last action may turn him to face the lead (an on-the-spot turn after arriving)
            seq = per.get(cid) or []
            return bool(seq) and seq[-1]["clip"] not in V.LOCO and not (seq[-1].get("move") or {}).get("face_at") and not (seq[-1].get("move") or {}).get("mode") \
                and all(not (a.get("move") or {}).get("face_at") and not (a.get("move") or {}).get("mode") for a in seq)

        def turn(cid, target):
            ch = self.chars[cid]
            x, y = float(ch["pos"][0]), float(ch["pos"][1])
            mv = dict(place=[round(x, 3), round(y, 3)], to=[round(x, 3), round(y, 3)], face_at=[round(target[0], 3), round(target[1], 3)])
            seq = per.get(cid)
            if seq and any(a["clip"] in V.LOCO for a in seq):      # walked first: the turn happens on the spot once he arrives (no cut to hide it)
                last = seq[-1]
                last["move"] = dict(last.get("move") or {}, to=mv["to"], face_at=mv["face_at"])
            elif seq:
                first = seq[0]
                first["move"] = dict(first.get("move") or {}, **mv)
            else:
                clip = ch.get("_idle") or "Idle_Loop"
                per[cid] = [dict(char=cid, clip=clip, at=0.0, dur=1.0, _open=True, move=mv)]
            ch["yaw"] = math.atan2(target[0] - x, -(target[1] - y))
            ch["seen"] = True
            self.warn(f"social: {cid} turned to face {'the people round him' if cid == hero['id'] else hero['id']} (back was turned)")

        near = []
        for cid, ch in self.chars.items():
            if cid == hero["id"] or ch.get("state", "UP") != "UP" or ch.get("yaw") is None:
                continue
            x, y = float(ch["pos"][0]), float(ch["pos"][1])
            d = math.hypot(H[0] - x, H[1] - y)
            if not 0.3 < d <= self.FACE_RADIUS:
                continue
            near.append((cid, x, y))
            if not (idle_only(cid) or ends_idle(cid)):
                continue
            want = math.atan2(H[0] - x, -(H[1] - y))
            if abs(MO.wrap(ch["yaw"] - want)) > self.FACE_OFF:
                turn(cid, H)
        hid = hero["id"]
        if len(near) >= 2 and hero.get("state", "UP") == "UP" and hero.get("yaw") is not None and idle_only(hid):
            cx = sum(n[1] for n in near) / len(near); cy = sum(n[2] for n in near) / len(near)
            want = math.atan2(cx - H[0], -(cy - H[1]))
            if abs(MO.wrap(hero["yaw"] - want)) > self.HERO_OFF:
                turn(hid, (cx, cy))

    def body_pass(self, per, falls):
        """Body-state continuity. Every character has a state (UP / LIE / SLIDE / SIT); an action may only start from the state its clip needs.
        Lying and wanting to walk -> the character gets up first; a second 'collapse' while already lying is the same lying pose held; a fall ends in
        a landing (hard = lying on the ground, soft = a crouch); somebody left lying or sitting stays that way through the beats where he does nothing else."""
        for cid, seq in per.items():
            ch = self.chars[cid]
            st = ch.get("state", "UP")
            out, shift, floor, nf = [], 0.0, 0.0, 0
            mine = [f for f in falls if f["char"] == cid]
            for act in seq:
                act["at"] = round(act["at"] + shift, 3)
                clip = act["clip"]
                fall = (act.get("move") or {}).get("mode") == "fall"
                need, left = V.BODY.get(clip, ("UP", "UP"))
                if not ch.get("_acted"):                         # the first thing a character does defines where he starts: lying, sitting ...
                    ch["_acted"] = True
                    st = need if not (clip in V.LYING or fall) else "UP"
                if act["at"] < floor:                            # the landing of a fall is played out before anything else starts
                    shift += floor - act["at"]; act["at"] = round(floor, 3)
                if clip == "LayToIdle" and st != "LIE":          # getting up from the ground when already standing: nothing to show (sliding: slide out of it)
                    if st != "SLIDE":
                        continue
                    act.update(clip="Slide_Exit", dur=V.CLIP_LEN["Slide_Exit"]); act.pop("_open", None); act.pop("_min", None); clip = "Slide_Exit"; need, left = "SLIDE", "UP"
                if clip in V.LYING and st in ("LIE", "SLIDE"):    # already on the floor: a second collapse is the same lying body, held
                    mn = max(0.3, float(act.get("_min", 0.3)))
                    hold = dict(act, clip="Death01", skip=1.0, _open=True, _min=mn, dur=mn)
                    hold.pop("speed", None)
                    out.append(hold)
                    st = "LIE"
                    continue
                if st != need and not (fall and st == "SLIDE"):
                    chain = []
                    if st in V.GETUP and need in ("UP", "LIE"):
                        chain = [V.GETUP[st]]
                    elif st == "UP" and need == "SIT":
                        chain = [V.SITDOWN]
                    elif st == "UP" and need == "SLIDE":
                        chain = [("Slide_Start", 1.0)]
                    elif st in V.GETUP:                          # lying -> sitting, sitting -> lying ...: stand up, then lie/sit/slide down again
                        chain = [V.GETUP[st], V.SITDOWN if need == "SIT" else ("Slide_Start", 1.0)]
                    for tc, sp in chain:
                        d = round(V.CLIP_LEN.get(tc, 1.0) / sp, 3)
                        out.append(dict(char=cid, clip=tc, at=act["at"], dur=d, speed=sp))
                        act["at"] = round(act["at"] + d, 3)
                        shift += d
                if fall and nf < len(mine):
                    mine[nf]["at"] = round(act["at"], 3)
                out.append(act)
                st = left
                if fall:
                    hard = nf < len(mine) and mine[nf]["dz"] >= V.LAND_HARD
                    nf += 1
                    land_at = round(act["at"] + act["dur"], 3)
                    if hard:
                        out.append(dict(char=cid, clip="Hit_Knockback", at=land_at, dur=round(V.CLIP_LEN["Hit_Knockback"], 3), _open=True, _min=round(V.CLIP_LEN["Hit_Knockback"], 3)))
                        st, floor = "LIE", land_at + V.CLIP_LEN["Hit_Knockback"]
                    else:
                        out.append(dict(char=cid, clip="Jump_Land", at=land_at, dur=V.CLIP_LEN["Jump_Land"]))
                        st, floor = "UP", land_at + 0.7
            seq[:] = out
            ch["state"] = st
        for cid, ch in self.chars.items():                        # still lying / sliding / sitting in a beat where the character has no action of his own
            st = ch.get("state", "UP")
            if cid not in per and st in V.KEEP and ch.get("seen"):
                clip = V.KEEP[st]
                per[cid] = [dict(char=cid, clip=clip, at=0.0, dur=1.0, _open=True, **({"skip": 1.0} if clip == "Death01" else {}))]

    def lip(self, a, b):
        """Where a fall along a->b really begins: the last point of the plateau before the terrain drops away."""
        n = max(4, int(math.hypot(b[0] - a[0], b[1] - a[1]) / 0.25))
        h0 = self.G(*a)
        for i in range(1, n + 1):
            p = (a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n)
            if self.G(*p) < h0 - 0.6:
                j = max(0, i - 3)                                  # step back ~0.75 m so the body centre, not the toes, goes over the edge
                return (a[0] + (b[0] - a[0]) * j / n, a[1] + (b[1] - a[1]) * j / n)
        return None

    def horizon(self, tp, az, h0):
        """Highest terrain elevation angle (degrees) seen from tp along compass bearing az (0 = +Y, 90 = +X)."""
        ux, uy = math.sin(math.radians(az)), math.cos(math.radians(az))
        return max(math.degrees(math.atan2(self.G(tp[0] + ux * d, tp[1] + uy * d) - h0, d)) for d in (15, 30, 50, 80, 120, 180, 260, 380))

    def sun_for(self, tod, tp=None, view=None):
        """(azimuth, elevation) of the sun/moon for a time of day. Presets are the default; the first beat that wants to LOOK at the sun
        (look:sun) scans the terrain horizon around the subject and puts the sun over the lowest horizon; a beat that wants the scenery LIT
        (look:lit, camera looking along compass bearing `view`) puts the sun 50-80 degrees to the side of the view over the lower horizon, so ridges
        and slopes in front of the camera catch long warm grazing light. The sun always sits a little above the horizon it rises over so it
        reaches the subject. The result is shared by every shot of that time of day."""
        k = skyfx.resolve(tod)
        if k in self.sun_over:
            return self.sun_over[k]
        pre = skyfx.PRESETS[k]["sun"]
        if tp is None or k in ("day", "overcast", "night"):
            return (pre["az"], pre["elev"])
        h0 = self.G(*tp) + 1.7
        cands = list(range(0, 360, 5)) if view is None else [(view + s) % 360 for s in (-80, -70, -60, -50, 50, 60, 70, 80)]
        best = None
        for az in cands:
            hor = self.horizon(tp, az, h0)
            dev = abs((az - pre["az"] + 180) % 360 - 180)
            cost = hor + 0.05 * dev
            if best is None or cost < best[0]:
                best = (cost, az, hor)
        _, az, hor = best
        elev = min(20.0, max(pre["elev"] + 4.0, hor + 3.0))   # just above the rim it rises over: warm grazing light reaches the valley and the slopes
        self.sun_over[k] = (float(az), round(elev, 1))
        return self.sun_over[k]

    def follow_unreached(self, beat, focus, ctx):
        """When the story points the camera at a place that a traveller is meant to reach in this beat, but the beat is too short for the journey,
        the camera stays with the traveller: an empty slope is never what the story meant to show."""
        if isinstance(focus, list) or focus in self.chars or focus in self.groups:
            return focus
        tp = self._name(focus) if isinstance(focus, str) else None
        if tp is None:
            return focus
        for a in beat.get("do", []):
            if a.get("to") is None:
                continue
            who = a.get("who")
            for cid in (who if isinstance(who, list) else [who]):
                if cid not in self.chars:
                    continue
                dest = self.loc(a["to"], ctx + ".to")
                p = self.chars[cid]["pos"]
                d = math.hypot(p[0] - tp[0], p[1] - tp[1])
                if dest and math.hypot(dest[0] - tp[0], dest[1] - tp[1]) < 25.0 and d > 25.0:
                    self.warn(f"{ctx}: {cid} is still {d:.0f} m from {focus!r} when the beat ends (too short for the journey); the camera stays with {cid}")
                    return cid
        return focus

    COVER_MIN, COVER_LEN = 3.2, 2.7          # a beat longer than COVER_MIN s is cut into pieces of about COVER_LEN s, each from a new angle
    CLOSER = {"wide": ("medium", "close"), "full": ("medium", "close"), "follow": ("medium", "close"), "low": ("close", "medium"), "high": ("medium", "close"),
              "medium": ("close", "profile"), "profile": ("close", "medium"), "over": ("close", "medium"), "close": ("medium", "profile")}
    SIDES = ("3q_right", "3q_left", "front", "left", "right")

    def _quiet_camera(self, beat, bi, ctx, tod):
        """camera_for without leaving warnings/errors behind (used for the extra angles, which repeat what the main camera already reported)."""
        nw, ne = len(self.warns), len(self.errs)
        out = self.camera_for(beat, bi, ctx, [], tod, 4.0)
        del self.warns[nw:], self.errs[ne:]
        return out

    def alt_cams(self, b, bi, ctx, falls, tod):
        """Extra camera angles on the same moment (hard cuts: closer, from another side) for a person-focused beat; [] when the beat is a composed shot."""
        if falls or any(k in b for k in ("look", "bone", "size", "toward", "nosplit")) or b.get("shot") in ("aerial", "establishing"):
            return []
        foc, cid = b.get("focus"), None
        if isinstance(foc, list) and len(foc) == 1:
            foc = foc[0]
        if isinstance(foc, str) and foc in self.chars:
            cid = foc
        elif isinstance(foc, str) and foc in self.groups:         # a crowd: the cut goes to the person the lead is dealing with
            ms = self.groups[foc]
            hp = self.hero_point(b)
            cid = min(ms, key=lambda m: math.hypot(self.chars[m]["pos"][0] - hp[0], self.chars[m]["pos"][1] - hp[1])) if hp else ms[0]
        if cid is None:
            return []
        prev = b.get("side") or ("3q_right" if bi % 2 == 0 else "3q_left")
        sides = [x for x in self.SIDES if x != prev]
        out = []
        for j, name in enumerate(self.CLOSER.get(b.get("shot", "medium"), ("medium", "close"))):
            bj = {k: v for k, v in b.items() if k not in ("move", "aim", "do", "present", "narration", "hide")}
            bj.update(shot=name, focus=cid, side=sides[(2 * j + bi) % len(sides)])
            r = self._quiet_camera(bj, bi + j + 1, ctx, tod)
            if r and r[0]:
                out.append(r[0])
        return out

    def fall_plan(self, b, bi, ctx, falls, cam, tod):
        """A fall is three cuts, not one long shot: the person at the edge (close), HARD CUT as they go over (the tracking fall shot), HARD CUT to the landing
        (low, from the side). [(seconds from the beat start, camera)], or None when there is no room for the lead-in."""
        f = max(falls, key=lambda q: q["dur"])
        cid = f["char"]
        if cid not in self.chars:
            return None
        plan = []
        if f["at"] >= 0.8:
            r = self._quiet_camera(dict(b, shot="medium", focus=cid, side="3q_right", move="push"), bi, ctx, tod)
            if r and r[0]:
                plan.append((0.0, r[0]))
        plan.append((round(f["at"], 2) if plan else 0.0, cam))
        r = self._quiet_camera(dict(b, shot="full", focus=cid, side="3q_left", move="descend"), bi + 1, ctx, tod)
        if r and r[0]:
            plan.append((round(f["at"] + f["dur"] - 0.3, 2), r[0]))
        return plan if len(plan) > 1 else None

    def camera_for(self, *args, **kw):
        """The camera frames what the beat SHOWS. A traveller whose journey was cut short stands at the trimmed end of his walk for the whole shot (the cut
        to the arrival comes with the next shot), so for the framing his position is that point, not the arrival."""
        swapped = {cid: ch["pos"] for cid, ch in self.chars.items() if ch.get("_shown")}
        for cid in swapped:
            self.chars[cid]["pos"] = self.chars[cid]["_shown"]
        try:
            return self._camera_for(*args, **kw)
        finally:
            for cid, p in swapped.items():
                self.chars[cid]["pos"] = p

    def _camera_for(self, beat, bi, ctx, falls, tod, dur_hint):
        shot = beat.get("shot", "medium")
        if shot not in V.SHOTS:
            near = difflib.get_close_matches(shot, list(V.SHOTS), n=3)
            self.err(f"{ctx}: shot {shot!r} unknown (shots: {sorted(V.SHOTS)}; closest {near})")
            shot = "medium"
        T = V.SHOTS[shot]
        focus = beat.get("focus")
        if focus is None:
            acts = [a.get("who") for a in beat.get("do", [])]
            focus = acts[0] if acts and isinstance(acts[0], str) else (list(self.chars)[0])
        focus = self.follow_unreached(beat, focus, ctx)
        target, tp, size, heading = None, None, V.HUMAN_H, 0.0
        if isinstance(focus, list):
            pts = [self._name(f) for f in focus if self._name(f)]
            if not pts:
                self.err(f"{ctx}: focus {focus!r} unknown")
                return None
            tp = (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))
            size = max(3.0, 2 * max(math.hypot(p[0] - tp[0], p[1] - tp[1]) for p in pts) + 2.0)
            first = focus[0] if focus[0] in self.chars else None
            target = {"char": first} if first and len(pts) == 1 else {"point": [round(tp[0], 3), round(tp[1], 3), round(self.G(*tp) + 1.1, 3)]}
        elif focus in self.chars:
            ch = self.chars[focus]
            tp, size, heading = ch["pos"], V.HUMAN_H * ch["scale"], ch["yaw"]
            target = {"char": focus}
            if "bone" in beat:
                target["bone"] = beat["bone"]
        elif focus in self.groups:
            ms = self.groups[focus]
            tp = self._name(focus)
            hp = self.hero_point(beat)
            if hp and len(ms) > 3 and "size" not in beat:           # a crowd is shown as the cluster around the person the lead deals with, not as a speck of 40 people
                near = min(ms, key=lambda m: math.hypot(self.chars[m]["pos"][0] - hp[0], self.chars[m]["pos"][1] - hp[1]))
                cl = [m for m in ms if math.hypot(self.chars[m]["pos"][0] - self.chars[near]["pos"][0], self.chars[m]["pos"][1] - self.chars[near]["pos"][1]) <= 6.0]
                if len(cl) >= 2:
                    tp = (sum(self.chars[m]["pos"][0] for m in cl) / len(cl), sum(self.chars[m]["pos"][1] for m in cl) / len(cl))
                    ms = cl
            size = max(4.0, 2.2 * max(math.hypot(self.chars[m]["pos"][0] - tp[0], self.chars[m]["pos"][1] - tp[1]) for m in ms) + 1.5)
            lead = min(ms, key=lambda m: math.hypot(self.chars[m]["pos"][0] - tp[0], self.chars[m]["pos"][1] - tp[1]))
            target = {"point": [round(tp[0], 3), round(tp[1], 3), round(self.G(*tp) + 1.1, 3)]}
            heading = self.chars[lead]["yaw"]
        else:
            tp = self._name(focus) if isinstance(focus, str) else self.loc(focus, ctx + ".focus")
            if tp is None:
                if isinstance(focus, str):
                    self.err(f"{ctx}: focus {focus!r} unknown (characters, groups, things, terrain anchors)")
                return None
            r = max([it["r"] for it in self.things.get(focus.split("[")[0], [])] or [0])
            size = float(beat.get("size", max(10.0, r * 3 if r else 14.0)))
            target = {"point": [round(tp[0], 3), round(tp[1], 3), round(self.G(*tp) + (beat.get("height") or 1.2), 3)]}
        lens = T["lens"]
        if "size" in beat or "point" in (target or {}):             # places / groups: size = visible width in metres at the subject
            width = float(beat.get("size", size))
            d = max(4.0, width * lens / 36.0 * 1.1)
            h = d * (0.15 + 0.12 * T["h"])
        else:                                                      # people: distances are multiples of the real body height
            d, h = T["d"] * size, T["h"] * size
        if falls and focus in ([f["char"] for f in falls] + [self.chars[f["char"]]["group"] for f in falls if self.chars[f["char"]]["group"]]):
            fz = max(f["dz"] for f in falls)
            d, h, lens = max(5.5, min(7.0, 0.08 * fz)), max(1.8, min(3.5, 0.04 * fz)), 36    # rides along with the faller (close enough to read the body), cliff + valley behind
            shot = "fall"
        # azimuth (director convention: camera offset = (sin az, -cos az) * dist; az == subject heading puts the camera in front of it)
        side = beat.get("side", "3q_right" if bi % 2 == 0 else "3q_left") if target and "char" in target else beat.get("side")
        offs = {"front": 0, "back": 180, "left": 90, "right": -90, "3q_right": -38, "3q_left": 38, "behind_right": 150, "behind_left": -150}
        if beat.get("shot") == "follow":
            side = "back"
        if isinstance(side, (int, float)):
            az = float(side)
        elif side in offs:
            az = math.degrees(heading) + offs[side]
        else:
            cx, cy = -tp[0], -tp[1]                                # default for places: camera on the side facing the valley centre
            az = math.degrees(math.atan2(cx, -cy)) if math.hypot(cx, cy) > 20 else 0.0
            if side == "sun" or beat.get("look") == "sun":
                pass
        view = None
        if beat.get("look") == "lit":                              # camera looks at the scenery ("toward": a place; default = the highest horizon) with the sun low at its side
            tw = self.loc(beat["toward"], ctx + ".toward") if beat.get("toward") else None
            if tw is not None:
                view = math.degrees(math.atan2(tw[0] - tp[0], tw[1] - tp[1])) % 360
            elif not beat.get("toward"):
                h0_ = self.G(*tp) + 1.7
                view = max(range(0, 360, 5), key=lambda a_: self.horizon(tp, a_, h0_))
        sun_az = self.sun_for(tod, tp if beat.get("look") in ("sun", "away_sun", "lit") else None, view)[0]
        framing = T.get("frame") if (target and "char" in target and "bone" not in target and not beat.get("look")) else None
        aim = float(beat.get("aim", T.get("aim", 0.0) * size / V.HUMAN_H if framing else 0.0))   # metres to aim the camera above (+) or below (-) the subject's centre
        if beat.get("look") == "lit" and view is not None:
            az = -view                                              # camera looks along bearing `view` (offset = (sin az, -cos az) * dist)
            h = min(h, 0.6 * size)
            lens = min(lens, 32)
            aim += d * math.tan(math.radians(12.0))                 # tilt up: ridge and dawn sky fill the upper half, the subject stays low in frame
        if beat.get("look") == "sun":                              # camera looks toward the sun (backlit subject, glowing sky)
            az = -sun_az
            h = min(h, 0.45 * size)
            lens = min(lens, 30)
            aim += d * math.tan(math.radians(min(14.0, 0.6 * self.sun_for(tod)[1])))   # tilt up so the sun/sky is in frame, subject low in the frame
        if aim and target is not None:
            if "char" in target:
                target["offset"] = [0.0, 0.0, round(aim, 3)]
            elif "point" in target:
                target["point"][2] = round(target["point"][2] + aim, 3)
        if beat.get("look") == "away_sun":
            az = -sun_az + 180
        pool = V.MOVE_POOL.get(shot) or (T["move"],)
        mv = beat.get("move") or pool[bi % len(pool)]
        tight = framing in ("bust", "waist")                      # a real close-up keeps its nominal distance at one end; the other end is wider (the move must stay in frame)
        if mv not in V.CAM_MOVES:
            self.err(f"{ctx}: camera move {mv!r} unknown ({V.CAM_MOVES})")
            mv = "static"
        fr = dict(az=round(az, 2), dist=round(d, 3), h=round(h, 3), lens=lens)
        to = dict(fr)
        sign = 1 if bi % 2 == 0 else -1
        if mv == "push":
            if tight:
                fr.update(dist=round(d * 1.32, 3), lens=round(lens * 0.95, 1))
            else:
                to.update(dist=round(d * 0.62, 3), lens=round(lens * 1.08, 1))
        elif mv == "pull":
            to.update(dist=round(d * (1.45 if tight else 1.6), 3))
        elif mv == "orbit":
            to.update(az=round(az + (42 if tight else 58) * sign, 2))
        elif mv == "arc":
            fr.update(dist=round(d * (1.25 if tight else 1.0), 3))
            to.update(az=round(az + 40 * sign, 2), dist=round(d * (1.0 if tight else 0.7), 3))
        elif mv == "zoom":
            fr.update(lens=round(lens * 0.78, 1))
        elif mv == "rise":
            to.update(h=round(h + 1.0 * size, 3), dist=round(d * 1.15, 3))
        elif mv == "descend":
            fr.update(h=round(h + 1.0 * size, 3)); to.update(h=round(max(0.2, h * 0.5), 3))
        if shot == "fall":
            to = dict(fr, az=round(fr["az"] - 14, 2), dist=round(fr["dist"] * 1.15, 3))
        cam = {"target": target, "from": fr, "to": to}
        if framing and "aim" not in beat:
            cam["frame"] = framing
        return cam, tp, size

    # ------------------------------------------------------------------------------------------------ main
    def run(self):
        self.build_world()
        self.build_cast()
        self.start_pos = {k: v["pos"] for k, v in self.chars.items()}
        self.start_yaw = {k: v["yaw"] for k, v in self.chars.items()}
        base_chars = {k: dict(v, hidden=set()) for k, v in self.chars.items()}
        keep = [(c["pos"][0], c["pos"][1], 1.4) for c in self.chars.values()]
        keep += [(p[0], p[1], 3.0) for k, p in self.anchors.items() if k not in ("center",)]
        paths = []
        for attempt in range(5):                                   # re-scatter until no thing sits on a route / subject
            self.errs = []
            self.chars = {k: dict(v, hidden=set(), seen=False) for k, v in base_chars.items()}
            self.scatter_things(keep + paths)
            shots, collisions, spts = self.run_scenes()
            hit = [p for p in spts if any(math.hypot(p[0] - q["pos"][0], p[1] - q["pos"][1]) < q["r"] + 0.9 for it in self.things.values() for q in it)]
            if not hit or self.errs:
                break
            paths += [(p[0], p[1], 1.0) for p in spts]
        else:
            self.warn("some things still overlap a walking route after 5 layout passes")
        if self.errs:
            raise StoryError(self.errs)
        self.dead_air(shots)
        return self.assemble(shots)

    def run_scenes(self):
        scenes = self.sb.get("scenes") or []
        if not scenes:
            self.err("scenes: empty")
        shots, spts = [], []
        tod, voice = "day", self.sb.get("voice", "bm_george")
        subj = []
        for si, sc in enumerate(scenes):
            sctx = f"scene[{si}]"
            beats = sc.get("beats") or []
            if not beats:
                self.err(f"{sctx}: needs beats")
                continue
            tod = sc.get("time", tod)
            try:
                skyfx.resolve(tod)
            except ValueError as e:
                self.err(f"{sctx}.time: {e}")
            text = (sc.get("narration") or "").strip()
            pieces = [None] * len(beats)
            span = 1
            if text and any(b.get("narration") for b in beats):
                self.err(f"{sctx}: give narration at scene level OR per beat, not both")
            if text:
                pieces = split_narration(text, len(beats))
                if len(pieces) < len(beats):
                    pieces = [text] + [None] * (len(beats) - 1); span = len(beats)
            else:
                pieces = [b.get("narration") for b in beats]
            pdur = {}                                          # seconds of speech per beat, from the narrator speaking each sentence whole
            if self.tts_pieces:
                idx = [i for i, p in enumerate(pieces) if p]
                import narrator as _nar
                for g in _nar.groups([pieces[i] for i in idx]):
                    for k, d in zip(g, self.tts_pieces([pieces[idx[k]] for k in g], sc.get("voice", voice))):
                        pdur[idx[k]] = d
            caps = self.dead_air_caps(sc, beats, pieces, pdur, span, voice)
            cur = []
            for bi, b in enumerate(beats):
                ctx = f"{sctx}.beats[{bi}]"
                btod = b.get("time", tod)
                if caps[bi] is not None:
                    b = self.tighten(b, caps[bi])
                b = self.stage(b, ctx, si, pieces[bi] or (text if span > 1 else ""))
                per, pts, falls = self.plan_actions(b, len(shots), ctx, 0)
                spts += pts
                cam, tp, size = self.camera_for(b, len(shots) + bi, ctx, falls, btod, 4.0) or (None, None, None)
                subj.append(tp)
                # who is in this beat (becomes visible from here on)
                appear = set(per)
                foc = b.get("focus")
                for w in ([foc] if isinstance(foc, str) else (foc or [])) + list(b.get("present", [])):
                    for m in self.members(w, ctx) if (w in self.chars or w in self.groups) else []:
                        appear.add(m)
                for m in appear:
                    self.chars[m]["seen"] = True
                hide_now = set(self.members(b.get("hide", []), ctx)) if b.get("hide") else set()
                acts = []
                need = float(b.get("secs", 4.0))
                chain_end = 0.0
                for cid, seq in per.items():
                    for a in seq:
                        chain_end = max(chain_end, a["at"] + (a["dur"] if not a.get("_open") else a.get("_min", 0.0)))
                need = max(need, chain_end + (0.2 if b.get("_cap") else 0.35))        # (a narrated beat ends soon after its action: the voice is waiting)
                sp = pieces[bi]
                spd = (pdur[bi] if bi in pdur else self.speech(sp, b.get("voice", sc.get("voice", voice)))) if sp else 0.0
                ev = self.cue_events(b, per)
                ndelay = 0.0
                if sp and span == 1:
                    ndelay, _w = cues.delay_for(sp, spd, ev, cues.MAX_DELAY if not shots and si == 0 else cues.MID_DELAY)
                    need = max(need, ndelay + spd + 0.2 + 0.4 + (0.45 if bi < len(beats) - 1 else 0.85))
                plan, alts = None, []
                if cam and falls:
                    need = max(need, max(f["at"] + f["dur"] for f in falls) + 1.5)         # room for the landing shot
                    plan = self.fall_plan(b, len(shots) + bi, ctx, falls, cam, btod)
                elif cam:
                    alts = self.alt_cams(b, len(shots) + bi, ctx, falls, btod)
                cur.append(dict(beat=b, per=per, cam=cam, dur=need, sp=sp, tod=btod, appear=appear, hide=hide_now, span=span if sp and span > 1 else 1,
                                spd=spd, falls=falls, plan=plan, alts=alts, ev=ev, ndelay=ndelay))
            if span > 1 and cur and cur[0]["sp"]:                  # one long narration under several beats: total must cover it
                tot = sum(c["dur"] for c in cur)
                need = cur[0]["spd"] + 0.2 + 0.4 + 0.85
                if tot < need:
                    for c in cur:
                        c["dur"] *= need / tot
                for _ in range(2):                                 # the voice waits for the first verb the picture acts out; the scene must still hold the voice
                    off, events = 0.0, []
                    for c in cur:
                        events += [(ph, off + at) for ph, at in c["ev"]]
                        off += c["dur"]
                    dl, _w = cues.delay_for(cur[0]["sp"], cur[0]["spd"], events, cues.MAX_DELAY if not shots and si == 0 else cues.MID_DELAY)
                    cur[0]["ndelay"] = dl
                    tot = sum(c["dur"] for c in cur)
                    if tot >= dl + need:
                        break
                    for c in cur:
                        c["dur"] *= (dl + need) / tot
            shots += cur
        return shots, None, spts

    def cue_events(self, b, per):
        """[(phrase, second within the beat at which that action starts)] for every action of the beat that was planned (what the voice may be cued to)."""
        out = []
        for d in b.get("do", []):
            phrase = d.get("action") or d.get("clip")
            if not phrase:
                continue
            who = d.get("who")
            ids = []
            for w in (who if isinstance(who, list) else [who]):
                ids += self.groups.get(w, []) if w in self.groups else ([w] if w in self.chars else [])
            fall = bool(re.match(r"^(fall|tumble|plunge)", str(phrase).strip().lower())) or d.get("mode") == "fall"
            best = None
            for cid in ids:
                for a in per.get(cid, []):
                    if (fall and (a.get("move") or {}).get("mode") == "fall") or (not fall and a["clip"] not in ("LayToIdle", "Slide_Exit", "Sitting_Exit", "Sitting_Enter")):
                        if best is None or a["at"] < best:
                            best = a["at"]
                        if not fall:
                            break
            if best is not None:
                out.append((phrase, best))
        return out

    def dead_air_caps(self, sc, beats, pieces, pdur, span, voice):
        """Longest time each beat may take so the voice never waits long for the picture (None = no limit). Only scenes that are narrated are limited."""
        if not any(pieces):
            return [None] * len(beats)
        spd = [((pdur[i] if i in pdur else self.speech(p, beats[i].get("voice", sc.get("voice", voice)))) if p else 0.0) for i, p in enumerate(pieces)]
        if span > 1:                                           # one sentence under several beats: its spoken time (+ a little) is shared out between them
            return [max(V.MIN_BEAT, (spd[0] + V.SPAN_EXTRA) / len(beats))] * len(beats)
        return [spd[i] + 1.05 + (V.DEAD_TAIL - 1.05) if pieces[i] else V.SILENT_BEAT for i in range(len(beats))]

    def tighten(self, b, cap):
        """A copy of the beat whose length (and the length of its travelling / gesturing actions) is squeezed to `cap` seconds. Falls, slips, climbs keep their own time."""
        secs = float(b.get("secs", 4.0))
        if any(re.match(V.TIGHT_KEEP, str(d.get("action") or d.get("clip") or "").strip().lower()) or d.get("mode") == "fall" for d in (b.get("do") or [])):
            return b
        cap = max(V.MIN_BEAT, cap)
        if secs <= cap + 0.05:
            return dict(b, _cap=round(cap, 2))                 # (journeys in it are still cut to the arrival when they would run past the cap)
        f = cap / secs
        out = dict(b, secs=round(cap, 2), _cap=round(cap, 2))
        out["do"] = [dict(d, secs=round(max(0.8, float(d["secs"]) * f), 2)) if d.get("secs") and not re.match(V.TIGHT_KEEP, str(d.get("action") or d.get("clip") or "").strip().lower())
                     and d.get("mode") != "fall" else d for d in (b.get("do") or [])]
        return out

    def dead_air(self, shots):
        """Warn about stretches where nobody speaks for too long (after the squeezing above there is nothing left to do automatically)."""
        t, last_end, last = 0.0, None, None
        for s in shots:
            if s["dur"] > V.MAX_SHOT:
                self.err(f"a single beat runs {s['dur']:.0f} s (limit {V.MAX_SHOT:.0f} s): an action's journey was not cut to the story's time budget")
            if s["sp"]:
                if last_end is not None and t + 0.2 + s.get("ndelay", 0.0) - last_end > V.DEAD_WARN:
                    self.warn(f"dead air: {t + 0.2 + s.get('ndelay', 0.0) - last_end:.1f} s of silence before \"{s['sp'][:40]}\" (after \"{last[:30]}\")")
                last_end, last = t + 0.2 + s.get("ndelay", 0.0) + s["spd"], s["sp"]
            t += s["dur"]
        if last_end is not None and t - last_end > V.DEAD_WARN + 1.0:
            self.warn(f"dead air: {t - last_end:.1f} s of silence after the last line")

    def cut_plan(self, s, dur):
        """[(start second within the beat, camera)] - every entry is a hard cut. A fall has its own three-cut plan; any other long beat is covered from several angles."""
        if s.get("plan"):
            pl = [(t, c) for t, c in s["plan"] if t < dur - 0.6]
            if len(pl) > 1 and all(pl[k + 1][0] - pl[k][0] >= 0.5 for k in range(len(pl) - 1)):
                return pl
        cams = [s["cam"]] + list(s.get("alts") or [])
        n = 1 if dur < self.COVER_MIN else min(len(cams), max(2, int(round(dur / self.COVER_LEN))))
        n = max(1, min(n, int(dur // 1.3)))
        return [(round(dur * k / n, 2), cams[k]) for k in range(n)]

    def assemble(self, shots):
        t = 0.0
        out_shots, out_idx = [], []
        for i, s in enumerate(shots):
            dur = round(s["dur"], 2)
            acts = []
            for cid, seq in s["per"].items():
                for k, a in enumerate(seq):
                    a = dict(a)
                    openact = a.pop("_open", False); a.pop("_min", None)
                    if openact or k == len(seq) - 1 and a["clip"].endswith("_Loop") and "move" not in a:
                        a["dur"] = round(max(0.3, dur - a["at"]), 3)
                    if a["at"] >= dur - 0.05:
                        continue
                    if a["at"] + a["dur"] > dur:
                        a["dur"] = round(dur - a["at"], 3)
                    acts.append(a)
            plan = self.cut_plan(s, dur)
            ends = [p[0] for p in plan[1:]] + [dur]
            idx = []
            for j, ((t0, cam), t1) in enumerate(zip(plan, ends)):
                sh = {"dur": round(t1 - t0, 2), "time": s["tod"], "camera": cam, "actions": []}
                so = self.sun_over.get(skyfx.resolve(s["tod"]))
                if so:
                    sh["env"] = {"sun_az": so[0], "sun_elev": so[1]}
                if j == 0:
                    if s["sp"]:
                        sh["narration"] = s["sp"]
                        if s["span"] > 1:
                            sh["narration_span"] = s["span"]
                        if s.get("ndelay", 0.0) > 0.05:
                            sh["narration_delay"] = round(s["ndelay"], 2)
                        if s["beat"].get("voice"):
                            sh["voice"] = s["beat"]["voice"]
                    if s["beat"].get("note"):
                        sh["note"] = s["beat"]["note"]
                for a in acts:                                       # an action belongs to the piece it starts in; its length runs on across the cuts
                    if t0 - 0.02 <= a["at"] < t1 - 0.02 or (j == len(plan) - 1 and a["at"] >= t0 - 0.02):
                        sh["actions"].append(dict(a, at=round(max(0.0, a["at"] - t0), 3)))
                out_idx.append(len(out_shots)); idx.append(len(out_shots))
                out_shots.append(sh)
            s["_out"] = idx
            t += dur
        # visibility: hidden until the first beat a character takes part in; "hide" beats hide again until they reappear
        vis, hidden = {cid: False for cid in self.chars}, {cid: [] for cid in self.chars}
        for i, s in enumerate(shots):
            for m in s["appear"]:
                vis[m] = True
            for m in s["hide"]:
                vis[m] = False
            for cid in self.chars:
                if not vis[cid]:
                    hidden[cid] += s["_out"]
        chars = []
        for cid in self.order:
            c = self.chars[cid]
            ent = {"id": cid, "model": c["model"], "pos": [round(c0, 3) for c0 in self.start_pos[cid]], "rot_z": round(math.degrees(self.start_yaw[cid]), 2),
                   "scale": c["scale"]}
            if c.get("look"):
                ent["look"] = c["look"]
                if c.get("rgb"):
                    ent["rgb"] = c["rgb"]
            elif c["color"]:
                ent["color"] = [round(v, 4) for v in c["color"]]
            if hidden[cid]:
                ent["hide_shots"] = hidden[cid]
            if c["anatomy"]:
                ent["anatomy"] = True
            if c.get("hero"):
                ent["hero"] = True
            pe = self.persona(cid)
            if pe["idle"] != "Idle_Loop":
                ent["idle"] = pe["idle"]
            if pe["quirk"]:
                ent["quirk"] = pe["quirk"]
            chars.append(ent)
        spec = {"fps": self.fps, "voice": self.sb.get("voice", "bm_george"), "terrain": self.terrain_spec, "characters": chars,
                "props": self.props, "lights": self.lights, "shots": out_shots}
        if self.platforms:                                       # designed things people stand on (a ship's deck): the director lifts characters there
            spec["platforms"] = self.platforms
        if self.sb.get("title"):
            spec["title"] = self.sb["title"]
        return spec


def repair_facing(spec, warn=print, rounds=4):
    """Nobody stands with his back to the lead, for the whole beat. The social pass turns people at the START of a beat, but the lead walks on and the people
    he was facing end up behind him. This runs the back-turned audit over the finished shot list and gives every flagged idle person (or the lead, when he has
    his back to the group) a turn on the spot toward where the lead (or the group) is at the flagged moment. Returns the number of turns added."""
    import facing_audit as FA
    total = 0
    for _ in range(rounds):
        bad = FA.audit(spec)
        if not bad:
            break
        chars, trk, starts, hero = FA.tracks(spec)
        done, added = set(), 0
        for (si, t, k, why, _off, _extra, _clip) in bad:
            if (si, k) in done or hero is None:
                continue
            sh, ts = spec["shots"][si], starts[si]
            act = next((a for a in sh.get("actions", []) if a["char"] == k and ts + a.get("at", 0) <= t <= ts + a.get("at", 0) + a.get("dur", sh["dur"])), None)
            if act is None or (act.get("move") or {}).get("mode"):
                continue
            H = trk[hero].sample(t)
            if why == "back to hero":
                tgt = (H[0], H[1])
            else:
                near = [trk[o].sample(t) for o in chars if o != hero and math.hypot(trk[o].sample(t)[0] - H[0], trk[o].sample(t)[1] - H[1]) < 5]
                if not near:
                    continue
                tgt = (sum(p[0] for p in near) / len(near), sum(p[1] for p in near) / len(near))
            act["move"] = dict(act.get("move") or {}, face_at=[round(tgt[0], 3), round(tgt[1], 3)])
            done.add((si, k))
            added += 1
            warn(f"facing: {k} turns toward {'the group' if why != 'back to hero' else hero} in shot {si} (his back was turned at {t}s)")
        total += added
        if not added:
            break
    return total


def compile_story(sb, tts=None, fps=24, tts_pieces=None):
    c = Compiler(sb, tts, fps, tts_pieces)
    spec = c.run()
    repair_facing(spec, c.warn)
    secs = sum(s["dur"] for s in spec["shots"])
    rep = {"title": sb.get("title"), "seconds": round(secs, 2), "frames": int(round(secs * fps)), "shots": len(spec["shots"]),
           "characters": len(spec["characters"]), "props": len(spec["props"]), "lights": len(spec["lights"]), "warnings": c.warns,
           "open_verbs": sorted(set(c.open_verbs)), "designed_props": c.designed_props}
    return spec, rep


def _perform_on():
    try:
        import agent
        return agent.enabled() and os.environ.get("MOTION_MODE", "agent") != "library"
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("story"); ap.add_argument("--out", required=True); ap.add_argument("--report")
    ap.add_argument("--tts", action="store_true", help="measure narration with the real narrator engines (see narrator.py) instead of estimating")
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--direction", help="story/<name>.direction.json from story/direct.py: the art director's camera + acting advice (optional; absent or empty = built-in camera)")
    a = ap.parse_args()
    sb = json.load(open(a.story))
    directed = None
    if a.direction and os.path.exists(a.direction):
        import direct
        dr = json.load(open(a.direction))
        directed = dict(status=dr.get("status"), models=dr.get("models"), beats_changed=direct.apply(sb, dr), reason=dr.get("reason"))
        print(f"direction: {directed['status']}, {directed['beats_changed']} beats re-directed by {directed['models']}", file=sys.stderr)
    tts, tts_pieces, proto = None, None, None
    if a.tts:
        import narrator
        texts = []                                         # the narration exactly as it will be spoken: scene text, or the beats' pieces joined into sentences
        for sc in sb.get("scenes", []):
            if sc.get("narration"):
                texts.append(sc["narration"])
            else:
                bt = [b["narration"] for b in sc.get("beats", []) if b.get("narration")]
                texts += [" ".join(bt[k] for k in g) for g in narrator.groups(bt)]
        proto = narrator.Narrator(voice=sb.get("voice"))
        engine = proto.prepare(texts)                      # ONE engine for the whole video: qwen when its sentences are in the voice bank (or a GPU is here), else the backup
        nars = {}
        def _n(voice):
            if voice not in nars:
                n = narrator.Narrator(engines=engine, voice=voice)
                n._mem, n.banks = proto._mem, proto.banks
                nars[voice] = n
            return nars[voice]
        tts = lambda text, voice: len(_n(voice).say(text)) / narrator.SR
        tts_pieces = lambda texts, voice: [len(x) / narrator.SR for x in _n(voice).pieces(texts)]
    try:
        spec, rep = compile_story(sb, tts, a.fps, tts_pieces)
    except StoryError as e:
        print(e, file=sys.stderr)
        if a.report:
            json.dump({"ok": False, "errors": e.errs}, open(a.report, "w"), indent=1)
        sys.exit(2)
    if _perform_on():                                       # the motion designer: movement authored for every acted action (library clips stay the fallback)
        import json as _j, motion_synth, perform
        rig = motion_synth.Rig(_j.load(open(os.path.join(HERE, "..", "motion", "rig_rest.json")))["bones"])
        rep["performance"] = perform.apply(spec, rig)
        pr = rep["performance"]
        print(f"performance: {len(pr['designed'])} motions designed, {len(pr['fell_back'])} fell back to the library ({pr['skipped']} over budget)", file=sys.stderr)
    for sh_ in spec["shots"]:
        for a_ in sh_.get("actions", []):
            a_.pop("says", None)
    if proto is not None:
        spec["narrator"] = dict(engine=proto.chain[0], id=proto.engine_id)
        rep["narrator"] = dict(spec["narrator"], notes=proto.notes)
    json.dump(spec, open(a.out, "w"), indent=1)
    rep["ok"] = True
    if directed:
        rep["direction"] = directed
    if a.report:
        json.dump(rep, open(a.report, "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
