"""Ask the agent to DESIGN a prop that the catalogue does not have (a ship with a climbable mast, a cooking cauldron, a spoon) as a short bpy builder script.

    design(what, context="", size_hint=None, call=None) -> dict      (validated, cached on disk; PropDesignError when two rounds fail)
    to_prop_spec(design, id, pos, rot_z=0.0) -> dict                  (an entry for the shot list's "props": {"build": {"code": ...}, "height"|"length": ...})
    catalog_fallback(what) -> {"asset": {"kit", "n"}, "label"} | None (the CC0 catalogue's best match: the caller's backup when design() fails)

The agent's code is DATA until scenes/propgen.py has checked it (AST allowlist) and run it inside Blender, where the result is measured and normalised.
Nothing here executes it. No silent fallbacks: design() raises, the caller decides (catalogue, primitive, retry).
The result dict:  name, height_m | length_m, footprint_r, code, anchors_doc {anchor: meaning}, slope, movable, model (who answered), key (cache key), version."""
import hashlib, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "scenes"))
import agent
import propgen

DESIGN_VERSION = "prop-design-1"
CACHE_DIR = os.path.join(HERE, "propcache")
H_MIN, H_MAX = 0.05, 40.0
MAX_TOKENS = 6000

SYSTEM = """You are the prop modeller of an automatic 3D video pipeline (Blender). Write ONE Blender-Python builder for the prop you are asked for.
Reply with ONE JSON object, no fences, no commentary:
{"name":"cooking cauldron","height_m":0.9,"footprint_r":0.55,"code":"<python source>","anchors_doc":{"rim":"top edge of the pot"},"stand_anchor":null,"slope":0.3,"movable":false}
Give "height_m" for upright things, "length_m" (longest horizontal side) for long things (ship, car, bridge, wagon). "footprint_r" = radius of the ground footprint in metres.
"stand_anchor" = the name of the anchor where people STAND on it (a ship's "deck", a tower's "top", a stage's "floor") or null if nobody stands on it. "slope" = steepest ground (rise/run) it may stand on (a ship 0.1, a rock 1.0). "movable" = true if people carry it (spoon, bucket, torch).

CODE CONTRACT (the code is checked by a validator first; anything outside it is rejected and you must rewrite it)
- Python 3, at most about 150 lines. Allowed imports, plain only: `import bpy`, `import bmesh`, `import math`, `import mathutils`, `import random` (no `as`, no `from bpy import ...`).
- Already in scope: mat(name, rgb, rough=0.7, metal=0.0, emit=None) -> material (rgb = floats 0-1 or '#rrggbb'; emit=(r,g,b,strength)); rng = a seeded random.Random.
- bpy is used ONLY as bpy.ops.<mesh|object|transform|curve>.*, bpy.data.<meshes|materials|objects|collections|curves>, bpy.context.<scene|view_layer|collection|object|active_object>.
- Build with bmesh (bmesh.new(), verts.new, faces.new, bmesh.ops.create_cube/create_cone/create_uvsphere/...), then bm.to_mesh(me); me = bpy.data.meshes.new(n); ob = bpy.data.objects.new(n, me);
  bpy.context.scene.collection.objects.link(ob); me.materials.append(mat(...)). bpy.ops.mesh.primitive_*_add is fine too. EVERY object needs a material.
- End the script with RESULT = [the objects that make up the prop]. Optionally set ANCHORS = {"name": (x, y, z)} (see below).
- Units: build in any size but with REAL proportions; +Z is up; the FRONT (bow, nose, door, spout) points to -Y. The origin does not matter: the prop is re-centred, set on the ground and scaled to height_m / length_m.
- NOT allowed: while loops, try/except, classes, .format() (use f-strings), names or attributes starting with an underscore, getattr/setattr/open/exec/eval/type, files, network, bpy.ops.wm/render/export/import, bpy.data.images/libraries.
  Keep it small: <= 24 segments per ring, <= 60 objects, <= 20000 faces. No textures, no text objects.
- bmesh: call bm.verts.ensure_lookup_table() / bm.faces.ensure_lookup_table() before you index bm.verts[i] or bm.faces[i] (the runner also does it for you).
  bm.faces.new([...]) needs at least 3 DIFFERENT vertices of the same bmesh, and the same face must not be made twice (no try/except here: build each face once, skip degenerate ones with `if len(set(idx)) >= 3`).
LOOK: stylised low-poly with flat colours, like Kenney / Quaternius assets: chunky simple shapes, 3-6 materials, strong readable silhouette, nothing fiddly. Make it look like what it is.
ANCHORS: named points that characters use. A BIG composite prop (ship, house, wagon, tower, well) must model the main body AND everything people interact with (mast, sail, door, deck, hatch, steps, helm, seat)
and give each a lower_snake_case anchor: mast_base, mast_top, deck, door, hatch, helm, seat, bow, stern, top ... (anchors are in the same units as the geometry).
A HELD prop (spoon, sword, torch, bucket, rope) is built upright along +Z with its handle at the bottom and gets an anchor "grip" where a hand holds it. Describe every anchor in "anchors_doc" and put exactly those names in ANCHORS.
"""

REPAIR = """Your previous answer was rejected. Fix EVERY problem below and send the COMPLETE corrected JSON object again (same format, full code, no diff).
PROBLEMS:
{problems}
YOUR PREVIOUS ANSWER:
{previous}"""


class PropDesignError(Exception):
    def __init__(self, msg, problems=None):
        super().__init__(msg)
        self.problems = list(problems or [])


def _norm(s):
    return re.sub(r"\s+", " ", str(s or "").strip().lower())


def key_of(what, size_hint=None):
    blob = json.dumps([DESIGN_VERSION, propgen.VERSION, _norm(what), size_hint], sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()


def _cache_dir():
    return os.environ.get("PROP_DESIGN_CACHE") or CACHE_DIR


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and v == v and abs(v) != float("inf")


def validate(d):
    """-> (clean dict | None, problems). Pure python."""
    if not isinstance(d, dict):
        return None, [f"the answer must be a JSON object, got {type(d).__name__}"]
    problems = []
    name = d.get("name")
    if not isinstance(name, str) or not name.strip():
        problems.append('"name" must be a non-empty string')
    out = {"name": str(name or "").strip()}
    sized = False
    for k in ("height_m", "length_m"):
        if k in d and d[k] is not None:
            if not _num(d[k]) or not (H_MIN <= d[k] <= H_MAX):
                problems.append(f'"{k}" must be a number between {H_MIN} and {H_MAX} metres, got {d[k]!r}')
            else:
                out[k] = float(d[k]); sized = True
    if not sized and not any("height_m" in p or "length_m" in p for p in problems):
        problems.append('give "height_m" (upright things) or "length_m" (long things)')
    fr = d.get("footprint_r")
    if not _num(fr) or not (0.01 <= fr <= 60.0):
        problems.append(f'"footprint_r" must be a number of metres between 0.01 and 60, got {fr!r}')
    else:
        out["footprint_r"] = float(fr)
    sl = d.get("slope", 0.3)
    if not _num(sl) or not (0.0 <= sl <= 2.0):
        problems.append(f'"slope" must be a number between 0 and 2, got {sl!r}')
    else:
        out["slope"] = float(sl)
    out["movable"] = bool(d.get("movable", False))
    code = d.get("code")
    if not isinstance(code, str):
        problems.append('"code" must be a string of Python source')
        code = ""
    else:
        problems += propgen.check(code)
        if "RESULT" not in code:
            problems.append("the code must end with RESULT = [the objects that make the prop]")
    out["code"] = code
    doc = d.get("anchors_doc", {})
    if doc is None:
        doc = {}
    if not isinstance(doc, dict):
        problems.append('"anchors_doc" must be an object {anchor: meaning}')
        doc = {}
    else:
        for a, meaning in doc.items():
            if not isinstance(a, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,40}", a):
                problems.append(f'anchor name {a!r} must be lower_snake_case')
            elif not re.search(r"""["']%s["']""" % re.escape(a), code) or "ANCHORS" not in code:
                problems.append(f'anchor {a!r} is documented but the code does not put it in ANCHORS')
    out["anchors_doc"] = {str(k): str(v) for k, v in doc.items()} if isinstance(doc, dict) else {}
    sa = d.get("stand_anchor")
    if isinstance(sa, str) and sa in out["anchors_doc"]:
        out["stand_anchor"] = sa                       # where people stand on this prop (deck, floor, roof ...): the director lifts characters there
    return (None if problems else out), problems


def _reply_json(res):
    text = res[0] if isinstance(res, tuple) else res
    model = str(res[1]) if isinstance(res, tuple) and len(res) > 1 else ""
    return (text if isinstance(text, dict) else agent.extract_json(text)), model


def _user(what, context, size_hint):
    d = {"prop": what}
    if context:
        d["story_context"] = str(context)[:600]
    if size_hint:
        d["size_hint"] = size_hint
    return json.dumps(d, ensure_ascii=False)


def _read_cache(path):
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    clean, problems = validate(d)           # the validator may have grown stricter since: an entry that no longer passes is redesigned
    if problems:
        return None
    clean.update(model=d.get("model", ""), key=d.get("key", ""), version=DESIGN_VERSION)
    return clean


def design(what, context="", size_hint=None, call=None):
    """One validated prop design from the agent (cached by what + size_hint). Raises agent.AgentError when nobody answers, PropDesignError when the design is unusable after a repair round."""
    if not _norm(what):
        raise ValueError("design: empty prop name")
    key = key_of(what, size_hint)
    path = os.path.join(_cache_dir(), key + ".json")
    hit = _read_cache(path)
    if hit is not None:
        return hit
    call = call or agent.call
    user = _user(what, context, size_hint)
    prev_text, problems, model = None, [], ""
    for rnd in range(2):
        prompt = user if rnd == 0 else user + "\n\n" + REPAIR.format(problems="\n".join(f"- {p}" for p in problems[:20]), previous=prev_text[:18000])
        res = call(SYSTEM, prompt, json_mode=True, max_tokens=MAX_TOKENS)
        raw = res[0] if isinstance(res, tuple) else res
        prev_text = raw if isinstance(raw, str) else json.dumps(raw)
        try:
            d, model = _reply_json(res)
        except (ValueError, json.JSONDecodeError) as e:
            problems = [f"the reply was not a valid JSON object ({e})"]
            continue
        clean, problems = validate(d)
        if not problems:
            clean.update(model=model, key=key, version=DESIGN_VERSION)
            os.makedirs(_cache_dir(), exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                json.dump({**{k: v for k, v in clean.items() if k not in ("version",)}}, f, indent=1, ensure_ascii=False)
            return clean
    raise PropDesignError(f"prop {what!r}: the agent's design is unusable after a repair round:\n  " + "\n  ".join(problems[:12]), problems)


RUNTIME_HINT = """Your code passed the validator but CRASHED when Blender ran it. Typical causes: bm.faces.new with fewer than 3 different vertices or a face that already exists, an index past the end of a list, bmesh data used after bm.free() or after bm.to_mesh(), a wrong argument type or count for a bmesh.ops call, an attribute that does not exist.
Find the line the crash names, fix the cause (do not hide it) and keep everything else: same prop, same proportions, same anchor names, same stand_anchor."""


def find_cached(code):
    """(path, design) of the cache entry whose builder code is exactly `code`, or None."""
    d = _cache_dir()
    if not os.path.isdir(d):
        return None
    for fn in sorted(os.listdir(d)):
        if fn.endswith(".json"):
            path = os.path.join(d, fn)
            try:
                with open(path, encoding="utf-8") as f:
                    raw = json.load(f)
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(raw, dict) and raw.get("code") == code:
                return path, raw
    return None


def repair_runtime(dsg, error, call=None):
    """The builder passed the validator but crashed in Blender: ask the agent for a corrected design of the SAME prop (validated, and written over the broken cache entry).
    Raises agent.AgentError when nobody answers, PropDesignError when the corrected design is unusable or changes the stand anchor."""
    call = call or agent.call
    code = dsg.get("code", "")
    problems = [f"Blender error: {str(error)[:900]}"]
    m = re.search(r"at line (\d+)", str(error))
    if m:
        lines = code.splitlines()
        ln = int(m.group(1))
        if 1 <= ln <= len(lines):
            problems.append(f"line {ln} of your code is: {lines[ln - 1].strip()[:200]}")
    problems.append(RUNTIME_HINT)
    prev = json.dumps({k: dsg[k] for k in ("name", "height_m", "length_m", "footprint_r", "code", "anchors_doc", "stand_anchor", "slope", "movable") if k in dsg}, ensure_ascii=False)
    user = _user(dsg.get("name") or "prop", "", None) + "\n\n" + REPAIR.format(problems="\n".join(f"- {p}" for p in problems), previous=prev[:18000])
    res = call(SYSTEM, user, json_mode=True, max_tokens=MAX_TOKENS)
    try:
        d, model = _reply_json(res)
    except (ValueError, json.JSONDecodeError) as e:
        raise PropDesignError(f"prop {dsg.get('name')!r}: the runtime repair was not a valid JSON object ({e})")
    clean, bad = validate(d)
    if not bad and dsg.get("stand_anchor") and clean.get("stand_anchor") != dsg["stand_anchor"]:
        bad = [f"stand_anchor must stay {dsg['stand_anchor']!r}"]
    if bad:
        raise PropDesignError(f"prop {dsg.get('name')!r}: the runtime repair is unusable:\n  " + "\n  ".join(bad[:10]), bad)
    key = dsg.get("key") or key_of(dsg.get("name"))
    clean.update(model=model, key=key, version=DESIGN_VERSION)
    os.makedirs(_cache_dir(), exist_ok=True)
    with open(os.path.join(_cache_dir(), key + ".json"), "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in clean.items() if k != "version"}, f, indent=1, ensure_ascii=False)
    return clean


def to_prop_spec(dsg, pid, pos, rot_z=0.0):
    """Shot-list prop entry for a design (props.place builds it with propgen.build)."""
    spec = {"id": pid, "build": {"code": dsg["code"]}, "pos": list(pos), "rot_z": rot_z}
    if "height_m" in dsg:
        spec["height"] = dsg["height_m"]
    if "length_m" in dsg:
        spec["length"] = dsg["length_m"]
    if not ("height" in spec or "length" in spec):
        raise ValueError(f"design {dsg.get('name')!r} has neither height_m nor length_m")
    return spec


def catalog_fallback(what):
    """Best CC0 catalogue match for `what` as {"asset": {"kit", "n"}, "label"}, or None when the catalogue has nothing (LookupError). Other errors (no network for the catalogue) propagate."""
    import props
    try:
        it = props.find(what)[0]
    except LookupError:
        return None
    return {"asset": {"kit": it["kit"], "n": it["n"]}, "label": f"{it['kit']}/{it['n']}"}


if __name__ == "__main__":                       # python story/prop_design.py "ship with a mast"   (a one-shot design, prints the JSON without the code)
    import time
    t0 = time.time()
    d = design(" ".join(sys.argv[1:]) or "cooking cauldron")
    print(f"designed in {time.time() - t0:.0f}s by {d['model'] or 'cache'}: {json.dumps({k: v for k, v in d.items() if k != 'code'}, indent=1)}\n{len(d['code'].splitlines())} lines of code")
