"""On-demand props: any object in a shot list is found (or generated), fetched, fitted and placed. Hard-fails on no match.
Library: CC0 mirror of Kenney/Quaternius/Poly Haven models (assets/props/catalog.json, built by tools_build_catalog.py).
Spec (shot-list top level):  "props": [{"id":"car1","find":"sedan","pos":[x,y,z],"rot_z":deg,"height":1.5,"length":4.5,
   "drive":{"path":[[x,y],...],"speed":8.0,"t0":0}}, {"find":"road straight","row":{"from":[x,y],"to":[x,y]}},
   {"glb":"path/to.glb",...}, {"gen":"prompt"}, {"build":{"code":"<bpy builder source>","anchors":{...}},"height":0.9|"length":12,"width":..,"seed":n}]
   (gen = GPU image-to-3D job output, referenced by manifest name; build = agent-authored builder run by scenes/propgen.py, already scaled to height/length/width,
   its named anchors land on the placed object as the JSON custom property "anchors": {name: [x,y,z]} in metres from the footprint centre on the ground, rot_z not applied)"""
import json, math, os, re, sys, urllib.error, urllib.parse, urllib.request, zlib
try:
    from mathutils import Vector      # only inside Blender; catalog search (find) also works in plain python for the story compiler
except ImportError:
    Vector = None

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.environ.get("PROPS_CACHE", os.path.join(HERE, "..", "props_cache"))   # outside assets/ (not licence-tracked: remote CC0 mirror)
CAT = os.path.join(CACHE, "catalog.json")
REPOS = ["opengameart-kenney-3d-art", "opengameart-quaternius-3d-art", "polyhaven-models-vehicles-and-transport"]   # zuujis-cc0 CC0 mirrors
SYN = {"house": "building", "home": "building", "car": "sedan", "vehicle": "sedan", "lorry": "truck", "street": "road",
       "tree": "tree", "bike": "motorcycle", "shop": "commercial", "skyscraper": "building", "pavement": "sidewalk"}
PREFER = ("glb format", "glb")

def _tok(s):
    return [t for t in re.split(r"[^a-z0-9]+", s.lower()) if t]

_cat = None
def _build_catalog():
    """Index model files from the CC0 mirror repos with tree-only clones (no blobs downloaded)."""
    import subprocess, tempfile
    out = {"repos": {}, "items": []}
    for r in REPOS:
        d = tempfile.mkdtemp(prefix="cat_")
        subprocess.run(["git", "clone", "-q", "--depth", "1", "--filter=blob:none", "--no-checkout",
                        f"https://github.com/zuujis-cc0/{r}", d], check=True)
        files = subprocess.run(["git", "-C", d, "ls-tree", "-r", "--name-only", "HEAD"], check=True, capture_output=True, text=True).stdout.splitlines()
        out["repos"][r] = subprocess.run(["git", "-C", d, "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
        for f in files:
            if f.lower().endswith((".glb", ".gltf")) and not any(x in f for x in ("/2k/", "/4k/", "/8k/")):
                p = f.split("/")
                out["items"].append({"r": r, "p": f, "kit": p[0], "n": os.path.splitext(p[-1])[0]})
    if len(out["items"]) < 1000:
        raise RuntimeError(f"prop catalog suspiciously small ({len(out['items'])})")
    os.makedirs(CACHE, exist_ok=True)
    json.dump(out, open(CAT, "w"), separators=(",", ":"))

def catalog():
    global _cat
    if _cat is None:
        if not os.path.exists(CAT):
            _build_catalog()
        _cat = json.load(open(CAT))
    return _cat

def find(query, k=1):
    q = [SYN.get(t, t) for t in _tok(query)]
    if not q:
        raise ValueError("empty prop query")
    scored = []
    for it in catalog()["items"]:
        name, kit = _tok(it["n"]), _tok(it["kit"])
        s = 0.0
        for t in q:
            if t in name: s += 3
            elif any(n.startswith(t) for n in name): s += 2
            if t in kit: s += 1
        if s <= 0 or not all(t in name or t in kit or any(n.startswith(t) for n in name) for t in q if len(t) > 2):
            continue
        s += 0.5 * it["p"].lower().endswith(".glb") - 0.01 * len(it["n"])
        scored.append((s, it))
    if not scored:
        raise LookupError(f"no library match for {query!r}; ask the generator: {{\"gen\": \"{query}\"}}")
    scored.sort(key=lambda x: -x[0])
    return [it for _, it in scored[:k]]

def exact(kit, name):
    """One catalog item by kit + file stem (used by the story compiler, which has already chosen a concrete asset)."""
    for it in catalog()["items"]:
        if it["kit"] == kit and it["n"] == name:
            return it
    raise LookupError(f"catalog has no {kit}/{name}")

def _get(urls, dst):
    """Download from the first mirror that answers (retries with backoff and jitter; netget.py); hard-fails only when every mirror failed."""
    import netget
    netget.get(urls, dst)

def _mirrors(it, rel):
    repo, sha = it["r"], catalog()["repos"][it["r"]]
    q = urllib.parse.quote(rel)
    return [f"https://raw.githubusercontent.com/zuujis-cc0/{repo}/{sha}/{q}", f"https://cdn.jsdelivr.net/gh/zuujis-cc0/{repo}@{sha}/{q}"]

# Textures that only refine a surface (normal / roughness / metal / occlusion / emissive maps). A kit that lists one it never shipped (a 404 on every mirror) must not
# stop a render: the surface simply renders without that map (stripped in _import). Geometry, buffers and colour textures are never skipped.
_OPTIONAL_MAPS = ("normal", "rough", "metal", "occlusion", "_orm", "emissive")

def _get_texture(it, rel, dst):
    try:
        _get(_mirrors(it, rel), dst)
    except RuntimeError as e:
        m = re.search(r"\((\d+) mirror\(s\), (\d+) without the file\)", str(e))
        gone = bool(m) and m.group(1) == m.group(2)
        if gone and any(k in rel.lower() for k in _OPTIONAL_MAPS):
            print(f"ASSET TEXTURE MISSING (optional map, rendered without it): {it['kit']}/{it['n']} -> {rel}", flush=True)
            return
        raise

def fetch(it):
    dst = os.path.join(CACHE, it["r"], it["p"])
    _get(_mirrors(it, it["p"]), dst)
    if dst.lower().endswith(".gltf"):
        g = json.load(open(dst))
        d = os.path.dirname(it["p"])
        for ref in [b["uri"] for b in g.get("buffers", [])]:
            if not ref.startswith("data:"):
                _get(_mirrors(it, d + "/" + ref), os.path.join(CACHE, it["r"], d, ref))
        for ref in [i["uri"] for i in g.get("images", []) if "uri" in i]:
            if not ref.startswith("data:"):
                _get_texture(it, d + "/" + ref, os.path.join(CACHE, it["r"], d, ref))
    if dst.lower().endswith(".glb"):         # Kenney GLBs reference external textures (Textures/colormap.png)
        import struct
        raw = open(dst, "rb").read(); n = struct.unpack("<I", raw[12:16])[0]
        g = json.loads(raw[20:20 + n]); d = os.path.dirname(it["p"])
        for im in g.get("images", []):
            if "uri" in im and not im["uri"].startswith("data:"):
                _get(_mirrors(it, d + "/" + urllib.parse.unquote(im["uri"])), os.path.join(CACHE, it["r"], d, urllib.parse.unquote(im["uri"])))
    if os.path.getsize(dst) < 200:
        raise RuntimeError(f"{dst} too small")
    return dst

def _bounds(objs):
    pts = [o.matrix_world @ Vector(c) for o in objs for c in o.bound_box]
    return (Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts))),
            Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts))))

def _import(bpy, path):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    new = [o for o in bpy.data.objects if o not in before]
    if not any(o.type == "MESH" for o in new):
        raise RuntimeError(f"{path}: no mesh")
    for o in new:                                           # optional maps the kit never shipped: drop their image nodes instead of rendering a magenta placeholder
        for slot in getattr(o, "material_slots", []):
            mt = slot.material
            if mt is not None and mt.use_nodes:
                gone = [n for n in mt.node_tree.nodes if n.type == "TEX_IMAGE" and n.image is not None and not n.image.packed_file
                        and not os.path.exists(bpy.path.abspath(n.image.filepath))]
                for n in gone:
                    mt.node_tree.nodes.remove(n)
    for o in [o for o in new if o.type == "LIGHT" or o.type == "CAMERA"]:
        bpy.data.objects.remove(o, do_unlink=True)
    new = [o for o in new if o.name in bpy.data.objects]
    top = bpy.data.objects.new("prop", None)
    bpy.context.scene.collection.objects.link(top)
    for o in new:
        if o.parent is None:
            o.parent = top
    bpy.context.view_layer.update()
    return top, new

def place(bpy, spec, fps, n_frames, gen_dir=None, ground=None):
    built = spec.get("build")
    if built is not None:
        import propgen
        if not isinstance(built, dict) or not isinstance(built.get("code"), str):
            raise ValueError(f"prop {spec.get('id')!r}: \"build\" needs {{\"code\": <bpy builder source>}}")
        seed = int(spec["seed"]) if "seed" in spec else zlib.crc32(str(spec.get("id", built["code"][:60])).encode())
        label = "build:" + propgen.cache_key(built["code"], spec.get("height"), spec.get("length"), spec.get("width"))[:10]
    elif "glb" in spec:
        path = spec["glb"]; label = path
    elif "gen" in spec:
        path = os.path.join(gen_dir or "gen/props", spec["gen"].replace(" ", "_") + ".glb")
        if not os.path.exists(path):
            raise FileNotFoundError(f"generated prop {spec['gen']!r} not available ({path}): run the asset3d GPU job with args "
                                    f'{{"prompts": [{spec["gen"]!r}]}}, add its release/asset_N.glb under that exact prompt in gen/props.json, then run fetch_gen.py')
        label = path
    elif "asset" in spec:
        it = exact(spec["asset"]["kit"], spec["asset"]["n"]); path = fetch(it); label = f"{it['kit']}/{it['n']}"
    else:
        it = find(spec["find"])[0]; path = fetch(it); label = f"{it['kit']}/{it['n']}"
    anchors = None
    fb_reason = None
    if built is not None:
        before = set(bpy.data.objects)
        try:
            top, anchors, _rep = propgen.build(bpy, built["code"], height=spec.get("height"), length=spec.get("length"), width=spec.get("width"), seed=seed,
                                               anchors=built.get("anchors"))
            objs = list(top.children_recursive)
        except Exception as e:
            fb = spec.get("fallback")
            if not fb:
                raise
            for o in [o for o in bpy.data.objects if o not in before]:       # what the failed builder left behind
                bpy.data.objects.remove(o, do_unlink=True)
            fb_reason = f"{type(e).__name__}: {str(e)[:300]}"
            print(f"PROP FALLBACK {spec.get('id')!r}: the designed builder failed ({fb_reason}); using catalogue model {fb['asset']['kit']}/{fb['asset']['n']}", flush=True)
            built = None
            it = exact(fb["asset"]["kit"], fb["asset"]["n"]); path = fetch(it); label = f"{it['kit']}/{it['n']}"
            top, objs = _import(bpy, path)
            anchors = None
    else:
        top, objs = _import(bpy, path)
    meshes = [o for o in objs if o.type == "MESH"]
    lo, hi = _bounds(meshes); size = hi - lo
    k = 1.0
    if built is not None:                         # propgen has already scaled it to height / length / width; only a footprint cap may still shrink it
        if "max_w" in spec:
            k = min(1.0, spec["max_w"] / max(size.x, size.y, 1e-6))
    elif "height" in spec:
        k = spec["height"] / max(size.z, 1e-6)
        if "max_w" in spec:                       # a flat, wide model (fire ring, fountain) must not become a monster when scaled to its height
            k = min(k, spec["max_w"] / max(size.x, size.y, 1e-6))
    elif "length" in spec: k = spec["length"] / max(size.x, size.y, 1e-6)
    elif "scale" in spec: k = spec["scale"]
    top.scale = (k, k, k)
    bpy.context.view_layer.update()
    lo, hi = _bounds(meshes)
    c = (lo + hi) / 2
    for o in objs:
        pass
    px, py, pz = (list(spec.get("pos", [0, 0, 0])) + [None])[:3] if len(spec.get("pos", [0, 0, 0])) < 3 else spec["pos"]
    if pz is None:
        pz = float(ground(px, py)) if ground else 0.0       # terrain: sit on the ground under the footprint centre
    top.location = Vector((px - c.x, py - c.y, pz - lo.z))   # centre on xy, sit on ground
    top.rotation_euler = (0, 0, math.radians(spec.get("rot_z", 0)))
    # rotate about the footprint centre rather than the origin
    top.location = Vector((px, py, pz)) - top.rotation_euler.to_matrix() @ Vector((c.x, c.y, lo.z))
    top["label"] = label
    if fb_reason:
        top["fallback_reason"] = fb_reason
    top["z_expect"] = pz
    if anchors is not None:                       # metres from the footprint centre on the ground, before rot_z (the story compiler rotates them by rot_z)
        top["anchors"] = json.dumps({n: [round(k * v, 5) for v in p_] for n, p_ in anchors.items()})
    top.name = spec.get("id", label)
    import sanity
    bpy.context.view_layer.update()
    sanity.ground_snap(bpy, top, pz, snap="drive" not in spec)   # auto-fix floating/sunk props, hard-fail if unfixable
    if "drive" in spec:
        _drive(bpy, top, objs, spec["drive"], fps, n_frames, (c.x, c.y, lo.z), k, pz)
    return top

def _drive(bpy, top, objs, d, fps, n_frames, off, k, z0=0.0):
    pts = [Vector((p[0], p[1], 0)) for p in d["path"]]
    seglen = [(pts[i + 1] - pts[i]).length for i in range(len(pts) - 1)]
    total = sum(seglen)
    if total <= 0: raise ValueError("drive path has zero length")
    sp, t0 = d.get("speed", 8.0), d.get("t0", 0.0)
    fwd = d.get("fwd_axis", "-Y")      # model's nose direction before rotation (Kenney cars face +Z/-Y in Blender)
    base_yaw = {"+X": 0, "+Y": -90, "-X": 180, "-Y": 90}[fwd]
    wheels = [o for o in objs if "wheel" in o.name.lower()]
    for f in range(1, n_frames + 1):
        dist = max(0.0, (f - 1) / fps - t0) * sp
        dist = min(dist, total)
        acc, i = 0.0, 0
        while i < len(seglen) - 1 and acc + seglen[i] < dist:
            acc += seglen[i]; i += 1
        u = (dist - acc) / max(seglen[i], 1e-9)
        p = pts[i].lerp(pts[i + 1], min(u, 1.0))
        dirv = (pts[i + 1] - pts[i]).normalized()
        yaw = math.atan2(dirv.y, dirv.x) + math.radians(base_yaw + 0)
        top.rotation_euler = (0, 0, yaw)
        top.location = Vector((p.x, p.y, z0)) - top.rotation_euler.to_matrix() @ Vector(off)
        top.keyframe_insert("location", frame=f); top.keyframe_insert("rotation_euler", frame=f)
        for w in wheels:
            w.rotation_mode = "XYZ"
            w.rotation_euler.x = dist / max(0.15, 0.3 * k) * -1
            w.keyframe_insert("rotation_euler", frame=f)

def row(bpy, spec, fps, n_frames, ground=None):
    """Repeat a tile along a line (roads, fences, sidewalks)."""
    a, b = Vector(spec["row"]["from"] + [0] * (3 - len(spec["row"]["from"]))), Vector(spec["row"]["to"] + [0] * (3 - len(spec["row"]["to"])))
    it = find(spec["find"])[0]; path = fetch(it)
    top0, objs0 = _import(bpy, path)
    lo, hi = _bounds([o for o in objs0 if o.type == "MESH"]); tile = max((hi - lo).x, (hi - lo).y) * spec.get("scale", 1.0)
    for o in [top0] + objs0:
        bpy.data.objects.remove(o, do_unlink=True)
    n = max(1, int(round((b - a).length / tile)))
    out = []
    d = (b - a).normalized()
    for i in range(n):
        s = dict(spec); s.pop("row"); s["pos"] = list(a + d * (tile * (i + 0.5))); s["rot_z"] = math.degrees(math.atan2(d.y, d.x)) + spec.get("rot_z", 0)
        s["id"] = f"{spec.get('id', 'row')}_{i}"
        if "scale" not in s: s["scale"] = 1.0
        out.append(place(bpy, s, fps, n_frames, ground=ground))
    return out

def apply(bpy, spec, fps, n_frames, ground=None):
    made, reg = [], []
    for p in spec.get("props", []):
        got = row(bpy, p, fps, n_frames, ground) if "row" in p else [place(bpy, p, fps, n_frames, ground=ground)]
        made += got
        for o in got:
            reg.append({"id": o.name, "group": p.get("id", o.name), "moving": "drive" in p, "soft": bool(p.get("soft")),
                        "z": float(o.get("z_expect", 0.0))})
    bpy.context.scene["props_reg"] = json.dumps(reg)
    return made
