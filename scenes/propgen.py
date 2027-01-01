"""Agent-authored props: a model writes a short Blender-Python BUILDER (bpy / bmesh primitives), this module checks it, runs it in a fenced namespace,
and turns what it made into one normalised prop (centred on its footprint, standing on z=0, in real metres, with named anchors).

    check(code)  -> list[str]      pure python (no bpy): AST allowlist. [] means the code may run.
    build(bpy, code, height=None, length=None, width=None, seed=0, anchors=None) -> (top, anchors, report)     (needs Blender)
    cache_key(code, height, length, width) -> str

THE CODE CONTRACT (what the agent is told, see story/prop_design.py)
    * allowed imports: bpy, bmesh, math, mathutils, random (plain `import x`, no aliases).  `bpy` may only be used as bpy.ops.<mesh|object|transform|curve>.*,
      bpy.data.<meshes|materials|objects|collections|curves|textures|node_groups>, bpy.context.<scene|view_layer|collection|object|active_object|selected_objects>.
    * helpers already in scope: mat(name, rgb, rough=0.7, metal=0.0, emit=None) -> material;  rng (random.Random seeded per prop);  math, mathutils, bmesh, random, bpy.
    * set RESULT = [objects] (the mesh/curve objects that make the prop).  If RESULT is missing, every object the code created is used.
    * optionally set ANCHORS = {"mast_base": (x, y, z), ...}: named points in the code's own units. +Z is up, the front (bow, nose, door) points to -Y.
    * no files, no network, no loops that wait (`while`), no try/except (errors must surface), no classes, no dunder / underscore attribute access.
Everything here hard-fails with the real error text: the CALLER decides what the backup is (catalogue asset, primitive, another design round).
Anchors returned by build() are in final metres relative to `top`'s origin, which is the footprint centre on the ground."""
import ast, hashlib, json, math, re

MAX_CHARS, MAX_LINES = 16000, 400
MAX_FACES, MAX_OBJECTS = 60000, 80
TIME_LIMIT = 20.0
VERSION = "propgen-1"

ALLOWED_IMPORTS = {"bpy", "bmesh", "math", "mathutils", "random"}
FROM_OK = {"math", "random", "mathutils", "bmesh"}                 # `from bpy import ...` would dodge the bpy fence
BANNED_NAMES = {"exec", "eval", "compile", "open", "input", "__import__", "globals", "locals", "vars", "getattr", "setattr", "delattr", "breakpoint",
                "exit", "quit", "help", "memoryview", "type"}
BANNED_ATTRS = {"format", "format_map",                              # "{0.__class__}".format(x) reaches dunders through a string
                "gi_frame", "gi_code", "gi_yieldfrom", "cr_frame", "cr_code", "ag_frame", "ag_code", "f_globals", "f_locals", "f_back", "f_builtins",
                "f_code", "tb_frame", "tb_next", "func_globals", "mro", "exec", "eval", "compile",
                "filepath", "load", "write", "read", "save", "open", "system", "popen", "execute"}
BPY_TOP = {"ops", "data", "context"}
OPS_OK = {"mesh", "object", "transform", "curve"}
OPS_BAD_WORDS = ("delete", "bake", "render", "export", "import", "save", "load", "open", "quit", "wm", "script", "file", "image", "sequencer")
DATA_OK = {"meshes", "materials", "objects", "collections", "curves", "textures", "node_groups"}
CTX_OK = {"scene", "view_layer", "collection", "object", "active_object", "selected_objects"}
# keyword arguments that make a primitive explode: constant values above these are refused (non-constant values are caught by the face budget after the run)
KW_CAPS = {"segments": 128, "ring_count": 64, "vertices": 128, "u_segments": 128, "v_segments": 128, "subdivisions": 4, "number_cuts": 8, "cuts": 8,
           "levels": 3, "render_levels": 3, "resolution": 64, "resolution_u": 32, "resolution_v": 32, "count": 200, "radial_segments": 128}
MAX_INT = 2_000_000
SAFE_BUILTINS = ("abs all any bool dict divmod enumerate filter float int isinstance iter len list map max min next pow print range repr reversed round "
                 "set slice sorted str sum tuple zip chr ord hash callable hasattr bytes frozenset complex format "
                 "Exception ValueError TypeError RuntimeError KeyError IndexError StopIteration ZeroDivisionError AttributeError ArithmeticError "
                 "True False None").split()


# ------------------------------------------------------------------------------------------------------------ check (pure python)
def _dotted(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr); node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


def check(code):
    """All reasons the code may not run (empty list = allowed). Never raises on bad input."""
    if not isinstance(code, str) or not code.strip():
        return ["code is empty"]
    out = []
    if len(code) > MAX_CHARS:
        out.append(f"code is {len(code)} characters (max {MAX_CHARS}); build a simpler prop")
    n_lines = code.count("\n") + 1
    if n_lines > MAX_LINES:
        out.append(f"code is {n_lines} lines (max {MAX_LINES}); build a simpler prop")
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return out + [f"syntax error on line {e.lineno}: {e.msg}"]
    parent = {}
    for p in ast.walk(tree):
        for c in ast.iter_child_nodes(p):
            parent[c] = p

    def bad(node, msg):
        out.append(f"line {getattr(node, 'lineno', '?')}: {msg}")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name not in ALLOWED_IMPORTS:
                    bad(node, f"import {a.name!r} is not allowed (only {sorted(ALLOWED_IMPORTS)})")
                elif a.asname and a.asname != a.name:
                    bad(node, f"`import {a.name} as {a.asname}` is not allowed: use the plain name")
        elif isinstance(node, ast.ImportFrom):
            if node.level or node.module not in FROM_OK:
                bad(node, f"`from {'.' * node.level}{node.module} import ...` is not allowed (only from {sorted(FROM_OK)}; use `import bpy` and bpy.ops/bpy.data)")
            else:
                for a in node.names:
                    if a.name == "*" or a.name.startswith("_") or (a.asname and a.asname != a.name):
                        bad(node, f"import of {a.name!r} (alias {a.asname!r}) is not allowed")
        elif isinstance(node, ast.Name):
            if node.id in BANNED_NAMES or node.id.startswith("__"):
                bad(node, f"name {node.id!r} is not allowed")
            if node.id == "bpy":
                if isinstance(node.ctx, (ast.Store, ast.Del)):
                    bad(node, "`bpy` must not be reassigned")
                elif not (isinstance(parent.get(node), ast.Attribute) and parent[node].value is node):
                    bad(node, "`bpy` may only be used as bpy.ops / bpy.data / bpy.context (no aliases)")
        elif isinstance(node, ast.Attribute):
            a = node.attr
            if a.startswith("_"):
                bad(node, f"attribute {a!r}: names starting with an underscore are not allowed")
            if a in BANNED_ATTRS:
                bad(node, f"attribute .{a} is not allowed" + (" (use an f-string instead of .format)" if a.startswith("format") else ""))
            d = _dotted(node)
            if isinstance(node.value, ast.Name) and node.value.id == "bpy":
                if a not in BPY_TOP:
                    bad(node, f"bpy.{a} is not allowed (only {sorted(BPY_TOP)})")
                else:                                              # bpy.ops / bpy.data / bpy.context must be followed by a member: no aliasing of the whole namespace
                    up = parent.get(node)
                    if not (isinstance(up, ast.Attribute) and up.value is node):
                        bad(node, f"bpy.{a} must be used directly (bpy.{a}.<name>), not stored or passed around")
            if d and d.startswith("bpy."):
                p = d.split(".")
                if p[1] == "ops" and len(p) >= 3 and p[2] not in OPS_OK:
                    bad(node, f"bpy.ops.{p[2]} is not allowed (only {sorted(OPS_OK)})")
                if p[1] == "ops" and len(p) >= 4:
                    w = p[3].lower()
                    if any(x in w for x in OPS_BAD_WORDS):
                        bad(node, f"bpy.ops.{p[2]}.{p[3]} is not allowed")
                if p[1] == "data" and len(p) >= 3 and p[2] not in DATA_OK:
                    bad(node, f"bpy.data.{p[2]} is not allowed (only {sorted(DATA_OK)})")
                if p[1] == "context" and len(p) >= 3 and p[2] not in CTX_OK:
                    bad(node, f"bpy.context.{p[2]} is not allowed (only {sorted(CTX_OK)})")
        elif isinstance(node, ast.Constant):
            if isinstance(node.value, str) and "__" in node.value:
                bad(node, "string containing a double underscore is not allowed")
            if isinstance(node.value, (int, float)) and not isinstance(node.value, bool) and abs(node.value) > MAX_INT:
                bad(node, f"number {node.value} is too large (limit {MAX_INT})")
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            if isinstance(node.right, ast.Constant) and isinstance(node.right.value, (int, float)) and node.right.value > 16:
                bad(node, "exponent above 16 is not allowed")
        elif isinstance(node, ast.Call):
            for kw in node.keywords:
                cap = KW_CAPS.get(kw.arg or "")
                if cap is not None and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, (int, float)) and kw.value.value > cap:
                    bad(node, f"{kw.arg}={kw.value.value} is too high (max {cap}): low-poly props only")
        elif isinstance(node, ast.While):
            bad(node, "`while` loops are not allowed (use `for ... in range(n)`)")
        elif isinstance(node, ast.Try):
            bad(node, "try/except is not allowed: errors must surface")
        elif isinstance(node, ast.ClassDef):
            bad(node, "classes are not allowed")
        elif isinstance(node, (ast.Yield, ast.YieldFrom, ast.Await, ast.AsyncFunctionDef, ast.AsyncFor, ast.AsyncWith)):
            bad(node, "generators / async code are not allowed")
        elif isinstance(node, (ast.FunctionDef, ast.Lambda)):
            args = node.args
            for arg in args.posonlyargs + args.args + args.kwonlyargs + ([args.vararg] if args.vararg else []) + ([args.kwarg] if args.kwarg else []):
                if arg.arg.startswith("__"):
                    bad(node, f"argument name {arg.arg!r} is not allowed")
            if isinstance(node, ast.FunctionDef) and node.name.startswith("__"):
                bad(node, f"function name {node.name!r} is not allowed")
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            bad(node, "global / nonlocal are not allowed")
    seen, uniq = set(), []
    for m in out:
        if m not in seen:
            seen.add(m); uniq.append(m)
    return uniq


def cache_key(code, height=None, length=None, width=None):
    blob = json.dumps([VERSION, code, height, length, width], sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()


# ------------------------------------------------------------------------------------------------------------ run (fenced exec)
class _Timeout(Exception):
    pass


class _time_limit:
    """SIGALRM guard for python code that spins. (A single long bpy operator cannot be interrupted: KW_CAPS keeps those small.) Hard-fails where it cannot be enforced."""
    def __init__(self, seconds):
        self.s = seconds

    def __enter__(self):
        import signal, threading
        if threading.current_thread() is not threading.main_thread() or not hasattr(signal, "setitimer"):
            raise RuntimeError("propgen: the time limit for prop code cannot be enforced here (needs the main thread and SIGALRM)")

        def on_alarm(signum, frame):
            raise _Timeout(f"prop code ran longer than {self.s:g} s")
        self.old = signal.signal(signal.SIGALRM, on_alarm)
        signal.setitimer(signal.ITIMER_REAL, self.s)

    def __exit__(self, *a):
        import signal
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, self.old)
        return False


def _parse_rgb(c):
    if isinstance(c, str):
        h = c.lstrip("#")
        if not re.fullmatch(r"[0-9a-fA-F]{6}", h):
            raise ValueError(f"colour {c!r}: use (r,g,b) floats 0-1 or '#rrggbb'")
        c = tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    c = tuple(float(v) for v in c)
    if len(c) not in (3, 4) or not all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in c):
        raise ValueError(f"colour {c!r}: need 3 or 4 floats between 0 and 1")
    return c[:3]


def _make_mat_helper(bpy):
    made = {}

    def mat(name, rgb, rough=0.7, metal=0.0, emit=None):
        key = (name, tuple(_parse_rgb(rgb)), float(rough), float(metal), tuple(emit) if emit is not None and not isinstance(emit, str) else emit)
        if key in made:
            return made[key]
        r, g, b = _parse_rgb(rgb)
        m = bpy.data.materials.new(str(name))
        m.use_nodes = True
        bsdf = m.node_tree.nodes["Principled BSDF"]
        bsdf.inputs["Base Color"].default_value = (r, g, b, 1.0)
        bsdf.inputs["Roughness"].default_value = min(1.0, max(0.0, float(rough)))
        bsdf.inputs["Metallic"].default_value = min(1.0, max(0.0, float(metal)))
        if emit is not None:
            e = tuple(emit) if not isinstance(emit, str) else emit
            if isinstance(e, tuple) and len(e) == 4:
                er, eg, eb = _parse_rgb(e[:3]); strength = float(e[3])
            elif isinstance(e, tuple) and len(e) == 3:
                er, eg, eb = _parse_rgb(e); strength = 1.0
            else:
                er, eg, eb = _parse_rgb(e); strength = 1.0
            bsdf.inputs["Emission Color"].default_value = (er, eg, eb, 1.0)
            bsdf.inputs["Emission Strength"].default_value = strength
        m.diffuse_color = (r, g, b, 1.0)
        made[key] = m
        return m
    return mat


def lookup(seq):
    """bmesh sequences must have their lookup table rebuilt before an element is fetched by index: the classic bmesh mistake is made impossible."""
    seq.ensure_lookup_table()
    return seq


class _Lookup(ast.NodeTransformer):
    """bm.verts[i] / bm.faces[i] / bm.edges[i]  ->  lookup(bm.verts)[i]   (and  bm.verts.ensure_lookup_table()[i]  -> lookup(bm.verts)[i])."""
    def visit_Subscript(self, node):
        self.generic_visit(node)
        v = node.value
        if isinstance(node.ctx, ast.Load):
            if isinstance(v, ast.Attribute) and v.attr in ("verts", "faces", "edges"):
                node.value = ast.Call(func=ast.Name(id="lookup", ctx=ast.Load()), args=[v], keywords=[])
            elif isinstance(v, ast.Call) and isinstance(v.func, ast.Attribute) and v.func.attr == "ensure_lookup_table" and not v.args:
                node.value = ast.Call(func=ast.Name(id="lookup", ctx=ast.Load()), args=[v.func.value], keywords=[])
        return node


def _line_of(exc):
    import traceback
    ln = None
    for fr in traceback.extract_tb(exc.__traceback__):
        if fr.filename == "<prop>":
            ln = fr.lineno
    return ln


def _run(code, modules, extras, seed):
    """Run checked `code` with restricted builtins and imports. `modules` maps the allowed import names to module objects. Returns the namespace."""
    import random as _random
    import builtins as _b

    def safe_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level or name not in modules:
            raise ImportError(f"import {name!r} is not allowed")
        return modules[name]
    bi = {k: getattr(_b, k) for k in SAFE_BUILTINS if hasattr(_b, k)}
    bi["__import__"] = safe_import
    ns = {"__builtins__": bi, "__name__": "prop"}
    ns.update(modules)
    ns.update(extras)
    ns["lookup"] = lookup
    _random.seed(seed)
    tree = ast.fix_missing_locations(_Lookup().visit(ast.parse(code)))
    try:
        with _time_limit(TIME_LIMIT):
            exec(compile(tree, "<prop>", "exec"), ns)
    except Exception as e:
        ln = _line_of(e)
        raise RuntimeError(f"prop code failed{f' at line {ln}' if ln else ''}: {type(e).__name__}: {e}") from e
    return ns


def _num3(name, v):
    try:
        t = tuple(float(x) for x in v)
    except (TypeError, ValueError):
        raise RuntimeError(f"ANCHORS[{name!r}] must be three numbers (x, y, z), got {v!r}")
    if len(t) != 3 or not all(math.isfinite(x) for x in t):
        raise RuntimeError(f"ANCHORS[{name!r}] must be three finite numbers (x, y, z), got {v!r}")
    return t


def _clean_anchors(d, what):
    if d is None:
        return {}
    if not isinstance(d, dict):
        raise RuntimeError(f"{what} must be a dict name -> (x, y, z), got {type(d).__name__}")
    out = {}
    for k, v in d.items():
        if not isinstance(k, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,40}", k):
            raise RuntimeError(f"{what}: anchor name {k!r} must be lower_snake_case")
        out[k] = _num3(k, v)
    return out


# ------------------------------------------------------------------------------------------------------------ build (Blender)
def build(bpy, code, height=None, length=None, width=None, seed=0, anchors=None):
    """Run the agent's builder code and return (top, anchors, report).
    top      empty object "prop" (scale 1, at the origin) parenting everything; geometry is baked normalised: footprint centred on x/y = 0, lowest point z = 0, real metres.
    anchors  {name: (x, y, z)} in final metres relative to top's origin (footprint centre on the ground), unrotated.
    report   {faces, objects, bbox, scale, notes, source_bbox}.
    height / length (longest horizontal side) / width (shorter horizontal side): the LARGEST requested value decides the scale; none given -> scale 1."""
    problems = check(code)
    if problems:
        raise RuntimeError("prop code rejected:\n  " + "\n  ".join(problems))
    import bmesh as _bmesh, mathutils as _mu, random as _random
    Vector, Matrix = _mu.Vector, _mu.Matrix
    pre = set(bpy.data.objects)
    pre_names = {o.name for o in pre}
    modules = {"bpy": bpy, "bmesh": _bmesh, "math": math, "mathutils": _mu, "random": _random}
    ns = _run(code, modules, {"mat": _make_mat_helper(bpy), "rng": _random.Random(seed)}, seed)

    gone = pre_names - {o.name for o in bpy.data.objects}
    if gone:
        raise RuntimeError(f"prop code deleted objects it did not create: {sorted(gone)[:5]}")
    created = [o for o in bpy.data.objects if o not in pre]
    res = ns.get("RESULT")
    if res is None:
        result = list(created)
    else:
        if not isinstance(res, (list, tuple)) or not res:
            raise RuntimeError("RESULT must be a non-empty list of objects")
        result = []
        for o in res:
            if not isinstance(o, bpy.types.Object):
                raise RuntimeError(f"RESULT must contain objects, found {type(o).__name__}")
            if o.name not in bpy.data.objects:
                raise RuntimeError(f"RESULT object {o.name!r} was removed again")
            result.append(o)
    if not result:
        raise RuntimeError("prop code created no objects")
    notes = []

    # everything that belongs to the prop = result objects and their descendants; helpers the code made and did not list are removed
    keep = set()
    stack = list(result)
    while stack:
        o = stack.pop()
        if o in keep:
            continue
        keep.add(o); stack.extend(o.children)
    for o in created:
        if o not in keep:
            bpy.data.objects.remove(o, do_unlink=True)
            notes.append(f"removed helper object {o.name!r} that was not in RESULT")
    keep = [o for o in keep if o.name in bpy.data.objects]
    for o in keep:
        if o.type not in ("MESH", "CURVE", "SURFACE", "FONT", "META", "EMPTY"):
            raise RuntimeError(f"object {o.name!r} is a {o.type}: props may contain only meshes, curves and empties")

    # bake modifiers and convert curves to plain meshes, so what is counted, measured and rendered is the same geometry
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    for o in list(keep):
        if o.type == "EMPTY":
            continue
        if o.type != "MESH" or len(o.modifiers):
            ev = o.evaluated_get(dg)
            me = bpy.data.meshes.new_from_object(ev, preserve_all_data_layers=True, depsgraph=dg)
            if o.type == "MESH":
                for m in list(o.modifiers):
                    o.modifiers.remove(m)
                o.data = me
            else:
                no = bpy.data.objects.new(o.name, me)
                for col in o.users_collection:
                    col.objects.link(no)
                no.parent = o.parent; no.matrix_basis = o.matrix_basis.copy()
                for ch in list(o.children):
                    ch.parent = no
                keep[keep.index(o)] = no
                for i, r in enumerate(result):
                    if r is o:
                        result[i] = no
                bpy.data.objects.remove(o, do_unlink=True)
                notes.append(f"converted {no.name!r} to a mesh")
    meshes = [o for o in keep if o.type == "MESH"]
    if not meshes:
        raise RuntimeError("prop has no mesh objects")
    if len(meshes) > MAX_OBJECTS:
        raise RuntimeError(f"prop has {len(meshes)} mesh objects (max {MAX_OBJECTS}); merge parts or simplify")
    faces = sum(len(o.data.polygons) for o in meshes)
    if faces > MAX_FACES:
        raise RuntimeError(f"prop has {faces} faces (max {MAX_FACES}); lower segment counts")
    if faces == 0:
        raise RuntimeError("prop meshes have no faces")

    neutral = None
    for o in meshes:
        slots = list(o.material_slots)
        if not slots or any(s.material is None for s in slots):
            if neutral is None:
                neutral = bpy.data.materials.get("prop_neutral") or bpy.data.materials.new("prop_neutral")
                neutral.use_nodes = True
                neutral.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.55, 0.52, 0.47, 1.0)
            if not slots:
                o.data.materials.append(neutral)
            else:
                for i, s in enumerate(slots):
                    if s.material is None:
                        o.data.materials[i] = neutral
            notes.append(f"{o.name!r} had no material: neutral grey added")

    # one parent for everything
    top = bpy.data.objects.new("prop", None)
    bpy.context.scene.collection.objects.link(top)
    keepset = set(keep)
    for o in keep:
        if o.parent is None or o.parent not in keepset:
            mw = o.matrix_world.copy()
            o.parent = top
            o.matrix_parent_inverse = Matrix.Identity(4)
            o.matrix_world = mw
    bpy.context.view_layer.update()

    def bounds():
        pts = [o.matrix_world @ Vector(c) for o in meshes for c in o.bound_box]
        return (Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts))),
                Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts))))
    lo, hi = bounds()
    size = hi - lo
    if not all(math.isfinite(v) for v in (*lo, *hi)) or max(size) <= 1e-6:
        raise RuntimeError(f"prop has no usable size (bbox {tuple(round(v, 4) for v in size)})")
    want = []
    for label, req, have in (("height", height, size.z), ("length", length, max(size.x, size.y)), ("width", width, min(size.x, size.y))):
        if req is not None:
            if not (isinstance(req, (int, float)) and math.isfinite(req) and req > 0):
                raise RuntimeError(f"{label} must be a positive number, got {req!r}")
            if have <= 1e-6:
                raise RuntimeError(f"prop has no {label} to scale (size {tuple(round(v, 4) for v in size)})")
            want.append((float(req), float(req) / have, label))
    k = 1.0
    if want:
        want.sort(key=lambda w: -w[0])
        k = want[0][1]
        if not (1e-4 < k < 1e4):
            raise RuntimeError(f"prop would have to be scaled by {k:.4g} to reach its {want[0][2]} of {want[0][0]} m (built {tuple(round(v, 3) for v in size)}): the builder's proportions are off")
    c0 = Vector(((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, lo.z))
    M = Matrix.Scale(k, 4) @ Matrix.Translation(-c0)              # centre footprint, sit on z=0, scale: baked into the top-level children, top stays identity
    for o in keep:
        if o.parent is top:
            o.matrix_basis = M @ o.matrix_basis
    bpy.context.view_layer.update()
    lo2, hi2 = bounds()
    if abs(lo2.z) > 1e-3 or abs((lo2.x + hi2.x) / 2) > 1e-3 or abs((lo2.y + hi2.y) / 2) > 1e-3:
        raise RuntimeError(f"prop normalisation failed: bbox now {tuple(round(v, 4) for v in lo2)} .. {tuple(round(v, 4) for v in hi2)}")

    a_in = _clean_anchors(ns.get("ANCHORS"), "ANCHORS")
    a_in.update(_clean_anchors(anchors, "anchors"))
    out_anchors = {n: tuple(round(v, 5) for v in (k * (Vector(p) - c0))) for n, p in a_in.items()}
    top["anchors"] = json.dumps({n: list(v) for n, v in out_anchors.items()})
    report = {"faces": faces, "objects": len(meshes), "bbox": [round(v, 4) for v in (hi2 - lo2)], "scale": round(k, 5),
              "source_bbox": [round(v, 4) for v in size], "notes": notes, "anchors": sorted(out_anchors)}
    return top, out_anchors, report
