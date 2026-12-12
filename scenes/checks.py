"""Registry of per-frame scene checks shared by qa.py (gate) and tests. Add a check = write one function + @check.
Each check: fn(bpy, sc, f, ctx) -> list of (frame, name, message). ctx is a dict that persists across frames."""
import json
import sanity

REG = []

def check(fn):
    REG.append(fn)
    return fn

def run_all(bpy, sc, f, ctx):
    out = []
    for fn in REG:
        out += fn(bpy, sc, f, ctx)
    return out

def _reg(sc, ctx):
    if "reg" not in ctx:
        ctx["reg"] = json.loads(sc.get("props_reg", "[]"))
    return ctx["reg"]

@check
def ground(bpy, sc, f, ctx, tol=0.05):
    """Every prop sits on its intended height: statics checked once, movers keep a constant ground plane."""
    errs = []
    for r in _reg(sc, ctx):
        o = bpy.data.objects[r["id"]]
        z0 = ctx.setdefault("z0", {})
        if r["moving"]:
            z = o.matrix_world.translation.z
            z0.setdefault(r["id"], z)
            if abs(z - z0[r["id"]]) > tol:
                errs.append((f, r["id"], f"drifts off ground plane by {z - z0[r['id']]:.2f} m"))
            if f == sc.frame_start:
                lo, _ = sanity.prop_bbox(o)
                if abs(lo.z - r["z"]) > tol:
                    errs.append((f, r["id"], f"{'floats' if lo.z > r['z'] else 'sinks'} {abs(lo.z - r['z']):.2f} m"))
        elif r["id"] not in ctx.setdefault("done_static", set()):
            ctx["done_static"].add(r["id"])
            lo, _ = sanity.prop_bbox(o)
            if abs(lo.z - r["z"]) > tol:
                errs.append((f, r["id"], f"{'floats' if lo.z > r['z'] else 'sinks'} {abs(lo.z - r['z']):.2f} m"))
    return errs

def _flat(lo, hi):
    return (hi.z - lo.z) < 0.3          # roads/paths: other props may legitimately overlap them

@check
def intersect(bpy, sc, f, ctx, pen=0.25):
    """No two solid props may interpenetrate by more than `pen` metres on every axis (static pairs once, movers per frame)."""
    errs = []
    reg = _reg(sc, ctx)
    boxes = {}
    for r in reg:
        if r["moving"] or r["id"] not in ctx.setdefault("sbox", {}):
            b = sanity.prop_bbox(bpy.data.objects[r["id"]])
            if not r["moving"]: ctx["sbox"][r["id"]] = b
        else:
            b = ctx["sbox"][r["id"]]
        boxes[r["id"]] = b
    todo_static = f == sc.frame_start
    for i, a in enumerate(reg):
        for b in reg[i + 1:]:
            if a["group"] == b["group"] or (a.get("soft") and b.get("soft")):      # soft = natural scatter (trees, rocks, bushes): overlapping canopies/piles are fine
                continue
            if not (a["moving"] or b["moving"]) and not todo_static:
                continue
            (alo, ahi), (blo, bhi) = boxes[a["id"]], boxes[b["id"]]
            if _flat(alo, ahi) or _flat(blo, bhi):
                continue
            ov = [min(ahi[k], bhi[k]) - max(alo[k], blo[k]) for k in range(3)]
            if all(o > pen for o in ov):
                errs.append((f, a["group"] + "~" + b["group"], f"intersect by {ov[0]:.2f}x{ov[1]:.2f}x{ov[2]:.2f} m"))
    return errs
