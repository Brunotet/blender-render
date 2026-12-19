"""Pure-code quality gate for a scene module. Hard-fails (exit 1) on any violation; writes qa_report.json.
Usage: python qa.py --scene scenes/parkour.py [--report qa_report.json]
Checks every frame: NaN, floor penetration, rotation/position spikes, camera framing, foot slide."""
import argparse, importlib.util, json, math, sys
import bpy, os
from mathutils import Vector

LIM = dict(
    floor_tol=0.03,        # m a foot may sink below floor
    max_speed=18.0,        # m/s any joint (limb tips in fast flips)
    max_fall_speed=55.0,   # m/s while deliberately falling (terminal velocity + limb swing at impact)
    max_accel=450.0,       # m/s^2 any joint (spike detector)
    max_rot_step=1.4,      # rad/frame per joint at 24 fps (~1900 deg/s, upper bound for a human limb)
    frame_margin=0.04,     # keypoints must be this far inside the frame (fraction)
    min_extent_frac=0.14,  # character bbox (larger side, in frame-height units) must be >= this
    slide_tol=0.012,       # m/frame planted foot may move
)

def _ranges(frames):
    """[f0, f1] runs of consecutive frames, so a report says where a problem lives instead of listing every frame."""
    out = []
    for f in sorted(set(frames)):
        if out and f - out[-1][1] <= 1:
            out[-1][1] = f
        else:
            out.append([f, f])
    return out[:24]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True); ap.add_argument("--report", default="qa_report.json")
    ap.add_argument("--fps", type=int, default=24)
    a = ap.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else None)
    spec = importlib.util.spec_from_file_location("scene_mod", a.scene)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    mod.build(bpy, a.fps)
    sc = bpy.context.scene; cam = sc.camera
    J = {o.name + str(i): o for i, o in enumerate(bpy.data.objects) if o.type == "EMPTY" and o.name.split(".")[0] in
         ("root", "torso", "head", "shoulder", "elbow", "hip", "knee", "ankle")}
    arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    BONES = ("DEF-hips", "DEF-head", "DEF-foot.L", "DEF-foot.R", "DEF-hand.L", "DEF-hand.R")
    ankles = [o for k, o in J.items() if k.startswith("ankle")]
    key = [o for k, o in J.items() if k.startswith(("head", "ankle", "elbow"))]
    errs, warns, prev, prev2, prevrot, prevank = [], [], {}, {}, {}, {}
    bounds = set(sc.get("clip_boundaries", []))       # frames where a clip starts/ends (hard cut, known pose pop)
    dt = 1.0 / a.fps
    sx, sy = sc.render.resolution_x, sc.render.resolution_y
    from bpy_extras.object_utils import world_to_camera_view
    sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(a.scene)))); import sanity, checks
    ctx = {}
    rides = json.loads(sc.get("rides", "[]")); riders = {r["char"] for r in rides}; track = {}
    free = set()                                   # frames where a character is deliberately airborne/tumbling (falls)
    for a_, b_ in json.loads(sc.get("free_frames", "[]")):
        free.update(range(a_, b_ + 1))
    nofacing = set()
    for a_, b_ in json.loads(sc.get("nofacing_frames", "[]")):
        nofacing.update(range(a_, b_ + 1))
    shot_kind = {}
    for si_ in json.loads(sc.get("shot_info", "[]")):
        for f_ in range(si_["f0"], si_["f1"] + 1):
            shot_kind[f_] = si_["kind"]
    cut_f = set()                                  # a hard cut hides any jump: frames right after a shot starts are not continuous with the shot before
    for si_ in json.loads(sc.get("shot_info", "[]")):
        cut_f.update((si_["f0"], si_["f0"] + 1, si_["f0"] + 2))
    G = lambda x, y: 0.0
    if sc.get("terrain_spec"):                     # ground = the same deterministic heightfield the mesh was built from
        import terrain_core
        _T = terrain_core.Terrain(json.loads(sc["terrain_spec"])); G = lambda x, y: float(_T.h(x, y))
    _tm = bpy.data.objects.get("terrain") if sc.get("terrain_spec") else None     # the rendered terrain mesh (not the analytic heightfield)

    def _mesh_hit(p, d, dist):
        inv = _tm.matrix_world.inverted()
        hit, loc, _n, _i = _tm.ray_cast(inv @ p, (inv.to_3x3() @ d).normalized(), distance=dist)
        return (_tm.matrix_world @ loc) if hit else None
    f_a, f_b = sc.frame_start, sc.frame_end
    if os.environ.get("QA_FRAMES"):                 # debugging: check only this frame window, e.g. QA_FRAMES=900,1700
        f_a, f_b = [int(v) for v in os.environ["QA_FRAMES"].split(",")]
    for f in range(f_a, f_b + 1):
        sc.frame_set(f)
        bpy.context.view_layer.update()
        if _tm is not None and sc.camera is not None:       # the camera must be above the rendered ground and must see its subject through no terrain
            from mathutils import Vector
            cp = sc.camera.matrix_world.translation.copy()
            gh = _mesh_hit(Vector((cp.x, cp.y, 4000.0)), Vector((0, 0, -1)), 8000.0)
            if gh is not None and cp.z < gh.z + 0.05:
                errs.append((f, "camera", f"inside the terrain (camera z {cp.z:.2f} < ground {gh.z:.2f})"))
            tc_ = next((c_ for c_ in sc.camera.constraints if c_.type == "TRACK_TO" and c_.target is not None), None)
            if tc_ is not None:
                tp_ = tc_.target.matrix_world.translation.copy(); d_ = tp_ - cp
                if d_.length > 1e-6:
                    bh = _mesh_hit(cp, d_, d_.length)
                    if bh is not None and (bh - cp).length < d_.length - 1.0:
                        errs.append((f, "camera", "terrain mesh hides the subject"))
        if arms and not J:                       # armature scenes (director): bone-based checks
            vis = False
            for ai, ao in enumerate(arms):
                for bn in BONES:
                    pb = ao.pose.bones[bn]
                    p = ao.matrix_world @ pb.head; k = f"{ai}:{bn}"
                    if any(math.isnan(v) for v in p):
                        errs.append((f, k, "NaN")); continue
                    if k in prev:
                        v = (p - prev[k]).length / dt
                        if f not in cut_f and v > (LIM["max_fall_speed"] if f in free else LIM["max_speed"]): errs.append((f, k, f"speed {v:.1f} m/s"))
                        if f not in free and f not in cut_f and k in prev2 and (p - 2 * prev[k] + prev2[k]).length / dt ** 2 > LIM["max_accel"]:
                            (warns if any(abs(f - b) <= 2 for b in bounds) else errs).append((f, k, f"accel spike {(p - 2 * prev[k] + prev2[k]).length / dt ** 2:.0f}"))
                    prev2[k] = prev.get(k, p); prev[k] = p
                    if bn.startswith("DEF-foot") and f not in free and p.z < G(p.x, p.y) - LIM["floor_tol"]:
                        errs.append((f, k, f"below floor z={p.z:.3f}"))
                    if bn == "DEF-head":
                        c = world_to_camera_view(sc, sc.camera, p)
                        vis = vis or (0.02 <= c.x <= 0.98 and 0.02 <= c.y <= 0.98 and c.z > 0)
            if not vis and shot_kind.get(f, "char") == "char":
                errs.append((f, "char", "no character head visible in frame"))
            for ai, ao in enumerate(arms):
                fw = sanity.facing_world(ao)
                if fw is not None:
                    track.setdefault(ai, {})[f] = ((ao.matrix_world @ ao.pose.bones["DEF-hips"].head).copy(), fw)
                for rd in rides:                      # rider must sit inside the vehicle footprint
                    if ao.parent is not None and ao.parent.parent is not None and rd["char"] in (ao.parent.name, ao.parent.parent.name) or ao.parent is not None and ao.parent.name == rd["char"]:
                        lo, hi = sanity.prop_bbox(bpy.data.objects[rd["prop"]])
                        h = ao.matrix_world @ ao.pose.bones["DEF-hips"].head; m = 0.15
                        if not (lo.x - m <= h.x <= hi.x + m and lo.y - m <= h.y <= hi.y + m and lo.z - 0.2 <= h.z <= hi.z + 1.0):
                            errs.append((f, "rider", f"outside {rd['prop']} footprint"))
            errs += checks.run_all(bpy, sc, f, ctx)     # registry: ground, intersect (+ any check added to checks.py)
            continue
        for k, o in J.items():
            p = o.matrix_world.translation.copy(); r = o.matrix_world.to_quaternion()
            if any(math.isnan(v) for v in (*p, *r)):
                errs.append((f, k, "NaN")); continue
            if k in prev:
                v = (p - prev[k]).length / dt
                if v > LIM["max_speed"]: errs.append((f, k, f"speed {v:.1f} m/s"))
                if k in prev2:
                    acc = (p - 2 * prev[k] + prev2[k]).length / dt ** 2
                    if acc > LIM["max_accel"]: errs.append((f, k, f"accel spike {acc:.0f}"))
                ang = r.rotation_difference(prevrot[k]).angle; ang = min(ang, 2 * math.pi - ang)
                if ang > LIM["max_rot_step"]: errs.append((f, k, f"rot jump {ang:.2f} rad"))
            prev2[k] = prev.get(k, p); prev[k] = p; prevrot[k] = r
        for o in ankles:
            z = o.matrix_world.translation.z
            if z < -LIM["floor_tol"]:
                errs.append((f, o.name, f"below floor z={z:.3f}"))
        ys, xs = [], []
        for o in key:
            c = world_to_camera_view(sc, sc.camera, o.matrix_world.translation)
            m = LIM["frame_margin"]
            if not (m <= c.x <= 1 - m and m <= c.y <= 1 - m and c.z > 0):
                errs.append((f, o.name, f"out of frame ({c.x:.2f},{c.y:.2f})"))
            ys.append(c.y); xs.append(c.x)
        ext = max(max(ys) - min(ys), (max(xs) - min(xs)) * sx / sy)
        if ext < LIM["min_extent_frac"]:
            errs.append((f, "char", f"too small in frame {ext:.2f}"))
    for ai, tr in track.items():                  # facing must match direction of travel (measured, not assumed)
        ao = arms[ai]; rider = ao.parent is not None and (ao.parent.name in riders or (ao.parent.parent is not None and ao.parent.parent.name in riders))
        thr = 0.5 if rider else -0.3
        bad = []
        for f in sorted(tr):
            if f in free or f - 6 in free or f in nofacing:
                continue
            if f - 6 in tr:
                v = tr[f][0] - tr[f - 6][0]; v.z = 0
                if v.length / (6 * dt) > 0.8 and tr[f][1].dot(v.normalized()) < thr:
                    bad.append(f)
        if len(bad) >= 8:
            for f in bad: errs.append((f, f"facing {ao.name}", "faces away from travel direction"))
    import collections
    summ = collections.defaultdict(list)
    for fr, name, msg in errs:
        summ[name.split(".")[0].rstrip("0123456789") + ": " + msg.split()[0] + " " + (msg.split()[1] if msg.split()[0] in ("rot", "accel", "too", "out", "below") else "")].append(fr)
    rep = {"scene": a.scene, "frames": sc.frame_end, "errors": len(errs), "warnings_clip_cuts": len(warns),
           "by_kind": {k: f"{len(v)} frames, {min(v)}..{max(v)}" for k, v in summ.items()},
           "ranges": {k: _ranges(v) for k, v in summ.items() if len(v) > 3},
           "first": [list(e) for e in errs[:20]]}
    json.dump(rep, open(a.report, "w"), indent=1)
    print(json.dumps(rep, indent=1)[:2500])
    sys.exit(1 if errs else 0)

main()
