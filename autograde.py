"""Preview gate: looks at real frames of every shot BEFORE the expensive render, fixes what it can, hard-fails on what it cannot.

    python autograde.py --scene scenes/director.py [--out grade.json] [--sheet preview.png] [--frames 2] [--passes 3]

For every shot it renders a few small frames (Cycles, low samples), measures them (scenes/grade.py: brightness, white-out, black, contrast) against
the shot's time of day, and
  * too dark / too bright shot  -> corrects the exposure of that shot (stops, damped), re-renders it, repeats up to --passes
  * blown-out or black frame that exposure cannot rescue -> exit 1 with a diagnosis (camera position, nearest lights and props, narration)
  * flat frame (no contrast)    -> advisory warning
Writes grade.json ({"ok", "exposure": {shot: stops}, "shots": [...]}) that render jobs apply with GRADE=grade.json, and a contact sheet
(one tile per shot; bar under each tile: green ok, amber auto-corrected, red failed) for a human glance."""
import argparse, importlib.util, json, math, os, sys, tempfile, time

import numpy as np
import bpy


def load_pixels(path):
    img = bpy.data.images.load(path)
    img.colorspace_settings.name = "Non-Color"            # raw display-encoded values, no transform
    w, h = img.size
    arr = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(arr)
    bpy.data.images.remove(img)
    return arr.reshape(h, w, 4)[::-1].copy()              # top-down rows


def save_png(rgb_top_down, path):
    h, w, _ = rgb_top_down.shape
    img = bpy.data.images.new("sheet", w, h, alpha=False)
    img.colorspace_settings.name = "Non-Color"
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[..., :3] = np.clip(rgb_top_down[..., :3], 0, 1)
    img.pixels.foreach_set(rgba[::-1].ravel())
    img.file_format = "PNG"
    img.filepath_raw = path
    img.save()
    bpy.data.images.remove(img)


def diagnose(bpy, sc, mathutils, sanity, frame):
    """Where the camera is relative to lights and props at `frame` (the usual causes of white-outs and black frames)."""
    sc.frame_set(frame)
    bpy.context.view_layer.update()
    cp = sc.camera.matrix_world.translation.copy()
    near_l = sorted(((o.matrix_world.translation - cp).length, o.name, float(o.data.energy)) for o in bpy.data.objects if o.type == "LIGHT" and o.data.type == "POINT")[:3]
    near_p = []
    for r in json.loads(sc.get("props_reg", "[]")):
        o = bpy.data.objects.get(r["id"])
        if o is None:
            continue
        lo, hi = sanity.prop_bbox(o)
        d = mathutils.Vector((max(lo.x - cp.x, 0, cp.x - hi.x), max(lo.y - cp.y, 0, cp.y - hi.y), max(lo.z - cp.z, 0, cp.z - hi.z))).length
        near_p.append((d, r["group"]))
    near_p.sort()
    return dict(camera=[round(v, 2) for v in cp], nearest_lights=[dict(m=round(d, 2), name=n, energy=e) for d, n, e in near_l],
                nearest_props=[dict(m=round(d, 2), name=n) for d, n in near_p[:3]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--out", default="grade.json")
    ap.add_argument("--sheet", default="preview.png")
    ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--height", type=int, default=270)
    ap.add_argument("--samples", type=int, default=6)
    ap.add_argument("--frames", type=int, default=2, help="preview frames per shot")
    ap.add_argument("--passes", type=int, default=3, help="exposure correction rounds")
    a = ap.parse_args()

    sys.path.insert(0, os.path.dirname(os.path.abspath(a.scene)))
    import grade, sanity, mathutils
    spec = importlib.util.spec_from_file_location("scene_mod", a.scene)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    os.environ.pop("RENDER_RANGE", None)
    os.environ.pop("GRADE", None)                          # grade from the scene's own exposure, not from an earlier grade
    mod.build(bpy, a.fps)
    sc = bpy.context.scene
    info = json.loads(sc["shot_info"]); n = len(info)
    ranges = [(s["f0"], s["f1"]) for s in info]
    times = json.loads(sc.get("times", "[]")) or ["day"] * n
    narr = [""] * n
    try:
        spec_json = json.load(open(os.environ["SHOTS"])) if os.environ.get("SHOTS") else None
        if spec_json and len(spec_json.get("shots", [])) == n:
            narr = [s.get("narration", "") for s in spec_json["shots"]]
    except Exception:
        pass

    sc.render.engine = "CYCLES"; sc.cycles.device = "CPU"; sc.cycles.samples = a.samples
    sc.cycles.use_denoising = True; sc.cycles.denoiser = "OPENIMAGEDENOISE"
    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = a.width, a.height, 100
    sc.render.image_settings.file_format = "PNG"
    sc.render.use_motion_blur = False                      # preview only
    tmp = tempfile.mkdtemp(prefix="autograde_")
    qs = [0.5] if a.frames <= 1 else [0.15 + 0.7 * k / (a.frames - 1) for k in range(a.frames)]
    picks = [sorted({f0 + int(round((f1 - f0) * q)) for q in qs}) for (f0, f1) in ranges]

    base = grade.read_exposure(sc, ranges)
    delta = [0.0] * n
    res, tiles = {}, {}

    def measure(i):
        out = []
        for f in picks[i]:
            sc.frame_set(f)
            path = os.path.join(tmp, f"s{i:02d}_{f}.png")
            sc.render.filepath = path
            bpy.ops.render.render(write_still=True)
            px = load_pixels(path)
            m = grade.metrics(px[..., :3])
            out.append(dict(frame=f, **m, problems=grade.problems(m, times[i])))
            tiles[i] = px[..., :3]                         # the last frame of the shot is the tile
        return out

    t0 = time.time()
    todo = list(range(n))
    used = 0
    for p in range(a.passes + 1):
        for i in todo:
            res[i] = measure(i)
        print(f"pass {p}: measured {len(todo)} shots ({time.time() - t0:.0f}s)", flush=True)
        if p == a.passes:
            break
        adj = []
        for i in todo:
            c = sum(grade.correction(fr, times[i]) for fr in res[i]) / len(res[i])
            if abs(c) >= 0.15:
                adj.append((i, c))
        if not adj:
            break
        used = p + 1
        for i, c in adj:
            delta[i] += c
        grade.key_exposure(sc, ranges, [b + d for b, d in zip(base, delta)])
        todo = [i for i, _ in adj]

    shots, fatal = [], []
    for i in range(n):
        fr = res[i]
        kinds = sorted({k for f in fr for k, _ in f["problems"]})
        status = "ok"
        if abs(delta[i]) >= 0.15:
            status = "adjusted"
        if "flat" in kinds and status == "ok":
            status = "flat"
        if "blown" in kinds or "black" in kinds:
            status = "blown" if "blown" in kinds else "black"
        row = dict(shot=i, time=times[i], status=status, exposure_delta=round(delta[i], 2), frames=[f["frame"] for f in fr],
                   mean=round(float(np.mean([f["mean"] for f in fr])), 3), clip_hi=round(float(np.max([f["clip_hi"] for f in fr])), 3),
                   spread=round(float(np.mean([f["spread"] for f in fr])), 3), narration=narr[i][:80])
        if status in ("blown", "black"):
            worst = max(fr, key=lambda f: f["clip_hi"]) if status == "blown" else min(fr, key=lambda f: f["mean"])
            row["diagnosis"] = diagnose(bpy, sc, mathutils, sanity, worst["frame"])
            row["why"] = [m for f in fr for k, m in f["problems"] if k == status][:1]
            fatal.append(row)
        shots.append(row)

    cols = min(6, n); rows = math.ceil(n / cols)
    th, tw = a.height, a.width
    sheet = np.zeros((rows * th, cols * tw, 3), dtype=np.float32)
    colour = {"ok": (0.1, 0.8, 0.2), "adjusted": (1.0, 0.7, 0.0), "flat": (1.0, 0.7, 0.0), "blown": (1.0, 0.1, 0.1), "black": (1.0, 0.1, 0.1)}
    for i in range(n):
        r, c = divmod(i, cols)
        t = tiles[i].copy()
        t[-8:, :, :] = colour[shots[i]["status"]]
        sheet[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = t
    save_png(sheet, a.sheet)

    report = dict(ok=not fatal, passes=used, exposure={str(i): round(d, 3) for i, d in enumerate(delta) if abs(d) >= 0.15}, shots=shots)
    json.dump(report, open(a.out, "w"), indent=1)
    for s in shots:
        print(f"shot {s['shot']:2d} {s['time']:8s} {s['status']:8s} mean {s['mean']:.2f} clip {s['clip_hi']:.2f} spread {s['spread']:.2f} ev {s['exposure_delta']:+.2f}")
    if fatal:
        print("\nFATAL: frames that exposure cannot fix:", file=sys.stderr)
        for s in fatal:
            print(f"  shot {s['shot']} ({s['time']}): {s['why']} -> {json.dumps(s['diagnosis'])}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
