"""Forced-bad tests for the self-handling machine. Run: python tests/test_machine.py  (exit 1 if any expectation fails)."""
import copy, json, os, sys, tempfile, time, urllib.request
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "scenes"))
os.environ.setdefault("PROPS_CACHE", os.path.join(ROOT, "props_cache"))
import bpy, importlib.util
import sanity, checks, props

base = json.load(open(os.path.join(ROOT, "scenes", "shots", "street.json")))
fails = []

def expect(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name, info)
    if not cond: fails.append(name)

def build(spec):
    f = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False); json.dump(spec, f); f.close()
    os.environ["SHOTS"] = f.name
    sp = importlib.util.spec_from_file_location("director", os.path.join(ROOT, "scenes", "director.py"))
    m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
    m.build(bpy, 24)
    return bpy.context.scene

# 1. good scene: zero errors, camera fit logged
sc = build(base)
ctx = {}; errs = checks.run_all(bpy, sc, sc.frame_start, ctx)
expect("good scene: 0 registry errors", errs == [], errs[:3])
expect("good scene: camera fit logged", "cam_fit" in sc, sc.get("cam_fit"))

# 2. floating prop is detected
h1 = bpy.data.objects["h1"]; z = h1.location.z; h1.location.z += 2.0; bpy.context.view_layer.update()
errs = checks.run_all(bpy, sc, sc.frame_start, {})
expect("floating house flagged", any("floats" in e[2] and e[1] == "h1_0" or "floats" in e[2] for e in errs), errs[:2])
# 3. ground_snap auto-fixes it, and hard-fails when not allowed to
sanity.ground_snap(bpy, h1, 0.0, snap=True)
expect("ground_snap fixed floating house", abs(sanity.prop_bbox(h1)[0].z) < 0.03)
h1.location.z += 2.0; bpy.context.view_layer.update()
try:
    sanity.ground_snap(bpy, h1, 0.0, snap=False); expect("ground_snap hard-fails when unfixable", False)
except RuntimeError as e:
    expect("ground_snap hard-fails when unfixable", True, str(e))
h1.location.z = z; bpy.context.view_layer.update()

# 4. intersecting props are detected
h2 = bpy.data.objects["h2"]; save = h2.location.copy()
h2.location.x = h1.location.x + 1.0; h2.location.y = h1.location.y; bpy.context.view_layer.update()
errs = checks.run_all(bpy, sc, sc.frame_start, {})
expect("intersecting houses flagged", any("intersect" in e[2] for e in errs), errs[:2])

# 5. camera too close: auto-corrects (scale > 1)
s2 = copy.deepcopy(base); s2["shots"][0]["camera"]["from"]["dist"] = 4.5; s2["shots"][0]["camera"]["to"]["dist"] = 4.5
sc = build(s2)
fit = json.loads(sc["cam_fit"])
expect("camera auto-pulls back when subject does not fit", fit[0]["dist_scale"] > 1.0, fit)

# 6. impossible framing hard-fails
s3 = copy.deepcopy(base); s3["shots"][0]["camera"]["from"]["dist"] = 0.3; s3["shots"][0]["camera"]["to"]["dist"] = 0.3
try:
    build(s3); expect("impossible framing hard-fails", False)
except RuntimeError as e:
    expect("impossible framing hard-fails", "does not fit" in str(e), str(e)[:90])

# 7. fetch retries with backoff then hard-fails
calls = []
def boom(*a, **k): calls.append(1); raise OSError("network down")
real_open, real_sleep = urllib.request.urlopen, time.sleep
urllib.request.urlopen = boom; time.sleep = lambda s: None
try:
    props._get("https://example.invalid/x.glb", os.path.join(tempfile.mkdtemp(), "x.glb")); expect("fetch hard-fails", False)
except RuntimeError as e:
    expect("fetch retried 4x then hard-failed", len(calls) == 4 and "after retries" in str(e), f"calls={len(calls)}")
finally:
    urllib.request.urlopen, time.sleep = real_open, real_sleep

print("RESULT:", "ALL PASS" if not fails else f"FAILED {fails}")
sys.exit(1 if fails else 0)
