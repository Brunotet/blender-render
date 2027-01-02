"""story/propcheck.py: check -> agent repair -> recheck -> catalogue fallback, with fake Blender and a fake agent (no network, no bpy)."""
import json, os, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(ROOT, "story"), os.path.join(ROOT, "scenes")]
import propcheck, prop_design

fails = []
def check(name, ok):
    print(("PASS " if ok else "FAIL ") + name)
    if not ok: fails.append(name)

GOOD = "import bpy\nRESULT = []\n# good\n"
BAD = "import bpy\nRESULT = []\n# bad\n"
FIXED = "import bpy\nRESULT = []\n# fixed\n"
tmp = tempfile.mkdtemp()
os.environ["PROP_DESIGN_CACHE"] = os.path.join(tmp, "cache")
os.makedirs(os.environ["PROP_DESIGN_CACHE"])

def write_cache(code, name="cauldron", key="k1"):
    d = {"name": name, "height_m": 0.9, "footprint_r": 0.5, "slope": 0.3, "movable": False, "code": code, "anchors_doc": {}, "model": "x", "key": key}
    json.dump(d, open(os.path.join(os.environ["PROP_DESIGN_CACHE"], key + ".json"), "w"))

def shots(code_a, fallback=True, platform=False):
    a = {"id": "a_0", "build": {"code": code_a}, "pos": [0, 0], "height": 0.9}
    if fallback: a["fallback"] = {"asset": {"kit": "K", "n": "N"}}
    return {"props": [a, {"id": "b_0", "build": {"code": GOOD}, "pos": [1, 1], "height": 1.0}, {"id": "c", "asset": {"kit": "K", "n": "T"}, "pos": [2, 2]}],
            "platforms": [{"prop": "a_0", "anchor": "deck", "r": 1, "pos": [0, 0]}] if platform else []}

def fake_blender(path):
    spec = json.load(open(path))
    return [{"id": p["id"], "ok": "bad" not in p["build"]["code"], "error": "" if "bad" not in p["build"]["code"] else "RuntimeError: prop code failed at line 3: TypeError: boom"}
            for p in spec["props"] if isinstance(p.get("build"), dict)]

def fake_repair_ok(dsg, error):
    assert "boom" in error and dsg["code"] == BAD
    return {**dsg, "code": FIXED, "model": "fake"}

def mk(code, **kw):
    p = os.path.join(tmp, "s.json"); json.dump(shots(code, **kw), open(p, "w")); return p

# 1. everything builds: nothing touched
write_cache(GOOD)
p = mk(GOOD); before = open(p).read()
r = propcheck.run(p, assets=False, check=fake_blender, repair=fake_repair_ok)
check("a clean shot list passes untouched", r["ok"] and not r["repaired"] and not r["fallbacks"] and open(p).read() == before)

# 2. a crash is repaired by the agent and rechecked
write_cache(BAD)
p = mk(BAD)
r = propcheck.run(p, assets=False, check=fake_blender, repair=fake_repair_ok)
s = json.load(open(p))
check("the agent's rewrite replaces the builder and the recheck passes", r["ok"] and r["repaired"] and s["props"][0]["build"]["code"] == FIXED and r["rounds"] == 1)
check("other props keep their code, catalogue props are untouched", s["props"][1]["build"]["code"] == GOOD and s["props"][2]["asset"]["n"] == "T")

# 3. the agent keeps failing: the catalogue model stands in, its platform goes
def fake_repair_bad(dsg, error):
    return {**dsg, "code": BAD + "# still", "model": "fake"}
write_cache(BAD)
p = mk(BAD, platform=True)
r = propcheck.run(p, assets=False, check=fake_blender, repair=fake_repair_bad, rounds=2)
s = json.load(open(p))
check("after the last round the catalogue backup is used", r["ok"] and len(r["fallbacks"]) == 1 and s["props"][0].get("asset") == {"kit": "K", "n": "N"} and "build" not in s["props"][0] and "fallback" not in s["props"][0])
check("the platform of a replaced prop is dropped", s["platforms"] == [])

# 4. the agent is unreachable: backup at once
def fake_repair_down(dsg, error):
    raise RuntimeError("agent down")
write_cache(BAD)
p = mk(BAD)
r = propcheck.run(p, assets=False, check=fake_blender, repair=fake_repair_down)
check("an unreachable agent goes straight to the backup", r["ok"] and r["fallbacks"] and r["rounds"] <= 1)

# 5. no backup and no repair: hard fail, shot list untouched
write_cache(BAD)
p = mk(BAD, fallback=False); before = open(p).read()
r = propcheck.run(p, assets=False, check=fake_blender, repair=fake_repair_down)
check("no repair and no backup is a hard failure", not r["ok"] and r["failed"] and r["failed"][0]["id"] == "a_0" and open(p).read() == before)

# 6. a builder that is not in the cache cannot be repaired (clear reason), backup used
os.remove(os.path.join(os.environ["PROP_DESIGN_CACHE"], "k1.json"))
p = mk(BAD)
r = propcheck.run(p, assets=False, check=fake_blender, repair=fake_repair_ok)
check("code missing from the cache goes to the backup", r["ok"] and r["fallbacks"])

# 7. prop_design.repair_runtime: validated, keeps the stand anchor, writes the cache
call_log = []
def fake_call(system, user, json_mode=False, max_tokens=0):
    call_log.append(user)
    return json.dumps({"name": "cauldron", "height_m": 0.9, "footprint_r": 0.5, "code": "import bpy\nme = bpy.data.meshes.new('m')\nob = bpy.data.objects.new('o', me)\nbpy.context.scene.collection.objects.link(ob)\nme.materials.append(mat('a', (1, 0, 0)))\nRESULT = [ob]\n", "anchors_doc": {}, "stand_anchor": None, "slope": 0.3, "movable": False}), "fake-model"
dsg = {"name": "cauldron", "height_m": 0.9, "footprint_r": 0.5, "slope": 0.3, "movable": False, "code": "x = 1\nbm.faces.new([a, b])\n", "anchors_doc": {}, "key": "k9"}
new = prop_design.repair_runtime(dsg, "RuntimeError: prop code failed at line 2: TypeError: faces.new(...): sequence incorrect size", call=fake_call)
check("repair prompt carries Blender's error and the offending line", "sequence incorrect size" in call_log[0] and "bm.faces.new([a, b])" in call_log[0])
check("the repaired design is cached under the same key", os.path.exists(os.path.join(os.environ["PROP_DESIGN_CACHE"], "k9.json")) and prop_design.find_cached(new["code"]) is not None)
try:
    prop_design.repair_runtime({**dsg, "stand_anchor": "deck"}, "boom", call=fake_call); check("a repair that drops the stand anchor is refused", False)
except prop_design.PropDesignError:
    check("a repair that drops the stand anchor is refused", True)

# 8. catalogue models that cannot be downloaded (a kit that ships no textures) are replaced BEFORE the render
import props
props.exact = lambda kit, n: {"kit": kit, "n": n}
NOFETCH = {"Barrel"}
fetch = lambda it: it["n"] not in NOFETCH
DSG = {"name": "barrel", "height_m": 0.9, "footprint_r": 0.4, "code": "import bpy\nRESULT = []\n# soup barrel\n"}
def cat(n="Barrel", **kw):
    return {"props": [{"id": "barrel_0", "asset": {"kit": "K", "n": n}, "pos": [1, 2], "rot_z": 30, "height": 0.95, "what": "barrel of soup broth", **kw},
                      {"id": "tree_0", "asset": {"kit": "K", "n": "Pine"}, "pos": [3, 3], "height": 9}]}
def agent_down(what, context=""):
    raise RuntimeError("agent down")

sp = cat()
r = propcheck.check_assets(sp, fetch=fetch, design=lambda what, context="": DSG)
check("an unfetchable catalogue model is rebuilt by the agent from its description", len(r) == 1 and r[0]["now"] == "designed by the agent" and sp["props"][0]["build"]["code"] == DSG["code"] and "asset" not in sp["props"][0])
check("the replacement keeps position, heading and the story's height", sp["props"][0]["pos"] == [1, 2] and sp["props"][0]["rot_z"] == 30 and sp["props"][0]["height"] == 0.95)
check("fetchable models are not touched", sp["props"][1]["asset"]["n"] == "Pine")

sp = cat()
r = propcheck.check_assets(sp, fetch=fetch, design=agent_down, find=lambda w, k=1: [{"kit": "K", "n": "Barrel"}, {"kit": "K", "n": "Keg"}])
check("with the agent down another catalogue model that downloads is used", r[0]["now"] == "catalogue K/Keg" and sp["props"][0]["asset"] == {"kit": "K", "n": "Keg"})

sp = cat()
r = propcheck.check_assets(sp, fetch=fetch, design=agent_down, find=lambda w, k=1: [{"kit": "K", "n": "Barrel"}])
check("nothing to replace it with is reported, not hidden", r and r[0]["now"] is None and sp["props"][0]["asset"]["n"] == "Barrel")

sp = cat("Pine")
check("a clean catalogue list reports nothing", propcheck.check_assets(sp, fetch=fetch, design=agent_down) == [])

p = os.path.join(tmp, "s8.json"); json.dump(cat(), open(p, "w"))
r = propcheck.run(p, check=lambda path: [{"id": q["id"], "ok": True} for q in json.load(open(path))["props"] if isinstance(q.get("build"), dict)],
                  repair=fake_repair_ok, assets=lambda spec: propcheck.check_assets(spec, fetch=fetch, design=lambda what, context="": DSG))
s = json.load(open(p))
check("run() rewrites the shot list with the replacement and Blender-checks it", r["ok"] and r["assets"] and r["checked"] == 1 and s["props"][0]["build"]["code"] == DSG["code"])

p = os.path.join(tmp, "s9.json"); json.dump(cat(), open(p, "w")); before = open(p).read()
r = propcheck.run(p, check=fake_blender, repair=fake_repair_ok, assets=lambda spec: propcheck.check_assets(spec, fetch=fetch, design=agent_down, find=lambda w, k=1: []))
check("an unreplaceable model is a hard failure and the shot list stays as it was", not r["ok"] and r["failed"] and r["failed"][0]["id"] == "barrel_0" and open(p).read() == before)

print("ALL PASS" if not fails else f"FAILED: {fails}")
sys.exit(1 if fails else 0)
