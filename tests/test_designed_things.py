"""A designed thing (agent-built ship) is never dropped for lack of room: clearances are relaxed and reported; a thing placed 'at' another may overlap it;
platforms are reported once per thing (the scatter runs several passes)."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ["STORY_LLM_URL"] = "http://offline.invalid"; os.environ["STORY_LLM_KEY"] = "k"
sys.path[:0] = [os.path.join(HERE, "..", "story"), os.path.join(HERE, "..", "scenes")]
import compile as C, prop_design

fails = []
def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else "  " + str(info)))
    if not ok:
        fails.append(name)

code = "import bpy\nbpy.ops.mesh.primitive_cube_add(size=1)\nRESULT=[bpy.context.active_object]\nANCHORS={'deck':(0,0,0.5)}\n"
dsg = dict(name="sailing ship", height_m=10.0, footprint_r=6.0, slope=0.0, movable=False, code=code, anchors_doc={"deck": "deck"}, stand_anchor="deck", model="fake", key="k", version="v")
prop_design.design = lambda what, context="", size_hint=None, call=None: dsg
sb = {"title": "t", "voice": "bm_george", "seed": 1, "world": {"terrain": "flat", "seed": 1},
      "cast": [{"id": "a", "hero": True, "gender": "male", "outfit": "villager", "hair": "buzzed", "hair_color": "black", "skin": "olive", "color": "brown", "at": "center", "face": "center"},
               {"id": "crew", "crowd": 6, "gender": "male", "outfit": ["villager"], "at": {"near": "center", "dist": 5}, "spread": 4, "formation": "cluster"}],
      "things": [{"id": "ship", "what": "sailing ship with a tall mast", "count": 1, "at": {"near": "center", "dist": 12}, "height": 10},
                 {"id": "pine_mast", "what": "pine", "count": 1, "at": {"near": "ship", "dist": 0}, "height": 8}],
      "scenes": [{"time": "day", "narration": "He went aboard a ship.", "beats": [{"shot": "establishing", "focus": "ship", "side": "3q_right", "secs": 3,
                  "do": [{"who": "a", "action": "walk", "from": "center", "to": {"near": "ship", "dist": 2}, "secs": 3}]}]}]}
spec, rep = C.compile_story(sb)
ids = [p["id"] for p in spec["props"]]
check("the designed ship is placed", "ship_0" in ids, ids)
check("its prop entry carries the builder code", any(p["id"] == "ship_0" and "build" in p for p in spec["props"]))
check("the thing placed at the ship is placed too", "pine_mast_0" in ids, ids)
check("one platform, reported once", len(spec.get("platforms", [])) == 1, spec.get("platforms"))
check("a relaxed placement is reported once", sum("ignoring clearances" in w for w in rep["warnings"]) == 1, rep["warnings"])
check("the designed prop is in the report", [d["name"] for d in rep["designed_props"]] == ["sailing ship"], rep["designed_props"])
# a stand-in from the library ("cauldron" described as a "chest") is refused with a message that asks for a proper description
scn = [{"time": "day", "narration": "He stood there.", "beats": [{"shot": "establishing", "focus": "a", "side": "3q_right", "secs": 3,
        "do": [{"who": "a", "action": "walk", "from": "center", "to": {"near": "center", "dist": 3}, "secs": 3}]}]}]
sb2 = dict(sb, scenes=scn, things=[{"id": "cauldron", "what": "chest", "count": 1, "at": {"near": "center", "dist": 4}, "height": 0.8}])
try:
    C.compile_story(sb2); check("a stand-in thing is refused", False)
except Exception as e:
    check("a stand-in thing is refused", "stand-in" in str(e) and "cauldron" in str(e), str(e)[:300])
sb3 = dict(sb, scenes=scn, things=[{"id": "cauldron", "what": "large black iron cooking cauldron", "count": 1, "at": {"near": "center", "dist": 4}, "height": 0.8}])
spec3, rep3 = C.compile_story(sb3)
check("the same thing described as itself is designed", any(p["id"] == "cauldron_0" and "build" in p for p in spec3["props"]))
sb4 = dict(sb, scenes=scn, things=[{"id": "tree", "what": "pine", "count": 1, "at": {"near": "center", "dist": 16}, "height": 8}, {"id": "home", "what": "house", "count": 1, "at": {"near": "center", "dist": 30}}])
try:
    C.compile_story(sb4); check("ordinary ids with library concepts still compile", True)
except Exception as e:
    check("ordinary ids with library concepts still compile", False, str(e)[:300])

print("ALL PASS" if not fails else "FAILED: " + ", ".join(fails))
sys.exit(1 if fails else 0)
