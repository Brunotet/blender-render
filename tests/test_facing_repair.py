"""story/compile.repair_facing: people the lead walks away from are turned toward him; the audit is clean afterwards."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(ROOT, "story"), os.path.join(ROOT, "scenes")]
import compile as C, facing_audit as FA

fails = []
def check(name, ok):
    print(("PASS " if ok else "FAIL ") + name)
    if not ok: fails.append(name)

def spec():
    return {"fps": 24, "characters": [{"id": "hero", "pos": [0, 0], "rot_z": 0, "hero": True}, {"id": "crew", "pos": [0, 3], "rot_z": 0}],
            "shots": [{"dur": 4.0, "actions": [{"char": "hero", "clip": "Idle_Loop", "at": 0, "dur": 4.0}, {"char": "crew", "clip": "Idle_Loop", "at": 0, "dur": 4.0}]},
                      {"dur": 4.0, "actions": [{"char": "hero", "clip": "Walk_Loop", "at": 0, "dur": 1.0, "move": {"to": [0, 6]}},
                                               {"char": "hero", "clip": "Idle_Loop", "at": 1.0, "dur": 3.0},
                                               {"char": "crew", "clip": "Idle_Loop", "at": 0, "dur": 4.0}]}]}

s = spec()
check("the scenario is flagged before the repair", any(b[2] == "crew" and b[3] == "back to hero" for b in FA.audit(s)))
w = []
n = C.repair_facing(s, w.append)
check("a turn toward the lead is added and reported", n >= 1 and any("crew turns toward hero" in x for x in w))
check("the audit is clean afterwards", FA.audit(s) == [])
crew1 = [a for a in s["shots"][1]["actions"] if a["char"] == "crew"][0]
check("the turn is a face_at on the spot, at the lead's position", crew1["move"]["face_at"] == [0.0, 6.0] and "to" not in crew1["move"])
g = {"fps": 24, "characters": [{"id": "hero", "pos": [0, 0], "rot_z": 0, "hero": True}, {"id": "a", "pos": [-1, 3], "rot_z": 0}, {"id": "b", "pos": [1, 3], "rot_z": 0}],
     "shots": [{"dur": 4.0, "actions": [{"char": k, "clip": "Idle_Loop", "at": 0, "dur": 4.0} for k in ("hero", "a", "b")]}]}
check("the lead with his back to two people is flagged", any(b[3] == "hero back to group" for b in FA.audit(g)))
C.repair_facing(g, lambda m: None)
hero_act = [a for a in g["shots"][0]["actions"] if a["char"] == "hero"][0]
check("the lead turns toward the centre of the group", hero_act["move"]["face_at"] == [0.0, 3.0] and FA.audit(g) == [])
c0 = {"fps": 24, "characters": [{"id": "a", "pos": [0, 0]}], "shots": [{"dur": 2.0, "actions": []}]}
check("no hero: nothing to do", C.repair_facing(c0, lambda m: None) == 0)

print("ALL PASS" if not fails else f"FAILED: {fails}")
sys.exit(1 if fails else 0)
