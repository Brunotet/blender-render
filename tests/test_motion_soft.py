"""motion_synth soft solving: a hand a few cm beyond reach is clamped (second attempt) instead of failing the render; other problems stay hard."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "scenes"))
import motion_synth as MS

fails = []
def check(name, ok):
    print(("PASS " if ok else "FAIL ") + name)
    if not ok: fails.append(name)

RIG = MS.Rig(json.load(open(os.path.join(ROOT, "motion", "rig_rest.json")))["bones"])
far = {"name": "far", "dur": 2.0, "keys": [{"t": 0, "pelvis": [0, 0.92, 0]}, {"t": 0.5, "pelvis": [0.05, 0.9, 0], "hand_r": [0.9, 1.7, -0.15]}, {"t": 1, "pelvis": [0, 0.92, 0]}]}
try:
    MS.clip(far, RIG); check("strict solving rejects a hand far beyond reach", False)
except RuntimeError as e:
    check("strict solving rejects a hand far beyond reach", "cannot reach" in str(e))
try:
    c, res = MS.clip(far, RIG, soft=True)
    check("soft solving clamps it and reports the shortfall", res["soft"] and not res["problems"] and c is not None)
except RuntimeError as e:
    check("soft solving clamps it and reports the shortfall", False)
fast = {"name": "f", "dur": 0.5, "keys": [{"t": 0, "pelvis": [0, 0.92, 0]}, {"t": 1, "pelvis": [0, 3.5, 0]}]}
try:
    MS.clip(fast, RIG, soft=True); check("soft solving never excuses a pelvis that flies", False)
except RuntimeError:
    check("soft solving never excuses a pelvis that flies", True)

print("ALL PASS" if not fails else f"FAILED: {fails}")
sys.exit(1 if fails else 0)
