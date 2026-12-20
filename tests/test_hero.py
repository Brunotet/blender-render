"""Offline tests (no bpy): hero-only sound effects locked to real motion events, pose exaggeration, character catalogue.
    python tests/test_hero.py"""
import json, math, os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
for p in (ROOT, os.path.join(ROOT, "scenes"), os.path.join(ROOT, "story")):
    sys.path.insert(0, p)
import audio, cast, posebake, syncfx

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  {info}" if info and not ok else ""))
    if not ok:
        fails.append(name)


# ---- 1. sound effects: hero only, on the clip's real foot-plants / hit frames ---------------------------------------
meta = syncfx.clipmeta()
check("clipmeta covers the library", len(meta) >= 80 and meta["Walk_Loop"]["plants"] and meta["Death01"]["hits"], str(len(meta)))
spec = dict(fps=24, characters=[dict(id="a", hero=True), dict(id="b"), dict(id="c")],
            shots=[dict(dur=4.0, actions=[dict(char="a", clip="Walk_Loop", at=0.5, dur=3.0), dict(char="b", clip="Walk_Loop", at=0, dur=4.0),
                                          dict(char="c", clip="Sword_Attack" if "Sword_Attack" in meta else "Punch_Cross", at=0.0, dur=1.0)])])
ev, total = audio.plan(spec)
steps = [e for e in ev if e["cat"] == "step"]
check("only the hero makes footsteps", steps and all(0.5 <= e["t"] < 3.5 for e in steps), str(steps[:3]))
check("no strike sound from an extra", not [e for e in ev if e["cat"] == "strike"])
period = meta["Walk_Loop"]["len"]
gaps = [round(b["t"] - a["t"], 3) for a, b in zip(steps, steps[1:])]
check("steps follow the measured walk cycle", gaps and abs(sum(gaps[1:]) / max(1, len(gaps) - 1) - period / len(meta["Walk_Loop"]["plants"])) < 0.12, str(gaps))
spec["characters"][2]["hero"] = True
ev2, _ = audio.plan(spec)
check("a second lead gets its strike sound on the hit frame", [e for e in ev2 if e["cat"] == "strike"])
spec["shots"][0]["actions"][1]["sfx"] = True
ev3, _ = audio.plan(spec)
check("an extra can opt in with sfx", len([e for e in ev3 if e["cat"] == "step"]) > len(steps))
p, h = syncfx.synced("Walk_Loop", 10.0, 2.0, 2.0, 24)
check("speed 2 doubles the step rate", len(p) >= 2 * len(syncfx.synced("Walk_Loop", 10.0, 2.0, 1.0, 24)[0]) - 1)
imp = syncfx.impacts(dict(fps=24, characters=[dict(id="a", hero=True)], shots=[dict(dur=3, actions=[dict(char="a", clip="Idle_Loop", move=dict(mode="fall", to=[0, 0]), at=0, dur=2.0)])]))
check("a hero fall ends with an impact", imp and abs(imp[0][0] - 2.0) < 1e-6, str(imp))

# ---- 2. exaggeration: bigger gestures, capped, legs nearly untouched ----------------------------------------------------
def quat(axis, deg):
    a = math.radians(deg) / 2
    return [math.cos(a)] + [math.sin(a) * c for c in axis]

def angle(q):
    return math.degrees(2 * math.acos(min(1.0, abs(q[0]))))

def pose(bone, q):
    return {(f'pose.bones["{bone}"].rotation_quaternion', i): q[i] for i in range(4)}

ref = pose("DEF-spine.002", quat((1, 0, 0), 0))
out = posebake.exaggerate(pose("DEF-spine.002", quat((1, 0, 0), 20)), ref, 1.0)
q = [out[(f'pose.bones["DEF-spine.002"].rotation_quaternion', i)] for i in range(4)]
check("spine swing is amplified (20 deg -> ~30)", 28 < angle(q) < 32, f"{angle(q):.1f}")
out = posebake.exaggerate(pose("DEF-upper_arm.L", quat((0, 1, 0), 150)), pose("DEF-upper_arm.L", quat((0, 1, 0), 0)), 1.0)
q = [out[(f'pose.bones["DEF-upper_arm.L"].rotation_quaternion', i)] for i in range(4)]
check("added rotation is capped", angle(q) <= 150 + 70.5, f"{angle(q):.1f}")
out = posebake.exaggerate(pose("DEF-thigh.L", quat((1, 0, 0), 30)), pose("DEF-thigh.L", quat((1, 0, 0), 0)), 1.0)
q = [out[(f'pose.bones["DEF-thigh.L"].rotation_quaternion', i)] for i in range(4)]
check("legs stay close to the original", 30 <= angle(q) <= 34, f"{angle(q):.1f}")
check("energy 0 leaves the pose alone", posebake.exaggerate(pose("DEF-spine.002", quat((1, 0, 0), 20)), ref, 0.0) == pose("DEF-spine.002", quat((1, 0, 0), 20)))
out = posebake.exaggerate(pose("DEF-spine.002", quat((1, 0, 0), 20)), ref, 2.0)
q = [out[(f'pose.bones["DEF-spine.002"].rotation_quaternion', i)] for i in range(4)]
check("energy 2 is stronger than energy 1", angle(q) > 35, f"{angle(q):.1f}")
n = math.sqrt(sum(x * x for x in q))
check("result stays a unit quaternion", abs(n - 1) < 1e-6)

# ---- 3. catalogue ----------------------------------------------------------------------------------------------------------
a = cast.resolve_look(dict(gender="female"), random.Random(5))
b = cast.resolve_look(dict(gender="female"), random.Random(5))
check("looks are deterministic per seed", a == b)
check("random looks differ person to person", len({json.dumps(cast.resolve_look(dict(gender="male"), random.Random(i)), sort_keys=True) for i in range(12)}) > 6)
for bad in (dict(outfit="spacesuit"), dict(hair="mohawk"), dict(skin="green"), dict(aura="pink"), dict(hair_color="rainbow")):
    try:
        cast.resolve_look(dict(gender="male", **bad), random.Random(1)); check(f"rejects {bad}", False)
    except ValueError as e:
        check(f"rejects {list(bad)[0]}", "have" in str(e))
try:
    cast.resolve_look(dict(gender="female", beard=True), random.Random(1)); check("beard on a woman rejected", False)
except ValueError:
    check("beard on a woman rejected", True)
check("arcane outfit brings an aura", cast.resolve_look(dict(gender="male", outfit="arcane"), random.Random(1))["aura"] == "cyan")

# ---- 4. director notes of the interpreter ---------------------------------------------------------------------------------
import interpret
words = " ".join(["word"] * 22)
flat = dict(scenes=[dict(time="day", narration=words, beats=[dict(shot="medium", focus="a")])])
good = dict(scenes=[dict(time="day", narration=words, beats=[dict(shot="wide", focus="a"), dict(shot="close", focus="a")])])
check("lint flags a long sentence on a single beat", any("2 beats" in n for n in interpret.lint(flat)), str(interpret.lint(flat)))
check("lint accepts varied beats", not interpret.lint(good), str(interpret.lint(good)))
mism = dict(scenes=[dict(time="day", narration="The sun rose over the hills.", beats=[dict(shot="wide", focus="a"), dict(shot="close", focus="a")])])
check("lint knows sunrise is not day", any("sunrise" in n.lower() or "time" in n.lower() for n in interpret.lint(mism)), str(interpret.lint(mism)))

# ---- 5. poses switch exactly on camera cuts; crossfades stay inside a shot --------------------------------------------------
class _C:
    def __init__(self, v): self.v, self.start = v, 0.0
    def sample(self, t, loop): return {('pose.bones["b"].location', 0): self.v}
a_, b_ = _C(0.0), _C(10.0)
base = dict(clip=_C(5.0), speed=1.0)
cut = [dict(start=1, dur=10, clip=a_, speed=1.0, loop=True, xf=6, xf_in=0, xf_out=0, energy=0.0),
       dict(start=11, dur=10, clip=b_, speed=1.0, loop=True, xf=6, xf_in=0, xf_out=0, energy=0.0)]
pz = [p[('pose.bones["b"].location', 0)] for p in posebake.compose(cut, 20, base)]
check("a cut switches on its exact frame (no frames between the two poses)", pz[9] == 0.0 and pz[10] == 10.0, str(pz[7:13]))
soft = [dict(cut[0], xf_in=6, xf_out=6), dict(cut[1], xf_in=6, xf_out=6)]
pz2 = [p[('pose.bones["b"].location', 0)] for p in posebake.compose(soft, 20, base)]
check("inside a shot the clips still crossfade", 0.0 < pz2[9] < 10.0 and 0.0 < pz2[10] < 10.0, str(pz2[7:13]))
old_style = [dict(start=1, dur=10, clip=a_, speed=1.0, loop=True, xf=6), dict(start=11, dur=10, clip=b_, speed=1.0, loop=True, xf=6)]
pz3 = [p[('pose.bones["b"].location', 0)] for p in posebake.compose(old_style, 20, base)]
check("segments without xf_in/xf_out behave as before", pz3 == pz2, str(pz3[7:13]))

import subprocess
if subprocess.run([sys.executable, os.path.join(HERE, "test_audio.py")]).returncode:
    fails.append("test_audio")

print("ALL PASS" if not fails else f"FAILED: {fails}")
sys.exit(1 if fails else 0)
