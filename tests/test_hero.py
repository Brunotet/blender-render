"""Offline tests (no bpy): hero-only sound effects locked to real motion events, pose exaggeration, character catalogue.
    python tests/test_hero.py"""
import math, json, os, random, sys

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


# ---- 6. a crowd is made of individuals: only the person the lead faces reacts; everybody has their own phase and speed ------------------
import copy, compile as SC, vocab
_vocab = vocab
check("ambient clips exist in the library", all(c in vocab.CLIPS for c, _ in vocab.AMBIENT + vocab.AMBIENT_LISTEN) and vocab.SOLO <= set(vocab.CLIPS) and vocab.TALK <= set(vocab.CLIPS))
sb0 = json.load(open(os.path.join(ROOT, "story", "cob_real.story.json")))


def crowd_run(do_extra, action="crouch"):
    sb = copy.deepcopy(sb0)
    sb["scenes"] = [dict(time="day", narration="A test.", beats=[dict(shot="medium", focus="villagers", secs=3.0, present=["villagers", "nunez"],
                                                                        do=[dict(who="villagers", action=action, secs=3.0, **do_extra)])])]
    sp = SC.compile_story(sb)
    sp = sp[0] if isinstance(sp, tuple) else sp
    pos = {c["id"]: c["pos"] for c in sp["characters"]}
    acts = [a for a in sp["shots"][0]["actions"] if a["char"].startswith("villagers_")]
    return sp, pos, acts


sp, pos, acts = crowd_run({})
crouchers = [a["char"] for a in acts if a["clip"] == "Crouch_Idle_Loop"]
hero = next(c["pos"] for c in sp["characters"] if c.get("hero"))
nearest = min((c for c in pos if c.startswith("villagers_")), key=lambda c: math.hypot(pos[c][0] - hero[0], pos[c][1] - hero[1]))
check("only one villager crouches", len(crouchers) == 1, str(crouchers))
check("the one who crouches is the villager nearest the lead", crouchers == [nearest], f"{crouchers} vs {nearest}")
check("the others carry on with their own calm idles", len(acts) == 15 and len({a["clip"] for a in acts if a["char"] not in crouchers}) >= 2, str({a["clip"] for a in acts}))
check("the one who crouches faces the lead", any(a["char"] in crouchers and a.get("move", {}).get("face_at") for a in acts))
check("no background villager is exaggerated", not [a for a in acts if a["char"] not in crouchers and "energy" in a])
sp2, _, acts2 = crowd_run({"sync": True})
check("sync: true makes the whole crowd crouch", sum(a["clip"] == "Crouch_Idle_Loop" for a in acts2) == 15)
sp3, _, acts3 = crowd_run({"react": 4})
check("react: 4 lets four crouch", sum(a["clip"] == "Crouch_Idle_Loop" for a in acts3) == 4)
sp4, _, acts4 = crowd_run({}, action="talk")
talk = sum(a["clip"] == "Idle_Talking_Loop" for a in acts4)
check("when talking, a few speak and the rest listen", 2 <= talk <= 8 and talk < 15, str(talk))
sp5, _, acts5 = crowd_run({}, action="dance")
check("dancing is shared by everyone", sum(a["clip"] == "Dance_Loop" for a in acts5) == 15)
check("each dancer has an own phase, speed and start", len({a["phase"] for a in acts5}) >= 12 and len({a["speed"] for a in acts5}) >= 12 and len({a["at"] for a in acts5}) >= 12,
      f'{len({a["phase"] for a in acts5})} {len({a["speed"] for a in acts5})} {len({a["at"] for a in acts5})}')
spa, _, acta = crowd_run({})
check("the same story gives the same crowd every time", [(a["char"], a["clip"]) for a in acta] == [(a["char"], a["clip"]) for a in acts])


sb_f = copy.deepcopy(sb0)
sb_f["scenes"] = [sb0["scenes"][6]]
sb_f["scenes"][0]["beats"] = sb_f["scenes"][0]["beats"][:1]
spf = SC.compile_story(sb_f)
spf = spf[0] if isinstance(spf, tuple) else spf
cam0 = spf["shots"][0]["camera"]
check("a journey too long for its beat: the camera stays with the traveller, not on the empty goal", cam0["target"].get("char") == "nunez", str(cam0["target"]))


# ---- 5. cinematic coverage: journeys, close-ups, cuts, falls ---------------------------------------------------------
def story_of(beats, narration="He walks. He looks.", world="cliff_valley"):
    b = copy.deepcopy(sb0)
    b["scenes"] = [dict(time="day", narration=narration, beats=beats)]
    return SC.compile_story(b)[0]


far = story_of([dict(shot="wide", focus="nunez", secs=2.0, present=["nunez"],
                     do=[dict(who="nunez", action="walk", **{"from": {"at": "valley_floor", "offset": [0, 40]}}, to={"at": "valley_floor", "offset": [0, -30]}, secs=2.0)])])
fd = sum(x["dur"] for x in far["shots"])
check("a 70 m walk in a 2 s beat is not fast-forwarded and does not take half a minute", fd <= 12.0 and not [a for sh in far["shots"] for a in sh["actions"] if a["clip"] == "Walk_Loop" and a.get("speed", 1) > 1.31], f"{fd:.1f}s")
check("the long journey is a jog (a natural gait), then a cut to the arrival", any(a["clip"] == "Jog_Fwd_Loop" for sh in far["shots"] for a in sh["actions"]))
away = story_of([dict(shot="wide", focus="nunez", secs=3.0, present=["nunez"], do=[dict(who="nunez", action="talk", to={"at": "valley_floor", "offset": [0, -250]}, secs=3.0)]),
                 dict(shot="medium", focus="nunez", secs=3.0, do=[dict(who="nunez", action="gasp", to={"at": "valley_floor", "offset": [200, -250]}, secs=3.0)])], narration="He speaks. He gasps.")
ad = [sh["dur"] for sh in away["shots"]]
check("a far walk to the place of an action done on the spot (talk, gasp) is budgeted like any journey: no shot runs for minutes", max(ad) < 15.0 and sum(ad) < 40.0, f"max {max(ad):.0f}s total {sum(ad):.0f}s")
back = story_of([dict(shot="medium", focus="nunez", secs=1.5, present=["nunez"], do=[dict(who="nunez", action="walk", **{"from": {"at": "valley_floor", "offset": [0, 0]}}, to={"at": "valley_floor", "offset": [0, 3]}, secs=1.5)]),
                 dict(shot="medium", focus="nunez", secs=1.0, do=[dict(who="nunez", action="walk", to={"at": "valley_floor", "offset": [0, -1]}, secs=1.0)])], narration="He walks. He walks back.")
import motion as _MO
_t0, _mv, _pace = 0.0, [], 0.0
for _sh in back["shots"]:
    for _a in _sh["actions"]:
        if "move" in _a and _a["clip"] in _vocab.LOCO:
            _mv.append((_t0 + _a["at"], _t0 + _a["at"] + _a["dur"], _a["move"])); _pace = max(_pace, _vocab.LOCO[_a["clip"]] * _a.get("speed", 1.0))
    _t0 += _sh["dur"]
_c0 = back["characters"][0]
_tr = _MO.build((_c0["pos"][0], _c0["pos"][1], math.radians(_c0.get("rot_z", 0))), _mv)
_vm = max(math.hypot(_tr.sample((i + 1) / 24)[0] - _tr.sample(i / 24)[0], _tr.sample((i + 1) / 24)[1] - _tr.sample(i / 24)[1]) * 24 for i in range(int(_t0 * 24)))
check("a walk back the way he came (a reversal) is given the time to turn: nobody zips off faster than 1.3x the stride's pace", _vm < 1.3 * _pace and len(_mv) >= 2, f"{_vm:.2f} m/s vs pace {_pace:.2f}, {len(_mv)} moves")
near = story_of([dict(shot="medium", focus="nunez", secs=2.5, present=["nunez"],
                      do=[dict(who="nunez", action="walk", **{"from": {"at": "valley_floor", "offset": [0, 0]}}, to={"at": "valley_floor", "offset": [0, 3]}, secs=2.5)])])
check("a short walk stays a walk", [a["clip"] for sh in near["shots"] for a in sh["actions"]][:1] == ["Walk_Loop"])

LONG = "He speaks to them for a long time and tells them everything about the mountains, the snow and the sky that he has seen."
talk = story_of([dict(shot="wide", focus="nunez", secs=7.0, present=["nunez"], do=[dict(who="nunez", action="talk", secs=7.0)])], narration=LONG)
sz = [(sh["camera"]["from"]["dist"], sh["camera"].get("frame")) for sh in talk["shots"]]
check("a 7 s beat is cut into several angles (hard cuts)", len(talk["shots"]) >= 2, str(sz))
check("the cuts get closer to the person: one has a bust frame", any(f == "bust" for _, f in sz), str(sz))
check("the cuts do not shorten the beat", sum(sh["dur"] for sh in talk["shots"]) >= 6.95, str(sum(sh["dur"] for sh in talk["shots"])))
check("only the first piece carries the narration", [bool(sh.get("narration")) for sh in talk["shots"]] == [True] + [False] * (len(talk["shots"]) - 1))
check("cuts at different angles (not the same camera twice in a row)", all(talk["shots"][k]["camera"]["from"] != talk["shots"][k + 1]["camera"]["from"] for k in range(len(talk["shots"]) - 1)))
check("every action starts inside its piece", all(0 <= a["at"] < sh["dur"] for sh in talk["shots"] for a in sh["actions"]))

# dead air: a 7 s beat under a one-second sentence is squeezed, the voice never waits long for the picture
brief = story_of([dict(shot="wide", focus="nunez", secs=7.0, present=["nunez"], do=[dict(who="nunez", action="talk", secs=7.0)])], narration="He speaks.")
bd = sum(sh["dur"] for sh in brief["shots"])
check("a 7 s beat under a one-second sentence is squeezed (no long silence)", bd <= 4.6, f"{bd:.1f}s")
check("the squeezed talk keeps its own beat length at least the minimum", bd >= 1.6)
multi = story_of([dict(shot="wide", focus="nunez", secs=6.0, present=["nunez"], do=[dict(who="nunez", action="talk", secs=6.0)]),
                  dict(shot="close", focus="nunez", secs=6.0, do=[dict(who="nunez", action="gasp", secs=6.0)]),
                  dict(shot="medium", focus="nunez", secs=6.0, do=[dict(who="nunez", action="talk", secs=6.0)])], narration="He speaks. He gasps. He stops.")
md = sum(sh["dur"] for sh in multi["shots"])
check("three 6 s beats under three short sentences take about as long as the voice", md <= 12.5, f"{md:.1f}s")

fall = story_of([dict(shot="wide", focus="nunez", secs=3.0, present=["nunez"],
                      do=[dict(who="nunez", action="fall", **{"from": {"at": "cliff_top", "offset": [0, 0]}}, to={"at": "valley_floor", "offset": [0, 0]}, secs=3.0)])], narration="He falls.")
kinds = [(sh["camera"]["from"]["dist"], sh["dur"]) for sh in fall["shots"]]
check("a fall is cut into lead-in, the fall itself and the landing (hard cuts)", len(fall["shots"]) >= 3, str(kinds))
check("the landing comes from a different, closer angle than the fall", fall["shots"][-1]["camera"]["from"]["dist"] < fall["shots"][-2]["camera"]["from"]["dist"] if len(fall["shots"]) >= 3 else False, str(kinds))
import types
for _m in ("bpy", "mathutils", "bpy_extras", "bpy_extras.object_utils"):
    sys.modules.setdefault(_m, types.ModuleType(_m))
import director, vocab as _V
bad = [(nm, director.validate(sp_, list(_V.CLIP_LEN) + list(_V.LOCO))) for nm, sp_ in (("far", far), ("near", near), ("talk", talk), ("fall", fall))]
check("the director accepts every cut shot list", not [b_ for b_ in bad if b_[1]], str(bad))


# ---- 5b. body-state continuity: no standing up through the floor, no second fall from the ground, no pose that jumps ------------------
def timeline(story, cid):
    t, acts = 0.0, []
    for sh in story["shots"]:
        acts += [(t + a["at"], a) for a in sh["actions"] if a["char"] == cid]
        t += sh["dur"]
    return sorted(acts, key=lambda x: x[0])


def mismatches(acts):
    st, bad = None, []
    for t, a in acts:
        c = a["clip"]
        fall = (a.get("move") or {}).get("mode") == "fall"
        need, left = _V.BODY.get(c, ("UP", "UP"))
        if c == "Death01" and a.get("skip"):
            need, left = "LIE", "LIE"                                  # the held lying pose
        if st is not None and st != need and not (fall and st == "SLIDE"):
            bad.append((round(t, 2), c, st, need))
        st = left
    return bad


FALL = dict(who="nunez", action="fall", to={"at": "valley_floor", "offset": [0, 0]})
seqy = story_of([dict(shot="wide", focus="nunez", secs=3.0, present=["nunez"], do=[dict(who="nunez", action="slip", secs=0.8, **{"from": {"at": "cliff_top", "offset": [0, 0]}}), dict(FALL, secs=2.0)]),
                 dict(shot="low", focus="nunez", secs=2.0, do=[dict(who="nunez", action="collapse", secs=2.0)]),
                 dict(shot="medium", focus="nunez", secs=2.0, do=[dict(who="nunez", action="talk", secs=2.0)]),
                 dict(shot="wide", focus="nunez", secs=3.0, do=[dict(who="nunez", action="walk", to={"at": "valley_floor", "offset": [0, 8]}, secs=3.0)])],
                narration="He slips. He falls. He lies still. He gets up. He walks away.")
tl = timeline(seqy, "nunez")
names = [a["clip"] for _, a in tl]
check("slip -> fall -> landing -> get up -> walk: every action starts from the body state the previous one left", not mismatches(tl), str(mismatches(tl)) + " " + str(names))
check("the slip is a short moment of losing the footing right before the tumble", any(a["clip"] == "Slide_Start" and a["dur"] <= _V.SLIP_LEAD + 1e-6 for _, a in tl)
      and [a["clip"] for _, a in tl][[i for i, (_, a) in enumerate(tl) if a["clip"] == "Slide_Start"][0] + 1] == "Jump_Loop", str(names))
check("a long fall ends lying on the ground (hard landing)", "Hit_Knockback" in names, str(names))
check("collapse after that landing is not a second fall (the lying body is held)", not [1 for _, a in tl if a["clip"] == "Death01" and not a.get("skip")] and any(a["clip"] == "Death01" and a.get("skip") for _, a in tl), str(names))
check("he gets up (LayToIdle) before he walks or talks again", "LayToIdle" in names and names.index("LayToIdle") > names.index("Hit_Knockback") and
      any(n in _V.LOCO or n.startswith("Idle_Talk") for n in names[names.index("LayToIdle") + 1:]), str(names))
land = [t for t, a in tl if a["clip"] == "Hit_Knockback"][0]; ff = [(t, a) for t, a in tl if a["clip"] == "Jump_Loop"][0]
check("the landing starts exactly when the fall ends", abs(land - (ff[0] + ff[1]["dur"])) < 0.05, f"{land} vs {ff[0] + ff[1]['dur']}")
rest = story_of([dict(shot="wide", focus="nunez", secs=3.0, present=["nunez"], do=[dict(who="nunez", action="collapse", secs=2.0)]),
                 dict(shot="medium", focus="nunez", secs=2.5, do=[dict(who="love", action="talk", secs=2.5)]),
                 dict(shot="medium", focus="nunez", secs=2.5, do=[dict(who="nunez", action="wake", secs=2.5)])], narration="He faints. She speaks. He wakes.")
rl = [a["clip"] for _, a in timeline(rest, "nunez")]
check("somebody left lying stays lying through a beat of his own that has no action", rl[:3] == ["Death01", "Death01", "LayToIdle"] and not mismatches(timeline(rest, "nunez")), str(rl))
sit = story_of([dict(shot="medium", focus="nunez", secs=3.0, present=["nunez"], do=[dict(who="nunez", action="walk", to={"at": "valley_floor", "offset": [0, 3]}, secs=1.5), dict(who="nunez", action="sit", secs=2.0)]),
                dict(shot="medium", focus="nunez", secs=3.0, do=[dict(who="nunez", action="walk", to={"at": "valley_floor", "offset": [0, 7]}, secs=3.0)])], narration="He sits down. He leaves.")
sl = [a["clip"] for _, a in timeline(sit, "nunez")]
check("sitting down plays the sit-down and getting up plays the stand-up (no popping into a chair)", "Sitting_Enter" in sl and "Sitting_Exit" in sl and not mismatches(timeline(sit, "nunez")), str(sl))
import lying
check("lying lifts the root (no sinking), standing does not", lying.lift_at("Death01", 1.0) > 0.07 and lying.lift_at("Death01", 0.0) == 0.0 and lying.lift_at("LayToIdle", 1.0) == 0.0)
check("the lift follows a held lying pose (skip)", lying.offset([(1.0, 3.0, "Death01", 1.0, 1.0, 2.4)], 2.0) > 0.07)
check("the director accepts the lying shot lists", not director.validate(seqy, list(_V.CLIP_LEN) + list(_V.LOCO)))


# ---- 5c. everybody is different: own resting pose, own walk, own posture; the camera does not repeat itself ----------------------------------
q1, q2 = posebake.make_quirk(101), posebake.make_quirk(202)
PB = {('pose.bones["DEF-head"].rotation_quaternion', 0): 1.0, ('pose.bones["DEF-head"].rotation_quaternion', 1): 0.0, ('pose.bones["DEF-head"].rotation_quaternion', 2): 0.0,
      ('pose.bones["DEF-head"].rotation_quaternion', 3): 0.0, ('pose.bones["DEF-upper_arm.L"].rotation_quaternion', 0): 1.0, ('pose.bones["DEF-upper_arm.L"].rotation_quaternion', 1): 0.0,
      ('pose.bones["DEF-upper_arm.L"].rotation_quaternion', 2): 0.0, ('pose.bones["DEF-upper_arm.L"].rotation_quaternion', 3): 0.0, ('pose.bones["DEF-hips"].location', 2): 0.9}
a1, a2 = q1(PB), q2(PB)
check("two characters get different postures", a1 != a2 and a1 != PB)
check("a quirk never turns a bone by more than 8 degrees", all(2 * math.acos(min(1.0, abs(v[('pose.bones["%s"].rotation_quaternion' % b, 0)]))) <= math.radians(8.0) + 1e-6 for v in (a1, a2) for b in ("DEF-head", "DEF-upper_arm.L")))
check("the same seed gives the same posture", posebake.make_quirk(101)(PB) == a1)
check("the lead has no quirk", posebake.make_quirk(0) is None and posebake.make_quirk(None) is None)
check("the hips (and everything that is not a rotation of a listed bone) are untouched", a1[('pose.bones["DEF-hips"].location', 2)] == 0.9)
crowd = story_of([dict(shot="wide", focus="villagers", secs=3.0, present=["nunez", "villagers"], do=[dict(who="villagers", action="walk", to={"at": "villagers", "offset": [0, 3]}, secs=4.0)])])
ents = [c for c in crowd["characters"] if c["id"].startswith("villagers_")]
check("a crowd has different resting poses / postures", len({c.get("idle", "Idle_Loop") for c in ents}) > 1 and len({c.get("quirk") for c in ents}) == len(ents), str([(c.get("idle"), c.get("quirk")) for c in ents]))
walks = {a["clip"] for sh in crowd["shots"] for a in sh["actions"] if a["char"].startswith("villagers_") and a["clip"].startswith("Walk")}
check("the crowd does not all walk the same way", len(walks) > 1, str(walks))
check("the lead keeps the plain idle and walk", not [c for c in crowd["characters"] if c.get("hero") and (c.get("idle") or c.get("quirk"))])
def moves_of(st):
    ks = []
    for sh in st["shots"]:
        fr_, to_ = sh["camera"]["from"], sh["camera"]["to"]
        ks.append("orbit" if abs(to_["az"] - fr_["az"]) > 20 else "push" if to_["dist"] < fr_["dist"] - 0.05 else "pull" if to_["dist"] > fr_["dist"] + 0.05
                  else "zoom" if to_["lens"] != fr_["lens"] else "static")
    return ks


tri = story_of([dict(shot="medium", focus="nunez", secs=2.5, present=["nunez"], do=[dict(who="nunez", action="talk", secs=2.5)]) for _ in range(4)], narration="He talks. He talks. He talks. He talks.")
kinds = moves_of(tri)
check("neighbouring cuts do not use the same camera move", all(kinds[k] != kinds[k + 1] for k in range(len(kinds) - 1)), str(kinds))
check("four talking cuts use at least three different moves", len(set(kinds)) >= 3, str(kinds))
orb = story_of([dict(shot="wide", focus="nunez", secs=2.5, move="orbit", present=["nunez"], do=[dict(who="nunez", action="talk", secs=2.5)])], narration="He talks.")
big = max(abs(sh["camera"]["to"]["az"] - sh["camera"]["from"]["az"]) for sh in orb["shots"])
check("an orbit sweeps 35 degrees or more (exaggerated, not a drift)", big >= 35, f"{big}")
push = story_of([dict(shot="wide", focus="nunez", secs=2.5, move="push", present=["nunez"], do=[dict(who="nunez", action="talk", secs=2.5)])], narration="He talks.")
c0 = push["shots"][0]["camera"]
check("a push on a wide shot closes in by a third or more", c0["to"]["dist"] <= 0.7 * c0["from"]["dist"], str((c0["from"]["dist"], c0["to"]["dist"])))
check("the director accepts the new moves", not director.validate(tri, list(_V.CLIP_LEN) + list(_V.LOCO)) and not director.validate(crowd, list(_V.CLIP_LEN) + list(_V.LOCO)))



# ---- 5d. staging: people in a scene relate to each other (crowd rings round the lead, listeners face the speaker, lovers stand close) -------------
def staged(beats, narration="A test."):
    sb = copy.deepcopy(sb0)
    sb["scenes"] = [dict(time="day", narration=narration, beats=beats)]
    c = SC.Compiler(sb, None, 24, None)
    return c, c.run()


def facing(c, a, b):
    ya = c.chars[a]["yaw"]; pa, pb = c.chars[a]["pos"], c.chars[b]["pos"]
    d = (pb[0] - pa[0], pb[1] - pa[1]); n = math.hypot(*d) or 1.0
    return math.degrees(math.acos(max(-1.0, min(1.0, (math.sin(ya) * d[0] - math.cos(ya) * d[1]) / n))))


VF = {"at": "valley_floor", "offset": [0, 0]}
LEAD = dict(shot="wide", focus="nunez", secs=2.0, present=["nunez"], do=[dict(who="nunez", action="stand", secs=2.0, **{"from": VF})])
cs, spec_s = staged([LEAD, dict(shot="medium", focus="villagers", secs=3.0, present=["villagers"], do=[dict(who="villagers", action="talk", secs=3.0)])])
vs = list(cs.groups["villagers"]); hp = cs.chars["nunez"]["pos"]
dd = [math.hypot(cs.chars[m]["pos"][0] - hp[0], cs.chars[m]["pos"][1] - hp[1]) for m in vs]
check("a crowd that talks to the lead stands round him, not scattered over the field", max(dd) <= 8.0 and min(dd) >= 1.5, str([round(x, 1) for x in dd]))
check("every one of them faces him (nobody talks to a back)", max(facing(cs, m, "nunez") for m in vs) <= 25, str(sorted(round(facing(cs, m, "nunez")) for m in vs)))
cen = (sum(cs.chars[m]["pos"][0] for m in vs) / len(vs), sum(cs.chars[m]["pos"][1] for m in vs) / len(vs))
ya = cs.chars["nunez"]["yaw"]; vv = (cen[0] - hp[0], cen[1] - hp[1]); ang_h = math.degrees(math.acos(max(-1, min(1, (math.sin(ya) * vv[0] - math.cos(ya) * vv[1]) / (math.hypot(*vv) or 1)))))
check("the lead faces the people who talk to him", ang_h <= 40, f"{ang_h:.0f}")
check("staging adds no errors", not cs.errs, str(cs.errs))
gasps = [a["char"] for sh in spec_s["shots"] for a in sh["actions"] if a["clip"] == "Hit_Chest"]
check("when the lead has just arrived among them, the nearest react", 1 <= len(set(gasps)) <= 4, str(gasps))
check("the staged shot list passes the director", not director.validate(spec_s, list(_V.CLIP_LEN) + list(_V.LOCO)))
cs2, spec_s2 = staged([LEAD, dict(shot="medium", focus="villagers", secs=3.0, present=["villagers"], do=[dict(who="villagers", action="talk", secs=3.0)])])
check("the same story is staged the same way every time", [(a["char"], a["clip"], a.get("move")) for sh in spec_s["shots"] for a in sh["actions"]] == [(a["char"], a["clip"], a.get("move")) for sh in spec_s2["shots"] for a in sh["actions"]])
cp, spec_p = staged([LEAD, dict(shot="medium", focus="love", secs=3.0, present=["love"], do=[dict(who="love", action="stand", secs=3.0)])], narration="He loves her.")
dpair = math.hypot(cp.chars["nunez"]["pos"][0] - cp.chars["love"]["pos"][0], cp.chars["nunez"]["pos"][1] - cp.chars["love"]["pos"][1])
check("two lovers stand close and face each other", dpair <= 2.4 and facing(cp, "nunez", "love") <= 25 and facing(cp, "love", "nunez") <= 25, f"{dpair:.1f} {facing(cp, 'nunez', 'love'):.0f} {facing(cp, 'love', 'nunez'):.0f}")
cq, _ = staged([LEAD, dict(shot="medium", focus="love", secs=3.0, present=["love"], do=[dict(who="love", action="stand", secs=3.0)])], narration="She waits.")
check("nothing in the words about love: she is left where the story put her", math.hypot(cq.chars["nunez"]["pos"][0] - cq.chars["love"]["pos"][0], cq.chars["nunez"]["pos"][1] - cq.chars["love"]["pos"][1]) > 5.0)
cl, _ = staged([LEAD, dict(shot="medium", focus="love", secs=3.0, present=["love"], do=[dict(who="love", action="talk", secs=3.0)])], narration="She speaks.")
check("somebody who speaks to the lead stands face to face with him", math.hypot(cl.chars["nunez"]["pos"][0] - cl.chars["love"]["pos"][0], cl.chars["nunez"]["pos"][1] - cl.chars["love"]["pos"][1]) <= 2.4 and facing(cl, "love", "nunez") <= 25)


# ---- 5e. the voice says it when the picture shows it ----------------------------------------------------------------------------------------
import cues
SENT = "A mountaineer named Nunez falls down a cliff into a hidden valley where every person has been blind for generations."
dl, wd = cues.delay_for(SENT, 7.5, [("walk", 0.0), ("slip", 3.9), ("fall", 4.2)])
check("the first verb the picture acts out is found (falls)", wd == "fall", str(wd))
check("the voice is held back until the fall starts (2.4 s cap, the film's opening)", 1.8 <= dl <= cues.MAX_DELAY, str(dl))
check("inside the film the voice may lead the picture by a moment instead of pausing for long", cues.delay_for(SENT, 7.5, [("fall", 4.2)], cues.MID_DELAY)[0] <= cues.MID_DELAY)
check("an action that happens before its word needs no delay", cues.delay_for("He falls.", 1.0, [("fall", 0.1)])[0] == 0.0)
check("irregular and related verbs match (fell, tumbles, ran ~ run)", cues.delay_for("He fell.", 1.0, [("tumble", 1.5)])[1] == "fell" or cues.delay_for("He fell.", 1.0, [("tumble", 1.5)])[1] == "fall", str(cues.delay_for("He fell.", 1.0, [("tumble", 1.5)])))
check("no verb in common: no delay", cues.delay_for("The sky is blue.", 2.0, [("walk", 3.0)]) == (0.0, None))
spn = story_of([dict(shot="wide", focus="nunez", secs=2.0, present=["nunez"], do=[dict(who="nunez", action="walk", **{"from": {"at": "cliff_top", "offset": [0, 3]}}, to={"at": "cliff_top", "offset": [0, 0]}, secs=2.0)]),
                dict(shot="wide", focus="nunez", secs=3.0, present=["nunez"], do=[dict(who="nunez", action="slip", secs=0.8), dict(FALL, secs=2.0)]),
                dict(shot="low", focus="nunez", secs=2.0, do=[dict(who="nunez", action="collapse", secs=2.0)])],
               narration="A mountaineer named Nunez falls down a cliff into a hidden valley where every person has been blind for generations.")
nd = spn["shots"][0].get("narration_delay", 0.0)
tf = 0.0
for sh in spn["shots"]:
    if any((a.get("move") or {}).get("mode") == "fall" for a in sh["actions"]):
        tf += min(a["at"] for a in sh["actions"] if (a.get("move") or {}).get("mode") == "fall"); break
    tf += sh["dur"]
word_t = dict((w_, t_) for w_, t_ in reversed(cues.word_times(spn["shots"][0]["narration"], 7.5)))["fall"]
check("a sentence spread over several beats: the compiler holds the voice so that 'falls' is spoken as the fall starts (or as late as the cap allows)", nd > 0.5 and (abs((0.15 + nd + word_t) - tf) < 1.2 or abs(nd - cues.MAX_DELAY) < 1e-6), f"delay {nd} fall at {tf:.2f} word at {word_t:.2f}")
check("the delayed voice still fits its scene", sum(sh["dur"] for sh in spn["shots"]) >= nd + 7.0, str(sum(sh["dur"] for sh in spn["shots"])))

class _P:
    start, len = 0.0, 10.0
    def sample(self, t, loop): return {('pose.bones["b"].location', 0): t % 10.0}


ph = lambda v: posebake.compose([dict(start=1, dur=5, clip=_P(), speed=1.0, loop=True, xf=0, xf_in=0, xf_out=0, energy=0.0, phase=v)], 5, dict(clip=_P(), speed=1.0))[2][('pose.bones["b"].location', 0)]
check("a loop part-way through its cycle starts at another pose", abs(ph(0.0) - ph(0.5)) > 4.0, f"{ph(0.0)} {ph(0.5)}")
bi = posebake.compose([], 4, dict(clip=_P(), speed=1.0, phase=0.3))[0][('pose.bones["b"].location', 0)]
check("the idle base also takes a phase", abs(bi - 3.0) < 1e-6, str(bi))

import subprocess
for _t in ("test_motion.py", "test_netget.py", "test_audio.py", "test_direct.py", "test_designed_things.py", "test_propcheck.py", "test_facing_repair.py", "test_motion_soft.py", "test_props_textures.py"):
    if subprocess.run([sys.executable, os.path.join(HERE, _t)]).returncode:
        fails.append(_t[:-3])

print("ALL PASS" if not fails else f"FAILED: {fails}")
sys.exit(1 if fails else 0)
