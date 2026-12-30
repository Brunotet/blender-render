"""The motion designer: asks the agent for ONE movement as a POSE SCRIPT (see scenes/motion_synth.py), timed to the beat and to the narrator's words.

    design(req, rig)  ->  {"script": pose script (validated: every limb reachable, feet on the floor, speeds possible), "model": who answered, "rounds": n}

Nothing the agent says is executed: it is JSON that is validated by the solver itself (the same FK/IK that Blender's pose will show). Problems go back to
the agent as plain sentences ("hand_r cannot reach its target at t=0.60, short by 0.31 m ...") for up to ROUNDS repair rounds; after that MotionDesignError
is raised and the caller (story/perform.py) keeps the library clip for that one action and says so in the report. Designs are cached on disk by request.
"""
import hashlib, json, math, os, re, sys, concurrent.futures as cf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "scenes"))
import numpy as np
import agent
import motion_synth as MS

VERSION = 3
ROUNDS = 2
CACHE = os.environ.get("MOTION_DESIGN_CACHE", os.path.join(HERE, "motioncache"))


class MotionDesignError(Exception):
    def __init__(self, msg, problems=None):
        super().__init__(msg)
        self.problems = problems or []


def rig_card(rig):
    """The measured body, in the coordinates the agent writes in."""
    ch = rig.to_char
    sh = ch(rig.head["DEF-upper_arm.L"]); hip = ch(rig.head["DEF-thigh.L"]); ank = ch(rig.ank0["L"])
    return (f"BODY (metres, [f,u,l]; this mannequin is {ch(rig.tail['DEF-head'])[1]:.2f} m tall): standing pelvis [0,{ch(rig.head['DEF-hips'])[1]:.2f},0]; "
            f"shoulder joints [{sh[0]:.2f},{sh[1]:.2f},+-{abs(sh[2]):.2f}]; hip joints u {hip[1]:.2f}, l +-{abs(hip[2]):.2f}; standing ankles [{ank[0]:.2f},{rig.ank_h:.2f},+-{abs(ank[2]):.2f}] "
            f"(a foot key is the ANKLE target: u is the height ABOVE standing, 0 = foot flat on the floor, 0.3 = knee-high lift); head top u {ch(rig.tail['DEF-head'])[1]:.2f}; "
            f"relaxed hands hang near [-0.04,0.94,+-0.26]. Reach: an arm reaches {sum(rig.l_arm):.2f} m from its shoulder joint (a hand above the head: u up to ~1.95, "
            f"arms straight out forward: f up to ~0.55); a leg reaches {sum(rig.l_leg):.2f} m from its hip joint (deepest useful crouch: pelvis u ~0.50).")


SYSTEM = """You are a master character animator. Design ONE movement for a 3D human as a POSE SCRIPT in JSON. A solver turns your keyframes into bone rotations
with IK, so you give POSITIONS of hands, feet and pelvis, plus torso lean and head angles. Everything you do must be physically possible and look like a real
person acting: weight shifts, anticipation before a big move, follow-through after it, the head leading the body, asymmetry, hands never frozen.

COORDINATES: every position is [f, u, l] = [forward, up, left of the character] in metres, origin = the floor under the standing pelvis. Angles are degrees.

{card}

CHANNELS of a key (all optional; a channel you never mention relaxes: arms hang, feet stay planted where they stand, torso upright):
 "pelvis":[f,u,l] hip centre (crouch = lower u, step/climb/rise = change u and f);  "pelvis_yaw": deg (+ turns the hips left)
 "lean":[pitch,roll,yaw] torso bend: pitch + bends forward, roll + leans left, yaw + twists the shoulders left
 "head":[pitch,yaw,roll]: pitch + looks down (-20 looks up), yaw + looks left; relative to the character, not the torso
 "hand_l","hand_r":[f,u,l] WRIST target;  "elbow_l","elbow_r":[f,u,l] where the elbow points (optional: raise an elbow, tuck it)
 "foot_l","foot_r":[f,u,l] ANKLE target (see BODY);  "knee_l","knee_r": [f,u,l] where the knee points (optional);  "foot_yaw_l/r", "foot_pitch_l/r": deg
Time: each key has "s" = seconds from the start (first key s=0, last key s = the duration); use the WORD TIMES to land the strongest pose ON the word it illustrates.
RULES:
 - 5 to 10 keys. Start and end in a relaxed standing pose (so it blends with what comes before/after) unless the action HOLDS its final pose (then say "hold": true).
 - If the pelvis moves more than 10 cm sideways/forward or changes height, give foot_l and foot_r in every key (planted feet repeat the same target; a step = lift u to 0.08-0.15 and move f/l).
 - Reaching or climbing: the hands go where the thing is; lean toward it; pelvis follows. Climbing up a vertical pole: pelvis rises, hands alternate above the head, feet alternate on the pole.
 - Hands hold or touch things at points in front of the body, e.g. holding a spoon to the mouth: hand [0.22,1.40,+-0.05] with head pitch 8.
 - Speeds: a hand moves at most 6 m/s, the pelvis at most 3 m/s. Do not make everything symmetric. No dead time: something moves in every key.
 - The motion must show the ACTION, readable from a wide camera: big, clear poses, not twitches.
OUTPUT: ONLY this JSON, no fences, no commentary: {{"keys":[{{"s":0,...}},...],"hold":false,"note":"one line on what the pose sequence shows"}}
Format example (a different action, to show the syntax only, do not copy its poses): {{"keys":[{{"s":0,"pelvis":[0,0.92,0]}},{{"s":0.6,"pelvis":[0.05,0.88,0],"lean":[10,0,0],"hand_r":[0.4,1.3,-0.15],"head":[-5,10,0]}},{{"s":1.2,"pelvis":[0,0.92,0]}}],"hold":false,"note":"reach out"}}"""


def words_timeline(text, speech_dur):
    """[(word, seconds from the start of the speech)] by letter weights; commas/full stops are short pauses (same model as cues.word_times)."""
    toks = re.findall(r"[A-Za-zÀ-ÿ'’-]+|[,;:—–.!?]", str(text))
    ws = [((1.05 if t in ",;:—–" else 1.4) if not t[0].isalpha() else max(2.0, float(len(t)))) for t in toks]
    tot = sum(ws) or 1.0
    out, acc = [], 0.0
    for t, w in zip(toks, ws):
        if t[0].isalpha():
            out.append((t, speech_dur * acc / tot))
        acc += w
    return out


def _fmt_words(words, lo, hi):
    ws = [f"{w} {t - lo:.1f}" for w, t in words if lo - 0.05 <= t <= hi]
    return ", ".join(ws) if ws else "(no speech during this action)"


def make_prompt(req, card):
    lines = [f"ACTION: {req['verb']}"]
    if req.get("sentence"):
        lines.append(f"NARRATION (spoken while this happens): {req['sentence']}")
    lines.append(f"DURATION: {req['dur']:.2f} s - design for exactly this length (the last key is at s={req['dur']:.2f})")
    if req.get("words"):
        lines.append("WORD TIMES (seconds from the start of the action): " + req["words"])
    lines.append(f"CHARACTER: {req.get('who', 'a person')}")
    if req.get("scene"):
        lines.append(f"SCENE: {req['scene']}")
    if req.get("props"):
        lines.append("OBJECTS NEAR HIM (character frame): " + req["props"])
    if req.get("prev"):
        lines.append(f"JUST BEFORE: {req['prev']}")
    if req.get("next"):
        lines.append(f"RIGHT AFTER: {req['next']}")
    lines.append("LOOP: " + ("yes, the last pose equals the first so it repeats seamlessly" if req.get("loop") else "no"))
    return "\n".join(lines)


def request_key(req):
    keep = {k: req.get(k) for k in ("verb", "sentence", "dur", "loop", "who", "props", "words", "prev", "next", "scene")}
    keep["dur"] = round(float(keep["dur"]), 2)
    return hashlib.sha1((json.dumps(keep, sort_keys=True) + f"|v{VERSION}").encode()).hexdigest()[:16]


def normalise(obj, req):
    """The agent's reply -> a pose script of exactly the requested length (keys by seconds -> phase)."""
    if not isinstance(obj, dict):
        raise ValueError("the reply is not a JSON object")
    s = obj.get("script") if isinstance(obj.get("script"), dict) else obj
    keys = s.get("keys")
    if not isinstance(keys, list) or not keys:
        raise ValueError("no keys[] in the reply")
    dur = float(req["dur"])
    out = []
    for k in keys:
        if not isinstance(k, dict):
            raise ValueError("every key must be an object")
        k = dict(k)
        if "s" in k and "t" not in k:
            try:
                k["t"] = max(0.0, min(1.0, float(k.pop("s")) / dur))
            except (TypeError, ValueError):
                raise ValueError("key s must be a number of seconds")
        k.pop("s", None)
        out.append(k)
    out.sort(key=lambda k: k.get("t", 0))
    if out and isinstance(out[0].get("t"), (int, float)):
        out[0]["t"] = 0.0
    if out and isinstance(out[-1].get("t"), (int, float)) and out[-1]["t"] < 1.0 and not req.get("loop"):
        out.append(dict(out[-1], t=1.0))                      # the agent stopped early: hold its last pose to the end (never silently drops the length)
    return dict(name=req.get("name", "x"), dur=round(dur, 3), loop=bool(req.get("loop")), keys=out, hold=bool(s.get("hold")), note=str(s.get("note", ""))[:160])


def check(script, rig):
    """-> problems (strings, written for the agent). Runs the real solver."""
    probs = MS.validate_script(script)
    if probs:
        return probs
    try:
        res = MS.synth(script, rig)
    except ValueError as e:
        return [str(e)]
    probs = list(res["problems"])
    J = res["joints"]
    mv = max(float(np.ptp(J[k], axis=0).max()) for k in ("l_wrist", "r_wrist", "head_top", "pelvis", "l_ankle", "r_ankle"))
    if mv < 0.12:
        probs.append("almost nothing moves (largest joint travel %.2f m): the action must be readable, use bigger poses" % mv)
    for s_ in "lr":                                              # a hand inside the torso / head is a modelling mistake
        w = J[f"{s_}_wrist"]; hd = J["head_top"]
        d = np.linalg.norm(w[:, [0, 1, 2]] - (hd - np.array([0, 0.12, 0])), axis=1)
        if d.min() < 0.045:
            probs.append(f"hand_{s_} goes through the head")
    return probs


def design(req, rig, call=None, cache=True):
    """req: {verb, dur, sentence?, words?, who?, scene?, props?, prev?, next?, loop?, name?}. -> {"script","model","rounds","cached"}. Raises MotionDesignError."""
    key = request_key(req)
    path = os.path.join(CACHE, key + ".json")
    if cache and os.path.exists(path):
        d = json.load(open(path))
        d["script"]["name"] = req.get("name", d["script"].get("name", "x"))
        return dict(d, cached=True)
    call = call or agent.call
    system = SYSTEM.format(card=rig_card(rig))
    prompt = make_prompt(req, rig_card(rig))
    last_problems, model, script = [], "", None
    for rnd in range(ROUNDS + 1):
        user = prompt if rnd == 0 else (prompt + "\n\nYOUR PREVIOUS ANSWER:\n" + json.dumps(script["keys"], separators=(",", ":")) +
                                        "\n\nPROBLEMS (fix them all; return the COMPLETE corrected JSON):\n- " + "\n- ".join(last_problems))
        try:
            txt, model = call(system, user, json_mode=True, max_tokens=2600)
            script = normalise(agent.extract_json(txt), req)
        except (ValueError, TypeError, KeyError) as e:
            last_problems = [f"the reply was not a usable pose script: {e}"]
            script = script or dict(keys=[])
            continue
        last_problems = check(script, rig)
        if not last_problems:
            out = dict(script=script, model=model, rounds=rnd)
            if cache:
                os.makedirs(CACHE, exist_ok=True)
                json.dump(out, open(path, "w"), separators=(",", ":"))
            return dict(out, cached=False)
    raise MotionDesignError(f"no valid pose script for {req['verb']!r} after {ROUNDS + 1} tries: " + "; ".join(last_problems[:3]), last_problems)


def design_many(reqs, rig, call=None, workers=4):
    """-> list of (design dict | None, error string | None) in order. One failure never stops the others."""
    def one(r):
        try:
            return design(r, rig, call=call), None
        except (MotionDesignError, agent.AgentError) as e:
            return None, str(e)[:400]
    with cf.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        return list(ex.map(one, reqs))


if __name__ == "__main__":                       # python story/motion_design.py "climb a ship's mast hand over hand" [secs]  -> prints the script, writes /tmp/motion_design.png
    rig = MS.Rig(json.load(open(os.path.join(HERE, "..", "motion", "rig_rest.json")))["bones"])
    verb = sys.argv[1]; dur = float(sys.argv[2]) if len(sys.argv) > 2 else 3.0
    d = design(dict(verb=verb, dur=dur, name="cli"), rig)
    print(json.dumps(d["script"], indent=1)); print("answered by", d["model"], "rounds", d["rounds"])
    MS.stick_sheet(MS.synth(d["script"], rig), "/tmp/motion_design.png", frames=8, size=260)
