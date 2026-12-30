"""Performance pass: after the compiler has decided WHAT happens WHEN (shots, actions, exact durations, narration windows), the motion designer
(story/motion_design.py, the agent) authors a movement for every acted action instead of replaying a library clip. The library clip stays as the
fallback for that one action when the agent is unreachable or its design cannot be made valid; the report says which actions fell back and why.

    apply(spec, rig, call=None) -> report     mutates spec: spec["pose_scripts"][name] = pose script; action["clip"] = name (the library clip is kept in action["lib"])

Which actions: those the storyboard named with a verb (`says`) and that are not locomotion (walking/running keep the captured gaits), body-state changes
(falling, lying, sitting: the compiler's state machine owns those), idling or ambient background behaviour. MOTION_MODE=library switches the pass off."""
import json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "scenes"))
import vocab as V
import motion_design as MD

IDLE_WORDS = re.compile(r"^(idle|stand|wait|pause|watch|look|listen|breathe|rest|stare|sit|sitting|lie|sleep)\b", re.I)
MAX_DESIGNS = int(os.environ.get("MOTION_MAX_DESIGNS", "60"))
SKIP = set(V.LOCO) | set(V.BODY) | set(V.HOLDS) | {"Idle_Loop", "Driving_Loop", "Swim_Idle_Loop", "Jump_Loop", "Jump_Start", "Jump_Land", "Roll"}


def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")[:24] or "x"


def timeline(spec):
    """-> shot start times, narration windows [(t0, t1, text)]"""
    starts, t = [], 0.0
    for sh in spec["shots"]:
        starts.append(t); t += sh["dur"]
    wins = []
    for i, sh in enumerate(spec["shots"]):
        if sh.get("narration"):
            span = int(sh.get("narration_span", 1))
            t0 = starts[i] + float(sh.get("narration_delay", 0.0))
            t1 = starts[min(i + span, len(starts) - 1)] + (spec["shots"][min(i + span, len(starts) - 1)]["dur"] if i + span >= len(starts) else 0.0)
            wins.append((t0, max(t0 + 0.5, t1), sh["narration"]))
    return starts, wins


def who_text(ch):
    look = ch.get("look") or {}
    g = "woman" if ch.get("model") == "female" else "man"
    bits = [g]
    if ch.get("hero"):
        bits.append("the lead character")
    for k in ("outfit",):
        if look.get(k):
            bits.append(f"wearing {look[k]}")
    return f"{ch['id']} ({', '.join(bits)})"


def requests(spec):
    """-> list of (request dict, [(shot index, action index)]) with identical requests merged."""
    starts, wins = timeline(spec)
    chars = {c["id"]: c for c in spec["characters"]}
    per = {}
    for i, sh in enumerate(spec["shots"]):
        for j, a in enumerate(sh.get("actions", [])):
            per.setdefault(a["char"], []).append((starts[i] + a.get("at", 0.0), i, j))
    for v in per.values():
        v.sort()
    merged, order = {}, []
    for cid, lst in per.items():
        for n, (t0, i, j) in enumerate(lst):
            a = spec["shots"][i]["actions"][j]
            says = a.get("says")
            if not says or a["clip"] in SKIP or IDLE_WORDS.match(says.strip()) or (a.get("move") or {}).get("mode") == "fall":
                continue
            dur = float(a.get("dur", 0.0))
            if dur < 0.4:
                continue
            dur = round(min(dur, 12.0), 2)
            win = next((w for w in wins if w[0] - 0.4 <= t0 <= w[1]), None)
            words = sentence = None
            if win:
                sentence = win[2]
                tl = MD.words_timeline(sentence, win[1] - win[0])
                words = MD._fmt_words([(w, t + win[0]) for w, t in tl], t0, t0 + dur)
            def verb_of(k):
                if 0 <= k < len(lst):
                    s2 = spec["shots"][lst[k][1]]["actions"][lst[k][2]]
                    return s2.get("says") or None
                return None
            req = dict(verb=str(says), dur=dur, sentence=sentence, words=words, who=who_text(chars[cid]), prev=verb_of(n - 1), next=verb_of(n + 1),
                       loop=False, scene=f"{spec.get('terrain', {}).get('kind', 'open ground')}, time {spec['shots'][i].get('time', 'day')}")
            key = MD.request_key(req)
            if key not in merged:
                merged[key] = (req, []); order.append(key)
            merged[key][1].append((i, j))
    return [merged[k] for k in order]


def apply(spec, rig, call=None, workers=4, mode=None):
    mode = mode or os.environ.get("MOTION_MODE", "agent")
    rep = dict(mode=mode, designed=[], fell_back=[], skipped=0)
    if mode == "library":
        return rep
    reqs = requests(spec)
    if len(reqs) > MAX_DESIGNS:
        rep["skipped"] = len(reqs) - MAX_DESIGNS
        reqs = reqs[:MAX_DESIGNS]
    for n, (r, _) in enumerate(reqs):
        r["name"] = f"X_{slug(r['verb'])}_{n}"
    results = MD.design_many([r for r, _ in reqs], rig, call=call, workers=workers)
    spec.setdefault("pose_scripts", {})
    for (req, where), (d, err) in zip(reqs, results):
        if d is None:
            rep["fell_back"].append(dict(verb=req["verb"], dur=req["dur"], why=err))
            continue
        name = req["name"]
        spec["pose_scripts"][name] = d["script"]
        for (i, j) in where:
            a = spec["shots"][i]["actions"][j]
            a["lib"] = a["clip"]; a["clip"] = name; a.pop("speed", None); a.pop("phase", None); a.pop("skip", None); a["energy"] = 0.0
        rep["designed"].append(dict(name=name, verb=req["verb"], dur=req["dur"], model=d["model"], rounds=d["rounds"], cached=d.get("cached", False), note=d["script"].get("note", "")))
    for sh in spec["shots"]:
        for a in sh.get("actions", []):
            a.pop("says", None)
    return rep
