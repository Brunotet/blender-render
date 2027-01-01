"""Back-turned audit of a compiled shot list: who stands with their back to the lead, per shot (idle people within 6 m; the lead himself when he stands with
his back to two or more people near him). Used by tests and by CI as a QA gate.   python3 scenes/facing_audit.py shots.json
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import motion as M


def tracks(spec):
    """(chars by id, motion tracks by id, shot start times, hero id) of a compiled shot list: the positions the director will really give everybody."""
    chars = {c["id"]: c for c in spec["characters"]}
    moves = {k: [] for k in chars}; t0 = 0.0; starts = []
    for sh in spec["shots"]:
        starts.append(t0)
        for a in sh.get("actions", []):
            if "move" in a:
                dur = a.get("dur", sh["dur"] - a.get("at", 0)); moves[a["char"]].append((t0 + a.get("at", 0), t0 + a.get("at", 0) + dur, a["move"]))
        t0 += sh["dur"]
    trk = {}
    for k, c in chars.items():
        px, py = (list(c.get("pos", [0, 0])) + [0, 0])[:2]
        trk[k] = M.build((px, py, math.radians(c.get("rot_z", 0))), moves[k])
    return chars, trk, starts, next((k for k, c in chars.items() if c.get("hero")), None)


def audit(spec):
    chars = {c["id"]: c for c in spec["characters"]}
    moves = {k: [] for k in chars}; t0 = 0.0; starts = []
    for sh in spec["shots"]:
        starts.append(t0)
        for a in sh.get("actions", []):
            if "move" in a:
                dur = a.get("dur", sh["dur"] - a.get("at", 0)); moves[a["char"]].append((t0 + a.get("at", 0), t0 + a.get("at", 0) + dur, a["move"]))
        t0 += sh["dur"]
    trk = {}
    for k, c in chars.items():
        px, py = (list(c.get("pos", [0, 0])) + [0, 0])[:2]
        trk[k] = M.build((px, py, math.radians(c.get("rot_z", 0))), moves[k])
    hero = next((k for k, c in chars.items() if c.get("hero")), None)
    def clip_at(k, t, si):
        sh = spec["shots"][si]; ts = starts[si]; cl = None
        for a in sh.get("actions", []):
            if a["char"] == k and ts + a.get("at", 0) <= t <= ts + a.get("at", 0) + a.get("dur", sh["dur"]):
                cl = a["clip"]; mv = "to" in a.get("move", {}) and a["move"].get("to") != a["move"].get("place")
                return cl, mv
        return cl, False
    bad = []
    for si, sh in enumerate(spec["shots"]):
        for frac in (0.3, 0.8):
            t = starts[si] + sh["dur"] * frac
            H = trk[hero].sample(t) if hero else None
            for k in chars:
                if k == hero or H is None: continue
                x, y, yw = trk[k].sample(t); cl, mv = clip_at(k, t, si)
                if mv or cl is None or str(cl).startswith(("Death", "Lie", "Sleep", "Hit_Kn")): continue
                d = math.hypot(H[0] - x, H[1] - y)
                if d > 6.0 or d < 0.3: continue
                want = math.atan2(H[0] - x, -(H[1] - y)); off = abs(M.wrap(yw - want))
                if off > math.radians(100): bad.append((si, round(t, 1), k, "back to hero", round(math.degrees(off)), round(d, 1), cl))
            if H and hero:
                near = [(k, trk[k].sample(t)) for k in chars if k != hero and math.hypot(trk[k].sample(t)[0] - H[0], trk[k].sample(t)[1] - H[1]) < 5]
                hc, hm = clip_at(hero, t, si)
                if len(near) >= 2 and not hm and hc and not str(hc).startswith(("Death", "Lie", "Hit_Kn")):
                    cx = sum(p[0] for _, p in near) / len(near); cy = sum(p[1] for _, p in near) / len(near)
                    want = math.atan2(cx - H[0], -(cy - H[1])); off = abs(M.wrap(H[2] - want))
                    if off > math.radians(110): bad.append((si, round(t, 1), hero, "hero back to group", round(math.degrees(off)), len(near), hc))
    return bad


def empty_frames(spec):
    """Shots whose camera aims at a point (a place / a group) with nobody there: at 25 % and 75 % of the shot no character that acts in it is within
    max(4 m, half the visible width) of the aim point. Returns [(shot, time, nearest distance, camera distance)]."""
    chars = {c["id"]: c for c in spec["characters"]}
    moves = {k: [] for k in chars}; starts = []; t0 = 0.0
    for sh in spec["shots"]:
        starts.append(t0)
        for a in sh.get("actions", []):
            if "move" in a:
                dur = a.get("dur", sh["dur"] - a.get("at", 0)); moves[a["char"]].append((t0 + a.get("at", 0), t0 + a.get("at", 0) + dur, a["move"]))
        t0 += sh["dur"]
    trk = {}
    for k, c in chars.items():
        px, py = (list(c.get("pos", [0, 0])) + [0, 0])[:2]
        trk[k] = M.build((px, py, math.radians(c.get("rot_z", 0))), moves[k])
    out = []
    for si, sh in enumerate(spec["shots"]):
        tg = (sh.get("camera") or {}).get("target") or {}
        if "point" not in tg:
            continue
        acting = {a["char"] for a in sh.get("actions", [])}
        if not acting:
            continue
        f0, f1 = sh["camera"].get("from", {}), sh["camera"].get("to", {})
        cd = min(float(f0.get("dist", 10)) * 36.0 / float(f0.get("lens", 40)), float(f1.get("dist", 10)) * 36.0 / float(f1.get("lens", 40)))     # visible width in metres at the aim point (the narrower end of the move)
        for frac in (0.25, 0.75):
            t = starts[si] + sh["dur"] * frac
            d = min(math.hypot(trk[k].sample(t)[0] - tg["point"][0], trk[k].sample(t)[1] - tg["point"][1]) for k in acting)
            if d > max(4.0, 0.5 * cd):
                out.append((si, round(t, 1), round(d, 1), round(cd, 1)))
    return out


def pops(spec):
    """Mid-shot cuts: a character that is hard-placed (move.place) anywhere but at the start of a shot pops from one spot to another in plain view.
    Returns [(shot, char, action index in that character's list, `at`)]."""
    out = []
    for si, sh in enumerate(spec["shots"]):
        per = {}
        for a in sh.get("actions", []):
            per.setdefault(a["char"], []).append(a)
        for c, acts in per.items():
            acts.sort(key=lambda a: a.get("at", 0))
            for k, a in enumerate(acts):
                if "place" in (a.get("move") or {}) and (k > 0 or a.get("at", 0) > 0.05):
                    out.append((si, c, k, a.get("at", 0)))
    return out


if __name__ == "__main__":
    spec = json.load(open(sys.argv[1]))
    bad = audit(spec) + [(si, 0, c, "mid-shot pop", k, 0, at) for si, c, k, at in pops(spec)] + [(si, t, "camera", "empty frame", d, cd, 0) for si, t, d, cd in empty_frames(spec)]
    for b in bad:
        print(b)
    print(len(bad), "flags over", len(spec["shots"]), "shots")
    sys.exit(1 if bad else 0)
