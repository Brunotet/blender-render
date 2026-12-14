"""Shared event timing: WHEN do footsteps land and strikes hit, for the hero's actions. Used by audio.py (sound effects) and
director.py (camera punch) so sound, camera and motion are locked to the same frames. Pure Python (no bpy).
Source data: scenes/clipmeta.json (made by clipmeta.py from the real clips: foot-plant times and hit times, in clip seconds)."""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
META_PATH = os.path.join(HERE, "clipmeta.json")
CLIP_FPS = 24.0          # frame rate the library clips were authored at (clipmeta.json stores clip seconds at this rate)
_META = None


def clipmeta():
    global _META
    if _META is None:
        if not os.path.exists(META_PATH):
            raise RuntimeError(f"{META_PATH} missing - run clipmeta.py (needs bpy) to analyse the clip library")
        _META = json.load(open(META_PATH))
    return _META


def hero_ids(spec):
    """Characters that make sound / get camera punches: characters[].hero, else the first character (the lead)."""
    ids = [c["id"] for c in spec.get("characters", []) if c.get("hero")]
    if not ids and spec.get("characters"):
        ids = [spec["characters"][0]["id"]]
    return set(ids)


def synced(clip, at, dur, speed, fps):
    """-> (plants, hits): absolute times (s) of foot-plants and impacts of `clip` played from `at` for `dur` s at `speed`.
    The director advances one clip frame * speed per video frame, so clip seconds pass at speed*fps/CLIP_FPS per video second."""
    m = clipmeta().get(clip)
    if m is None:
        raise RuntimeError(f"clip {clip!r} is not in clipmeta.json (re-run clipmeta.py after adding clip packs)")
    rate = max(speed, 0.05) * fps / CLIP_FPS
    n = 1
    if m["loop"] and m["len"] > 0:
        n = int(dur * rate / m["len"]) + 2
    out = {"plants": [], "hits": []}
    for key in out:
        for k in range(n):
            for p in m[key]:
                t = (k * m["len"] + p) / rate
                if t < dur - 0.02:
                    out[key].append(at + t)
    return sorted(out["plants"]), sorted(out["hits"])


def impacts(spec):
    """Hero strikes and landings as [(absolute_time_s, strength)]: hit times of strike/reaction clips, and the end of every fall."""
    fps = float(spec.get("fps", 24))
    heroes = hero_ids(spec)
    out, t0 = [], 0.0
    for sh in spec["shots"]:
        for a in sh.get("actions", []):
            if a.get("char") not in heroes:
                continue
            at = t0 + a.get("at", 0)
            dur = a.get("dur", sh["dur"] - a.get("at", 0))
            mv = a.get("move", {})
            if mv.get("mode") == "fall":
                out.append((at + dur, 1.6))
                continue
            _plants, hits = synced(a["clip"], at, dur, a.get("speed", 1.0), fps)
            for t in hits:
                out.append((t, 1.0 + 0.5 * float(a.get("energy", 1.0) > 1.3)))
        t0 += sh["dur"]
    return sorted(out)
