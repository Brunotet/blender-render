#!/usr/bin/env python3
"""Art-director pass: the Joj agent directs the camera and the performance of a storyboard, the machine keeps what is valid.

    python story/direct.py story/x.story.json [--out story/x.direction.json] [--chunk 22]
    env: STORY_LLM_URL, STORY_LLM_KEY  (see agent.py)

Why: the built-in camera picks shot size / move / side from fixed pools, so every film feels templated. The agent reads the whole storyboard
the way a human director would (who is the emotional centre of each beat, what the words say, what came before) and picks, per beat:
  shot   one of vocab.SHOTS      (close on emotion, wide for geography, low for power, high for weakness ...)
  move   one of vocab.CAM_MOVES  (push in, arc round a confrontation, rise on discovery, pull back on loss ...)
  side   the camera's side of the subject: front / left / right / 3q_right / 3q_left / behind_right / behind_left / back
  energy how big the hero's acting is in that beat (0 = plain .. 2.5 = huge)

The reply is ADVICE. It is validated against the live vocabulary, sanity rules drop what would look wrong (the same shot+move twice in a row, a zoom on a
wide shot, aerials everywhere), and the compiler still judges the finished shot list. If the agent is down, slow or useless the pass writes an
empty direction (status "fallback" + the reason) and the built-in camera runs exactly as before: this step can never stop a render.

Writes story/<name>.direction.json  (compile.py --direction applies it).
"""
import argparse, json, os, re, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vocab as V
import agent

SIDES = ("front", "back", "left", "right", "3q_right", "3q_left", "behind_right", "behind_left")
CHUNK = 22
WIDE_SHOTS = ("wide", "establishing", "aerial", "high")


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def beats_of(story):
    """[(scene index, beat index in scene, scene, beat)] in film order: the global beat number is the position in this list."""
    return [(si, bi, sc, b) for si, sc in enumerate(story.get("scenes", [])) for bi, b in enumerate(sc.get("beats", []))]


def _who(w):
    return "+".join(map(str, w)) if isinstance(w, list) else str(w)


def sheet(story, lo, hi):
    """The storyboard as a director reads it: one line per beat, the scene's words above its beats."""
    rows, last = [], None
    for g, (si, bi, sc, b) in enumerate(beats_of(story)):
        if g < lo or g >= hi:
            continue
        if si != last:
            rows.append(f'SCENE {si} ({sc.get("time", "day")}) words: "{(sc.get("narration") or " ".join(x.get("narration", "") for x in sc.get("beats", []))).strip()[:150]}"')
            last = si
        acts = "; ".join(f'{_who(a.get("who"))} {a.get("action") or a.get("clip")}' + (f' to {a["to"]}' if isinstance(a.get("to"), str) else "") for a in b.get("do", []))[:130]
        rows.append(f'  beat {g}: shot={b.get("shot", "-")} move={b.get("move", "-")} side={b.get("side", "-")} focus={_who(b.get("focus", "-"))} secs={b.get("secs", "-")} do: {acts or "-"}')
    return "\n".join(rows)


def cast_line(story):
    out = []
    for c in story.get("cast", []):
        n = c.get("crowd")
        out.append(f'{c.get("id")}' + (" (HERO)" if c.get("hero") else "") + (f" (crowd of {n})" if n else ""))
    return ", ".join(out)


SYSTEM = (
    "You are the director and cinematographer of a narrated 3D explainer video. The picture must be hand-directed and human, never templated. "
    "Craft rules you follow: vary shot size between neighbouring beats; every camera move is motivated by what happens (push in on a feeling, arc round a confrontation, "
    "rise on a discovery, pull back on a loss or on realising something, descend toward danger); wide shots show where people stand and who is near whom; close shots carry emotion; "
    "low angles give power, high angles give weakness; 'over' is for two people talking; aerial and establishing are for the first beat of a place, not for dialogue; "
    "never the same shot and move twice in a row; a zoom only on close or medium shots; change the camera side (side) so the film is not always shot from the front; "
    "energy is how big the lead's acting is in that beat: 0.8 quiet, 1.0 normal, 1.4 emotional, 1.8 shock or triumph, never above 2.5."
)


def prompt(story, lo, hi, decided):
    p = ("STORY: " + str(story.get("title", "untitled")) + "\nCAST: " + cast_line(story) + "\n\n"
         "Allowed shot values: " + ", ".join(V.SHOTS) + ". Allowed move values: " + ", ".join(V.CAM_MOVES) + ". Allowed side values: " + ", ".join(SIDES) + ".\n")
    if decided:
        p += "ALREADY DIRECTED (stay consistent with these, do not repeat them): " + "; ".join(f"beat {i}: {d.get('shot')}/{d.get('move')}" for i, d in decided) + "\n"
    p += ("\nDirect EVERY beat below. Reply with ONE JSON object only, no prose: "
          '{"beats":[{"i":<beat number>,"shot":"..","move":"..","side":"..","energy":<number>,"why":"max 8 words"}, ...]}\n\nSTORYBOARD\n' + sheet(story, lo, hi))
    return p


def validate(obj, lo, hi, locked=()):
    """-> (accepted {beat number: patch}, rejected [reason]). Unknown values are dropped one by one, never guessed."""
    acc, rej = {}, []
    items = obj.get("beats") if isinstance(obj, dict) else None
    if not isinstance(items, list):
        return acc, ["the reply has no 'beats' list"]
    for it in items:
        if not isinstance(it, dict) or not isinstance(it.get("i"), int) or isinstance(it.get("i"), bool):
            rej.append(f"bad beat entry {str(it)[:60]}")
            continue
        i = it["i"]
        if not lo <= i < hi:
            rej.append(f"beat {i} is outside {lo}..{hi - 1}")
            continue
        if i in locked:
            rej.append(f"beat {i} is locked by the storyboard")
            continue
        p = {}
        shot = str(it.get("shot", "")).strip().lower()
        if shot in V.SHOTS:
            p["shot"] = shot
        elif shot:
            rej.append(f"beat {i}: unknown shot {shot!r}")
        mv = str(it.get("move", "")).strip().lower()
        if mv in V.CAM_MOVES:
            p["move"] = mv
        elif mv and mv != "-":
            rej.append(f"beat {i}: unknown move {mv!r}")
        sd = str(it.get("side", "")).strip().lower()
        if sd in SIDES:
            p["side"] = sd
        elif sd and sd != "-":
            rej.append(f"beat {i}: unknown side {sd!r}")
        en = it.get("energy")
        if isinstance(en, (int, float)) and not isinstance(en, bool) and 0.0 <= float(en) <= 2.5:
            p["energy"] = round(float(en), 2)
        elif en is not None:
            rej.append(f"beat {i}: energy {en!r} is not a number 0..2.5")
        if p:
            p["why"] = str(it.get("why", ""))[:80]
            acc[i] = p
    return acc, rej


def sanity(acc, story, prev_end=None):
    """Drop advice that would look wrong. Mutates acc, returns the list of dropped things."""
    drops, prev, n_aerial = [], prev_end, 0
    flat = beats_of(story)
    for i in sorted(acc):
        p = acc[i]
        b = flat[i][3]
        shot = p.get("shot", b.get("shot"))
        if p.get("move") == "zoom" and shot in WIDE_SHOTS:
            drops.append(f"beat {i}: zoom on a {shot} shot"); p.pop("move")
        if shot in ("aerial", "establishing") and flat[i][1] != 0:
            drops.append(f"beat {i}: {shot} in the middle of a scene"); p.pop("shot", None); shot = b.get("shot")
        if shot == "aerial":
            n_aerial += 1
            if n_aerial > max(1, len(acc) // 5):
                drops.append(f"beat {i}: too many aerials"); p.pop("shot", None); shot = b.get("shot")
        key = (p.get("shot", b.get("shot")), p.get("move", b.get("move")))
        if prev is not None and key == prev and key[1] is not None:
            drops.append(f"beat {i}: same shot+move as the beat before"); p.pop("move", None)
            key = (key[0], b.get("move"))
        prev = key
        if not {k for k in p if k != "why"}:
            acc.pop(i)
    return drops


def direct(story, call=None, chunk=CHUNK):
    """-> direction dict. Never raises: any failure is recorded as status 'fallback'."""
    call = call or agent.call
    flat = beats_of(story)
    n = len(flat)
    out = dict(version=1, status="ok", beats={}, rejected=[], dropped=[], models=[], seconds=0.0)
    if not n:
        return dict(out, status="fallback", reason="no beats")
    locked = {g for g, (_, _, _, b) in enumerate(flat) if b.get("lock")}
    t0, decided = time.time(), []
    for lo in range(0, n, chunk):
        hi = min(n, lo + chunk)
        acc, last_err = {}, ""
        for attempt in range(2):
            try:
                txt, who = call(SYSTEM, prompt(story, lo, hi, decided[-3:]), True, 3500)
                obj = agent.extract_json(txt)
            except (agent.AgentError, ValueError, json.JSONDecodeError) as e:
                last_err = f"{type(e).__name__}: {e}"
                log(f"  director chunk {lo}-{hi - 1}, attempt {attempt + 1}: {last_err[:160]}")
                continue
            acc, rej = validate(obj, lo, hi, locked)
            out["rejected"] += rej[:12]
            if acc:
                out["models"].append(who)
                break
            last_err = "no usable beat in the reply"
        if not acc:
            out["status"] = "partial" if out["beats"] else "fallback"
            out["reason"] = (out.get("reason", "") + f" chunk {lo}-{hi - 1}: {last_err};").strip()
            continue
        out["dropped"] += sanity(acc, story, decided[-1][1].get("_end") if decided else None)
        for i, p in acc.items():
            out["beats"][str(i)] = p
        decided = [(i, dict(out["beats"][str(i)])) for i in sorted(int(k) for k in out["beats"])][-3:]
        for _, d in decided:
            d["_end"] = (d.get("shot"), d.get("move"))
    out["seconds"] = round(time.time() - t0, 1)
    if out["status"] == "ok" and len(out["beats"]) < max(1, n // 2):
        out["status"] = "partial"
    return out


def apply(story, direction):
    """Write the accepted advice into the storyboard (in place). Returns how many beats changed."""
    flat = beats_of(story)
    hero = next((c["id"] for c in story.get("cast", []) if c.get("hero")), None)
    changed = 0
    for k, p in (direction.get("beats") or {}).items():
        i = int(k)
        if not 0 <= i < len(flat):
            continue
        b = flat[i][3]
        if b.get("lock"):
            continue
        for f in ("shot", "move", "side"):
            if f in p:
                b[f] = p[f]
        if "energy" in p:
            for a in b.get("do", []):
                who = a.get("who")
                who = who if isinstance(who, list) else [who]
                if "energy" not in a and (hero in who or str(b.get("focus")) in map(str, who)):
                    a["energy"] = p["energy"]
        changed += 1
    return changed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("story")
    ap.add_argument("--out")
    ap.add_argument("--chunk", type=int, default=CHUNK)
    a = ap.parse_args()
    story = json.load(open(a.story))
    out_path = a.out or re.sub(r"\.story\.json$", ".direction.json", a.story)
    if not agent.enabled():
        d = dict(version=1, status="fallback", reason="agent disabled or STORY_LLM_URL/KEY not set", beats={})
    else:
        d = direct(story, chunk=a.chunk)
    json.dump(d, open(out_path, "w"), indent=1, ensure_ascii=False)
    log(f"director: {d['status']}, {len(d.get('beats', {}))} beats directed" + (f" ({d.get('reason')})" if d.get("reason") else "") + f" -> {out_path}")


if __name__ == "__main__":
    main()
