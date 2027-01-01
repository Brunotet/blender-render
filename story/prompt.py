"""Builds story/PROMPT.md: the system prompt that turns ANY script into a storyboard JSON the compiler understands.
Generated from the live vocabulary (vocab.py, skyfx presets, terrain anchors, cast catalogue) so the LLM can never name a clip/concept/shot that does not exist.
    python story/prompt.py            -> writes story/PROMPT.md

The prompt is COMPACT on purpose: free-tier providers cap a request (input + reply) at about 8000 tokens per minute, and this text is sent with
every call. Everything the compiler can decide on its own (clip lengths, walking speeds, default camera moves, asset heights) is left out.
"""
import copy, json, os, sys, warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "scenes"))
warnings.filterwarnings("ignore")
import vocab as V
import skyfx
import terrain_core
import cast


def verbs_by_clip():
    d = {}
    for verb, clip in V.VERBS.items():
        d.setdefault(clip, []).append(verb)
    return d


def _anchor(a, xy):
    return f"{a}[{xy[0]},{xy[1]}]" + (f"@{xy[2]}" if xy[2] else "")


def build():
    anchors = {}
    for k in ("flat", "hills", "mountain", "valley", "cliff_valley"):
        T = terrain_core.Terrain(dict(kind=k))
        anchors[k] = {a: [round(float(x)) for x in v] for a, v in T.anchors().items()}
    times = sorted(skyfx.PRESETS) + sorted(skyfx.ALIASES)
    vb = verbs_by_clip()
    clips = [c for c in V.CLIPS if c != "ClimbUp_1m_RM"]
    verbs = sorted({v for c in clips for v in vb.get(c, [])})
    exact = [c for c in clips if not vb.get(c)]
    concept_lines = "\n".join(f"{n} ({c['h']:g}m): {' '.join(sorted(set(c['words']) - {n}))}".rstrip(": ") for n, c in V.CONCEPTS.items())
    anchor_lines = []
    for k, v in anchors.items():
        if k == "cliff_valley":
            diff = {a: xy for a, xy in v.items() if anchors["valley"].get(a) != xy}
            anchor_lines.append(f"{k}: as valley, except " + " ".join(_anchor(a, xy) for a, xy in diff.items()))
        else:
            anchor_lines.append(f"{k}: " + " ".join(_anchor(a, xy) for a, xy in v.items()))
    outfit_lines = "\n".join(f"  {k}: {v['about']}" for k, v in cast.OUTFITS.items())
    ex = json.load(open(os.path.join(HERE, "country_of_the_blind.story.json")))
    ex_cast = copy.deepcopy(ex["cast"][:2])
    ex_cast[0].pop("color", None)
    ex_cast[0].update({"hero": True, "outfit": "explorer"})
    ex_cast[1]["outfit"] = ["villager", "farmer", "elder"]
    ex_scene = copy.deepcopy(ex["scenes"][0])
    for beat in ex_scene["beats"]:
        for d in beat.get("do", []):
            if d.get("action") == "slip":
                d["energy"] = 1.8
    ex_short = json.dumps({"title": ex["title"], "voice": ex["voice"], "world": ex["world"], "cast": ex_cast,
                           "things": ex["things"][:2], "scenes": [ex_scene]}, separators=(",", ":"), ensure_ascii=False)
    return f"""# Storyboard writer (system prompt)

You turn a script into a STORYBOARD JSON for an automatic 3D video compiler. You only DESCRIBE scenes; the compiler builds the world (resolves words to
animations, assets and places, sizes things naturally, lights, times each shot to the narration, plans the camera). Use ONLY the vocabulary below: the
compiler rejects anything else and sends back its errors to repair. Output ONE JSON object, no fences, no commentary.

## Schema
{{"title":str, "voice":"bm_george" (male British; also bm_fable bm_lewis am_michael am_fenrir am_adam am_onyx; female af_heart bf_emma), "seed":int,
 "world":{{"terrain":flat|hills|mountain|valley|cliff_valley,"seed":int}},
 "cast":[{{"id","hero":true,"gender":male|female,"outfit":OUTFIT,"hair":HAIR,"hair_color":HAIRCOLOR,"skin":SKIN,"beard":bool,"aura":AURA,"color":colour (main garment),"scale":0.9-1.1,"at":LOC,"face":LOC}},
         {{"id","crowd":2-40,"gender":male|female|mixed,"outfit":OUTFIT or [OUTFITS],"at":LOC,"spread":m,"formation":cluster|ring|line|grid,"palette":[colours]}}],
 "things":[{{"id","what":CONCEPT,"count":n,"at":LOC,"spread":m or [inner,outer],"height":m}}],
 "scenes":[{{"time":TIME,"narration":"the script's exact words (cut verbatim into scenes)","beats":[BEAT,..]}}]}}
BEAT={{"shot":SHOT,"focus":id|[ids]|LOC,"side":front|back|left|right|3q_right|3q_left|behind_right|behind_left|degrees,"move":push|pull|orbit|rise|static|descend,
 "look":"sun"|"away_sun","aim":m above(+)/below(-) subject centre (-0.7 for someone lying down),"size":visible width m,"secs":min seconds,"time":TIME,
 "present":[ids on screen],"hide":[ids leaving],"narration":"this beat's own words (then the scene has none)",
 "do":[{{"who":id|[ids],"action":VERB,"from":LOC,"to":LOC,"face":LOC,"secs":s,"speed":0.6-1.7,"energy":0-2.5}}]}}
- The first cast member (or `"hero":true`) is the LEAD: only it makes sound effects (steps, hits) and gets camera punches on impacts. For a magical/mythic lead use outfit `arcane` (glowing runes and eyes, aura, sparks) plus an `aura` colour. Vary crowds (several outfits, gender mixed). OUTFIT:
{outfit_lines}
  HAIR male: {" ".join(cast.HAIR_FOR["male"])}; female: {" ".join(cast.HAIR_FOR["female"])}. HAIRCOLOR: {" ".join(sorted(cast.HAIR_COLORS))}. SKIN: {" ".join(cast.SKINS)}.
  AURA: {" ".join(cast.AURA_COLORS)}. All optional; unset values are varied automatically.
- Acting must be BIG: strong verbs, real actions for the lead in every beat (run climb stagger shout reach kneel fight), not just standing/walking. `energy` 1 = normal,
  1.6-2 = shouting/fighting/panic/triumph, 0.5 = calm/tired. Cut hard: every beat is a new angle on a new moment of the sentence, in sentence order.
- Actions of one character in a beat run in sequence; different characters in parallel. Crowds move as a formation. A crowd addressed as a whole does NOT act as one body: for
  reactions and gestures (crouch, kneel, flinch, gasp, talk, shout) only the person nearest the lead reacts and everyone else keeps their own calm behaviour; walking/working/dancing
  is done by all, each with their own timing. Whole crowd together: `"sync":true`; `"react":N` for N people; a member id (`villagers_3`) for one person.
  Shots last as long as the voice needs; narrate only the script's words.
- A character exists from its first appearance (acts, is focused or is in `present`) until a beat lists it in `hide`. No teleporting unless a beat gives `from` (a hard cut).
  Steep cliffs are not walkable: `fall` with `to` = landing place. A fall needs a visible CAUSE: beat n he runs/climbs/reaches and `slip`s, beat n+1 `fall`. Landing, lying and getting up are automatic: no `collapse` after a fall.
- Night: write time `night` (the compiler keeps it readable). Make each scene show its sentence: place first (wide/establishing/aerial) when new, low for power, follow for travel; never the same shot twice in a row; 2-4 beats per scene.
- People are the picture: `close` (head+shoulders, faces readable) or `medium` (waist up) for anyone speaking, reacting or acting; wide/full only to show a place, never two in a row.
  Long beats are auto-cut into more angles and a `fall` into edge/fall/landing, so write each beat as ONE 2-3 s moment (about one beat per 2-3 s of speech) and name
  destinations instead of long walks. Never leave the voice silent for over ~3 s.

## LOC
terrain anchor | character/group/thing id | "huts[2]" | [x,y] metres | {{"at":LOC,"offset":[dx,dy]}} | {{"near":LOC,"dist":m,"az":compass deg, 0=north(+Y) 90=east}}
| {{"between":[LOC,LOC],"t":0..1}} | {{"toward":LOC,"from":LOC,"dist":m}} | {{"scatter":LOC,"r":m,"seed":n}}

## Terrain anchors (name[x,y]@ground height m, 0 if omitted)
{chr(10).join(anchor_lines)}
cliff_valley = high plateau (cliff_approach, cliff_top ~91 m) over a 90 m cliff into a hidden valley ringed by mountains, with a walkable slope out (exit_slope_base to exit_slope_top).

## TIME
{' '.join(times)}
## SHOT
{' '.join(V.SHOTS)}   (default camera moves are automatic)
## Colours
{' '.join(sorted(V.COLORS))} or #rrggbb

## VERBS for `action` (each selects an animation; every character can do all)
{' '.join(verbs)}
OPEN ACTIONS: when no verb says what the sentence says, write the action in 2-6 plain words naming the movement ("climb the mast hand over hand", "lift the spoon to his mouth"); a motion designer animates it.

## CONCEPT for `what` (height; synonyms accepted). Anything not listed is built by a prop designer: describe it ("sailing ship with one tall mast"). NEVER substitute a different listed object for a thing the script names (a cauldron is not a "chest", a spoon is not a "signpost"): the thing's `id` and its `what` must name the same object, so describe a cauldron as "large black iron cooking cauldron".
{concept_lines}

## Example (first scene of a longer storyboard)
{ex_short}

## Repair
On "COMPILER ERRORS" return the COMPLETE corrected JSON (no diff): replace unknown verbs/things/locations with listed ones, shorten a walk or cut with `from`, use `fall` or another anchor for impossible routes.
"""


if __name__ == "__main__":
    out = os.path.join(HERE, "PROMPT.md")
    open(out, "w", encoding="utf-8").write(build())
    print("wrote", out, os.path.getsize(out), "bytes")
