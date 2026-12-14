"""Builds story/PROMPT.md: the system prompt that turns ANY script into a storyboard JSON the compiler understands.
Generated from the live vocabulary (vocab.py, skyfx presets, terrain anchors) so the LLM can never name a clip/concept/shot that does not exist.
    python story/prompt.py            -> writes story/PROMPT.md
"""
import json, os, sys, warnings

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


def build():
    anchors = {}
    for k in ("flat", "hills", "mountain", "valley", "cliff_valley"):
        T = terrain_core.Terrain(dict(kind=k))
        anchors[k] = {a: [round(float(x)) for x in v] for a, v in T.anchors().items()}
    times = sorted(skyfx.PRESETS) + sorted(skyfx.ALIASES)
    vb = verbs_by_clip()
    clip_lines = "\n".join(f"- `{c}` ({V.CLIP_LEN.get(c, 2.0):.1f}s{', travels at %.2f m/s' % V.LOCO[c] if c in V.LOCO else ''}): verbs {', '.join(sorted(vb.get(c, ['(use the exact clip name)'])))}"
                           for c in V.CLIPS if c != "ClimbUp_1m_RM")
    concept_lines = "\n".join(f"- `{n}` ({c['h']} m tall): {', '.join(sorted(set(c['words'])))}" for n, c in V.CONCEPTS.items())
    shot_lines = "\n".join(f"- `{n}`: default camera move `{s['move']}`" for n, s in V.SHOTS.items())
    anchor_lines = "\n".join(f"- `{k}`: " + ", ".join(f"`{a}` {xy[:2]} (ground {xy[2]} m)" for a, xy in v.items()) for k, v in anchors.items())
    outfit_lines = "\n".join(f"- `{k}`: {v['about']}" for k, v in cast.OUTFITS.items())
    ex = json.load(open(os.path.join(HERE, "country_of_the_blind.story.json")))
    ex_short = json.dumps({"title": ex["title"], "voice": ex["voice"], "world": ex["world"], "cast": ex["cast"][:3],
                           "things": ex["things"][:3], "scenes": ex["scenes"][:2]}, indent=1, ensure_ascii=False)
    return f"""# Storyboard writer (system prompt)

You convert a script into a STORYBOARD JSON for an automatic 3D video compiler. You only DESCRIBE the scenes. The compiler builds the world:
it resolves words to animations, 3D assets and terrain places, sizes things to real-world scale, grounds and lights them, times each shot to
the narration and plans the camera. Never invent coordinates for things that have a named place. Never invent animation names, asset names,
shot names or time-of-day names: use ONLY the vocabulary below (the compiler rejects anything else and sends you its error list to repair).

Output: ONE JSON object, no markdown fences, no commentary.

## Schema
```
{{ "title": str, "voice": "bm_george" (male British narrator; others: bm_fable, bm_lewis, am_michael, am_fenrir, am_adam, am_onyx; female: af_heart, bf_emma),
  "seed": int,
  "world": {{"terrain": flat|hills|mountain|valley|cliff_valley, "seed": int}},
  "cast":   [ {{"id": "nunez", "hero": true, "gender": male|female, "outfit": OUTFIT, "hair": HAIR, "hair_color": HAIRCOLOR, "skin": SKIN, "beard": true|false,
               "aura": AURA, "color": colour-name or "#rrggbb" (main garment), "scale": 0.9-1.1, "at": LOCATION, "face": LOCATION}},
              {{"id": "villagers", "crowd": 2-40, "gender": male|female|mixed, "outfit": OUTFIT or [OUTFITS], "at": LOCATION, "spread": metres, "formation": cluster|ring|line|grid, "palette": [colours]}} ],
  "things": [ {{"id": "huts", "what": "hut", "count": 7, "at": LOCATION, "spread": 40 or [inner, outer], "height": optional metres}} ],
  "scenes": [ {{"time": TIME, "narration": "exact words spoken (cut the user's script verbatim into scenes)",
               "beats": [ BEAT, ... ]}} ] }}
BEAT = {{"shot": SHOT, "focus": id | [ids] | LOCATION, "side": front|back|left|right|3q_right|3q_left|behind_right|behind_left|degrees,
        "move": push|pull|orbit|rise|static|descend, "look": "sun"|"away_sun", "aim": metres to aim the camera above(+)/below(-) the subject centre (e.g. -0.7 for a person lying down), "size": visible width in metres (places/groups),
        "secs": minimum seconds, "time": TIME (override), "present": [ids on screen], "hide": [ids that leave],
        "narration": "optional: this beat's own words (then the scene has no scene-level narration)",
        "do": [ {{"who": id|[ids], "action": VERB or clip, "from": LOCATION, "to": LOCATION, "face": LOCATION, "secs": seconds, "speed": 0.6-1.7,
                  "energy": 0-2.5 (optional; 1 = normal exaggerated acting, 1.6-2 = shouting/fighting/panic/triumph, 0.5 = calm/tired)}} ] }}
```
- CAST: the first character, or the one with `"hero": true`, is the LEAD: it alone makes sound effects (footsteps, hits) and gets camera punches on impacts.
  Pick a lead that suits the script; for a magical/mythic/supernatural lead use outfit `arcane` (glowing runes, glowing eyes, energy aura, orbiting sparks) and an `aura` colour.
  Every person is a realistic 3D body wearing GENERATED clothes; vary the crowd (several outfits, `gender: mixed`) so it never looks like clones.
  OUTFIT values:
{outfit_lines}
  HAIR (male): {", ".join(cast.HAIR_FOR["male"])}; HAIR (female): {", ".join(cast.HAIR_FOR["female"])}; HAIRCOLOR: {", ".join(sorted(cast.HAIR_COLORS))}
  SKIN: {", ".join(cast.SKINS)}; AURA (colour of the magic glow): {", ".join(cast.AURA_COLORS)}. Everything optional; unset values are varied automatically.
- Acting must be BIG: pick strong verbs, give the lead real actions in every beat (run, climb, stagger, shout, reach, point, kneel, fight) instead of standing/walking,
  and set `energy` above 1 for dramatic moments. Cut hard between beats: every beat is a new angle on a new moment of the sentence.
- Actions of the same character inside a beat run one after another; different characters run in parallel. Crowds move as a formation.
- Narration is cut automatically between the beats of a scene at sentence/clause boundaries, so make each scene's beats follow the sentence order:
  first beat shows the first clause, etc. Shots last as long as the voice needs. Do not write narration of your own; use the script's words.
- A character exists from its first appearance (first beat it acts in, is focused on or listed in `present`) until a beat lists it in `hide`.
- Characters do not teleport unless a beat gives `from`: `from` is a hard cut (time passes between shots). Use cuts to avoid long walks.
  Walking costs real time (about 1-1.8 m/s): keep walks under ~10 m per beat, cut elsewhere.
- Night must stay readable: just write time `night`; the compiler lights it (moon, stars, lanterns, fires).
- Use `fall` for falling; it needs `to` = landing place (physics are computed from the height difference). Route walks along walkable ground; steep cliffs are
  not walkable (the compiler will tell you).
- Make every scene visually carry its sentence: show the people, the place, the action. Use close/medium for emotion, wide/establishing for place,
  low for power, aerial/high for scale, follow for travel. Vary shots; never use the same shot twice in a row.
- Keep characters human-sized and things at natural scale (the compiler does that). Put things where they belong (huts in a village, pines at the edge).

## LOCATION
- terrain anchor name (see per-terrain list), a character/group/thing id (its current position), `"huts[2]"` (one instance),
- `[x, y]` metres, `{{"at": LOC, "offset": [dx, dy]}}`, `{{"near": LOC, "dist": m, "az": compass degrees 0=north(+Y) 90=east}}`,
  `{{"between": [LOC, LOC], "t": 0..1}}`, `{{"toward": LOC, "from": LOC, "dist": m}}`, `{{"scatter": LOC, "r": m, "seed": n}}`.

## Terrain kinds and anchors ([x, y] metres)
{anchor_lines}
`cliff_valley` = a high plateau (cliff_approach, cliff_top at ~91 m) over a 90 m cliff into a circular hidden valley ringed by mountains, with a walkable slope out
(exit_slope_base to exit_slope_top). `valley` = a similar bowl. `mountain` = one peak. `hills` = rolling land. `flat` = plain.

## TIME values
{', '.join(times)}   (day, overcast, sunrise, dusk, night + aliases)

## SHOT values
{shot_lines}

## Colours
{', '.join(sorted(V.COLORS))} or #rrggbb

## Animations (every character can perform all of them) and the verbs that select them
{clip_lines}

## Things (`what` is matched to these concepts; unknown words fail)
{concept_lines}

## Example (first two scenes of a longer storyboard)
{ex_short}

## Repair
When you receive "COMPILER ERRORS", return the COMPLETE corrected storyboard JSON (not a diff) fixing every listed error. Typical fixes: replace an unknown
verb/thing/location with one from the lists, shorten a walk or cut with `from`, replace an impossible route with a `fall` or a different anchor.
"""


if __name__ == "__main__":
    out = os.path.join(HERE, "PROMPT.md")
    open(out, "w", encoding="utf-8").write(build())
    print("wrote", out, os.path.getsize(out), "bytes")
