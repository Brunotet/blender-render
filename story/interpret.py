#!/usr/bin/env python3
"""Script text -> storyboard JSON, with a compile/repair loop. No human in the loop.

    python story/interpret.py scripts/x.txt --name x [--rounds 4] [--chunk-words 160] [--notes notes.txt]
    env: STORY_LLM_URL, STORY_LLM_KEY   (the n8n "LLM Relay" webhook: free-tier models, several fallbacks)

How it works
  1. The system prompt is generated from the LIVE vocabulary (story/prompt.py), so the model can only name clips, things,
     shots, times and terrain places that exist.
  2. Stage 1 asks for the outline (title, voice, world, cast, things). Stage 2 asks for the scenes, a few sentences at a time
     (small requests fit free-tier token limits); every scene chunk must carry the script's own words verbatim.
  3. The real compiler (story/compile.py) is the judge: every error it prints is fed back to the model, which fixes only
     the chunk (or the outline) the error belongs to. Up to --rounds repair rounds.
  4. Nothing is guessed silently: if the compiler still rejects the storyboard after the last round the run FAILS with the
     full error list in story/<name>.interpret.json.
Writes story/<name>.story.json (+ story/<name>.interpret.json: rounds, errors, warnings) on success.
"""
import argparse, importlib.util, json, os, re, sys, time, urllib.error, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "scenes"))


class RelayError(Exception):
    pass


class Unresolved(Exception):
    def __init__(self, errs, history):
        self.errs, self.history = errs, history
        super().__init__("storyboard still rejected after the last repair round:\n  " + "\n  ".join(errs[:40]))


def log(*a):
    print(*a, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------------------------- LLM access
def _post(url, key, body, timeout):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"content-type": "application/json", "x-relay-key": key, "user-agent": "story-interpreter"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


# Free-tier providers cap input + reply tokens PER MINUTE (Groq on-demand: 8000 for every model that is left) and count the reply budget (`max_tokens`)
# when the request arrives, so one oversized request is refused outright and can never succeed by retrying. Every call therefore (1) shrinks its
# reply budget to what fits, (2) waits until the last minute's usage leaves room, and (3) hard-fails with a clear message if even the input does not fit.
TPM = int(os.environ.get("STORY_LLM_TPM", "8000"))   # provider cap on tokens per minute; 0 = do not budget
REASON = 1100                                         # headroom the relay adds for reasoning models (+1024) and rounding
MIN_REPLY = 700                                       # a smaller reply budget cannot hold even one scene
CHARS_PER_TOKEN = 3.0                                 # measured on this prompt: 3.2 chars/token; 3.0 keeps a margin


def est_tokens(*texts):
    return int(sum(len(t) for t in texts) / CHARS_PER_TOKEN) + 40


def room_for_reply(system, user, tpm=None):
    tpm = TPM if tpm is None else tpm
    return 10 ** 9 if not tpm else tpm - REASON - est_tokens(system, user)


def squeeze(system, build, want=1500, levels=3):
    """Build the user prompt from fullest (level 0) to leanest until the reply room is at least `want` tokens; the leanest is used regardless
    (fit() then refuses it loudly if even that cannot work)."""
    user = build(0)
    for level in range(1, levels):
        if room_for_reply(system, user) >= want:
            break
        user = build(level)
    return user


def fit(system, user, max_tokens, tpm=None):
    """Largest reply budget this request may ask for so that input + reply + reasoning headroom stays inside the per-minute cap."""
    tpm = TPM if tpm is None else tpm
    if not tpm:
        return max_tokens
    room = room_for_reply(system, user, tpm)
    if room < MIN_REPLY:
        raise RelayError(f"request does not fit the {tpm}-tokens-per-minute provider limit: the input alone is about {est_tokens(system, user)} tokens "
                         f"(system prompt {est_tokens(system)}); shorten the prompt or raise STORY_LLM_TPM if the provider allows more")
    return min(max_tokens, room)


class Pacer:
    """Remembers what was spent in the last 60 s and waits until a request fits (clock and sleep are injectable for tests)."""
    def __init__(self, clock=time.monotonic, sleep=time.sleep):
        self.spent, self.clock, self.sleep = [], clock, sleep

    def wait(self, need, tpm):
        while tpm:
            now = self.clock()
            self.spent = [(t, n) for t, n in self.spent if now - t < 60]
            used = sum(n for _, n in self.spent)
            if used + need <= tpm or not self.spent:
                return
            delay = max(1.0, self.spent[0][0] + 60 - now + 0.5)
            log(f"  pacing: {used} of {tpm} tokens used in the last minute, this call needs {need}; waiting {delay:.0f}s")
            self.sleep(delay)

    def charge(self, n):
        self.spent.append((self.clock(), n))


PACER = Pacer()


def auto_chunk_words(system, tpm=None):
    """Script words per scene request: a scene costs about 40 reply tokens per narrated word once pretty-printed, so size chunks to the reply room."""
    tpm = TPM if tpm is None else tpm
    if not tpm:
        return 160
    return max(30, min(160, fit(system, "x" * 2600, 99999, tpm) // 40))


WHO = {}                                              # which model answered how many calls (written into the interpret report)


def ask(system, user, json_mode=True, max_tokens=5000, tries=6, timeout=None, agent=None):
    """One relay call with back-off. Rate limits and provider hiccups are retried; auth errors are not.
    agent=True asks the Joj agent first (the relay itself falls back to Groq / Hugging Face if the agent is down or its JSON is invalid);
    agent=None follows STORY_AGENT (default on)."""
    url, key = os.environ.get("STORY_LLM_URL"), os.environ.get("STORY_LLM_KEY")
    if not url or not key:
        raise RelayError("STORY_LLM_URL / STORY_LLM_KEY are not set")
    if agent is None:
        agent = os.environ.get("STORY_AGENT", "1") != "0"
    timeout = timeout or (300 if agent else 170)
    max_tokens = fit(system, user, max_tokens)
    in_tok = est_tokens(system, user)
    if not agent:                                      # (the agent has no per-minute token cap we know of; the Groq chain behind it does)
        PACER.wait(in_tok + max_tokens + REASON, TPM)
    body = {"system": system, "prompt": user, "json": json_mode, "max_tokens": max_tokens, "temperature": 0.2}
    if agent:
        body["agent"] = True
    wait, err = 8, ""
    for n in range(tries):
        try:
            d = _post(url, key, body, timeout)
            if d.get("ok") and d.get("text"):
                who = str(d.get("model") or "?")
                WHO[who] = WHO.get(who, 0) + 1
                if who != "joj-agent":
                    PACER.charge(in_tok + est_tokens(d["text"]) + 600)   # input + reply + the reasoning the provider also counts
                return d["text"]
            err = str(d.get("error") or "empty reply")
        except urllib.error.HTTPError as e:
            if e.code in (400, 401, 403, 404):
                raise RelayError(f"relay refused the request (HTTP {e.code})")
            try:
                err = f"HTTP {e.code}: {json.loads(e.read().decode()).get('last', '')[:160]}"
            except Exception:
                err = f"HTTP {e.code}"
        except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError, OSError) as e:
            err = repr(e)
        log(f"  relay attempt {n + 1}/{tries} failed ({err}); retrying in {wait}s")
        time.sleep(wait)
        wait = min(wait * 2, 100)
    raise RelayError(f"relay unavailable after {tries} attempts: {err}")


def extract_json(text):
    t = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text.strip())
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        pass
    a, b = t.find("{"), t.rfind("}")
    if a < 0 or b <= a:
        raise ValueError("no JSON object in the reply")
    return json.loads(t[a:b + 1])


def ask_json(system, user, check, max_tokens=5000, attempts=4):
    """Ask until the reply parses AND `check(obj)` returns no problems; problems are told back to the model."""
    msg, last = user, None
    for n in range(attempts):
        text = ask(system, msg, True, max_tokens, agent=(None if n == 0 else False))      # first try: the agent; after a rejected reply: the strict-JSON chain (hands in hand)
        try:
            obj = extract_json(text)
            problems = check(obj)
        except (ValueError, json.JSONDecodeError) as e:
            obj, problems = None, [f"the reply was not valid JSON ({e}); it was probably cut off by the reply limit: write compact JSON on few lines, "
                                   "at most 3 beats per scene and one action per beat unless the sentence needs more"]
        except (AttributeError, TypeError, KeyError, IndexError) as e:
            # valid JSON of the wrong shape (a string where an object belongs, a list of strings as scenes ...): tell the model, never crash
            obj, problems = None, [f"the reply has the wrong shape ({type(e).__name__}: {e}); return exactly the JSON structure asked for: "
                                   "objects where objects are expected, lists of objects for scenes and beats"]
        if not problems:
            return obj
        last = problems
        log(f"  reply rejected: {problems[0][:140]}")
        msg = user + "\n\nYOUR PREVIOUS REPLY WAS REJECTED:\n- " + "\n- ".join(problems) + "\nReturn ONLY the corrected JSON object."
    raise Unresolved(last or ["no usable reply"], [])


# --------------------------------------------------------------------------------------------- script handling
def words_of(s):
    return re.findall(r"[a-z0-9]+", re.sub(r"[’']", "", s.lower()))


def chunk_script(text, target_words):
    """Split into chunks of whole paragraphs (else whole sentences) of about target_words words."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    units = []
    for p in paras:
        if len(paras) >= 3 or len(words_of(p)) <= target_words:
            units.append(re.sub(r"\s+", " ", p))
        else:
            units += [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[\"“A-Z0-9])", re.sub(r"\s+", " ", p)) if s.strip()]
    chunks, cur = [], []
    for u in units:
        cur.append(u)
        if sum(len(words_of(x)) for x in cur) >= target_words:
            chunks.append(" ".join(cur)); cur = []
    if cur:
        if chunks and len(words_of(" ".join(cur))) < target_words // 3:
            chunks[-1] += " " + " ".join(cur)
        else:
            chunks.append(" ".join(cur))
    return chunks


def scene_text(sc):
    parts = [sc.get("narration") or ""] + [b.get("narration") or "" for b in sc.get("beats") or []]
    return " ".join(p for p in parts if p)


# --------------------------------------------------------------------------------------------- compiler access
_COMPILER = None


def compiler():
    global _COMPILER
    if _COMPILER is None:
        spec = importlib.util.spec_from_file_location("story_compile", os.path.join(HERE, "compile.py"))
        _COMPILER = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_COMPILER)
    return _COMPILER


def check(sb, fps):
    c = compiler()
    try:
        _, rep = c.compile_story(json.loads(json.dumps(sb)), None, fps)
        return [], rep
    except c.StoryError as e:
        return list(e.errs), None
    except Exception as e:  # a shape the compiler did not expect is a problem to repair, never a crash
        return [f"the compiler could not read the storyboard ({type(e).__name__}: {e}); every scene, beat, `do` entry and `focus` must have the documented shape"], None


TIME_WORDS = {"sunrise": ("sunrise", "sunrises", "dawn", "daybreak", "first light", "sun rose", "sun rises", "sun came up", "sun comes up", "sun appeared", "sun climbed"),
              "dusk": ("sunset", "dusk", "twilight", "nightfall"),
              "night": ("midnight", "moonlight", "moonlit", "at night", "the night", "that night", "tonight", "starlit", "stars")}


def lint(sb):
    """Director's notes on a storyboard that already compiles: things a viewer would notice (flat, repetitive, wrong time of day).
    Returned as 'scene[i]...' strings so the repair loop can send them to the right chunk."""
    import skyfx
    notes, prev_shot, tod = [], None, "day"
    for si, s in enumerate(sb["scenes"]):
        tod = s.get("time", tod)
        tods = {skyfx.ALIASES.get(str(t).lower(), str(t).lower()) for t in [tod] + [b.get("time") for b in s.get("beats") or []] if t}
        txt = scene_text(s).lower()
        want = {k for k, ws in TIME_WORDS.items() if any(re.search(r"\b" + re.escape(w) + r"\b", txt) for w in ws)}
        if want and not (want & tods):
            notes.append(f"scene[{si}]: the narration mentions {sorted(want)} but the scene time is {sorted(tods)}; set `time` to match what the viewer hears")
        beats = s.get("beats") or []
        if len(beats) < 2 and len(words_of(txt)) >= 14:
            notes.append(f"scene[{si}]: a {len(words_of(txt))}-word sentence needs at least 2 beats with different shots (place first, then the person)")
        for bi, b in enumerate(beats):
            if b.get("shot") == prev_shot:
                notes.append(f"scene[{si}].beats[{bi}]: shot {prev_shot!r} repeats the previous beat; use a different shot "
                             "(wide/establishing/aerial for place, close for feeling, low for power, follow for travel)")
            prev_shot = b.get("shot")
    return notes


# --------------------------------------------------------------------------------------------- generation stages
OUTLINE_KEYS = ("title", "voice", "seed", "world", "cast", "things")


def compact(o):
    return json.dumps(o, ensure_ascii=False, separators=(",", ":"))


def error_lines(errs, n=12, width=240):
    """The few most useful problems, each shortened: repair prompts must stay inside the provider's per-minute token cap."""
    return [e if len(e) <= width else e[:width - 1] + "…" for e in errs[:n]] + ([f"(+{len(errs) - n} more of the same kind)"] if len(errs) > n else [])


def gen_outline(system, script, notes, errs=None, current=None):
    if errs:
        user = ("TASK: OUTLINE (repair)\nCurrent outline:\n" + compact(current) +
                "\n\nCOMPILER ERRORS:\n- " + "\n- ".join(error_lines(errs)) +
                "\n\nReturn the COMPLETE corrected outline JSON with exactly the keys title, voice, seed, world, cast, things. No scenes.")
    else:
        user = ("TASK: OUTLINE\nSCRIPT:\n" + script.strip() + "\n\n" +
                ("REVIEW NOTES (from a previous render; respect them):\n" + notes + "\n\n" if notes else "") +
                "Return ONE JSON object with exactly the keys title, voice, seed, world, cast, things. No scenes yet.\n"
                "Cast every person the script mentions (a crowd for groups); list every object, animal, plant or building the script mentions "
                "in `things` with sensible counts; pick the terrain that fits the places in the script; pick a male voice for a male narrator.")

    def ok(o):
        if not isinstance(o, dict):
            return ["the reply must be ONE JSON object with the outline keys"]
        miss = [k for k in OUTLINE_KEYS if k not in o]
        return [f"missing keys: {miss}"] if miss else (["cast must be a non-empty list"] if not o.get("cast") else [])
    o = ask_json(system, user, ok, 3500)
    return {k: o[k] for k in OUTLINE_KEYS}


def gen_chunk(system, outline, chunk, prev, notes, errs=None, current=None):
    ctx = compact({k: outline[k] for k in ("world", "cast", "things")})
    cur = compact(current) if errs else ""
    full_direction = ('Direction: give every scene 2-4 beats with DIFFERENT shots (never the same shot twice in a row); show the place first (wide / establishing / aerial) '
                      'when it is new, faces for emotion (close / medium), power with low, travel with follow; make the people DO what the sentence says '
                      '(`do` with real destinations); set `time` to what the words say (sunrise, day, dusk, night).\n')

    def build(level):
        """level 0 = everything; 1 and 2 drop optional context (direction text, current scenes, notes, long error lists) so the reply keeps room."""
        parts = ["TASK: SCENES" + (" (repair)" if errs else "") + "\nSTORYBOARD OUTLINE (fixed; use its ids):\n" + ctx + "\n\n"]
        if prev and level < 2:
            parts.append("PREVIOUS SCENE ENDED: " + prev + "\n\n")
        if notes and level < 1:
            parts.append("REVIEW NOTES (from a previous render; respect them):\n" + notes[:1500] + "\n\n")
        parts.append("SCRIPT CHUNK (narrate exactly these words, in order, cut into scenes at sentence boundaries):\n" + chunk + "\n\n")
        if errs:
            if level < 2 and len(cur) <= (3500 if level == 0 else 1500):
                parts.append("YOUR CURRENT SCENES FOR THIS CHUNK:\n" + cur + "\n\n")
            else:
                parts.append("(write this chunk again from scratch)\n\n")
            parts.append("PROBLEMS TO FIX (compiler errors and director notes):\n- " + "\n- ".join(error_lines(errs, 12 if level == 0 else 6, 240 if level == 0 else 160)) + "\n\n")
        parts.append(full_direction if level == 0 else "Direction: 2-4 beats per scene with different shots; show what the sentence says; set `time` from the words.\n")
        parts.append('Return ONE JSON object {"scenes": [...]} covering exactly this chunk, using only ids from the outline.')
        return "".join(parts)
    user = squeeze(system, build)
    want = words_of(chunk)

    def ok(o):
        sc = o.get("scenes") if isinstance(o, dict) else None
        if not isinstance(sc, list) or not sc:
            return ['reply must be {"scenes": [ ... ]} with at least one scene']
        for i, s in enumerate(sc):
            if not isinstance(s, dict) or not isinstance(s.get("beats") or [], list) or any(not isinstance(b, dict) for b in (s.get("beats") or [])):
                return [f"scenes[{i}] must be an object with a `beats` list of objects (got {type(s).__name__}); every scene and every beat is a JSON object"]
        got = words_of(" ".join(scene_text(s) for s in sc))
        if got != want:
            return [f"the narration must be the chunk's words verbatim and complete (expected {len(want)} words, got {len(got)}; "
                    f"first difference near: {next((' '.join(want[max(0, i - 3):i + 4]) for i, (a, b) in enumerate(zip(want, got)) if a != b), 'the end')})"]
        return []
    return ask_json(system, user, ok, 5000)["scenes"]


def summarize_end(scenes):
    if not scenes:
        return ""
    s = scenes[-1]
    b = (s.get("beats") or [{}])[-1]
    return f"time={s.get('time', 'day')}, last shot={b.get('shot', '?')}, focus={json.dumps(b.get('focus'), ensure_ascii=False)}"


# --------------------------------------------------------------------------------------------- main loop
def interpret(script, fps=24, rounds=6, chunk_words=None, notes="", lint_rounds=2):
    import prompt
    system = prompt.build()
    if chunk_words is None:
        chunk_words = auto_chunk_words(system)
    history = []
    log(f"token budget: {TPM or 'unlimited'}/min; system prompt about {est_tokens(system)} tokens; scene chunks of about {chunk_words} words")
    log("stage 1: outline")
    outline = gen_outline(system, script, notes)
    chunks = chunk_script(script, chunk_words)
    log(f"stage 2: {len(chunks)} scene chunks")
    per_chunk, prev = [], ""
    for i, ch in enumerate(chunks):
        log(f"  chunk {i + 1}/{len(chunks)}")
        sc = gen_chunk(system, outline, ch, prev, notes)
        per_chunk.append(sc)
        prev = summarize_end(sc)
    for rnd in range(rounds + 1):
        sb = dict(outline, scenes=[s for sc in per_chunk for s in sc])
        errs, rep = check(sb, fps)
        soft = False
        if not errs and lint_rounds > 0:
            errs = lint(sb)
            soft = bool(errs)
            lint_rounds -= 1 if soft else 0
        history.append({"round": rnd, "errors": errs, "director_notes": soft})
        if not errs:
            return sb, rep, history
        log(f"round {rnd}: {len(errs)} {'director notes' if soft else 'compiler errors'}, e.g. {errs[0][:150]}")
        if rnd == rounds:
            if soft:
                return sb, rep, history
            raise Unresolved(errs, history)
        starts, n = [], 0
        for sc in per_chunk:
            starts.append(n); n += len(sc)
        scene_errs, global_errs = {}, []
        for e in errs:
            m = re.search(r"scene\[(\d+)\]", e)
            if m and int(m.group(1)) < n:
                ci = max(i for i, s0 in enumerate(starts) if s0 <= int(m.group(1)))
                scene_errs.setdefault(ci, []).append(e)
            else:
                global_errs.append(e)
        # a repair the model cannot deliver this round keeps the last version and is tried again next round; the loop still ends in Unresolved
        if global_errs:
            log("  repairing the outline")
            try:
                outline = gen_outline(system, script, notes, global_errs, outline)
            except Unresolved as e:
                log(f"  outline repair failed ({e.errs[0][:120]}); keeping the previous outline for this round")
        prev = ""
        for i, ch in enumerate(chunks):
            if i in scene_errs or global_errs:
                log(f"  repairing chunk {i + 1}")
                try:
                    per_chunk[i] = gen_chunk(system, outline, ch, prev, notes, (scene_errs.get(i) or global_errs), per_chunk[i])
                except Unresolved as e:
                    log(f"  chunk {i + 1} repair failed ({e.errs[0][:120]}); keeping the previous version for this round")
            prev = summarize_end(per_chunk[i])
    raise AssertionError("unreachable")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("script")
    ap.add_argument("--name", required=True)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--chunk-words", type=int, default=None, help="script words per scene request (default: sized to the provider's token budget)")
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--notes", help="text file with review notes (e.g. from a failed QA / preview) the model must respect")
    ap.add_argument("--outdir", default=HERE)
    a = ap.parse_args()
    script = open(a.script, encoding="utf-8").read()
    notes = open(a.notes, encoding="utf-8").read() if a.notes else ""
    out = os.path.join(a.outdir, f"{a.name}.story.json")
    rep_path = os.path.join(a.outdir, f"{a.name}.interpret.json")
    try:
        sb, rep, hist = interpret(script, a.fps, a.rounds, a.chunk_words, notes)
    except Exception as e:  # any failure leaves a report that gets committed; nothing dies without saying why
        import traceback
        errs = getattr(e, "errs", None) or [f"{type(e).__name__}: {e}"]
        json.dump({"ok": False, "error": str(e)[:400], "errors": errs, "history": getattr(e, "history", []),
                   "traceback": "" if isinstance(e, (Unresolved, RelayError)) else traceback.format_exc()[-2000:]},
                  open(rep_path, "w"), indent=1, ensure_ascii=False)
        log(str(e))
        sys.exit(3)
    json.dump(sb, open(out, "w"), indent=1, ensure_ascii=False)
    json.dump({"ok": True, "report": rep, "history": hist, "answered_by": WHO}, open(rep_path, "w"), indent=1, ensure_ascii=False)
    log(f"wrote {out}: {rep['frames']} frames, {rep['shots']} shots, {len(rep['warnings'])} warnings, {len(hist) - 1} repair rounds")


if __name__ == "__main__":
    main()
