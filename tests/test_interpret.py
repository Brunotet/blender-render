"""Offline test of the interpreter loop: a fake 'LLM' that answers from the known-good storyboard but makes the mistakes a real one makes
(prose instead of JSON, an unknown thing, an unknown verb, altered narration). The loop must repair all of them via the real compiler.
    python tests/test_interpret.py
"""
import copy, json, os, re, sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "story"))
import interpret as I

TRUTH = json.load(open(os.path.join(ROOT, "story", "country_of_the_blind.story.json")))
SCRIPT = "\n\n".join(I.scene_text(s) for s in TRUTH["scenes"])
CALLS = {"n": 0}
SEEN = {"prose": False, "thing": False, "verb": False, "words": False}


def truth_scenes_for(user):
    chunk = user.split("SCRIPT CHUNK", 1)[1].split("):\n", 1)[1].split("\n\n")[0]
    want = I.words_of(chunk)
    out, got = [], []
    for s in TRUTH["scenes"]:
        if len(got) >= len(want):
            break
        w = I.words_of(I.scene_text(s))
        if want[len(got):len(got) + len(w)] == w:
            out.append(copy.deepcopy(s)); got += w
    return out


def fake_ask(system, user, json_mode=True, max_tokens=5000, tries=6, timeout=170, agent=None):
    CALLS["n"] += 1
    assert "Storyboard writer" in system, "system prompt must come from prompt.build()"
    if user.startswith("TASK: OUTLINE"):
        o = {k: copy.deepcopy(TRUTH[k]) for k in I.OUTLINE_KEYS}
        if "(repair)" not in user.splitlines()[0]:
            if not SEEN["prose"]:
                SEEN["prose"] = True
                return "Sure! Here is the storyboard you asked for."
            SEEN["thing"] = True
            o["things"][0]["what"] = "zzqxj widget"
        return json.dumps(o)
    if user.startswith("TASK: SCENES"):
        sc = truth_scenes_for(user)
        repair = "(repair)" in user.splitlines()[0]
        if not repair and sc and "remembers the saying" in I.scene_text(sc[0]) and not SEEN["verb"]:
            SEEN["verb"] = True
            sc[0]["beats"][0].setdefault("do", [{"who": "nunez", "action": "wibble", "to": "valley_floor"}])[0]["action"] = "wibble"
        if not repair and sc and "no word for sight" in I.scene_text(sc[0]) and not SEEN["words"]:
            SEEN["words"] = True
            sc[0]["narration"] = "He was mistaken."
            sc[0]["beats"] = [dict(b, narration=None) for b in sc[0]["beats"]]
            for b in sc[0]["beats"]:
                b.pop("narration")
        return json.dumps({"scenes": sc})
    raise AssertionError("unexpected prompt: " + user[:80])


def main():
    I.ask = fake_ask
    sb, rep, hist = I.interpret(SCRIPT, fps=24, rounds=4, chunk_words=18)
    assert rep["frames"] > 500, rep
    assert all(SEEN.values()), f"fault injection did not run: {SEEN}"
    assert len(hist) >= 2 and hist[0]["errors"], "expected at least one repair round"
    assert hist[-1]["errors"] == [], hist[-1]
    assert not any(t["what"].startswith("zzqxj") for t in sb["things"]), "bad thing was not repaired"
    assert I.words_of(" ".join(I.scene_text(s) for s in sb["scenes"])) == I.words_of(SCRIPT), "narration was altered"
    print(f"PASS interpret loop: {CALLS['n']} model calls, {len(hist) - 1} repair rounds, {rep['frames']} frames")

    # hard failure when the model never fixes the error
    I.ask = lambda system, user, *a, **k: (json.dumps({k2: (TRUTH[k2] if k2 != "things" else [dict(TRUTH["things"][0], what="zzqxj")]) for k2 in I.OUTLINE_KEYS})
                                          if user.startswith("TASK: OUTLINE") else json.dumps({"scenes": truth_scenes_for(user)}))
    try:
        I.interpret(SCRIPT, fps=24, rounds=1, chunk_words=18)
    except I.Unresolved as e:
        assert any("zzqxj" in x for x in e.errs)
        print("PASS hard-fail when unresolved")
    else:
        raise AssertionError("expected Unresolved")


def budget_tests():
    """Free-tier providers cap input + reply tokens per minute (8000 now). A request over the cap is refused outright, so the interpreter must
    fit every request itself (this is the failure that stopped two real runs: a 19 KB prompt + 5000 reply tokens = 12.5k > 8k)."""
    import prompt
    system = prompt.build()
    sys_tok = I.est_tokens(system)
    assert sys_tok < 3600, f"system prompt is {sys_tok} tokens; it is sent with every call and must leave room for the reply under the 8000/min cap"
    print(f"PASS system prompt is {sys_tok} tokens ({len(system)} bytes)")

    # every request kind fits: input + reply budget + reasoning headroom <= cap, and the reply room is big enough for a scene chunk
    for user in ("x" * 2600, "x" * 6000):   # first-chunk size, repair-chunk size
        mt = I.fit(system, user, 5000, 8000)
        assert I.est_tokens(system, user) + mt + I.REASON <= 8000, (len(user), mt)
        assert mt >= I.MIN_REPLY
    assert I.fit(system, "x", 300, 8000) == 300, "a small reply budget must be left alone"
    assert I.fit(system, "x" * 9000, 5000, 0) == 5000, "tpm 0 = unbudgeted"
    print("PASS replies are shrunk to fit the per-minute cap")

    # repair requests: the worst case (long outline, long current scenes, many errors, notes) sheds optional context until the reply has room
    big_outline = {"world": {"terrain": "cliff_valley"}, "cast": [{"id": f"c{i}", "gender": "male", "outfit": "villager", "at": "valley_floor"} for i in range(14)],
                   "things": [{"id": f"t{i}", "what": "hut", "count": 7, "at": "valley_floor", "spread": [12, 40]} for i in range(10)], "title": "t", "voice": "bm_george", "seed": 1}
    cur = [{"time": "day", "narration": "word " * 20, "beats": [{"shot": "wide", "focus": "c1", "do": [{"who": "c1", "action": "walk", "to": "valley_floor", "secs": 3}] * 3}] * 3}] * 3
    errs = ["scene[1].beats[0].do[0]: " + "walk to nowhere " * 20] * 30
    seen = []
    orig_ask, orig_tpm = I.ask, I.TPM
    I.TPM = 8000

    def spy(s, u, j=True, mt=5000, *a, **k):
        seen.append((len(u), I.room_for_reply(s, u, 8000)))
        return json.dumps({"scenes": [{"narration": "one two", "beats": []}]})   # valid, so gen_chunk returns after ONE request
    I.ask = spy
    try:
        for notes in ("", "n" * 3000):
            I.gen_chunk(system, big_outline, "one two", "time=day, last shot=wide, focus=c1", notes, errs, cur)
    finally:
        I.ask, I.TPM = orig_ask, orig_tpm
    assert len(seen) == 2, seen
    assert all(room >= I.MIN_REPLY for _, room in seen), f"a repair request left no room for the reply: {seen}"
    full = I.squeeze(system, lambda lvl: "x" * [9000, 5500, 3000][lvl])
    assert len(full) == 5500 or len(full) == 3000, len(full)
    print(f"PASS worst-case repair requests keep reply room: {[(n, r) for n, r in seen]} (chars, tokens)")

    try:
        I.fit(system, "x" * 30000, 5000, 8000)
    except I.RelayError as e:
        assert "does not fit" in str(e)
        print("PASS an input that can never fit hard-fails with a clear message")
    else:
        raise AssertionError("expected RelayError for an oversized input")

    cw = I.auto_chunk_words(system, 8000)
    assert 30 <= cw <= 160, cw
    assert I.auto_chunk_words(system, 0) == 160
    print(f"PASS scene chunks are {cw} words under the 8000/min cap")

    # pacing: a second big call waits until the first minute's usage has aged out; nothing waits when it fits
    now = {"t": 1000.0}
    slept = []
    P = I.Pacer(clock=lambda: now["t"], sleep=lambda s: (slept.append(s), now.__setitem__("t", now["t"] + s)))
    P.wait(7000, 8000); assert not slept, "first call must not wait"
    P.charge(5400)
    now["t"] += 10
    P.wait(1500, 8000); assert not slept, "a call that fits inside the cap must not wait"
    P.wait(7000, 8000)
    assert slept and 45 <= sum(slept) <= 62, slept
    print(f"PASS pacing waits {sum(slept):.0f}s for the window to clear, then goes")

    # truncated replies are told to shorten; repair context stays small
    assert all(len(x) <= 240 for x in I.error_lines(["e" * 900] * 40)) and len(I.error_lines(["e"] * 40)) == 13
    print("PASS repair prompts are capped")


def remedy_tests():
    """Deterministic backups in the compiler: mistakes a model keeps making must not bounce the storyboard forever.
    A clip that cannot travel (spell, wave, talk ...) given a destination = walk there, then do it in place."""
    t = copy.deepcopy(TRUTH)
    a = t["scenes"][0]["beats"][0]["do"][0]
    assert a.get("to"), "fixture moved: first action needs a destination"
    for clip in ("Spell_Simple_Idle_Loop", "gesture", "announce"):
        a["action"] = clip; a.pop("secs", None)
        errs, rep = I.check(t, 24)
        assert errs == [], (clip, errs)
        spec, _ = I.compiler().compile_story(copy.deepcopy(t), None, 24)
        acts, t0 = [], 0.0          # beats may be cut into several camera pieces: read the character's actions on the global timeline
        for sh in spec["shots"][:4]:
            acts += [dict(x, at=t0 + x["at"]) for x in sh["actions"] if x.get("char") == a["who"]]
            t0 += sh["dur"]
        acts.sort(key=lambda x: x["at"])
        assert acts[0]["clip"] == "Walk_Loop" and acts[0]["move"]["to"], (clip, acts[:2])
        assert acts[1]["clip"] != "Walk_Loop" and abs(acts[1]["at"] - (acts[0]["at"] + acts[0]["dur"])) < 0.01, (clip, acts[:2])
    print("PASS a non-travelling clip with a destination walks there first, then acts in place")

    # a route straight through a cliff: the compiler finds the way itself (detour / scramble), keeps the beat's length, never hands the error back
    def go(action, to, frm, secs=5.0):
        t = copy.deepcopy(TRUTH)
        d = t["scenes"][-1]["beats"][2]["do"][0]
        d.update(action=action, to=to, secs=secs); d["from"] = frm
        return t
    base = {"at": "valley_floor", "offset": [0, 20]}
    c = I.compiler()
    for action in ("climb", "walk"):
        t = go(action, "cliff_approach", base)
        errs, _ = I.check(t, 24)
        assert errs == [], (action, errs)
        spec, rep = c.compile_story(copy.deepcopy(t), None, 24)
        assert any("routed around" in w or "nearest reachable" in w for w in rep["warnings"]), rep["warnings"]
        last = spec["shots"][-2]
        assert last["dur"] < 9.0, f"{action}: an unplanned detour stretched the beat to {last['dur']} s"
    print("PASS climbing out of the valley is routed by the compiler and the beat keeps its length")
    cc = c.Compiler(copy.deepcopy(TRUTH), None, 24); cc.build_world()
    route, _ = cc.walk_legs((0.0, 90.0), (0.0, 77.0), "x")               # down a sheer face: nothing walkable, a fall is the only way
    assert route is None and "cannot be reached on foot" in cc.errs[0] and "fall" in cc.errs[0], cc.errs
    cc = c.Compiler(copy.deepcopy(TRUTH), None, 24); cc.build_world()
    route, _ = cc.walk_legs((0.0, 20.0), (0.0, 77.0), "y")               # up onto a sheer face: go to the nearest place that can be reached
    assert route and "nearest reachable place" in cc.warns[0], (route, cc.warns, cc.errs)
    print("PASS a walk down a cliff is refused with a precise hint (fall / reachable places)")


def shape_tests():
    """Run #7 crashed with AttributeError when the model answered with valid JSON of the wrong shape (scenes as strings). The loop must tell the
    model and retry, keep the old version when a repair cannot be delivered, and main() must always leave a report."""
    import subprocess, tempfile
    state = {"strings": 0, "list": 0, "outline_list": 0}

    def ask(system, user, json_mode=True, max_tokens=5000, tries=6, timeout=170, agent=None):
        if user.startswith("TASK: OUTLINE"):
            if state["outline_list"] < 1:
                state["outline_list"] += 1
                return json.dumps(["not", "an", "object"])
            return json.dumps({k: copy.deepcopy(TRUTH[k]) for k in I.OUTLINE_KEYS})
        if state["strings"] < 2:
            state["strings"] += 1
            return json.dumps({"scenes": ["He falls.", "He wakes."]})
        if state["list"] < 1:
            state["list"] += 1
            return json.dumps([{"narration": "x"}])
        return json.dumps({"scenes": truth_scenes_for(user)})
    I.ask = ask
    sb, rep, hist = I.interpret(SCRIPT, fps=24, rounds=3, chunk_words=18)
    assert state["strings"] == 2 and state["list"] == 1 and state["outline_list"] == 1, state
    assert hist[-1]["errors"] == [], hist[-1]
    print("PASS wrong-shaped replies are repaired, not fatal")

    # the compiler meeting an unexpected shape is an error to repair, not an exception
    bad = copy.deepcopy(TRUTH)
    bad["scenes"][0]["beats"][0]["do"] = "walks"
    errs, _ = I.check(bad, 24)
    assert errs and "could not read" in errs[0] or errs, errs
    print("PASS an unreadable storyboard becomes a repair message")

    # main() must write a failure report for ANY exception
    d = tempfile.mkdtemp()
    sp = os.path.join(d, "s.txt"); open(sp, "w").write(SCRIPT)
    boom = ("import sys; sys.path.insert(0, %r); import interpret as I\n"
            "def ask(*a, **k): raise KeyError('boom')\nI.ask = ask\nsys.argv = ['x', %r, '--name', 't', '--outdir', %r]\nI.main()\n") % (os.path.join(ROOT, "story"), sp, d)
    r = subprocess.run([sys.executable, "-c", boom], capture_output=True, text=True)
    assert r.returncode == 3, (r.returncode, r.stderr[-400:])
    rep = json.load(open(os.path.join(d, "t.interpret.json")))
    assert rep["ok"] is False and rep["errors"], rep
    print("PASS any failure leaves a report (exit 3)")


if __name__ == "__main__":
    main()
    budget_tests()
    remedy_tests()
    shape_tests()
