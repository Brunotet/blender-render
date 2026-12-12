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


def fake_ask(system, user, json_mode=True, max_tokens=5000, tries=6, timeout=170):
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


if __name__ == "__main__":
    main()
