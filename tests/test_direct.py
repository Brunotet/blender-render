"""Offline tests of the agent client and the art-director pass (a fake relay stands in for the agent).
    python tests/test_direct.py
"""
import copy, json, os, sys, urllib.error

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "story"))
sys.path.insert(0, os.path.join(ROOT, "scenes"))
import agent, direct, interpret as I, vocab as V
import compile as C

STORY = json.load(open(os.path.join(ROOT, "story", "cob_real.story.json")))
N = len(direct.beats_of(STORY))
os.environ["STORY_LLM_URL"], os.environ["STORY_LLM_KEY"] = "http://relay.invalid/x", "k"


def good_reply(story, lo=0, hi=None):
    flat = direct.beats_of(story)
    hi = len(flat) if hi is None else hi
    shots = ["close", "medium", "low", "wide", "full", "profile"]
    moves = ["push", "arc", "pull", "orbit", "rise", "descend"]
    return json.dumps({"beats": [{"i": i, "shot": shots[i % 6], "move": moves[(i * 5 + 1) % 6], "side": "3q_right" if i % 2 else "front",
                                  "energy": 1.4, "why": "test"} for i in range(lo, hi)]})


# ---- validate
acc, rej = direct.validate({"beats": [{"i": 0, "shot": "close", "move": "push", "side": "front", "energy": 1.2},
                                      {"i": 1, "shot": "dutch_angle", "move": "whip", "side": "up", "energy": 9},
                                      {"i": 2, "shot": "WIDE"}, {"i": 99, "shot": "close"}, {"i": 3, "shot": "close"}, "junk", {"i": True}]}, 0, 18, locked={3})
assert acc[0] == {"shot": "close", "move": "push", "side": "front", "energy": 1.2, "why": ""}, acc
assert 1 not in acc and acc[2]["shot"] == "wide", acc
assert 99 not in acc and 3 not in acc, acc
assert len(rej) >= 6, rej
assert direct.validate("nonsense", 0, 5)[0] == {} and direct.validate({"beats": 3}, 0, 5)[0] == {}
print("PASS validation keeps only what the vocabulary knows")

# ---- sanity
sb = copy.deepcopy(STORY)
flat = direct.beats_of(sb)
mid = next(g for g, (si, bi, sc, b) in enumerate(flat) if bi > 0 and g > 3)
acc = {0: {"shot": "close", "move": "push"}, 1: {"shot": "close", "move": "push"}, 2: {"shot": "wide", "move": "zoom"}, mid: {"shot": "aerial"}}
drops = direct.sanity(acc, sb)
assert "move" not in acc.get(1, {}) and "move" not in acc.get(2, {}) and "shot" not in acc.get(mid, {}), (acc, drops)
assert len(drops) >= 3, drops
acc = {i: {"shot": "aerial"} for i in range(0, N, 1) if flat[i][1] == 0}
direct.sanity(acc, sb)
assert sum(1 for p in acc.values() if p.get("shot") == "aerial") <= max(1, len(acc) // 5 + 1), acc
print("PASS sanity drops zooms on wide shots, aerials mid-scene, repeats and aerial floods")

# ---- direct(): good agent, chunked
calls = []


def fake_call(system, user, json_mode=True, max_tokens=3000):
    calls.append(user)
    assert "director" in system and json_mode
    import re
    nums = [int(x) for x in re.findall(r"\n  beat (\d+):", user)]
    return good_reply(STORY, min(nums), max(nums) + 1), agent.AGENT_MODEL


d = direct.direct(copy.deepcopy(STORY), call=fake_call, chunk=7)
assert d["status"] == "ok" and len(d["beats"]) >= N - 3, (d["status"], len(d["beats"]), d.get("reason"))
assert len(calls) == 3 and "ALREADY DIRECTED" in calls[1] and "ALREADY DIRECTED" not in calls[0], len(calls)
assert d["models"] == [agent.AGENT_MODEL] * 3
print(f"PASS the whole storyboard is directed in {len(calls)} chunked calls, later chunks see the earlier decisions")

# ---- apply + the real compiler is the judge
sb = copy.deepcopy(STORY)
n = direct.apply(sb, d)
assert n >= N - 3
spec0, rep0 = C.compile_story(copy.deepcopy(STORY), None, 24)
spec1, rep1 = C.compile_story(sb, None, 24)
assert spec1["shots"] and len(spec1["shots"]) >= 10
cam = lambda sp: [json.dumps(s["camera"], sort_keys=True) for s in sp["shots"]]
assert cam(spec0) != cam(spec1), "the directed camera must differ from the template camera"
hero = next(c["id"] for c in STORY["cast"] if c.get("hero"))
assert any(a.get("energy") == 1.4 for sh in spec1["shots"] for a in sh["actions"] if a["char"] == hero), "acting energy reaches the hero"
print(f"PASS directed storyboard compiles ({len(spec1['shots'])} shots) with a different camera and the lead's acting energy")

# ---- locked beats are never overridden
sb = copy.deepcopy(STORY)
direct.beats_of(sb)[2][3]["lock"] = True
b2 = dict(direct.beats_of(sb)[2][3])
direct.apply(sb, {"beats": {"2": {"shot": "high", "move": "descend"}}})
assert direct.beats_of(sb)[2][3] == b2
print("PASS a locked beat keeps its own camera")

# ---- fallbacks: agent down, prose, garbage -> empty direction, compile unchanged
def down(*a, **k):
    raise agent.AgentError("relay unavailable")


d = direct.direct(copy.deepcopy(STORY), call=down)
assert d["status"] == "fallback" and d["beats"] == {} and "relay unavailable" in d["reason"], d
sb = copy.deepcopy(STORY)
assert direct.apply(sb, d) == 0 and sb == STORY
d = direct.direct(copy.deepcopy(STORY), call=lambda *a, **k: ("Sure! Here is my direction.", "x"))
assert d["status"] == "fallback" and d["beats"] == {}, d
d = direct.direct(copy.deepcopy(STORY), call=lambda *a, **k: (json.dumps({"beats": [{"i": 0, "shot": "dutch", "move": "whip"}]}), "x"))
assert d["status"] == "fallback" and d["beats"] == {}, d
spec2, _ = C.compile_story(sb, None, 24)
assert cam(spec2) == cam(spec0)
print("PASS an unavailable, chatty or useless agent leaves the built-in camera exactly as it was")

# ---- partial: second chunk fails
state = {"n": 0}


def flaky(system, user, json_mode=True, max_tokens=3000):
    state["n"] += 1
    import re
    nums = [int(x) for x in re.findall(r"\n  beat (\d+):", user)]
    if min(nums) >= 7:
        raise agent.AgentError("busy")
    return good_reply(STORY, min(nums), max(nums) + 1), agent.AGENT_MODEL


d = direct.direct(copy.deepcopy(STORY), call=flaky, chunk=7)
assert d["status"] == "partial" and 0 < len(d["beats"]) < N and "busy" in d["reason"], d
print("PASS a failed chunk leaves its beats on the built-in camera and the rest directed")

# ---- agent client
sent = []


def post_ok(url, key, body, timeout):
    sent.append(body)
    return {"ok": True, "text": "{}", "model": "joj-agent"}


agent.post = post_ok
assert agent.call("s", "u") == ("{}", "joj-agent") and sent[0]["agent"] is True and sent[0]["json"] is True
seq = [{"ok": False, "error": "x"}, {"ok": True, "text": "hi", "model": "openai/gpt-oss-120b"}]
agent.post = lambda *a: seq.pop(0)
assert agent.call("s", "u", sleep=lambda s: None) == ("hi", "openai/gpt-oss-120b")


def refused(*a):
    raise urllib.error.HTTPError("u", 401, "no", {}, None)


agent.post = refused
try:
    agent.call("s", "u", sleep=lambda s: None); raise SystemExit("401 must raise")
except agent.AgentError as e:
    assert "401" in str(e)
agent.post = lambda *a: {"ok": False, "error": "all providers failed"}
try:
    agent.call("s", "u", tries=2, sleep=lambda s: None); raise SystemExit("must raise")
except agent.AgentError as e:
    assert "2 attempts" in str(e)
print("PASS agent client: asks with agent=true, reports who answered, retries, refuses on 401")

# ---- interpreter: agent first, hands-in-hands on rejection
bodies = []
I._post = lambda url, key, body, timeout: (bodies.append((dict(body), timeout)) or {"ok": True, "text": "{}", "model": "joj-agent"})
I.ask("s", "u", True, 100)
I.ask("s", "u", True, 100, agent=False)
assert bodies[0][0].get("agent") is True and bodies[0][1] >= 300 and "agent" not in bodies[1][0], bodies
assert I.WHO.get("joj-agent") == 2
os.environ["STORY_AGENT"] = "0"
I.ask("s", "u", True, 100)
assert "agent" not in bodies[2][0]
del os.environ["STORY_AGENT"]
first_agent = []
I.ask = lambda s, u, j=True, mt=5000, *a, **k: (first_agent.append(k.get("agent", "unset")) or ("not json" if len(first_agent) == 1 else '{"ok":1}'))
assert I.ask_json("s", "u", lambda o: [], 100) == {"ok": 1}
assert first_agent == [None, False], first_agent
print("PASS interpreter asks the agent first and moves to the strict-JSON chain after a rejected reply")

# ---- nobody stands with his back to the lead (social pass), checked on the compiled positions and headings
import facing_audit
flags = facing_audit.audit(spec0)
assert flags == [], flags
orig, orig_rf = C.Compiler.social_pass, C.repair_facing
C.Compiler.social_pass = lambda self, per: None
C.repair_facing = lambda spec, warn=print, rounds=4: 0          # the final facing repair would hide the back-turned people too
try:
    spec_off, _ = C.compile_story(copy.deepcopy(STORY), None, 24)
finally:
    C.Compiler.social_pass = orig
    C.repair_facing = orig_rf
assert len(facing_audit.audit(spec_off)) >= 3, "without the social pass the story has back-turned people (the audit must see them)"
print("PASS no back-turned people near the lead with the social pass; the audit finds them without it")

# ---- a cut happens at the shot cut: a late-starting action that carries `place` gets an idle hold in front of it (no mid-shot pop)
per = {"a": [dict(char="a", clip="Walk_Loop", at=0.4, dur=1.4, move={"place": [1.0, 2.0], "to": [3.0, 4.0]})],
       "b": [dict(char="b", clip="Idle_Loop", at=0.0, dur=0.4, move={"place": [5.0, 5.0], "to": [5.0, 5.0]}), dict(char="b", clip="Walk_Loop", at=0.4, dur=1.0, move={"to": [6.0, 6.0]})]}
C.Compiler.hold_places(per)
assert per["a"][0]["clip"] == "Idle_Loop" and per["a"][0]["at"] == 0.0 and per["a"][0]["dur"] == 0.4 and per["a"][0]["move"]["place"] == [1.0, 2.0], per["a"]
assert "place" not in per["a"][1]["move"] and per["a"][1]["move"]["to"] == [3.0, 4.0] and len(per["b"]) == 2, per
spec_p = {"shots": [{"dur": 2, "actions": [dict(char="a", clip="Walk_Loop", at=0.4, dur=1.0, move={"place": [1, 1], "to": [2, 2]})]}]}
assert facing_audit.pops(spec_p) and not facing_audit.pops({"shots": [{"dur": 2, "actions": per["a"]}]})
assert facing_audit.pops(spec0) == [] and facing_audit.pops(spec1) == [], (facing_audit.pops(spec0), facing_audit.pops(spec1))
print("PASS cuts only happen at the shot cut (no character pops from one spot to another in the middle of a shot)")

# ---- the camera frames what the beat SHOWS: a journey cut short stands at the trimmed end for the shot, not at the arrival that only appears after the cut
comp = C.Compiler.__new__(C.Compiler)
comp.chars = {"a": {"pos": (30.0, 30.0), "_shown": (2.0, 3.0)}, "b": {"pos": (7.0, 8.0)}}
seen = {}
comp._camera_for = lambda *a, **k: seen.update({k_: tuple(v["pos"]) for k_, v in comp.chars.items()}) or "cam"
assert comp.camera_for({}, 0, "x", [], "day", 4.0) == "cam"
assert seen == {"a": (2.0, 3.0), "b": (7.0, 8.0)}, seen
assert comp.chars["a"]["pos"] == (30.0, 30.0), "the arrival position is restored after the framing"
empty = {"characters": [{"id": "a", "pos": [0, 0]}], "shots": [{"dur": 3.0, "actions": [dict(char="a", clip="Idle_Loop", at=0.0, dur=3.0)],
                                                              "camera": {"target": {"point": [9.0, 9.0, 1.0]}, "from": {"dist": 10, "lens": 44}, "to": {"dist": 10, "lens": 44}}}]}
assert facing_audit.empty_frames(empty), "an aim point 12 m from the only actor is an empty frame"
empty["shots"][0]["camera"]["target"]["point"] = [1.0, 1.0, 1.0]
assert facing_audit.empty_frames(empty) == []
assert facing_audit.empty_frames(spec0) == [] and facing_audit.empty_frames(spec1) == [], (facing_audit.empty_frames(spec0), facing_audit.empty_frames(spec1))
print("PASS the camera aims at the shown part of a cut journey; the audit finds cameras aimed at nothing")

# ---- disabled agent: the pass writes a fallback direction and never raises
os.environ["STORY_AGENT"] = "0"
assert not agent.enabled()
print("ALL PASS")
