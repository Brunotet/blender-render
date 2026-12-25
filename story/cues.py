"""Narration cues: the picture must show a thing when the voice says it.

A sentence that says "falls" is only in sync when the fall starts on screen as the word is spoken. The compiler knows when every action of a beat
starts and roughly how long the voice takes to reach every word; this module finds the first verb of the sentence that one of the beat's actions
acts out and says how long the voice has to wait for the picture (the voice never runs ahead of its picture; it is only ever held back a little).
Pure functions on text and numbers - no vocabulary of one story: verbs match by stem, plus a few families of near-synonyms."""
import re

MAX_DELAY = 2.4          # the voice never waits longer than this for a picture: the opening of a film may breathe ...
MID_DELAY = 1.6          # ... but inside it a pause is a pause: there the voice may lead the picture by a moment instead

FAMILIES = [
    {"fall", "tumble", "plunge", "drop", "collapse", "slip", "trip", "faint", "topple", "stumble", "crash", "sink"},
    {"run", "jog", "sprint", "rush", "hurry", "dash", "flee", "escape", "race", "chase", "charge"},
    {"climb", "scramble", "ascend", "scale", "crawl"},
    {"walk", "stroll", "march", "hike", "trek", "amble", "wander", "approach", "go", "enter", "arrive", "head", "follow", "leave", "step"},
    {"talk", "speak", "say", "tell", "shout", "call", "announce", "explain", "argue", "plead", "cry", "yell", "answer", "ask", "warn"},
    {"look", "watch", "stare", "see", "gaze", "notice", "spot", "behold", "observe", "glance", "gasp", "startle"},
    {"grab", "seize", "take", "catch", "carry", "lift", "pick", "snatch", "drag", "pull", "push", "hold"},
    {"fight", "punch", "hit", "strike", "attack", "slash", "kill", "stab", "duel", "battle"},
    {"jump", "leap", "hop", "bound", "vault"},
    {"sit", "kneel", "rest", "crouch", "hide", "lie"},
    {"turn", "spin", "swing", "wave", "point", "reach", "open", "touch", "light", "ignite", "switch"},
]
IRREGULAR = {"fell": "fall", "fallen": "fall", "ran": "run", "saw": "see", "seen": "see", "stood": "stand", "sat": "sit", "spoke": "speak", "took": "take",
             "taken": "take", "caught": "catch", "held": "hold", "struck": "strike", "lit": "light", "swept": "sweep", "rose": "rise", "rode": "ride",
             "went": "go", "gone": "go", "came": "come", "left": "leave", "threw": "throw", "thrown": "throw", "fought": "fight", "sank": "sink",
             "slid": "slide", "knelt": "kneel", "lay": "lie", "told": "tell", "said": "say", "stole": "steal", "dove": "dive", "swam": "swim"}


def lemma(word):
    """A crude stem: 'falls', 'falling', 'fell' -> 'fall'; 'climbed', 'climbs' -> 'climb'; 'slipped' -> 'slip'; 'tumbles' -> 'tumbl' (both sides get the same treatment)."""
    w = re.sub(r"[^a-z]", "", str(word).lower())
    if w in IRREGULAR:
        return IRREGULAR[w]
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            w = w[: -len(suf)]
            break
    if len(w) >= 4 and w[-1] == w[-2] and w[-1] not in "ls":      # slipped -> slipp -> slip ; (fall stays fall)
        w = w[:-1]
    return w.rstrip("e") if len(w) > 4 else w


def family_of(lem):
    for f in FAMILIES:
        if lem in {lemma(x) for x in f}:
            return frozenset(lemma(x) for x in f)
    return frozenset([lem])


def word_times(text, dur):
    """[(lemma, start second within the speech)] - the speech time is shared out by letters, a comma or a full stop counting as a short pause."""
    toks = re.findall(r"[A-Za-zÀ-ÿ'’-]+|[,;:—–.!?]", str(text))
    weights, out = [], []
    for t in toks:
        weights.append((0.8 + 0.25 if t in ",;:—–" else 1.4) if not t[0].isalpha() else max(2.0, len(t) * 1.0))
    tot = sum(weights) or 1.0
    acc = 0.0
    for t, w in zip(toks, weights):
        if t[0].isalpha():
            out.append((lemma(t), dur * acc / tot))
        acc += w
    return out


def delay_for(text, dur, events, limit=MAX_DELAY):
    """How long the voice must wait so that the first verb the picture acts out is spoken as it starts.
    events = [(phrase, seconds from the start of the narrated stretch at which that action starts on screen)]. -> (delay seconds, matched word or None)."""
    ev = []
    for phrase, t in events:
        first = str(phrase or "").strip().split()
        if first:
            lem = lemma(first[0])
            ev.append((lem, family_of(lem), float(t)))
    if not ev:
        return 0.0, None
    for lem_w, t_w in word_times(text, dur):
        exact = [e for e in ev if e[0] == lem_w]
        fam = [e for e in ev if lem_w in e[1] and e[0] != lem_w]
        pick = (exact or fam)
        if pick:
            vis = min(pick, key=lambda e: e[2])[2] if exact else max(pick, key=lambda e: e[2])[2]
            return round(max(0.0, min(limit, vis - t_w)), 2), lem_w
    return 0.0, None
