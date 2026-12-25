"""Staging: people in a scene must relate to each other, whatever the script.

The storyboard writer (an LLM) names who does what; it rarely says who stands where and who looks at whom, and a crowd addressed as a whole is
deliberately calm and independent (see Compiler.reactors). Left alone that gives a villager speaking to somebody's back, a crowd scattered over
the whole field while the lead is "among" them, and two lovers talking from 15 m apart. This pass runs on every beat just before it is planned
and adds the missing blocking as ordinary `do` entries (so pace, terrain, pose-state and timing rules apply to them as to anything else):

  * AUDIENCE   a crowd that talks, reacts or is addressed together with the lead forms an arc in front of him (nearest people first, two rows),
               facing him; the nearest few react (a gasp) when he has just arrived among them. Re-formed when he moves on.
  * PAIR       two individuals in the same beat who talk (or whose words speak of love / marriage ...) stand about 1.8 m apart, face to face.
  * FACING     whoever speaks turns to the person or group addressed; everyone else present without an action of his own listens, facing the speaker.
               Nobody stands with his back to the person speaking to him.
Pure geometry on the compiler's current positions; no vocabulary of any one story."""
import math, random, re

import vocab as V

LOVE = re.compile(r"\b(love|loves|loved|lover|beloved|wife|husband|marry|marries|marriage|bride|groom|kiss|kisses|embrace|embraces|hug|hugs|sweetheart|darling|wedding|wed)\b", re.I)
ARC_FRONT = math.radians(80)       # the audience spreads this far to each side of the direction the lead faces
RING_R = (2.7, 4.3, 5.9)           # radius of the rows of the audience (m)
ROW1 = 7                           # people in a row
MAX_AUDIENCE = 21
PAIR_DIST = 1.8
PAIR_REACH = 25.0                   # somebody who speaks within this distance of the lead (even off screen) is speaking to him
ATTEND = re.compile(r"^(listen|watch|stare|look|observe|gather|surround|gape|marvel|gawk|wonder)", re.I)
NEAR_LEAD = 45.0                   # a crowd within this distance of the lead is part of his scene even when he is not on screen
IDLE_LIKE = ("Idle_Loop", "Idle_FoldArms_Loop")     # actions that keep a person where he is: he may be turned to face somebody
WALK_IN = 2.6                      # a place at most this far away is walked to; further away people are simply there at the cut


class Stage:
    # ------------------------------------------------------------------------------------------------ helpers
    def _hero_id(self):
        return next((c["id"] for c in self.chars.values() if c.get("hero")), None)

    def _involved(self, b):
        """-> ordered list of names (characters and groups) taking part in this beat."""
        out = []
        foc = b.get("focus")
        for w in ([foc] if isinstance(foc, str) else list(foc or [])) + list(b.get("present", [])):
            if isinstance(w, str) and (w in self.chars or w in self.groups) and w not in out:
                out.append(w)
        for a in b.get("do", []):
            who = a.get("who")
            for w in (who if isinstance(who, list) else [who]):
                if isinstance(w, str) and (w in self.chars or w in self.groups) and w not in out:
                    out.append(w)
        return out

    def _clip_quiet(self, a):
        phrase = a.get("action") or a.get("clip")
        if not phrase:
            return None
        n = len(self.errs)
        try:
            return self.clip_of(phrase, "stage")
        finally:
            del self.errs[n:]                           # (an unknown verb is reported once, by the planner, not here)

    def _pos(self, name):
        p = self._name(name)
        return (float(p[0]), float(p[1])) if p else None

    def _owner(self, cid):
        """The id the storyboard uses for this character: its group when it belongs to one."""
        g = self.chars[cid]["group"]
        return g if g is not None else cid

    def _face_vec(self, cid):
        y = self.chars[cid].get("yaw", 0.0)
        return (math.sin(y), -math.cos(y))

    def _ok_spot(self, p):
        return abs(p[0]) < self.half - 2 and abs(p[1]) < self.half - 2 and self.slope(p[0], p[1]) <= 0.6

    @staticmethod
    def _has_face(a):
        return bool(a.get("face") or a.get("face_at"))

    def _entry(self, cid, action, near, face, to=None, **kw):
        """A `do` entry that puts one person at `near` (walking there when it is close, else simply there at the cut) and turns him to `face`."""
        cur = self.chars[cid]["pos"]
        e = {"who": cid, "action": action, "face": [round(face[0], 3), round(face[1], 3)], "abs": True}
        if near is not None and math.hypot(near[0] - cur[0], near[1] - cur[1]) > 0.5:
            near = [round(near[0], 3), round(near[1], 3)]
            if math.hypot(near[0] - cur[0], near[1] - cur[1]) <= WALK_IN:
                e["to"] = near
            else:
                e["from"] = near
        e.update(kw)
        if "to" in e:
            e.pop("secs", None)                         # a walk takes the time it takes
        return e

    # ------------------------------------------------------------------------------------------------ the pass
    def stage(self, b, ctx, si, text=""):
        """-> the beat with blocking added (a copy; the storyboard is not touched)."""
        hero = self._hero_id()
        names = self._involved(b)
        do = [dict(a) for a in b.get("do", [])]
        speakers, reactors, attending = [], [], []     # owner names (characters / groups)
        for a in do:
            c = self._clip_quiet(a)
            who = a.get("who")
            for w in (who if isinstance(who, list) else [who]):
                if w in self.chars or w in self.groups:
                    if c in V.TALK:
                        speakers.append(w)
                    elif c == "Hit_Chest":
                        reactors.append(w)
                    elif ATTEND.match(str(a.get("action") or "")):
                        attending.append(w)
        narr = " ".join(str(x) for x in (b.get("narration"), text) if x)
        loving = bool(LOVE.search(narr))
        extra = []
        busy = {w for a in do for w in (a.get("who") if isinstance(a.get("who"), list) else [a.get("who")])}

        def has_travel(w):
            return any(w in (a.get("who") if isinstance(a.get("who"), list) else [a.get("who")]) and (a.get("to") is not None or a.get("from") is not None) for a in do)

        look = {}                                      # where a group will be once the arc has formed
        groups = [n for n in names if n in self.groups]
        moving = {w for a in do if a.get("to") is not None or a.get("from") is not None for w in (a.get("who") if isinstance(a.get("who"), list) else [a.get("who")])}
        has_entry = {w for a in do for w in (a.get("who") if isinstance(a.get("who"), list) else [a.get("who")])}
        voices = bool(speakers)                          # somebody speaks in this beat: a crowd that is present but has nothing to do listens
        indivs = [n for n in names if n in self.chars and self.chars[n]["group"] is None]
        if not hasattr(self, "_ring"):
            self._ring = {}

        # AUDIENCE: a crowd that speaks, reacts or watches, together with the lead (who is part of the scene even when the camera is on them)
        hero_in = bool(hero) and (hero in names or (self.chars[hero].get("seen") and hero not in set(self.members(b.get("hide", []), ctx))))
        if hero_in:
            hp = tuple(self.chars[hero]["pos"])
            for g in groups:
                if g in moving or not (g in speakers or g in reactors or g in attending or (voices and g not in has_entry and g in b.get("present", []))):
                    continue
                gc = self._pos(g)
                if gc is None or (hero not in names and math.hypot(gc[0] - hp[0], gc[1] - hp[1]) > NEAR_LEAD):
                    continue
                mem = sorted(self.groups[g], key=lambda m: math.hypot(self.chars[m]["pos"][0] - hp[0], self.chars[m]["pos"][1] - hp[1]))
                dists = [math.hypot(self.chars[m]["pos"][0] - hp[0], self.chars[m]["pos"][1] - hp[1]) for m in mem]
                if g in self._ring and sum(dists[:min(len(mem), ROW1)]) / min(len(mem), ROW1) < RING_R[1] + 1.0 and max(dists[:min(len(mem), ROW1)]) < 8.0:
                    gx0 = sum(self.chars[m]["pos"][0] for m in mem[:ROW1]) / min(len(mem), ROW1); gy0 = sum(self.chars[m]["pos"][1] for m in mem[:ROW1]) / min(len(mem), ROW1)
                    look[g] = (gx0, gy0)                        # still around him from before: only make sure he faces them
                    if hero not in busy:
                        extra.append({"who": hero, "action": "listen" if g in speakers else "stand", "face": [round(gx0, 3), round(gy0, 3)]})
                        busy.add(hero)
                    continue
                near0 = dists[0]
                arrived = near0 > 9.0                          # he was not among them a moment ago: the nearest ones are startled
                gx = sum(self.chars[m]["pos"][0] for m in mem) / len(mem); gy = sum(self.chars[m]["pos"][1] for m in mem) / len(mem)
                d = math.hypot(gx - hp[0], gy - hp[1]) or 1.0
                base = math.atan2((gx - hp[0]) / d, (gy - hp[1]) / d)       # compass bearing the arc is centred on: the side the crowd is on, so it walks least
                rnd = random.Random(f"{self.rng_seed}:{g}:{si}:aud")
                outer = 1.7 * sum(1 for k, v in self._ring.items() if k != g and isinstance(k, str) and v[1] == si and math.hypot(v[0][0] - hp[0], v[0][1] - hp[1]) < 5.0)
                chosen = mem[:min(len(mem), MAX_AUDIENCE)]
                rows = [chosen[k:k + ROW1] for k in range(0, len(chosen), ROW1)]
                used = 0
                for ri, row in enumerate(rows):
                    for k, m in enumerate(row):
                        t = (k + 0.5) / len(row) - 0.5
                        spot = None
                        for shrink in (0.0, 0.5, 1.0, 1.5):
                            ang = base + 2 * ARC_FRONT * t + rnd.uniform(-0.12, 0.12)
                            r = max(1.8, RING_R[ri] - shrink) + outer + rnd.uniform(-0.25, 0.25)
                            p = (hp[0] + r * math.sin(ang), hp[1] + r * math.cos(ang))
                            if self._ok_spot(p):
                                spot = p
                                break
                        if spot is None:
                            continue
                        startled = arrived and used < 3
                        kw = {} if g not in has_entry else {"secs": 1.0 if startled else 0.06}
                        extra.append(self._entry(m, "gasp" if startled else "listen", spot, hp, **kw))
                        used += 1
                        busy.add(m)
                self._ring[g] = (hp, si)
                spots = [e.get("to") or e.get("from") or self.chars[e["who"]]["pos"] for e in extra if self._owner(e["who"]) == g]
                if spots:
                    look[g] = (sum(p[0] for p in spots) / len(spots), sum(p[1] for p in spots) / len(spots))
                    if hero not in busy:                       # he looks at them (and listens when they speak)
                        extra.append({"who": hero, "action": "listen" if g in speakers else "stand", "face": [round(look[g][0], 3), round(look[g][1], 3)]})
                        busy.add(hero)

        # PAIR: two individuals who talk to each other (or whose words speak of love) stand close and face to face
        if hero_in:
            others = [n for n in indivs if n != hero]
            partner = next((n for n in others if n in speakers or hero in speakers or loving), None)
            if partner is not None and not has_travel(partner) and not has_travel(hero):
                a, p = tuple(self.chars[hero]["pos"]), tuple(self.chars[partner]["pos"])
                d = math.hypot(p[0] - a[0], p[1] - a[1])
                if d > 3.2 and (loving or (hero in names and d < NEAR_LEAD) or d < PAIR_REACH):
                    mover = hero if (b.get("focus") == partner and hero not in busy) else partner
                    still, move = (partner, hero) if mover == hero else (hero, partner)
                    sp_, mp_ = tuple(self.chars[still]["pos"]), tuple(self.chars[move]["pos"])
                    k = PAIR_DIST / (d or 1.0)
                    spot = (sp_[0] + (mp_[0] - sp_[0]) * k, sp_[1] + (mp_[1] - sp_[1]) * k)
                    if self._ok_spot(spot) and move not in busy:
                        glad = loving and move != hero and move not in speakers
                        extra.append(self._entry(move, "nod" if glad else ("talk" if move in speakers else "listen"), spot, sp_))
                        busy.add(move)
                        look[move] = spot
                        if still not in busy:
                            extra.append({"who": still, "action": "talk" if still in speakers else "look", "face": [round(spot[0], 3), round(spot[1], 3)]})
                            busy.add(still)
                        else:                                  # he has an action of his own already: only turn him (idle-like actions), never override a movement
                            for a in do:
                                if a.get("who") == still and not self._has_face(a) and a.get("to") is None and a.get("from") is None and self._clip_quiet(a) in IDLE_LIKE:
                                    a["face"] = [round(spot[0], 3), round(spot[1], 3)]

        # FACING: speakers look at who they address; everybody else present listens, facing the speaker
        for a in do:
            who = a.get("who")
            ws = who if isinstance(who, list) else [who]
            c = self._clip_quiet(a)
            if c in V.TALK and not self._has_face(a) and a.get("to") is None and a.get("from") is None:
                w0 = next((w for w in ws if w in self.chars or w in self.groups), None)
                tgt = self._addressee(w0, names, hero if hero_in else None, look)
                if tgt is not None:
                    a["face"] = [round(tgt[0], 3), round(tgt[1], 3)]
        sp0 = next((w for w in speakers if w in self.chars or w in self.groups), None)
        if sp0 is not None:
            spp = look.get(sp0) or self._pos(sp0)
            sp_members = set(self.members(sp0, ctx)) if sp0 else set()
            for n in indivs + ([hero] if hero_in and hero not in indivs else []):
                if n in sp_members or n in busy or has_travel(n):
                    continue
                if spp and math.hypot(spp[0] - self.chars[n]["pos"][0], spp[1] - self.chars[n]["pos"][1]) < 40.0 and tuple(spp) != tuple(self.chars[n]["pos"]):
                    extra.append({"who": n, "action": "listen", "face": [round(spp[0], 3), round(spp[1], 3)]})
                    busy.add(n)
            for a in do:                                       # somebody present who is doing something that does not move him: he turns to the speaker too
                who = a.get("who")
                if isinstance(who, str) and (who in indivs or who == hero) and who not in sp_members and not self._has_face(a) and a.get("to") is None and a.get("from") is None \
                        and self._clip_quiet(a) in IDLE_LIKE and spp:
                    a["face"] = [round(spp[0], 3), round(spp[1], 3)]
        # ATTENTION: the lead, present and without an action, looks at what the beat is about (a crowd, a person, an arrival) - never past it
        foc = b.get("focus")
        if hero_in and hero not in busy and isinstance(foc, str) and foc != hero and (foc in self.chars or foc in self.groups):
            fp = look.get(foc) or self._pos(foc)
            if fp and 0.5 < math.hypot(fp[0] - self.chars[hero]["pos"][0], fp[1] - self.chars[hero]["pos"][1]) < 30.0:
                extra.append({"who": hero, "action": "stand", "face": [round(fp[0], 3), round(fp[1], 3)]})
                busy.add(hero)
        if not extra and do == b.get("do", []):
            return b
        return dict(b, do=extra + do)

    def _addressee(self, w0, names, hero, look):
        """Where a speaker looks: the lead when a crowd member or another character speaks; the nearest other group / individual when the lead speaks."""
        if w0 is None:
            return None
        me = self._pos(w0)
        if hero and w0 != hero:
            return self._pos(hero)
        best = None
        for n in names:
            if n == w0 or n not in self.chars and n not in self.groups:
                continue
            p = look.get(n) or self._pos(n)
            if p is None or me is None:
                continue
            d = math.hypot(p[0] - me[0], p[1] - me[1])
            if d > 0.5 and (best is None or d < best[0]):
                best = (d, p)
        return best[1] if best else None
