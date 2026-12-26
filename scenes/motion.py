"""Root motion of one character: where it stands and which way it faces at any moment.  Pure python (no bpy), so tests/test_motion.py can prove it.

The director hands over the character's moves [(ta, tb, move)] and gets a Track back.  A straight interpolation between waypoints looks robotic;
what a person does instead, and what this does:
  * sets off and comes to rest gently: speed ramps up over ~0.25 s and down over ~0.25 s, never full speed in one frame
  * does not stop at every waypoint: consecutive legs form ONE run whose corners are rounded, and the body heading follows the curve
  * turns for as long as the angle needs: a small change of heading is blended in while already walking away; only a big one (or a reversal)
    is a turn on the spot, and that one takes longer the further it goes
Exactness is kept: a run starts and ends at the place and time of its plain legs, falls (ballistic, drawn by the director) and cuts (place) are untouched."""
import bisect, math

TURN_MIN, TURN_PER_RAD, TURN_MAX, TURN_SHARE = 0.18, 0.22, 0.9, 0.25  # s: stationary turn = 0.18 + 0.22 s per radian (max 0.9), at most 25 % of the move
TURN_RATE = 6.0          # rad/s on average (the smooth ease peaks at 1.5x): fastest on-the-spot turn
MOVING_TURN = 0.7        # rad (~40 deg): a smaller change of heading is blended in while setting off, no stop
STOP_TURN = 2.0          # rad (~115 deg): a sharper corner stops and turns on the spot
MAX_YAW_RATE = 6.5       # rad/s: a corner that would need a faster turn than this (short legs at speed) is a stop and a turn instead
EASE_FRAC, EASE_MAX, EASE_MIN, EASE_MIN_RUN, EASE_ACCEL, EASE_FAST = 0.12, 0.28, 0.083, 0.2, 7.0, 0.15   # ramp = 12 % of the run, 2 frames..0.28 s (speed/7 s for fast gaits, <= 15 % of the run); runs shorter than 0.2 s are not eased
ROUND_FRAC, ROUND_MIN, ROUND_MAX, ROUND_PER_MS = 0.45, 0.3, 1.6, 0.45   # corner cut: at most 45 % of a leg, ~0.45 m per m/s of speed (0.3..1.6 m)
TOL_T = 0.02             # s: legs that follow each other closer than this are one run
EPS = 1e-9


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def smooth(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def heading(dx, dy):
    """Yaw of a direction in the director's convention (facing vector = (sin yaw, -cos yaw))."""
    return math.atan2(dx, -dy)


def turn_time(angle, avail):
    """Seconds a stationary turn of this size takes, inside a move that lasts `avail`."""
    dur = min(TURN_MAX, TURN_MIN + TURN_PER_RAD * abs(angle), TURN_SHARE * avail)
    return max(0.0, dur, min(abs(angle) / TURN_RATE, 0.6 * avail))     # never faster than TURN_RATE if the move leaves the time


def ease(u, q):
    """Position fraction at time fraction u for a speed that ramps up over the first q and down over the last q (trapezoid), cruising in between."""
    u = min(1.0, max(0.0, u))
    if q <= EPS:
        return u
    c = 1.0 / (1.0 - q)
    if u < q:
        return c * u * u / (2 * q)
    if u > 1.0 - q:
        return 1.0 - c * (1.0 - u) ** 2 / (2 * q)
    return c * (u - q / 2)


class Path:
    """Waypoints visited at given times, corners rounded, heading along the tangent, eased start and stop."""

    def __init__(self, pts, times):
        n = len(pts)
        assert n >= 2 and len(times) == n and all(times[i + 1] > times[i] for i in range(n - 1))
        verts, knots = [tuple(pts[0])], [0]
        for k in range(1, n - 1):
            p0, p1, p2 = pts[k - 1], pts[k], pts[k + 1]
            ax, ay, bx, by = p1[0] - p0[0], p1[1] - p0[1], p2[0] - p1[0], p2[1] - p1[1]
            la, lb = math.hypot(ax, ay), math.hypot(bx, by)
            th = abs(wrap(heading(bx, by) - heading(ax, ay)))
            if th < 0.05:
                verts.append(tuple(p1)); knots.append(len(verts) - 1)
                continue
            v = 0.5 * (la / (times[k] - times[k - 1]) + lb / (times[k + 1] - times[k]))
            d = min(ROUND_FRAC * la, ROUND_FRAC * lb, max(ROUND_MIN, min(ROUND_MAX, ROUND_PER_MS * v)))
            A = (p1[0] - ax / la * d, p1[1] - ay / la * d)
            B = (p1[0] + bx / lb * d, p1[1] + by / lb * d)
            m = 2 * max(2, math.ceil(th / 0.35))
            first = len(verts)
            for i in range(m + 1):
                s = i / m; w0, w1, w2 = (1 - s) ** 2, 2 * s * (1 - s), s * s
                verts.append((w0 * A[0] + w1 * p1[0] + w2 * B[0], w0 * A[1] + w1 * p1[1] + w2 * B[1]))
            knots.append(first + m // 2)
        verts.append(tuple(pts[-1])); knots.append(len(verts) - 1)
        S = [0.0]
        for i in range(len(verts) - 1):
            S.append(S[-1] + math.hypot(verts[i + 1][0] - verts[i][0], verts[i + 1][1] - verts[i][1]))
        self.v, self.S, self.len = verts, S, S[-1]
        self.kt, self.ks = list(times), [S[i] for i in knots]
        self.t0, self.t1 = times[0], times[-1]
        T = self.t1 - self.t0
        r = 0.0
        if T >= EASE_MIN_RUN:
            base = min(EASE_MAX, max(EASE_FRAC * T, min(EASE_MIN, 0.25 * T)))
            r = max(base, min(self.len / T / EASE_ACCEL, EASE_FAST * T, 0.9))      # a jog or sprint takes longer to get going than a stroll (but never costs more than ~15 % in cruise speed)
        self.q = r / T
        nv = len(verts)
        hs = [None] * (nv - 1)                             # heading of every non-degenerate segment, unwrapped along the path
        last = None
        for i in range(nv - 1):
            dx, dy = verts[i + 1][0] - verts[i][0], verts[i + 1][1] - verts[i][1]
            if math.hypot(dx, dy) > 1e-9:
                h = heading(dx, dy)
                hs[i] = h if last is None else last + wrap(h - last)
                last = hs[i]
        assert last is not None, "a path of zero length"
        before, after = [None] * nv, [None] * nv           # heading of the last segment before a vertex / the first one from it on
        cur = None
        for i in range(nv):
            before[i] = cur
            if i < nv - 1 and hs[i] is not None:
                cur = hs[i]
        cur = None
        for i in range(nv - 1, -1, -1):
            if i < nv - 1 and hs[i] is not None:
                cur = hs[i]
            after[i] = cur
        self.hs = hs
        self.vy = [after[i] if before[i] is None else before[i] if after[i] is None else (before[i] + after[i]) / 2 for i in range(nv)]
        self.start_yaw = after[0]
        self.end_yaw = before[nv - 1]

    def max_yaw_rate(self):
        """Fastest turn (rad/s) along the run, sampled at 48 Hz."""
        n = max(2, int((self.t1 - self.t0) * 48))
        worst, prev = 0.0, self.at(self.t0)[2]
        for i in range(1, n + 1):
            h = self.at(self.t0 + (self.t1 - self.t0) * i / n)[2]
            worst = max(worst, abs(h - prev) * n / (self.t1 - self.t0)); prev = h
        return worst

    def _s(self, t):
        u = (t - self.t0) / (self.t1 - self.t0)
        tw = self.t0 + ease(u, self.q) * (self.t1 - self.t0)
        k = min(max(bisect.bisect_right(self.kt, tw) - 1, 0), len(self.kt) - 2)
        f = (tw - self.kt[k]) / (self.kt[k + 1] - self.kt[k])
        return self.ks[k] + (self.ks[k + 1] - self.ks[k]) * min(1.0, max(0.0, f))

    def at(self, t):
        """(x, y, heading) at time t (clamped to the run)."""
        s = min(max(self._s(min(max(t, self.t0), self.t1)), 0.0), self.len)
        j = min(max(bisect.bisect_right(self.S, s) - 1, 0), len(self.v) - 2)
        while self.hs[j] is None:                          # (a degenerate segment: take the nearest real one)
            j = j - 1 if j > 0 and self.hs[j - 1] is not None else j + 1
        l = self.S[j + 1] - self.S[j]
        d = min(max(s - self.S[j], 0.0), l)
        f = d / l
        x = self.v[j][0] + (self.v[j + 1][0] - self.v[j][0]) * f
        y = self.v[j][1] + (self.v[j + 1][1] - self.v[j][1]) * f
        h = self.hs[j]
        z = min(0.5 * l, 0.25)                             # near a vertex the heading blends towards the vertex heading: smooth through the rounded corners
        if d < z:
            h = self.vy[j] + (h - self.vy[j]) * d / z
        elif d > l - z:
            h = h + (self.vy[j + 1] - h) * (d - (l - z)) / z
        return x, y, h


# ---- track segments ------------------------------------------------------------------------------------------------------------------------------------

class _Hold:
    def __init__(self, t0, t1, x, y, yaw): self.t0, self.t1, self.p = t0, t1, (x, y, yaw)
    def at(self, t): return self.p


class _Turn:                                              # on the spot
    def __init__(self, t0, t1, x, y, y0, y1): self.t0, self.t1, self.x, self.y, self.y0, self.y1 = t0, t1, x, y, y0, y1
    def at(self, t):
        k = smooth((t - self.t0) / (self.t1 - self.t0))
        return self.x, self.y, self.y0 + (self.y1 - self.y0) * k


class _Glide:                                             # straight and steady (falls: the director draws the real arc over it)
    def __init__(self, t0, t1, x0, y0, x1, y1, yaw): self.t0, self.t1, self.a, self.b, self.yaw = t0, t1, (x0, y0), (x1, y1), yaw
    def at(self, t):
        k = (t - self.t0) / (self.t1 - self.t0)
        return self.a[0] + (self.b[0] - self.a[0]) * k, self.a[1] + (self.b[1] - self.a[1]) * k, self.yaw


class _Run:                                               # eased walk along one rounded path
    def __init__(self, path, fixed, off, ramp):
        self.path, self.fixed, self.off, self.ramp = path, fixed, off, ramp
        self.t0, self.t1 = path.t0, path.t1
    def at(self, t):
        x, y, h = self.path.at(t)
        if self.fixed is not None:
            return x, y, self.fixed
        if self.off:
            h += self.off * (1.0 - smooth((t - self.t0) / self.ramp))
        return x, y, h


class Track:
    def __init__(self, start):
        self.segs, self.starts = [], []
        self.falls, self.places, self.turns = [], [], []
        self.start = tuple(start)
        self.end = tuple(start)

    def _add(self, seg):
        self.segs.append(seg); self.starts.append(seg.t0)

    def sample(self, t):
        """(x, y, yaw) at time t."""
        if not self.segs:
            return self.end
        if t >= self.segs[-1].t1:
            return self.end
        i = max(bisect.bisect_right(self.starts, t) - 1, 0)
        return self.segs[i].at(max(t, self.segs[i].t0))


def _path_of(legs):
    return Path([(legs[0][2], legs[0][3])] + [(l[4], l[5]) for l in legs], [legs[0][0]] + [l[1] for l in legs])


class _Builder:
    def __init__(self, start):
        self.tr = Track(start)
        self.x, self.y, self.yaw = float(start[0]), float(start[1]), float(start[2])
        self.t = 0.0
        self.run = None

    def hold(self, t1):
        if t1 > self.t + EPS:
            self.tr._add(_Hold(self.t, t1, self.x, self.y, self.yaw))
        self.t = max(self.t, t1)

    def turn_to(self, yaw1, ta, avail):
        """Stationary turn to yaw1 starting at ta; returns when it is done."""
        d = wrap(yaw1 - self.yaw)
        if abs(d) <= 0.05:
            return ta
        dur = turn_time(d, avail)
        if dur <= EPS:
            self.yaw = self.yaw + d
            return ta
        self.tr._add(_Turn(ta, ta + dur, self.x, self.y, self.yaw, self.yaw + d))
        self.tr.turns.append((ta, ta + dur))
        self.yaw += d; self.t = ta + dur
        return ta + dur

    def flush(self):
        r = self.run
        if r is None:
            return
        self.run = None
        legs = r["legs"]
        pts = [(legs[0][2], legs[0][3])] + [(l[4], l[5]) for l in legs]
        path = _path_of(legs)
        if r["fixed"] is not None:
            seg = _Run(path, r["fixed"], 0.0, 1.0)
            self.yaw = r["fixed"]
        else:
            d = wrap(r["yaw_in"] - path.start_yaw)
            ramp = min(max(abs(d) / 3.5, 0.2), 0.5, 0.6 * (path.t1 - path.t0)) if abs(d) > 0.02 else 1.0
            seg = _Run(path, None, d if abs(d) > 0.02 else 0.0, ramp)
            if abs(d) > 0.02:
                self.tr.turns.append((path.t0, path.t0 + ramp))
            self.yaw = path.end_yaw
        self.tr._add(seg)
        self.t = path.t1
        self.x, self.y = pts[-1]

    def move(self, ta, tb, mv):
        ta = max(float(ta), self.t)
        tb = max(float(tb), ta)
        if "place" in mv:                                   # hard cut: appear at a new spot (and heading) at the start of this action
            self.flush(); self.hold(ta)
            self.x, self.y = float(mv["place"][0]), float(mv["place"][1])
            if "yaw" in mv:
                self.yaw = math.radians(mv["yaw"])
            self.tr.places.append(ta)
        tx, ty = [float(v) for v in (mv.get("to") or mv.get("place") or [self.x, self.y])[:2]]
        if mv.get("mode", "walk") == "fall":
            self.flush(); self.hold(ta)
            self.tr.falls.append((ta, tb, self.x, self.y, tx, ty, max(1, round(mv.get("turns", 1.0)))))
            if tb > ta + EPS:
                self.tr._add(_Glide(ta, tb, self.x, self.y, tx, ty, self.yaw))
            self.x, self.y, self.t = tx, ty, max(tb, self.t)
            return
        dx, dy = tx - self.x, ty - self.y
        dist = math.hypot(dx, dy)
        follow, target = False, None
        if "face_at" in mv:                                 # turn on the spot to look at a point (nobody walks backwards)
            target = heading(mv["face_at"][0] - tx, mv["face_at"][1] - ty)
        elif mv.get("face", True) and dist > 1e-3:
            target, follow = heading(dx, dy), True
        if dist <= 1e-3:                                    # stands: maybe turns to look somewhere
            self.flush(); self.hold(ta)
            self.x, self.y = tx, ty
            if target is not None:
                self.turn_to(target, ta, tb - ta)
            return
        if tb - ta < 1e-3:                                  # no time to travel: a cut
            self.flush(); self.hold(ta)
            self.x, self.y = tx, ty
            if target is not None:
                self.yaw = self.yaw + wrap(target - self.yaw)
            return
        if follow and self.run is not None and self.run["fixed"] is None and ta - self.t <= TOL_T and abs(wrap(target - self.yaw)) <= STOP_TURN:
            legs = self.run["legs"] + [(self.t, tb, self.x, self.y, tx, ty)]
            if _path_of(legs).max_yaw_rate() <= MAX_YAW_RATE:              # the walk goes on round the corner
                self.run["legs"] = legs
                self.x, self.y, self.t, self.yaw = tx, ty, tb, target
                return
        self.flush(); self.hold(ta)
        if follow:
            d = wrap(target - self.yaw)
            if abs(d) > MOVING_TURN:
                t_go = self.turn_to(target, ta, tb - ta)
                yaw_in = target
            else:
                t_go, yaw_in = ta, self.yaw
            self.run = dict(legs=[(t_go, tb, self.x, self.y, tx, ty)], fixed=None, yaw_in=yaw_in)
            self.x, self.y, self.t, self.yaw = tx, ty, tb, target
            return
        fixed = self.yaw if target is None else target       # moves without facing the way it goes: the body keeps its heading
        t_go = self.turn_to(fixed, ta, tb - ta) if target is not None else ta
        self.run = dict(legs=[(t_go, tb, self.x, self.y, tx, ty)], fixed=fixed, yaw_in=fixed)
        self.x, self.y, self.t, self.yaw = tx, ty, tb, fixed

    def finish(self):
        self.flush()
        self.tr.end = (self.x, self.y, self.yaw)
        return self.tr


def build(start, moves):
    """start = (x, y, yaw); moves = [(ta, tb, move dict)] in time order.  Returns a Track: .sample(t) -> (x, y, yaw); .falls; .places; .turns."""
    b = _Builder(start)
    for ta, tb, mv in moves:
        b.move(ta, tb, mv)
    return b.finish()
