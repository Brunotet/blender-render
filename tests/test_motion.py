"""Offline tests (no bpy) of the root motion: eased starts/stops, one smooth run through waypoints, turns that fit their angle, exact endpoints.
    python tests/test_motion.py"""
import math, os, random, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scenes"))
import motion as M

FPS = 24
fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  {info}" if info and not ok else ""))
    if not ok:
        fails.append(name)


def trace(moves, start, tail=0.5):
    tr = M.build(start, moves)
    T = moves[-1][1] + tail
    rows, prev = [], None
    for f in range(int(T * FPS) + 1):
        t = f / FPS
        x, y, yw = tr.sample(t)
        v = 0.0 if prev is None else math.hypot(x - prev[0], y - prev[1]) * FPS
        w = 0.0 if prev is None else M.wrap(yw - prev[2]) * FPS
        rows.append(dict(t=t, x=x, y=y, yaw=yw, v=v, w=w)); prev = (x, y, yw)
    return tr, rows


def row_at(rows, t):
    return min(rows, key=lambda r: abs(r["t"] - t))


E = math.pi / 2            # heading of +x
# ---- 1. one leg: exact ends, gentle start and stop, steady cruise --------------------------------------------------------------------------------
tr, rows = trace([(1.0, 5.0, {"to": [5, 0]})], (0, 0, E))
r0, r1 = row_at(rows, 1.0), row_at(rows, 5.0)
check("a leg starts where it was and ends exactly at its destination at its end time", abs(r0["x"]) < 1e-9 and abs(r1["x"] - 5.0) < 1e-6 and abs(r1["y"]) < 1e-9, f"{r0['x']} {r1['x']}")
check("it stands still before it sets off and after it arrives", row_at(rows, 0.5)["v"] == 0 and row_at(rows, 5.4)["v"] == 0)
first = [r["v"] for r in rows if 1.0 < r["t"] <= 1.0 + 1 / FPS + 1e-9][0]
cruise = max(r["v"] for r in rows)
check("it does not jump to full speed in the first frame (eased start)", first < 0.45 * cruise, f"{first:.2f} vs {cruise:.2f}")
last = [r["v"] for r in rows if 5.0 - 1.5 / FPS < r["t"] <= 5.0][0]
check("and does not stop dead from full speed (eased stop)", last < 0.6 * cruise, f"{last:.2f} vs {cruise:.2f}")
check("cruise speed stays within 15 % of the plain average (the clip's stride still fits)", cruise < 1.15 * 5.0 / 4.0, f"{cruise:.2f}")
accel = max(abs(rows[i + 1]["v"] - rows[i]["v"]) * FPS for i in range(len(rows) - 1))
check("acceleration is human (< 12 m/s^2)", accel < 12.0, f"{accel:.1f}")
check("no heading change on a straight leg", all(abs(M.wrap(r["yaw"] - E)) < 1e-6 for r in rows))

# ---- 2. a corner: no stop, rounded, heading follows the curve -------------------------------------------------------------------------------------
moves = [(0.5, 3.5, {"to": [4, 0]}), (3.5, 6.5, {"to": [4, 4]})]
tr, rows = trace(moves, (0, 0, E))
mid = [r for r in rows if 3.0 <= r["t"] <= 4.0]
check("one run for the whole route", sum(type(s).__name__ == "_Run" for s in tr.segs) == 1)
check("it keeps walking through the corner (no stop-turn-go)", min(r["v"] for r in mid) > 0.8 * 4 / 3.0, f"{min(r['v'] for r in mid):.2f}")
cx = min(math.hypot(r["x"] - 4, r["y"]) for r in rows)
check("the corner is cut, a little (0.1..1.4 m inside the waypoint)", 0.1 < cx < 1.4, f"{cx:.2f}")
check("the route still ends exactly on its last waypoint", abs(row_at(rows, 6.5)["x"] - 4) < 1e-6 and abs(row_at(rows, 6.5)["y"] - 4) < 1e-6)
turn90 = M.wrap(row_at(rows, 6.5)["yaw"] - E)
check("heading turns the whole 90 degrees, the short way", abs(abs(turn90) - math.pi / 2) < 1e-6, f"{turn90}")
check("heading never steps more than 6 rad/s (a person turns, never snaps)", max(abs(r["w"]) for r in rows) < 6.0, f"{max(abs(r['w']) for r in rows):.2f}")
bad = 0
for r in rows:
    if r["v"] > 0.5:
        p = rows.index(r)
        vx, vy = rows[p]["x"] - rows[p - 1]["x"], rows[p]["y"] - rows[p - 1]["y"]
        if abs(M.wrap(M.heading(vx, vy) - r["yaw"])) > 0.35:
            bad += 1
check("while moving the body faces where it goes", bad == 0, f"{bad} frames off")
check("the heading change is announced to the facing check (nofacing windows exist only for settling)", all(b > a for a, b in tr.turns))

# ---- 3. a reversal stops and turns on the spot, longer for a bigger angle ----------------------------------------------------------------------------
moves = [(0.0, 3.0, {"to": [4, 0]}), (3.0, 6.0, {"to": [0.5, 0.3]})]
tr, rows = trace(moves, (0, 0, E))
check("a reversal is two runs with a stationary turn between them", [type(s).__name__ for s in tr.segs].count("_Run") == 2 and any(type(s).__name__ == "_Turn" for s in tr.segs), str([type(s).__name__ for s in tr.segs]))
near = min(rows[int(3.0 * FPS):int(3.6 * FPS)], key=lambda r: r["v"])
check("it comes to rest for the turn", near["v"] < 0.2, f"{near['v']:.2f}")


def turn_len(deg):
    tr_ = M.build((0, 0, 0.0), [(1.0, 5.0, {"to": [0, 0], "face_at": [math.sin(math.radians(deg)) * 5, -math.cos(math.radians(deg)) * 5]})])
    return tr_.turns[0][1] - tr_.turns[0][0] if tr_.turns else 0.0


t20, t90, t180 = turn_len(20), turn_len(90), turn_len(180)
check("a small turn is quick, a half turn takes longer (angle-scaled, 0.18..0.9 s)", 0.18 < t20 < t90 < t180 <= 0.9 + 1e-9 and t20 < 0.35 and t180 > 0.5, f"{t20:.2f} {t90:.2f} {t180:.2f}")
tr = M.build((0, 0, 0.0), [(1.0, 5.0, {"to": [0, 0], "face_at": [5, 0]})])
ys = [tr.sample(1.0 + i * 0.02)[2] for i in range(60)]
check("a turn on the spot is smooth (eased in and out, monotonic) and stays on the spot", all(ys[i + 1] >= ys[i] - 1e-9 for i in range(59)) and abs(ys[1] - ys[0]) < abs(ys[10] - ys[9]) and all(tr.sample(1.0 + i * 0.02)[:2] == (0, 0) for i in range(60)))
check("it ends facing the point", abs(M.wrap(tr.sample(4.0)[2] - M.heading(5, 0))) < 1e-9)

# ---- 4. a small change of heading is blended in while setting off (no turn on the spot) ----------------------------------------------------------------
tr, rows = trace([(1.0, 4.0, {"to": [3, 1.5]})], (0, 0, E))
check("setting off 25 degrees away from the way it goes does not stop to turn", not any(type(s).__name__ == "_Turn" for s in tr.segs))
check("it faces its direction of travel by the time it has gone a few strides", abs(M.wrap(row_at(rows, 2.6)["yaw"] - M.heading(3, 1.5))) < 1e-6)
check("the heading arrives gradually", abs(M.wrap(row_at(rows, 1.1)["yaw"] - E)) < abs(M.wrap(M.heading(3, 1.5) - E)) * 0.6)
tr, rows = trace([(1.0, 4.0, {"to": [-3, 0.1]})], (0, 0, E))
check("setting off the wrong way round (180 degrees) turns on the spot first, then goes", any(type(s).__name__ == "_Turn" for s in tr.segs) and row_at(rows, 1.15)["v"] < 0.01)

# ---- 5. falls, cuts, jumps, holds -------------------------------------------------------------------------------------------------------------------------------
tr = M.build((0, 0, 0.0), [(1.0, 2.0, {"to": [3, 0]}), (2.0, 3.0, {"to": [6, 0], "mode": "fall", "turns": 2}), (3.0, 6.0, {"to": [6, 5]})])
check("a fall is reported for the director to draw, with its tumbles", tr.falls == [(2.0, 3.0, 3.0, 0.0, 6.0, 0.0, 2)], str(tr.falls))
check("the walk before the fall reaches its mark", abs(tr.sample(2.0)[0] - 3.0) < 1e-6 and abs(tr.sample(3.0)[0] - 6.0) < 1e-6)
check("the walk after the fall starts from where it landed", abs(tr.sample(3.0)[0] - 6.0) < 1e-6 and abs(tr.sample(6.0)[1] - 5.0) < 1e-6)
tr = M.build((0, 0, 0.0), [(2.0, 3.0, {"place": [10, 10], "to": [10, 10], "yaw": 90}), (3.0, 5.0, {"to": [12, 10]})])
check("a cut puts the character there on the first frame (and says so)", tr.places == [2.0] and tr.sample(1.99)[:2] == (0, 0) and tr.sample(2.0)[:2] == (10, 10))
check("the heading of a cut is kept", abs(tr.sample(2.5)[2] - math.radians(90)) < 1e-9)
tr = M.build((1, 2, 0.3), [])
check("no moves: stands where it began", tr.sample(0.0) == (1, 2, 0.3) and tr.sample(99.0) == (1, 2, 0.3))
tr = M.build((0, 0, E), [(1.0, 3.0, {"to": [2, 0]}), (3.01, 5.0, {"to": [2, 3]})])
check("legs that follow each other within a frame are one run", sum(type(s).__name__ == "_Run" for s in tr.segs) == 1)
tr = M.build((0, 0, E), [(1.0, 3.0, {"to": [2, 0]}), (4.0, 6.0, {"to": [2, 3]})])
check("a pause between legs is a rest: two runs, it stands in between", sum(type(s).__name__ == "_Run" for s in tr.segs) == 2 and tr.sample(3.5)[:2] == (2, 0))
tr = M.build((0, 0, E), [(1.0, 3.0, {"to": [4, 0], "face": False})])
check("a move with face=False keeps the body's heading", all(abs(tr.sample(t)[2] - E) < 1e-9 for t in (0.5, 1.5, 2.5, 3.5)) and abs(tr.sample(3.0)[0] - 4) < 1e-6)

# ---- 6. many random routes: every frame is sane -----------------------------------------------------------------------------------------------------------------------
rnd = random.Random(7)
worst_step, worst_turn, worst_acc, ends_ok, n_bad, n_smooth = 0.0, 0.0, 0.0, True, 0, 0
for case in range(300):
    x, y, t = rnd.uniform(-20, 20), rnd.uniform(-20, 20), rnd.uniform(0, 2)
    start = (x, y, rnd.uniform(-math.pi, math.pi))
    mvs, speed = [], rnd.choice([1.0, 1.4, 4.9])
    for _ in range(rnd.randint(1, 6)):
        nx, ny = x + rnd.uniform(-12, 12), y + rnd.uniform(-12, 12)
        d = math.hypot(nx - x, ny - y)
        if d < 0.5:
            continue
        dur = d / speed
        mvs.append((t, t + dur, {"to": [nx, ny]})); x, y, t = nx, ny, t + dur
        if rnd.random() < 0.3:
            t += rnd.uniform(0.2, 2.0)
    if not mvs:
        continue
    tr, rows = trace(mvs, start)
    last = mvs[-1][2]["to"]
    x_, y_, _ = tr.sample(mvs[-1][1])
    ends_ok = ends_ok and math.hypot(x_ - last[0], y_ - last[1]) < 1e-6
    if any(math.isnan(q) for rr in rows for q in (rr["x"], rr["y"], rr["yaw"])):
        n_bad += 1
    plan = max(s_.path.len / (s_.t1 - s_.t0) for s_ in tr.segs if type(s_).__name__ == "_Run")      # what the run needs on average once its turn on the spot is paid for
    if min(m[1] - m[0] for m in mvs) < 0.8:      # a leg shorter than a stride or two cannot be made graceful: ends and NaN are still proven above
        continue
    n_smooth += 1
    worst_step = max(worst_step, max(rr["v"] for rr in rows) / plan)
    worst_turn = max(worst_turn, max(abs(rr["w"]) for rr in rows))
    worst_acc = max(worst_acc, max(abs(rows[i + 1]["v"] - rows[i]["v"]) * FPS for i in range(len(rows) - 1)) / plan)
check("300 random routes: every route ends on its last waypoint", ends_ok)
check("no NaN anywhere", n_bad == 0)
check("no frame is faster than 1.5x the average of its run (a ramp or a corner never makes a sprint)", worst_step < 1.5, f"{worst_step:.2f}")
check("no turn faster than 10 rad/s", worst_turn < 10.0, f"{worst_turn:.2f}")
check("acceleration stays gentle in every route (< 20 m/s^2 per m/s of pace)", worst_acc < 20.0, f"{worst_acc:.1f}")
a = M.build((0, 0, 0.0), mvs); b = M.build((0, 0, 0.0), mvs)
check("enough routes were measured for smoothness", n_smooth > 100, str(n_smooth))
check("deterministic", all(a.sample(i / 7.0) == b.sample(i / 7.0) for i in range(200)))

print("ALL PASS" if not fails else f"FAILED: {fails}")
sys.exit(1 if fails else 0)
