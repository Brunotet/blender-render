"""Video-to-motion retarget: motion JSON (motion/motion.py output: Y-up metres, subject-left=+X facing +Z)
-> UAL local pose channels, as a MotionClip that duck-types posebake.Clip.
Pipeline: One-Euro smoothing -> scale to UAL leg length -> foot contact detect -> 2-bone foot IK (planted feet)
-> floor clamp -> direction-aimed retarget (swing, + twist for torso) -> local quaternions.
Pure numpy; rest skeleton comes from rest_from_armature(arm) (bpy) or a JSON dump. Hard-fails on bad input
and on excessive foot-reach error / floor penetration.
"""
import json, math
import numpy as np

# mocap (x, y up, z fwd) -> blender (x, -z, y): subject-left stays +X, forward +Z -> -Y (UAL forward)
M = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])

# (ual bone, head joint, tail joint, side joint pair or None)
def _bones():
    b = [("DEF-hips", "pelvis", "spine1", ("l_hip", "r_hip")),
         ("DEF-spine.001", "spine1", "spine2", ("l_hip", "r_hip")),
         ("DEF-spine.002", "spine2", "chest", ("l_shoulder", "r_shoulder")),
         ("DEF-spine.003", "chest", "neck", ("l_shoulder", "r_shoulder")),
         ("DEF-neck", "neck", "head", ("l_shoulder", "r_shoulder")),
         ("DEF-head", "head", "head_top", ("l_shoulder", "r_shoulder"))]
    for s, U in (("l", "L"), ("r", "R")):
        b += [(f"DEF-shoulder.{U}", "chest", f"{s}_shoulder", None),
              (f"DEF-upper_arm.{U}", f"{s}_shoulder", f"{s}_elbow", None),
              (f"DEF-forearm.{U}", f"{s}_elbow", f"{s}_wrist", None),
              (f"DEF-hand.{U}", f"{s}_wrist", f"{s}_hand", None),
              (f"DEF-thigh.{U}", f"{s}_hip", f"{s}_knee", None),
              (f"DEF-shin.{U}", f"{s}_knee", f"{s}_ankle", None),
              (f"DEF-foot.{U}", f"{s}_ankle", f"{s}_toe", None)]
    return b
BONES = _bones()
ORDER = [b[0] for b in BONES]

def nrm(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)

def rest_from_armature(arm):
    return {b.name: {"parent": b.parent.name if b.parent else None, "head": list(b.head_local),
                     "tail": list(b.tail_local), "m": [list(r) for r in b.matrix_local.to_3x3()]}
            for b in arm.data.bones}

# ---------------- One-Euro filter ----------------
def one_euro(x, fps, min_cutoff=1.5, beta=0.4, dcut=1.0):
    """x: (T, ...) -> filtered, per-element adaptive low-pass (Casiez et al. 2012)."""
    def alpha(cut):
        tau = 1.0 / (2 * math.pi * cut)
        return 1.0 / (1.0 + tau * fps)
    y = np.array(x, float); dx = np.zeros_like(y[0]); prev = y[0].copy()
    ad = alpha(dcut)
    for t in range(1, len(y)):
        raw = (x[t] - prev) * fps
        dx = ad * raw + (1 - ad) * dx
        cut = min_cutoff + beta * np.abs(dx)
        a = alpha(cut)
        prev = a * x[t] + (1 - a) * prev
        y[t] = prev
    return y

# ---------------- rotation helpers ----------------
def swing(a, b):
    a, b = nrm(a), nrm(b)
    v = np.cross(a, b); c = float(a @ b)
    if c < -0.99999:
        p = np.cross(a, [1.0, 0, 0]); p = p if np.linalg.norm(p) > 1e-3 else np.cross(a, [0, 1.0, 0])
        p = nrm(p); return 2 * np.outer(p, p) - np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)

def axis_rot(axis, ang):
    k = nrm(axis); K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K

def m2q(m):
    t = np.trace(m)
    if t > 0:
        r = math.sqrt(1 + t) * 2; q = [r / 4, (m[2, 1] - m[1, 2]) / r, (m[0, 2] - m[2, 0]) / r, (m[1, 0] - m[0, 1]) / r]
    else:
        a = int(np.argmax(np.diag(m))); b, c = (a + 1) % 3, (a + 2) % 3
        r = math.sqrt(1 + m[a, a] - m[b, b] - m[c, c]) * 2
        q = [0.0] * 4; q[0] = (m[c, b] - m[b, c]) / r; q[1 + a] = r / 4
        q[1 + b] = (m[b, a] + m[a, b]) / r; q[1 + c] = (m[c, a] + m[a, c]) / r
    q = np.array(q); return q / np.linalg.norm(q)

def q2m(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])

def aim(rest_m, rest_dir, d, rest_side=None, side=None):
    """world rotation of a bone whose rest matrix is rest_m: swing rest_dir->d, then twist about d so rest_side->side."""
    S = swing(rest_dir, d)
    if rest_side is not None and side is not None:
        a = S @ rest_side; a = a - d * (a @ d); b = side - d * (side @ d)
        if np.linalg.norm(a) > 1e-6 and np.linalg.norm(b) > 1e-6:
            a, b = nrm(a), nrm(b)
            ang = math.atan2(float(d @ np.cross(a, b)), float(a @ b))
            S = axis_rot(d, ang) @ S
    return S @ rest_m

# ---------------- 2-bone IK ----------------
def two_bone(hip, target, pole_knee, l1, l2):
    """returns knee position; target clamped into reach. also returns reach error (metres, >0 if unreachable)."""
    v = target - hip; d = float(np.linalg.norm(v))
    lo, hi = abs(l1 - l2) + 1e-3, l1 + l2 - 1e-3
    err = max(d - hi, 0.0)
    d = min(max(d, lo), hi); u = nrm(v)
    a = (l1 * l1 - l2 * l2 + d * d) / (2 * d); h = math.sqrt(max(l1 * l1 - a * a, 0.0))
    p = pole_knee - hip; p = p - u * (p @ u)
    p = nrm(p) if np.linalg.norm(p) > 1e-6 else nrm(np.cross(u, [1.0, 0, 0]))
    return hip + u * a + p * h, hip + u * d, err

def smoothstep(x):
    x = min(max(x, 0.0), 1.0); return x * x * (3 - 2 * x)

# ---------------- main retarget ----------------
def retarget(motion, rest, min_cutoff=1.5, beta=0.4, ik=True, max_reach_err=0.05, max_bad_frac=0.10):
    """motion: dict from motion.py (joints, pos_world[T][J][3], fps). rest: dict bone -> parent/head/tail/m.
    Returns dict(locals={bone: (T,4) wxyz}, hips_loc=(T,3), stats)."""
    for k in ("joints", "pos_world", "fps"):
        if k not in motion:
            raise ValueError(f"motion JSON lacks {k!r}")
    for b, _, _, _ in BONES:
        if b not in rest:
            raise ValueError(f"rest skeleton lacks bone {b!r}")
    J = {n: i for i, n in enumerate(motion["joints"])}
    P = np.array(motion["pos_world"], float)               # (T, J, 3)
    fps = float(motion["fps"]); T = len(P)
    if T < 3 or not np.isfinite(P).all():
        raise ValueError("motion has <3 frames or non-finite values")
    P = P @ M.T                                            # blender axes
    P = one_euro(P, fps, min_cutoff, beta)

    R = {n: {k: np.array(v[k], float) for k in ("head", "tail")} for n, v in rest.items()}
    Rm = {n: np.array(v["m"], float) for n, v in rest.items()}
    ual_leg = np.linalg.norm(R["DEF-thigh.L"]["tail"] - R["DEF-thigh.L"]["head"]) + np.linalg.norm(R["DEF-shin.L"]["tail"] - R["DEF-shin.L"]["head"])
    src_leg = np.percentile(sum(np.linalg.norm(P[:, J[f"{s}_{a}"]] - P[:, J[f"{s}_{b}"]], axis=1) for s in "lr" for a, b in (("hip", "knee"), ("knee", "ankle"))) / 2, 85)  # 85th pct: pose-estimator leg length jitters long, so rarely over-reach
    sc = ual_leg / max(src_leg, 1e-6)
    pel0 = (R["DEF-hips"]["head"])
    P = (P - P[0:1, J["pelvis"]:J["pelvis"] + 1]) * sc + pel0   # pelvis starts at UAL rest hips

    l1 = np.linalg.norm(R["DEF-thigh.L"]["tail"] - R["DEF-thigh.L"]["head"])
    l2 = np.linalg.norm(R["DEF-shin.L"]["tail"] - R["DEF-shin.L"]["head"])
    stats = dict(frames=T, scale=round(float(sc), 3), reach_bad=0, max_reach_err=0.0, floor_fix_max=0.0, planted={})

    # floor: lowest foot point over the clip sits on z=0 (ankle floor height from rest)
    feet = [J[n] for n in ("l_heel", "r_heel", "l_toe", "r_toe") if n in J]
    foot_min = P[:, feet, 2].min(axis=1) if feet else P[:, [J["l_ankle"], J["r_ankle"]], 2].min(axis=1) - 0.08
    P[:, :, 2] -= np.percentile(foot_min, 2)
    ank_floor = float(R["DEF-shin.L"]["tail"][2])

    if ik:
        for s in ("l", "r"):
            a = P[:, J[f"{s}_ankle"]]; h = a[:, 2] - ank_floor
            vel = np.linalg.norm(np.gradient(a[:, :2], axis=0), axis=1) * fps
            contact = (h < 0.06) & (vel < 0.8)
            for t in range(1, T - 1):                       # drop 1-frame blips
                if contact[t] != contact[t - 1] and contact[t] != contact[t + 1]:
                    contact[t] = contact[t - 1]
            stats["planted"][s] = int(contact.sum())
            planted = None; w = np.zeros(T)
            for t in range(T):
                if contact[t]:
                    if planted is None:
                        planted = a[t, :2].copy()
                    w[t] = 1.0
                else:
                    planted = None
            for _ in range(4):                              # soften in/out over ~4 frames
                w = np.maximum(w, np.maximum(np.roll(w, 1) * 0.7, np.roll(w, -1) * 0.7))
            lock = None
            for t in range(T):
                if contact[t] and lock is None:
                    lock = a[t, :2].copy()
                if not contact[t]:
                    lock = None
                tgt = a[t].copy()
                if lock is not None:
                    tgt[:2] = lock; tgt[2] = max(ank_floor, tgt[2])
                    tgt = a[t] * (1 - w[t]) + tgt * w[t]
                hip = P[t, J[f"{s}_hip"]]
                knee, ank, err = two_bone(hip, tgt, P[t, J[f"{s}_knee"]], l1, l2)
                if err > max_reach_err:
                    stats["reach_bad"] += 1
                stats["max_reach_err"] = max(stats["max_reach_err"], round(err, 4))
                dtoe = P[t, J[f"{s}_toe"]] - a[t]
                P[t, J[f"{s}_knee"]], P[t, J[f"{s}_ankle"]] = knee, ank
                P[t, J[f"{s}_toe"]] = ank + dtoe
        if stats["reach_bad"] > max_bad_frac * T * 2:
            raise RuntimeError(f"retarget: foot reach error >{max_reach_err} m on {stats['reach_bad']} leg-frames - skeleton/root mismatch")

    # floor gate: pose estimators put feet slightly under/over the floor -> lift the whole body per frame (bounded, hard-fail beyond)
    lift = np.zeros(T)
    for s_ in ("l", "r"):
        lift = np.maximum(lift, ank_floor - P[:, J[f"{s_}_ankle"], 2])
        if f"{s_}_toe" in J:
            lift = np.maximum(lift, -P[:, J[f"{s_}_toe"], 2])
    lift = np.maximum(lift, 0.0)
    if lift.max() > 0.30:
        raise RuntimeError(f"retarget: floor lift {lift.max():.2f} m needed - feet far below floor, bad pose estimate")
    k_ = np.ones(5) / 5; lift = np.maximum(lift, np.convolve(np.pad(lift, 2, mode="edge"), k_, mode="valid"))
    P[:, :, 2] += lift[:, None]
    stats["floor_lift_max"] = round(float(lift.max()), 4)

    # direction aim -> world rotations (armature space), then locals
    out = {b: np.zeros((T, 4)) for b in ORDER}
    hips_loc = np.zeros((T, 3))
    rest_world = {n: Rm[n] for n in rest}
    for t in range(T):
        Wp = {}                                             # posed world rotation per bone
        for name in rest:                                   # parents first (dict order is topological in gltf import)
            pass
        done = {}
        def world(n):
            if n in done:
                return done[n]
            p = rest[n]["parent"]
            spec = next((b for b in BONES if b[0] == n), None)
            if spec is None:
                if p is None:
                    done[n] = Rm[n]
                else:
                    done[n] = world(p) @ Rm[p].T @ Rm[n]    # untouched bone follows parent (local identity)
                return done[n]
            _, hj, tj, side = spec
            d = nrm(P[t, J[tj]] - P[t, J[hj]])
            rd = Rm[n][:, 1]
            if side is not None:
                sv = P[t, J[side[0]]] - P[t, J[side[1]]]
                done[n] = aim(Rm[n], rd, d, Rm[n][:, 0], nrm(sv))
            else:
                done[n] = aim(Rm[n], rd, d)
            return done[n]
        for n in rest:
            world(n)
        for n in ORDER:
            p = rest[n]["parent"]
            Rpar = done[p] if p else np.eye(3)
            Rrel = (Rm[p].T @ Rm[n]) if p else Rm[n]
            L = (Rpar @ Rrel).T @ done[n] if p else (Rm[n]).T @ done[n]
            q = m2q(L)
            if t and np.dot(q, out[n][t - 1]) < 0:
                q = -q
            out[n][t] = q
        d0 = P[t, J["pelvis"]] - R["DEF-hips"]["head"]
        hips_loc[t] = Rm["DEF-hips"].T @ d0

    # floor / penetration check after IK
    lowest = min(P[:, J[n], 2].min() for n in ("l_toe", "r_toe") if n in J) if "l_toe" in J else 0.0
    stats["floor_fix_max"] = round(float(abs(min(lowest, 0.0))), 4)
    if stats["floor_fix_max"] > 0.05:
        raise RuntimeError(f"retarget: feet penetrate floor by {stats['floor_fix_max']} m")
    return dict(locals=out, hips_loc=hips_loc, fps=fps, stats=stats, positions=P)

class MotionClip:
    """Duck-types posebake.Clip: .start/.end/.len, sample(t, loop) -> {(data_path, idx): value}."""
    def __init__(self, res):
        self.res = res; T = len(res["hips_loc"]); self.fc = {}      # (clipbank.Adapted only mirrors .fc; sampling never reads it)
        self.start, self.end = 1.0, float(T); self.len = max(self.end - self.start, 1e-6)
    def sample(self, t, loop):
        if loop:
            t = self.start + ((t - self.start) % self.len)
        else:
            t = min(max(t, self.start), self.end)
        f = t - 1.0; i = int(math.floor(f)); i2 = min(i + 1, int(self.end) - 1); k = f - i
        out = {}
        for n, q in self.res["locals"].items():
            a, b = q[i], q[i2]
            if a @ b < 0: b = -b
            v = a + (b - a) * k; v = v / np.linalg.norm(v)
            for c in range(4):
                out[(f'pose.bones["{n}"].rotation_quaternion', c)] = float(v[c])
        h = self.res["hips_loc"]; v = h[i] + (h[i2] - h[i]) * k
        for c in range(3):
            out[('pose.bones["DEF-hips"].location', c)] = float(v[c])
        return out

def load_clip(path, rest):
    with open(path) as f:
        mo = json.load(f)
    return MotionClip(retarget(mo, rest))
