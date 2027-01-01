"""Agent-authored motion: a POSE SCRIPT (keyframes of root, torso lean, head, hand and foot targets in character metres) is turned into a clip
by exact forward kinematics + analytic 2-bone IK on the REAL rig (bone heads / rest matrices dumped by scenes/rigdump.py), so what is computed
here is what Blender shows. Pure numpy (no bpy): runs in the story compiler, in tests and in the director. Hard-fails with readable problems
(unreachable hand, foot through the floor, impossible speed) that the motion designer (story/motion_design.py) feeds back to the agent.

Character frame (metres, standing on the floor under the pelvis): f = forward, u = up, l = left of the character. A person is ~1.65 m tall:
pelvis u 0.92, shoulders u 1.44 (l +-0.19), head top u 1.65, arm reach from the shoulder 0.55, ankle height 0.104.

pose script = {"name", "dur": seconds, "loop": bool, "life": 0..1.5,
  "keys": [{"t": 0..1 (phase), "pelvis": [f,u,l], "pelvis_yaw": deg, "lean": [pitch,roll,yaw] deg (torso; pitch+ = bend forward, roll+ = lean left,
            yaw+ = twist left), "head": [pitch,yaw,roll] deg (relative to the character frame; pitch+ = look down, yaw+ = look left),
            "hand_l"/"hand_r": [f,u,l] wrist target, "elbow_l"/"elbow_r": [f,u,l] where the elbow points,
            "foot_l"/"foot_r": [f,u,l] ankle target (u = height above standing ankle: 0 = flat on the floor), "knee_l"/"knee_r": [f,u,l] pole,
            "foot_yaw_l"/"foot_yaw_r": deg, "foot_pitch_l"/"foot_pitch_r": deg (toe up +)}]}
A channel that no key mentions is relaxed/neutral (arms hang, feet stay where they stand, torso upright). Between keys everything is monotone cubic."""
import math, hashlib
import numpy as np
import mocap

FPS = 24
ANK = 0.104                                  # ankle height above the floor when standing (rig measurement)
SIDES = ("L", "R")
STAND_PELVIS_U = 0.9167
REF_ARM, REF_LEG = 0.5470, 0.8296    # the reference body the designer writes for: arm (upper + fore) and leg (thigh + shin) lengths in metres
REACH_TOL_HAND = 0.15         # an arm that stops 15 cm short of its mark (arm fully straight) is invisible; further than that the designer must fix the target
REACH_TOL_FOOT = 0.04         # a planted foot must be where it is said to be


# ------------------------------------------------------------------------------------------------ rig
def rx(a):
    c, s = math.cos(a), math.sin(a); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
def ry(a):
    c, s = math.cos(a), math.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
def rz(a):
    c, s = math.cos(a), math.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

def nrm(v):
    n = float(np.linalg.norm(v)); return v / n if n > 1e-9 else v

def swing(a, b):
    return mocap.swing(a, b)


class Rig:
    """Forward kinematics identical to Blender's pose-bone evaluation (parent_pose @ rest_offset @ basis)."""
    def __init__(self, rest):
        for b, _, _, _ in mocap.BONES:
            if b not in rest:
                raise ValueError(f"rest skeleton lacks bone {b!r}")
        self.rest = rest
        self.names = list(rest)
        self.head = {n: np.array(v["head"], float) for n, v in rest.items()}
        self.tail = {n: np.array(v["tail"], float) for n, v in rest.items()}
        self.Rm = {n: np.array(v["m"], float) for n, v in rest.items()}
        self.parent = {n: v["parent"] for n, v in rest.items()}
        self.order = []
        seen = set()
        def add(n):
            if n in seen:
                return
            if self.parent[n]:
                add(self.parent[n])
            seen.add(n); self.order.append(n)
        for n in self.names:
            add(n)
        ln = lambda n: float(np.linalg.norm(self.tail[n] - self.head[n]))
        self.len = {n: ln(n) for n in self.names}
        self.origin = np.array([0.0, self.head["DEF-hips"][1], 0.0])       # floor point under the standing pelvis
        self.pelvis0 = self.head["DEF-hips"].copy()
        self.l_arm = (self.len["DEF-upper_arm.L"], self.len["DEF-forearm.L"])
        self.l_leg = (self.len["DEF-thigh.L"], self.len["DEF-shin.L"])
        self.ank0 = {s: self.tail["DEF-shin." + s].copy() for s in SIDES}   # standing ankle (armature space)
        self.ank_h = float(self.ank0["L"][2])
        k = 0.5 * (sum(self.l_arm) / REF_ARM + sum(self.l_leg) / REF_LEG)     # this body's size against the reference: a script is written for 1.0 and scaled here
        self.k = 1.0 if abs(k - 1.0) < 0.004 else k

    # character frame <-> armature space (armature: +X left, -Y forward, +Z up)
    def to_arm(self, p):
        f, u, l = p; return self.origin + np.array([l, -f, u])
    def to_char(self, v):
        d = v - self.origin; return np.array([-d[1], d[2], d[0]])

    def fk(self, W, loc):
        """W: dict bone -> posed world rotation. Returns head positions for every bone (hips displaced by `loc`, bone-local)."""
        H = {}
        for n in self.order:
            p = self.parent[n]
            if p is not None and p not in H:
                continue
            if p is None:
                H[n] = self.head[n].copy()
            elif n == "DEF-hips":
                H[n] = self.head[n] + self.Rm[n] @ loc
            elif p in W:
                H[n] = H[p] + W[p] @ self.Rm[p].T @ (self.head[n] - self.head[p])
        return H

    def pose_world(self, loc_q, hips_loc):
        """Inverse of what synth emits: bone -> local quaternion (wxyz) dict + hips location -> (W, H, tail) in armature space. Used to check the solve."""
        W = {}
        for n in self.order:
            p = self.parent[n]
            if n in loc_q:
                L = mocap.q2m(np.array(loc_q[n]))
            else:
                L = np.eye(3)
            W[n] = (self.Rm[n] @ L) if p is None else (W[p] @ self.Rm[p].T @ self.Rm[n] @ L)
        H = self.fk(W, np.array(hips_loc, float))
        tail = {n: H[n] + W[n][:, 1] * self.len[n] for n in H}
        return W, H, tail


# ------------------------------------------------------------------------------------------------ keyframes
def _pchip(x, y, xs):
    """monotone cubic Hermite (Fritsch-Carlson) through (x, y); y: (K, ...) ; xs: sample points. Constant outside."""
    x = np.asarray(x, float); y = np.asarray(y, float); xs = np.asarray(xs, float)
    K = len(x)
    if K == 1:
        return np.repeat(y[:1], len(xs), axis=0)
    h = np.diff(x)
    dl = (y[1:] - y[:-1]) / h.reshape((-1,) + (1,) * (y.ndim - 1))
    m = np.zeros_like(y)
    if K == 2:
        m[:] = dl[0]
    else:
        for k in range(1, K - 1):
            a, b = dl[k - 1], dl[k]
            w1, w2 = 2 * h[k] + h[k - 1], h[k] + 2 * h[k - 1]
            with np.errstate(divide="ignore", invalid="ignore"):
                hm = (w1 + w2) / (w1 / np.where(a == 0, np.inf, a) + w2 / np.where(b == 0, np.inf, b))
            m[k] = np.where(a * b > 0, np.nan_to_num(hm), 0.0)
        for k, (d0, d1, hh, hh1) in ((0, (dl[0], dl[1], h[0], h[1])), (K - 1, (dl[-1], dl[-2], h[-1], h[-2]))):
            e = ((2 * hh + hh1) * d0 - hh * d1) / (hh + hh1)
            e = np.where(np.sign(e) != np.sign(d0), 0.0, e)
            e = np.where((np.sign(d0) != np.sign(d1)) & (np.abs(e) > 3 * np.abs(d0)), 3 * d0, e)
            m[k] = e
    out = np.zeros((len(xs),) + y.shape[1:])
    idx = np.clip(np.searchsorted(x, xs, side="right") - 1, 0, K - 2)
    for i, (xv, k) in enumerate(zip(xs, idx)):
        if xv <= x[0]:
            out[i] = y[0]; continue
        if xv >= x[-1]:
            out[i] = y[-1]; continue
        t = (xv - x[k]) / h[k]
        h00, h10, h01, h11 = 2 * t**3 - 3 * t**2 + 1, t**3 - 2 * t**2 + t, -2 * t**3 + 3 * t**2, t**3 - t**2
        out[i] = h00 * y[k] + h10 * h[k] * m[k] + h01 * y[k + 1] + h11 * h[k] * m[k + 1]
    return out


def _channel(keys, name, default, xs, dim):
    """-> (values (N, dim), weight (N,)): value where a key mentions the channel, weight 1 there, 0 where it never does (held values blend back to default)."""
    pts = [(k["t"], np.array(k[name], float)) for k in keys if k.get(name) is not None]
    if not pts:
        return np.tile(np.array(default, float), (len(xs), 1)), np.zeros(len(xs))
    ts = [p[0] for p in pts]; vs = np.array([p[1] for p in pts]).reshape(len(pts), dim)
    val = _pchip(ts, vs, xs).reshape(len(xs), dim)
    present = np.array([1.0 if k.get(name) is not None else 0.0 for k in keys])
    w = _pchip([k["t"] for k in keys], present, xs)
    w = np.clip(w, 0, 1)
    return val, w


def validate_script(s):
    probs = []
    if not isinstance(s, dict):
        return ["pose script must be a JSON object"]
    try:
        dur = float(s.get("dur", 0))
    except (TypeError, ValueError):
        dur = 0
    if not (0.25 <= dur <= 30):
        probs.append(f"dur {s.get('dur')!r}: seconds, 0.25..30")
    keys = s.get("keys")
    if not isinstance(keys, list) or len(keys) < 2:
        return probs + ["keys: need at least 2 keyframes (a start pose at t=0 and an end pose at t=1)"]
    last = -1.0
    for i, k in enumerate(keys):
        if not isinstance(k, dict) or not isinstance(k.get("t"), (int, float)):
            probs.append(f"keys[{i}]: needs numeric t (phase 0..1)"); continue
        if not (0 <= k["t"] <= 1):
            probs.append(f"keys[{i}].t {k['t']} outside 0..1")
        if k["t"] <= last:
            probs.append(f"keys[{i}].t {k['t']} not increasing")
        last = k["t"]
        for ch in ("pelvis", "hand_l", "hand_r", "elbow_l", "elbow_r", "foot_l", "foot_r", "knee_l", "knee_r"):
            v = k.get(ch)
            if v is not None and not (isinstance(v, list) and len(v) == 3 and all(isinstance(x, (int, float)) and abs(x) < 50 for x in v)):
                probs.append(f"keys[{i}].{ch}: need [f,u,l] numbers in metres")
        for ch, n in (("lean", 3), ("head", 3)):
            v = k.get(ch)
            if v is not None and not (isinstance(v, list) and len(v) == n and all(isinstance(x, (int, float)) and abs(x) <= 170 for x in v)):
                probs.append(f"keys[{i}].{ch}: need {n} angles in degrees (|x|<=170)")
        for ch in ("pelvis_yaw", "foot_yaw_l", "foot_yaw_r", "foot_pitch_l", "foot_pitch_r"):
            v = k.get(ch)
            if v is not None and not (isinstance(v, (int, float)) and abs(v) <= 170):
                probs.append(f"keys[{i}].{ch}: degrees")
    if keys and isinstance(keys[0], dict) and isinstance(keys[0].get("t"), (int, float)) and keys[0]["t"] != 0:
        probs.append("first key must be t=0")
    if keys and isinstance(keys[-1], dict) and isinstance(keys[-1].get("t"), (int, float)) and keys[-1]["t"] != 1 and not s.get("loop"):
        probs.append("last key must be t=1")
    return probs


# ------------------------------------------------------------------------------------------------ solve
def _two_bone(root, target, pole, l1, l2):
    """-> (mid joint, end point clamped into reach, reach error in metres)."""
    v = target - root; d = float(np.linalg.norm(v))
    lo, hi = abs(l1 - l2) + 1e-3, l1 + l2 - 1e-3
    err = max(d - hi, 0.0)
    d = min(max(d, lo), hi); u = nrm(v) if np.linalg.norm(v) > 1e-9 else np.array([0, 0, -1.0])
    a = (l1 * l1 - l2 * l2 + d * d) / (2 * d); h = math.sqrt(max(l1 * l1 - a * a, 0.0))
    p = pole - root; p = p - u * float(p @ u)
    p = nrm(p) if np.linalg.norm(p) > 1e-6 else nrm(np.cross(u, [1.0, 0, 0]))
    return root + u * a + p * h, root + u * d, err


def _aim(rig, n, d):
    """world rotation of bone n pointing its Y axis along d, swing-only from the rest orientation (twist-free)."""
    return swing(rig.Rm[n][:, 1], nrm(d)) @ rig.Rm[n]


def _local(rig, n, Wn, W):
    p = rig.parent[n]
    if p is None:
        return rig.Rm[n].T @ Wn
    return (W[p] @ rig.Rm[p].T @ rig.Rm[n]).T @ Wn


def synth(script, rig, fps=FPS, soft=False):
    """script -> dict(locals={bone: (T,4)}, hips_loc=(T,3), fps, stats, problems, soft, joints={name: (T,3) char-frame}). Raises ValueError on a malformed script.
    soft=True (the director's second attempt): a hand that cannot quite reach its mark simply stops at the nearest point it can touch (the solver already clamps it)
    and the shortfall is listed under "soft" instead of "problems"."""
    probs = validate_script(script)
    if probs:
        raise ValueError("pose script: " + "; ".join(probs[:8]))
    dur = float(script["dur"]); loop = bool(script.get("loop"))
    n = max(2, int(round(dur * fps)))
    T = n + 1
    ph = np.linspace(0.0, 1.0, T)
    keys = sorted((dict(k) for k in script["keys"]), key=lambda k: k["t"])
    if loop and keys[-1]["t"] < 1.0:
        keys.append(dict(keys[0], t=1.0))
    k = rig.k
    if k != 1.0:                                                           # every length in a script (metres) scales with the body; angles and times do not
        for kk in keys:
            for chn in ("pelvis", "hand_l", "hand_r", "elbow_l", "elbow_r", "foot_l", "foot_r", "knee_l", "knee_r"):
                if kk.get(chn) is not None:
                    kk[chn] = [v * k for v in kk[chn]]
    life = float(script.get("life", 1.0 if loop or dur > 1.6 else 0.5))
    seed = int(hashlib.sha1(str(script.get("name", "x")).encode()).hexdigest()[:6], 16)
    tsec = ph * dur
    ph0, ph1, ph2 = (seed % 100) / 100 * 2 * math.pi, (seed // 100 % 100) / 100 * 2 * math.pi, (seed // 10000 % 100) / 100 * 2 * math.pi

    def hz(base):                                              # a loop's breathing/sway completes whole cycles so the clip repeats seamlessly
        return max(1, round(base * dur)) / dur if loop else base

    def ch(name, default, dim=3):
        return _channel(keys, name, default, ph, dim)

    pel_default = [0.0, (STAND_PELVIS_U - 0.012) * k, 0.0]            # a hair of knee bend: dead-straight legs look robotic
    pel, _ = ch("pelvis", pel_default)
    pel = pel + life * np.stack([np.zeros(T), 0.0035 * np.sin(2 * math.pi * hz(0.27) * tsec + ph0), 0.008 * np.sin(2 * math.pi * hz(0.17) * tsec + ph1)], 1) * (1 if loop or dur > 1.2 else 0)
    pyaw, _ = ch("pelvis_yaw", [0.0], 1)
    lean, _ = ch("lean", [0.0, 0.0, 0.0])
    lean = lean + life * np.stack([0.9 * np.sin(2 * math.pi * hz(0.27) * tsec + ph0 + 1.0), 0.5 * np.sin(2 * math.pi * hz(0.17) * tsec + ph1), 0.6 * np.sin(2 * math.pi * hz(0.11) * tsec + ph2)], 1) * (1 if loop or dur > 1.2 else 0)
    head, _ = ch("head", [0.0, 0.0, 0.0])
    head = head + life * np.stack([1.2 * np.sin(2 * math.pi * hz(0.13) * tsec + ph2), 2.0 * np.sin(2 * math.pi * hz(0.09) * tsec + ph0), 0.8 * np.sin(2 * math.pi * hz(0.07) * tsec + ph1)], 1) * (1 if loop or dur > 1.2 else 0)
    hand, hw, elb, kne, foot, fw, fyaw, fpit = {}, {}, {}, {}, {}, {}, {}, {}
    for s in SIDES:
        sl = s.lower()
        hand[s], hw[s] = ch(f"hand_{sl}", [0, 0, 0])
        elb[s], _ = ch(f"elbow_{sl}", [0, 0, 0])
        kne[s], _ = ch(f"knee_{sl}", [0, 0, 0])
        foot[s], fw[s] = ch(f"foot_{sl}", [0, 0, 0])
        fyaw[s], _ = ch(f"foot_yaw_{sl}", [0.0], 1)
        fpit[s], _ = ch(f"foot_pitch_{sl}", [0.0], 1)
    has_elbow = {s: any(k.get(f"elbow_{s.lower()}") is not None for k in keys) for s in SIDES}
    has_knee = {s: any(k.get(f"knee_{s.lower()}") is not None for k in keys) for s in SIDES}

    locs = {b: np.zeros((T, 4)) for b in mocap.ORDER}
    hips_loc = np.zeros((T, 3))
    J = {k: np.zeros((T, 3)) for k in ("pelvis", "chest", "neck", "head_top", "l_wrist", "r_wrist", "l_elbow", "r_elbow", "l_ankle", "r_ankle",
                                        "l_knee", "r_knee", "l_toe", "r_toe", "l_shoulder", "r_shoulder")}
    stats = dict(frames=T, reach_hand=0.0, reach_foot=0.0, below_floor=0.0, max_wrist_speed=0.0, max_pelvis_speed=0.0)
    where = {"hand": (0.0, "", 0.0, None, None), "foot": (0.0, "", 0.0, None, None)}
    spine = ("DEF-spine.001", "DEF-spine.002", "DEF-spine.003")
    frac = (0.30, 0.40, 0.30)
    prev_q = {}
    for t in range(T):
        W = {}
        psi = math.radians(pyaw[t, 0])
        lo = pel[t]
        want = rig.to_arm(lo)
        hips_h = rig.head["DEF-hips"]
        loc = rig.Rm["DEF-hips"].T @ (want - hips_h)
        W["root"] = np.eye(3)
        Rz_p = rz(psi)
        W["DEF-hips"] = Rz_p @ rig.Rm["DEF-hips"]
        pitch, roll, yaw = (math.radians(a) for a in lean[t])
        cp = cr = cy = 0.0
        for b, fr in zip(spine, frac):                                     # cumulative bend: bones further up inherit the lower ones' bend
            cp += pitch * fr; cr += roll * fr; cy += yaw * fr
            W[b] = Rz_p @ rz(cy) @ rx(cp) @ ry(cr) @ rig.Rm[b]
        ph_, yw_, rl_ = (math.radians(a) for a in head[t])
        Wh = rz(yw_) @ rx(ph_) @ ry(rl_) @ rig.Rm["DEF-head"]
        d_head = Wh @ rig.Rm["DEF-head"].T                                  # neck takes ~40% of the head's turn
        ang = math.acos(max(-1.0, min(1.0, (np.trace(d_head) - 1) / 2)))
        if ang > 1e-6:
            ax = nrm(np.array([d_head[2, 1] - d_head[1, 2], d_head[0, 2] - d_head[2, 0], d_head[1, 0] - d_head[0, 1]]))
            W["DEF-neck"] = mocap.axis_rot(ax, ang * 0.4) @ rig.Rm["DEF-neck"]
        else:
            W["DEF-neck"] = rig.Rm["DEF-neck"]
        W["DEF-head"] = Wh
        H = rig.fk(W, loc)                                                   # torso + head are final; clavicles / arms / legs next
        tgt = {}
        Dc = W["DEF-spine.003"] @ rig.Rm["DEF-spine.003"].T                    # chest's rotation away from its rest orientation
        for s in SIDES:
            sho, ua, fa, hd = "DEF-shoulder." + s, "DEF-upper_arm." + s, "DEF-forearm." + s, "DEF-hand." + s
            sx = 1.0 if s == "L" else -1.0
            w_ = float(hw[s][t])
            d0 = nrm(rig.tail[sho] - rig.head[sho])
            if w_ > 0.02:                                                      # the shoulder girdle lifts / protracts toward a high or forward reach
                g = rig.to_arm(hand[s][t])
                rise = max(-0.6, min(1.0, (g[2] - H["DEF-spine.003"][2] - 0.12) / 0.6)) * w_
                fwd = max(-0.5, min(1.0, (H["DEF-spine.003"][1] - g[1]) / 0.6)) * w_
            else:
                rise = fwd = 0.0
            dd = nrm(Dc @ d0 + np.array([0.0, -0.22 * fwd, 0.30 * rise]))
            W[sho] = swing(rig.Rm[sho][:, 1], dd) @ rig.Rm[sho]
            S = rig.fk(W, loc)[ua]
            relax = S + Dc @ (np.array([sx * 0.07, 0.03, -0.505]) * k)               # relaxed hand: beside the hip, a touch forward
            goal = rig.to_arm(hand[s][t]) * w_ + relax * (1 - w_)
            if has_elbow[s]:
                pole = rig.to_arm(elb[s][t])
            else:
                pole = S + Dc @ (np.array([sx * 0.40, 0.25, -0.5]) if goal[2] > S[2] - 0.2 else np.array([sx * 0.45, 0.55, -0.35]))
            l1, l2 = rig.l_arm
            E, wr, err = _two_bone(S, goal, pole, l1, l2)
            W[ua] = _aim(rig, ua, E - S)
            W[fa] = _aim(rig, fa, wr - E)
            W[hd] = W[fa] @ rig.Rm[fa].T @ rig.Rm[hd]
            e_ = err * w_
            if e_ > where["hand"][0]:
                sug = rig.to_char(S + nrm(goal - S) * (l1 + l2 - 0.04))        # the nearest point the arm can touch: handed back to the designer as a number
                where["hand"] = (e_, s, ph[t], sug, S)
            stats["reach_hand"] = max(stats["reach_hand"], e_)
            tgt[s + "arm"] = (E, wr)
        H2 = rig.fk(W, loc)
        for s in SIDES:
            th, sh_, ft = "DEF-thigh." + s, "DEF-shin." + s, "DEF-foot." + s
            sx = 1.0 if s == "L" else -1.0
            hip = H2[th]
            std = rig.ank0[s]
            f_, u_, l_ = foot[s][t]
            a_t = np.array([l_, rig.origin[1] - f_, u_ + rig.ank_h])
            a = a_t * fw[s][t] + std * (1 - fw[s][t])                          # no key for this foot: it stays where it stands
            pole = rig.to_arm(kne[s][t]) if has_knee[s] else hip + np.array([sx * 0.10, -1.0, 0.0])
            l1, l2 = rig.l_leg
            K, an, err = _two_bone(hip, a, pole, l1, l2)
            W[th] = _aim(rig, th, K - hip)
            W[sh_] = _aim(rig, sh_, an - K)
            fy, fp = math.radians(fyaw[s][t, 0]), math.radians(fpit[s][t, 0])
            W[ft] = rz(fy) @ rx(-fp) @ rig.Rm[ft]
            stats["reach_foot"] = max(stats["reach_foot"], err)
            if err > where["foot"][0]:
                where["foot"] = (err, s, ph[t], rig.to_char(hip + nrm(a - hip) * (l1 + l2 - 0.04)), hip)
            tgt[s + "leg"] = (K, an)
        Hf = rig.fk(W, loc)
        # quaternions
        for b in mocap.ORDER:
            Lb = _local(rig, b, W[b], W)
            q = mocap.m2q(Lb)
            if t and float(np.dot(q, prev_q[b])) < 0:
                q = -q
            prev_q[b] = q; locs[b][t] = q
        hips_loc[t] = loc
        J["pelvis"][t] = rig.to_char(Hf["DEF-hips"]); J["chest"][t] = rig.to_char(Hf["DEF-spine.003"]); J["neck"][t] = rig.to_char(Hf["DEF-neck"])
        J["head_top"][t] = rig.to_char(Hf["DEF-head"] + W["DEF-head"][:, 1] * rig.len["DEF-head"])
        for s in SIDES:
            sl = s.lower()
            E, wr = tgt[s + "arm"]; K, an = tgt[s + "leg"]
            J[f"{sl}_elbow"][t] = rig.to_char(E); J[f"{sl}_wrist"][t] = rig.to_char(wr)
            J[f"{sl}_knee"][t] = rig.to_char(K); J[f"{sl}_ankle"][t] = rig.to_char(an)
            J[f"{sl}_toe"][t] = rig.to_char(Hf["DEF-foot." + s] + W["DEF-foot." + s][:, 1] * rig.len["DEF-foot." + s])
            J[f"{sl}_shoulder"][t] = rig.to_char(Hf["DEF-upper_arm." + s])
    sp = np.linalg.norm(np.diff(np.concatenate([J["l_wrist"], J["r_wrist"]], 1).reshape(T, 2, 3), axis=0), axis=2) * fps if T > 2 else np.zeros((1, 2))
    stats["max_wrist_speed"] = round(float(sp.max()), 2)
    stats["max_pelvis_speed"] = round(float((np.linalg.norm(np.diff(J["pelvis"], axis=0), axis=1) * fps).max()), 2)
    low = min(float(J[f"{x}_ankle"][:, 1].min()) - rig.ank_h for x in "lr")
    toe = min(float(J[f"{x}_toe"][:, 1].min()) for x in "lr")
    stats["below_floor"] = round(max(0.0, -low, -toe), 3)
    stats["reach_hand"] = round(stats["reach_hand"], 3); stats["reach_foot"] = round(stats["reach_foot"], 3)
    problems, soft_notes = [], []
    if where["hand"][0] > REACH_TOL_HAND:
        e, s, tt, sg, sh0 = where["hand"]
        (soft_notes if soft else problems).append(
            f"hand_{s.lower()} cannot reach its target at t={tt:.2f} (short by {e:.2f} m; an arm reaches only {sum(rig.l_arm):.2f} m from the shoulder): "
            f"set hand_{s.lower()} at that key to about [{sg[0]:.2f}, {sg[1]:.2f}, {sg[2]:.2f}] (the nearest point it can touch), or move the pelvis/lean toward the target")
    if where["foot"][0] > REACH_TOL_FOOT:
        e, s, tt, sg, hp0 = where["foot"]
        problems.append(f"foot_{s.lower()} cannot reach its target at t={tt:.2f} (short by {e:.2f} m; a leg reaches only {sum(rig.l_leg):.2f} m from the hip): "
                        f"lower the pelvis or set foot_{s.lower()} to about [{sg[0]:.2f}, {sg[1] - rig.ank_h:.2f}, {sg[2]:.2f}] (u is the height above the standing ankle)")
    if stats["below_floor"] > 0.03:
        problems.append(f"a foot goes {stats['below_floor']:.2f} m below the floor: raise foot u (it is the ankle height above standing) or lift the pelvis")
    if stats["max_wrist_speed"] > 9.0:
        problems.append(f"hand speed {stats['max_wrist_speed']} m/s is impossible (max 9): spread big hand moves over more of the duration")
    if stats["max_pelvis_speed"] > 6.0:
        problems.append(f"pelvis speed {stats['max_pelvis_speed']} m/s is impossible (max 6): spread the root move over more of the duration")
    return dict(locals=locs, hips_loc=hips_loc, fps=float(fps), stats=stats, problems=problems, soft=soft_notes, joints=J, dur=dur, loop=loop)


def clip(script, rig, fps=FPS, soft=False):
    """-> (mocap.MotionClip, result). Raises RuntimeError listing every problem so the designer can repair or fall back."""
    res = synth(script, rig, fps, soft=soft)
    if res["problems"]:
        raise RuntimeError("motion %r: " % script.get("name", "?") + "; ".join(res["problems"]))
    return mocap.MotionClip(res), res


# ------------------------------------------------------------------------------------------------ look at it (no Blender)
def stick_sheet(res, path, frames=8, size=300):
    """Contact sheet of the synthesized pose: side view (forward -> right) and front view for evenly spaced frames. For people (and the agent) to eyeball."""
    from PIL import Image, ImageDraw
    J = res["joints"]; T = len(J["pelvis"])
    idx = [int(round(i * (T - 1) / max(1, frames - 1))) for i in range(frames)]
    chains = [("pelvis", "chest", "neck", "head_top"), ("chest", "l_shoulder", "l_elbow", "l_wrist"), ("chest", "r_shoulder", "r_elbow", "r_wrist"),
              ("pelvis", "l_knee", "l_ankle", "l_toe"), ("pelvis", "r_knee", "r_ankle", "r_toe")]
    lo = min(float(np.min([J[k][:, 1].min() for k in J])), 0.0) - 0.1; hi = max(float(np.max([J[k][:, 1].max() for k in J])), 1.9) + 0.1
    sc = size / (hi - lo)
    cols = frames
    img = Image.new("RGB", (cols * size, 2 * size), (245, 245, 240))
    d = ImageDraw.Draw(img)
    for c, t in enumerate(idx):
        for row, (ax) in enumerate((0, 2)):         # 0 = forward (side view), 2 = left (front view)
            ox = c * size + size / 2; oy = row * size + size - 12
            d.line([(c * size, oy), ((c + 1) * size, oy)], fill=(190, 190, 190))
            for ch, col in zip(chains, ((30, 30, 30), (200, 60, 40), (40, 80, 200), (200, 60, 40), (40, 80, 200))):
                pts = [(ox + (J[k][t, ax] * (1 if ax == 0 else -1)) * sc, oy - (J[k][t, 1] - lo) * sc + 0) for k in ch]
                d.line(pts, fill=col, width=3)
            hx = ox + J["head_top"][t, ax] * (1 if ax == 0 else -1) * sc
            d.ellipse([hx - 7, oy - (J["head_top"][t, 1] - lo) * sc - 7, hx + 7, oy - (J["head_top"][t, 1] - lo) * sc + 7], outline=(30, 30, 30), width=2)
        d.text((c * size + 4, 4), f"{t / max(1, T - 1):.2f}", fill=(0, 0, 0))
    img.save(path)
    return path
