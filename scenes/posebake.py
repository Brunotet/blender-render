"""Pose compositor: evaluates clips directly and crossfades them with shortest-path quaternion blending,
then bakes one keyframe per frame onto the armature. Replaces NLA blending (NLA lerps quaternions without
a hemisphere check, which flips limbs mid-crossfade). Hard-fails on missing channels/bones."""
import math, re

def smooth(x):
    x = 0.0 if x < 0 else 1.0 if x > 1 else x
    return x * x * (3 - 2 * x)

def _fcurves(act):
    out = []
    for layer in act.layers:
        for strip in layer.strips:
            for cb in strip.channelbags:
                out.extend(cb.fcurves)
    if not out:
        raise RuntimeError(f"action {act.name}: no fcurves")
    return out

class Clip:
    def __init__(self, act):
        self.act = act
        self.fc = {(f.data_path, f.array_index): f for f in _fcurves(act)}
        self.start, self.end = act.frame_range
        self.len = max(self.end - self.start, 1e-6)

    def sample(self, t, loop):
        if loop:
            t = self.start + ((t - self.start) % self.len)
        else:
            t = min(max(t, self.start), self.end)
        return {k: f.evaluate(t) for k, f in self.fc.items()}

def _blend(a, b, w):
    out = {}
    paths = {}
    for (p, i) in set(a) | set(b):
        paths.setdefault(p, set()).add(i)
    for p, idxs in paths.items():
        if p.endswith("rotation_quaternion"):
            qa = [a.get((p, i), 1.0 if i == 0 else 0.0) for i in range(4)]
            qb = [b.get((p, i), 1.0 if i == 0 else 0.0) for i in range(4)]
            if sum(x * y for x, y in zip(qa, qb)) < 0:
                qb = [-x for x in qb]
            q = [x + (y - x) * w for x, y in zip(qa, qb)]
            n = math.sqrt(sum(x * x for x in q)) or 1.0
            for i in range(4):
                out[(p, i)] = q[i] / n
        else:
            d = 1.0 if p.endswith("scale") else 0.0
            for i in idxs:
                x, y = a.get((p, i), d), b.get((p, i), d)
                out[(p, i)] = x + (y - x) * w
    return out

# ---- exaggeration: every clip's motion is pushed further away from its own average pose (bigger gestures, torso/head sway, arm swing).
# Gain per bone at energy 1.0; legs stay close to 1 so planted feet do not slide against the director's fixed ground speed.
GAINS = [(r"DEF-spine", 1.5), (r"DEF-neck|DEF-head", 1.35), (r"DEF-hips", 1.4), (r"DEF-shoulder", 1.4), (r"DEF-upper_arm", 1.4),
         (r"DEF-forearm", 1.3), (r"DEF-hand", 1.25), (r"DEF-thigh", 1.08), (r"DEF-shin", 1.05)]
# Clips that already swing their limbs near the quality gate's speed limit (18 m/s at any joint): exaggeration is capped per clip family so the
# pose never exceeds what a body can do. Longest prefix wins; everything else may go to ENERGY_MAX.
ENERGY_MAX = 2.2
ENERGY_CAP = [("Hit_", 0.5), ("Death", 0.9), ("Roll", 1.1), ("Slide", 1.1), ("Dance", 1.5), ("Jump", 1.4), ("NinjaJump", 1.4), ("Sprint", 1.3),
              ("Punch", 1.3), ("Melee", 1.3), ("Sword", 1.4), ("OverhandThrow", 1.4), ("Spell_Simple_Shoot", 1.5)]

NO_FACING = ("Hit_", "Death", "Roll", "Slide", "Lie", "Sleep", "Dance")      # clips whose own root motion is not walking: facing vs travel is not checked

def energy_cap(clip_name):
    best = ENERGY_MAX
    for pref, cap in ENERGY_CAP:
        if str(clip_name).startswith(pref):
            best = min(best, cap)
    return best

MAX_EXTRA = math.radians(70)        # never add more than this much rotation to any bone (no folded joints)

def _qmul(a, b):
    return [a[0]*b[0]-a[1]*b[1]-a[2]*b[2]-a[3]*b[3], a[0]*b[1]+a[1]*b[0]+a[2]*b[3]-a[3]*b[2],
            a[0]*b[2]-a[1]*b[3]+a[2]*b[0]+a[3]*b[1], a[0]*b[3]+a[1]*b[2]-a[2]*b[1]+a[3]*b[0]]

def _qnorm(q):
    n = math.sqrt(sum(x * x for x in q)) or 1.0
    return [x / n for x in q]

def _qscale(q, g):
    """Rotation q (unit, shortest path) scaled to g times its angle; the extra angle is capped at MAX_EXTRA."""
    if q[0] < 0:
        q = [-x for x in q]
    w = min(1.0, q[0]); ang = 2 * math.acos(w); s = math.sqrt(max(0.0, 1 - w * w))
    if s < 1e-7:
        return [1.0, 0.0, 0.0, 0.0]
    na = ang + min((g - 1.0) * ang, MAX_EXTRA) if g > 1.0 else ang * g
    ax = [q[1] / s, q[2] / s, q[3] / s]
    return [math.cos(na / 2)] + [a * math.sin(na / 2) for a in ax]

def gain_of(bone):
    for rx, g in GAINS:
        if re.match(rx, bone):
            return g
    return 1.0

def clip_ref(clip, k=9):
    """Average pose of a clip (cached): per-bone mean rotation (sign-aligned quaternion average) and mean location."""
    ref = getattr(clip, "_ref", None)
    if ref is not None:
        return ref
    acc, n = {}, 0
    for j in range(k):
        t = clip.start + clip.len * j / (k - 1)
        for key, v in clip.sample(t, False).items():
            acc.setdefault(key, []).append(v)
    ref = {}
    paths = {}
    for (p, i), vs in acc.items():
        paths.setdefault(p, {})[i] = vs
    for p, comps in paths.items():
        if p.endswith("rotation_quaternion") and len(comps) == 4:
            first = [comps[i][0] for i in range(4)]
            tot = [0.0] * 4
            for j in range(k):
                q = [comps[i][j] for i in range(4)]
                sgn = 1.0 if sum(a * b for a, b in zip(q, first)) >= 0 else -1.0
                tot = [t_ + sgn * x for t_, x in zip(tot, q)]
            q = _qnorm(tot)
            for i in range(4):
                ref[(p, i)] = q[i]
        else:
            for i, vs in comps.items():
                ref[(p, i)] = sum(vs) / len(vs)
    try:
        clip._ref = ref
    except AttributeError:
        pass
    return ref

def exaggerate(sample, ref, energy):
    """Push a sampled pose away from the clip's average pose by the per-bone gains (scaled by energy; 0 = untouched)."""
    if energy <= 0:
        return sample
    out = dict(sample)
    paths = {}
    for (p, i) in sample:
        paths.setdefault(p, []).append(i)
    for p, idxs in paths.items():
        m = re.match(r'pose\.bones\["([^"]+)"\]\.(\w+)$', p)
        if not m:
            continue
        g = 1.0 + (gain_of(m.group(1)) - 1.0) * energy
        if abs(g - 1.0) < 1e-3:
            continue
        if m.group(2) == "rotation_quaternion" and all((p, i) in sample and (p, i) in ref for i in range(4)):
            q = [sample[(p, i)] for i in range(4)]
            r = [ref[(p, i)] for i in range(4)]
            d = _qmul([r[0], -r[1], -r[2], -r[3]], q)             # r^-1 * q = deviation from the average pose
            q2 = _qnorm(_qmul(r, _qscale(_qnorm(d), g)))
            for i in range(4):
                out[(p, i)] = q2[i]
        elif m.group(2) == "location":
            for i in idxs:
                if (p, i) in ref:
                    out[(p, i)] = ref[(p, i)] + (sample[(p, i)] - ref[(p, i)]) * g
    return out

# ---- posture quirks: every extra stands a little differently (head tilt, shoulders, arms, stance). A small constant rotation per bone, taken from the
# character's own seed, is added to the resting pose only (walking, gestures and falls play unchanged and take over from it with the usual crossfade).
QUIRK = [(r"DEF-spine", 3.0), (r"DEF-neck", 4.0), (r"DEF-head", 6.0), (r"DEF-shoulder", 3.5), (r"DEF-upper_arm", 6.0), (r"DEF-forearm", 4.0), (r"DEF-thigh", 2.5)]
QUIRK_MAX = math.radians(8.0)          # no bone is ever turned further than this by a quirk

def make_quirk(seed):
    """-> function(pose) adding the character's own posture offsets; None for the lead (seed 0/None)."""
    if not seed:
        return None
    import random
    cache = {}
    def off(path):
        o = cache.get(path)
        if o is None:
            m = re.match(r'pose\.bones\["([^"]+)"\]\.rotation_quaternion$', path)
            o = False
            if m:
                for rx, deg in QUIRK:
                    if re.match(rx, m.group(1)):
                        r = random.Random(f"{seed}:{m.group(1)}")
                        ax = [r.uniform(-1, 1) for _ in range(3)]
                        n = math.sqrt(sum(x * x for x in ax)) or 1.0
                        ang = min(QUIRK_MAX, math.radians(deg) * r.uniform(-1, 1))
                        o = [math.cos(ang / 2)] + [x / n * math.sin(ang / 2) for x in ax]
                        break
            cache[path] = o
        return o
    def apply(pose):
        out = dict(pose)
        for (p, i) in pose:
            if i == 0:
                o = off(p)
                if o and all((p, k) in pose for k in range(4)):
                    q = _qmul([pose[(p, k)] for k in range(4)], o)
                    for k in range(4):
                        out[(p, k)] = q[k]
        return out
    return apply

def compose(segs, n_frames, base, frames=None, quirk=None):
    """segs: list of dict(start, dur, clip(Clip), speed, loop, xf[, xf_in, xf_out]) ordered by start; base: dict(clip, speed).
    Returns [pose dict per frame 1..n_frames]; with `frames` (set) only those frames are evaluated, others are None."""
    poses = []
    for f in range(1, n_frames + 1):
        if frames is not None and f not in frames:
            poses.append(None)
            continue
        pose = base["clip"].sample(base["clip"].start + (f - 1) * base["speed"] + base.get("phase", 0.0) * getattr(base["clip"], "len", 0.0), True)
        if quirk is not None:
            pose = quirk(pose)
        for s in segs:
            xi, xo = s.get("xf_in", s["xf"]), s.get("xf_out", s["xf"])      # 0 = a camera cut: switch on exactly this frame, no blend
            w_in = (1.0 if f >= s["start"] else 0.0) if xi <= 0 else smooth((f - (s["start"] - xi / 2.0)) / xi)
            w_out = (0.0 if f >= s["start"] + s["dur"] else 1.0) if xo <= 0 else 1 - smooth((f - (s["start"] + s["dur"] - xo / 2.0)) / xo)
            w = w_in * w_out
            if w <= 0:
                continue
            c = s["clip"]
            ph = (s.get("phase", 0.0) if s["loop"] else s.get("skip", 0.0)) * getattr(c, "len", 0.0)   # a crowd member starts its loop part-way through the cycle; skip = a held pose starts at its last frame
            sp = c.sample(c.start + (f - s["start"]) * s["speed"] + ph, s["loop"])
            if s.get("energy", 0.0) > 0:
                sp = exaggerate(sp, clip_ref(c), s["energy"])
            pose = _blend(pose, sp, w)
        poses.append(pose)
    return poses

def bake(bpy, arm, poses, name):
    pb_names = {b.name for b in arm.pose.bones}
    first = next(p for p in poses if p is not None)
    for (p, _i) in first:
        bn = p.split('"')[1]
        if bn not in pb_names:
            raise RuntimeError(f"baked channel for unknown bone {bn}")
    act = bpy.data.actions.new(name)
    ad = arm.animation_data
    for t in list(ad.nla_tracks):
        ad.nla_tracks.remove(t)
    ad.action = act
    keys = sorted(first)
    have = [(n, pose) for n, pose in enumerate(poses) if pose is not None]
    for (p, i) in keys:
        fc = act.fcurve_ensure_for_datablock(arm, p, index=i)
        fc.keyframe_points.add(len(have))
        for j, (n, pose) in enumerate(have):
            kp = fc.keyframe_points[j]
            kp.co = (n + 1, pose.get((p, i), 0.0))
            kp.interpolation = "LINEAR"
        fc.update()
    return act
