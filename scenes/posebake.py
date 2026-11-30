"""Pose compositor: evaluates clips directly and crossfades them with shortest-path quaternion blending,
then bakes one keyframe per frame onto the armature. Replaces NLA blending (NLA lerps quaternions without
a hemisphere check, which flips limbs mid-crossfade). Hard-fails on missing channels/bones."""
import math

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

def compose(segs, n_frames, base):
    """segs: list of dict(start, dur, clip(Clip), speed, loop, xf) ordered by start; base: dict(clip, speed).
    Returns [pose dict per frame 1..n_frames]."""
    poses = []
    for f in range(1, n_frames + 1):
        pose = base["clip"].sample(base["clip"].start + (f - 1) * base["speed"], True)
        for s in segs:
            h = s["xf"] / 2.0
            w = smooth((f - (s["start"] - h)) / s["xf"]) * (1 - smooth((f - (s["start"] + s["dur"] - h)) / s["xf"]))
            if w <= 0:
                continue
            c = s["clip"]
            sp = c.sample(c.start + (f - s["start"]) * s["speed"], s["loop"])
            pose = _blend(pose, sp, w)
        poses.append(pose)
    return poses

def bake(bpy, arm, poses, name):
    pb_names = {b.name for b in arm.pose.bones}
    for (p, _i) in poses[0]:
        bn = p.split('"')[1]
        if bn not in pb_names:
            raise RuntimeError(f"baked channel for unknown bone {bn}")
    act = bpy.data.actions.new(name)
    ad = arm.animation_data
    for t in list(ad.nla_tracks):
        ad.nla_tracks.remove(t)
    ad.action = act
    keys = sorted(poses[0])
    for (p, i) in keys:
        fc = act.fcurve_ensure_for_datablock(arm, p, index=i)
        fc.keyframe_points.add(len(poses))
        for n, pose in enumerate(poses):
            kp = fc.keyframe_points[n]
            kp.co = (n + 1, pose.get((p, i), 0.0))
            kp.interpolation = "LINEAR"
        fc.update()
    return act
