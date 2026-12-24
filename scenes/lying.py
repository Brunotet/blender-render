"""A body on the floor must lie ON it. The clips that put a body down (Death01, Hit_Knockback, Slide_*, Roll, LayToIdle) end with the hips only
4-8 cm above the root, and a body is about 20 cm thick, so with the root on the ground the character sinks into it. Hip height of each clip
(metres, 13 samples from first to last frame, measured from the Quaternius UAL1/UAL2 GLBs with a standing hip height of 0.88 m) tells how
far down the body is at any moment; the root is lifted by up to LIFT metres while it is down (scaled with the character), and back to 0 when standing.
Pure python (no bpy) so it is testable."""
HIPS = {
    "Death01":       [0.88, 0.77, 0.70, 0.67, 0.49, 0.07, 0.08, 0.06, 0.06, 0.06, 0.06, 0.06, 0.06],
    "Hit_Knockback": [0.61, 0.81, 0.84, 0.44, 0.14, 0.04, 0.06, 0.11, 0.08, 0.06, 0.06, 0.06, 0.06],
    "LayToIdle":     [0.04, 0.04, 0.03, 0.03, 0.10, 0.23, 0.32, 0.36, 0.41, 0.54, 0.69, 0.82, 0.88],
    "Slide_Start":   [0.83, 0.75, 0.56, 0.33, 0.13, 0.08, 0.11, 0.07, 0.05, 0.05, 0.05, 0.05, 0.05],
    "Slide_Loop":    [0.05, 0.05, 0.05, 0.05, 0.04, 0.04, 0.05, 0.05, 0.05, 0.05, 0.04, 0.04, 0.05],
    "Slide_Exit":    [0.05, 0.06, 0.07, 0.06, 0.06, 0.11, 0.20, 0.33, 0.48, 0.63, 0.75, 0.82, 0.83],
    "Roll":          [0.51, 0.96, 1.12, 1.03, 0.67, 0.37, 0.07, 0.32, 0.58, 0.74, 0.83, 0.87, 0.88],
}
LIFT = 0.085          # metres the root rises when the body is flat on the floor
HIGH, LOW = 0.32, 0.06  # hip height above which nothing is lifted / at which the full lift applies
LOOPS = {"Slide_Loop"}

def hip(clip, u):
    """Hip height of `clip` at normalised time u (0..1, clamped), linearly interpolated."""
    t = HIPS[clip]
    u = min(1.0, max(0.0, u)) * (len(t) - 1)
    i = min(len(t) - 2, int(u))
    return t[i] + (t[i + 1] - t[i]) * (u - i)

def lift_at(clip, u):
    return LIFT * min(1.0, max(0.0, (HIGH - hip(clip, u)) / (HIGH - LOW)))

def offset(segs, t):
    """segs: [(t0, t1, clip, speed, skip, clip_len_s)] of one character, seconds. Root lift (metres at scale 1) at time t."""
    best = 0.0
    for (a, b, clip, speed, skip, ln) in segs:
        if a <= t <= b:
            u = ((t - a) * speed) / ln + skip
            u = (u % 1.0) if clip in LOOPS else u
            best = max(best, lift_at(clip, u))
    return best
