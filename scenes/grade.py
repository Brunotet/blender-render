"""Frame-health metrics and automatic exposure grade (used by autograde.py in CI and by the director when GRADE points at a grade.json).

Metrics are measured on DISPLAY-encoded frames (what the viewer sees, 0..1, Standard view transform), so the thresholds mean what they look like:
  mean      average luma           p5 / p95   shadows / highlights          clip_hi  share of pixels that are white
  clip_lo   share of crushed black  spread     p95 - p5 (flat = no contrast)
Each shot has a time of day; every time of day has an accepted band for `mean`. Night must stay visible but clearly dark, so its band is low.
A shot outside its band gets an exposure correction in stops (damped, clamped). A shot that is blown out / black cannot be saved by exposure alone:
it is reported with a diagnosis and the run hard-fails before any expensive render starts."""
import math

import numpy as np

BANDS = {"day": (0.30, 0.58), "overcast": (0.30, 0.58), "sunrise": (0.20, 0.55), "dusk": (0.16, 0.50), "night": (0.10, 0.36)}
MAX_EV = 2.5
BLOWN_CLIP = 0.30        # more than 30 % pure white = blown out (exposure cannot fix a light sitting in front of the lens)
BLACK_MEAN = 0.035
FLAT_SPREAD = 0.05


def srgb_to_lin(x):
    x = float(min(max(x, 0.0), 1.0))
    return x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4


def luma(rgb):
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


def metrics(rgb):
    """rgb: float array (H, W, >=3) in 0..1 display values."""
    y = luma(np.asarray(rgb, dtype=np.float32))
    p5, p95 = np.percentile(y, [5, 95])
    return dict(mean=float(y.mean()), p5=float(p5), p95=float(p95), spread=float(p95 - p5),
                clip_hi=float((y > 0.96).mean()), clip_lo=float((y < 0.04).mean()))


def band(tod):
    return BANDS.get(tod, BANDS["day"])


def problems(m, tod):
    """Fatal / advisory findings for one frame's metrics."""
    out = []
    if m["clip_hi"] > BLOWN_CLIP or m["mean"] > 0.88:
        out.append(("blown", f"{m['clip_hi'] * 100:.0f}% of the frame is white (mean {m['mean']:.2f})"))
    if m["mean"] < BLACK_MEAN or m["clip_lo"] > 0.92:
        out.append(("black", f"frame is black (mean {m['mean']:.3f})"))
    if m["spread"] < FLAT_SPREAD and not out:
        out.append(("flat", f"no contrast (spread {m['spread']:.3f})"))
    return out


def correction(m, tod):
    """Stops to add so this frame's mean lands in the middle of its time-of-day band (0.0 = already acceptable)."""
    lo, hi = band(tod)
    ok = lo <= m["mean"] <= hi and m["clip_hi"] < 0.12 and m["clip_lo"] < 0.60
    if ok:
        return 0.0
    mid = (lo + hi) / 2
    if m["mean"] > hi or m["clip_hi"] >= 0.12:
        mid = min(mid, m["mean"])                              # too bright / clipped highlights: only ever darken
    cur = max(m["mean"], 0.01)
    ev = math.log2(max(srgb_to_lin(mid), 1e-5) / max(srgb_to_lin(cur), 1e-5))
    if m["clip_hi"] >= 0.12 and ev > -0.3:
        ev = -0.5 * (1 + m["clip_hi"] * 4)                    # clipped highlights: darken even when the mean looks fine
    return max(-MAX_EV, min(MAX_EV, 0.8 * ev))


def read_exposure(sc, ranges):
    """Exposure value (stops) at the start of every shot as currently animated."""
    out = []
    for (f0, _f1) in ranges:
        sc.frame_set(f0)
        out.append(float(sc.view_settings.exposure))
    return out


def key_exposure(sc, ranges, values):
    """Key one constant exposure per shot (start and end frame). Every shot is keyed so ungraded shots do not inherit a neighbour's last key."""
    for (f0, f1), v in zip(ranges, values):
        for f in (f0, f1):
            sc.view_settings.exposure = float(v)
            sc.view_settings.keyframe_insert("exposure", frame=f)
    sc.frame_set(ranges[0][0])


def apply_grade(sc, ranges, deltas):
    """Add per-shot exposure deltas (stops) on top of whatever exposure the scene already animates (time-of-day presets)."""
    if not any(abs(d) > 1e-6 for d in deltas):
        return
    base = read_exposure(sc, ranges)
    key_exposure(sc, ranges, [b + d for b, d in zip(base, deltas)])
