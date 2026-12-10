"""Deterministic procedural terrain (pure numpy, no bpy). One heightfield function shared by
  - story/compile.py   (where can things stand, how high is the ground at x,y, cliff/rim/valley anchor points)
  - scenes/terrain.py  (the Blender mesh) and scenes/director.py (ground-follow, camera clearance, fall paths).
Spec (all optional): {"kind": flat|hills|mountain|valley|cliff_valley, "seed": 7, "size": 700, "res": 560,
  "valley_r": 55, "wall_w": 50, "rim": 70, "cliff_deg": 90, "cliff_w": 28, "roughness": 1.0, "snow": true}
Hard-fails on unknown kind."""
import math
import numpy as np

KINDS = ("flat", "hills", "mountain", "valley", "cliff_valley")
DEFAULTS = dict(kind="hills", seed=7, size=820.0, res=600, valley_r=72.0, wall_w=105.0, rim=62.0,
                cliff_deg=90.0, cliff_w=30.0, roughness=1.0, snow=True, floor_noise=0.7)


def _hash(ix, iy, seed):
    h = (ix.astype(np.int64).astype(np.uint64) * np.uint64(374761393)) ^ \
        (iy.astype(np.int64).astype(np.uint64) * np.uint64(668265263)) ^ np.uint64((seed * 2654435761) % (2 ** 32))
    h = (h ^ (h >> np.uint64(13))) * np.uint64(1274126177)
    h = h ^ (h >> np.uint64(16))
    return (h & np.uint64(0xFFFF)).astype(np.float64) / 65535.0


def vnoise(x, y, seed):
    xi, yi = np.floor(x), np.floor(y)
    xf, yf = x - xi, y - yi
    u, v = xf * xf * (3 - 2 * xf), yf * yf * (3 - 2 * yf)
    a, b = _hash(xi, yi, seed), _hash(xi + 1, yi, seed)
    c, d = _hash(xi, yi + 1, seed), _hash(xi + 1, yi + 1, seed)
    return a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v


def fbm(x, y, seed, octaves=5, gain=0.5):
    """-1..1 smooth fractal noise."""
    tot, amp, norm, f = 0.0, 1.0, 0.0, 1.0
    for o in range(octaves):
        tot = tot + amp * (vnoise(x * f, y * f, seed + o * 17) * 2 - 1)
        norm += amp; amp *= gain; f *= 2.0
    return tot / norm


def ridged(x, y, seed, octaves=5):
    """0..1 ridged multifractal (sharp crests, rock-like)."""
    tot, amp, norm, f = 0.0, 1.0, 0.0, 1.0
    for o in range(octaves):
        n = 1.0 - np.abs(vnoise(x * f, y * f, seed + o * 31) * 2 - 1)
        tot = tot + amp * n * n
        norm += amp; amp *= 0.5; f *= 2.0
    return tot / norm


def smoothstep(a, b, x):
    t = np.clip((x - a) / np.maximum(b - a, 1e-9), 0.0, 1.0)
    return t * t * (3 - 2 * t)


class Terrain:
    def __init__(self, spec=None):
        s = dict(DEFAULTS); s.update(spec or {})
        if s["kind"] not in KINDS:
            raise ValueError(f"terrain kind {s['kind']!r} unknown (have {KINDS})")
        self.s = s
        self.size, self.seed, self.kind = float(s["size"]), int(s["seed"]), s["kind"]
        self.cliff = math.radians(s["cliff_deg"])

    # ---- height -----------------------------------------------------------------------------------------------
    def h(self, x, y):
        x = np.asarray(x, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
        s, k, sd, R = self.s, self.kind, self.seed, self.s["roughness"]
        if k == "flat":
            z = 0.15 * fbm(x / 30, y / 30, sd, 3)
        elif k == "hills":
            z = R * (7.0 * fbm(x / 70, y / 70, sd, 4) + 1.6 * fbm(x / 14, y / 14, sd + 5, 3))
        elif k == "mountain":
            z = 0.0
            for i, (cx, cy, hh, rr) in enumerate(self._peaks()):
                d2 = ((x - cx) ** 2 + (y - cy) ** 2) / (rr * rr)
                z = np.maximum(z, hh * np.exp(-d2 ** 0.85))
            z = z * (0.75 + 0.5 * ridged(x / 60, y / 60, sd, 5)) + R * 3.0 * fbm(x / 25, y / 25, sd + 3, 4)
        else:                                                                    # valley / cliff_valley
            r = np.hypot(x, y); th = np.arctan2(y, x)
            R0, W, H = s["valley_r"], s["wall_w"], s["rim"]
            hang = H * (0.8 + 0.45 * fbm(np.cos(th) * 1.7 + 3, np.sin(th) * 1.7 + 3, sd + 11, 3))
            wall = np.full_like(r, W) if np.ndim(r) else W
            cl = None
            if k == "cliff_valley":                                              # one steep sector: the cliff
                dth = np.abs(((th - self.cliff + np.pi) % (2 * np.pi)) - np.pi)
                cw = s["cliff_w"] / max(R0 + W * 0.5, 1.0)
                cl = 1.0 - smoothstep(cw * 0.55, cw * 1.6, dth)
                wall = W * (1.0 - 0.80 * cl)
                hang = hang * (1.0 + 0.35 * cl)
            t = np.clip((r - R0) / np.maximum(wall, 1.0), 0.0, 1.0)
            prof = t * t * (3 - 2 * t)
            if cl is not None:                                                   # cliff sector: steep face with ledges
                kk = 6.0
                terr = (np.floor(prof * kk) + smoothstep(0.35, 0.65, (prof * kk) % 1.0)) / kk
                prof = prof * (1 - 0.7 * cl) + terr * 0.7 * cl
                prof = np.where(t >= 1.0, 1.0, prof)
            z = hang * prof
            rock = ridged(x / 26, y / 26, sd + 2, 5) * (H * 0.20) * smoothstep(0.05, 0.5, t) * R
            outer = np.maximum(r - (R0 + wall), 0.0)
            ringw = smoothstep(R0 + wall + 30, R0 + wall + 190, r)
            peaks = ringw * H * (0.7 + 1.5 * ridged(x / 75, y / 75, sd + 9, 5)) * R
            z = z + rock * (1 if cl is None else (1 - 0.75 * cl)) + outer * 0.10 * (1 + 0.5 * fbm(x / 80, y / 80, sd + 7, 3)) + peaks
            z = z + R * 2.2 * fbm(x / 60, y / 60, sd + 21, 4) * smoothstep(0.0, 1.0, t)
            floor = s["floor_noise"] * (fbm(x / 18, y / 18, sd + 4, 3) + 0.4 * fbm(x / 5, y / 5, sd + 6, 2))
            z = z + floor * (1 - smoothstep(0.0, 0.5, t))
            # skirt: gently fall away at the very edge of the mesh so the HDRI horizon is never cut by a hard wall
            edge = smoothstep(self.size * 0.40, self.size * 0.5, np.maximum(np.abs(x), np.abs(y)))
            z = z - edge * (H * 1.1)
        return z if np.ndim(z) else float(z)

    def _peaks(self):
        rng = np.random.default_rng(self.seed)
        pk = [(0.0, 0.0, 120.0 * self.s["roughness"], 140.0)]
        for i in range(6):
            a = rng.uniform(0, 2 * math.pi); d = rng.uniform(90, 230)
            pk.append((d * math.cos(a), d * math.sin(a), rng.uniform(55, 110), rng.uniform(60, 120)))
        return pk

    # ---- queries ----------------------------------------------------------------------------------------------
    def slope(self, x, y, e=1.0):
        gx = (self.h(x + e, y) - self.h(x - e, y)) / (2 * e)
        gy = (self.h(x, y + e) - self.h(x, y - e)) / (2 * e)
        return float(np.hypot(gx, gy)) if np.ndim(gx) == 0 else np.hypot(gx, gy)

    def polar(self, deg, r):
        a = math.radians(deg)
        x, y = r * math.cos(a), r * math.sin(a)
        return (x, y, float(self.h(x, y)))

    def anchors(self):
        """Named, terrain-derived places the story compiler may use (all (x,y,z))."""
        s = self.s; out = {"center": (0.0, 0.0, float(self.h(0.0, 0.0)))}
        if self.kind in ("valley", "cliff_valley"):
            R0, W = s["valley_r"], s["wall_w"]
            cd = s["cliff_deg"] if self.kind == "cliff_valley" else 90.0
            wall = W * (0.2 if self.kind == "cliff_valley" else 1.0)
            out["valley_floor"] = out["center"]
            out["cliff_foot"] = self.polar(cd, R0 - 6.0)
            out["cliff_landing"] = self.polar(cd, R0 - 2.0)
            out["cliff_top"] = self.polar(cd, R0 + wall + 4.0)
            out["cliff_approach"] = self.polar(cd, R0 + wall + 26.0)
            out["rim_far"] = self.polar(cd + 180.0, R0 + W + 6.0)
            out["exit_slope_base"] = self.polar(cd + 180.0, R0 + 4.0)
            out["exit_slope_top"] = self.polar(cd + 180.0, R0 + W + 2.0)
        return out

    def line_clear(self, p, q, clearance=0.3, n=28):
        """True if the straight segment p->q stays above the ground (camera line-of-sight check)."""
        for i in range(1, n):
            u = i / n
            x, y, z = [p[k] + (q[k] - p[k]) * u for k in range(3)]
            if float(self.h(x, y)) + clearance > z:
                return False
        return True

    def spec(self):
        return dict(self.s)
