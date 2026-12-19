"""Original sound synthesis (no samples, no attribution needed): footsteps, impacts, falls, wind, birds, crickets, music, reverb.
Every filter is a proper Butterworth section (a one-pole 'lowpass' on white noise leaks a constant hiss up to 16 kHz - that was the
'shh' in the first renders). Ambience has NO energy above ~500 Hz except tonal birds/crickets, so there is no broadband hiss to hear.
Pure numpy + scipy, deterministic for a given seed()."""
import math
import numpy as np
import deps

deps.need("scipy")
from scipy import signal          # noqa: E402

SR = 44100
_rng = np.random.default_rng(7)


def seed(n):
    global _rng
    _rng = np.random.default_rng(n)


def noise(n):
    return _rng.standard_normal(n).astype(np.float32)


def _sos(kind, fc, order):
    return signal.butter(order, fc, btype=kind, fs=SR, output="sos")


def lp(x, fc, order=4):
    return signal.sosfilt(_sos("lowpass", fc, order), x).astype(np.float32)


def hp(x, fc, order=2):
    return signal.sosfilt(_sos("highpass", fc, order), x).astype(np.float32)


def bp(x, lo, hi, order=2):
    return signal.sosfilt(_sos("bandpass", (lo, hi), order), x).astype(np.float32)


def ex(n, attack, tau):
    """Attack ramp x exponential decay envelope."""
    t = np.arange(n) / SR
    return (np.minimum(t / max(attack, 1e-4), 1.0) * np.exp(-t / tau)).astype(np.float32)


def norm(x, peak=1.0):
    m = float(np.abs(x).max())
    return (x * (peak / m)).astype(np.float32) if m > 0 else x.astype(np.float32)


def db(x):
    return 10 ** (x / 20.0)


def rnorm(x, target_db):
    """Scale to a given rms level (dBFS)."""
    r = float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) + 1e-12
    return (x * (db(target_db) / r)).astype(np.float32)


def rms_db(x):
    return 20 * math.log10(float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) + 1e-12)


def smooth_curve(points, n, fade):
    """Per-sample 0..1 curve from [(t0, t1, value)] spans, with Hann-smoothed edges (`fade` s)."""
    c = np.zeros(n, np.float32)
    for a, b, v in points:
        c[int(a * SR):min(int(b * SR), n)] = v
    k = max(int(fade * SR) | 1, 3)
    w = np.hanning(k)
    return signal.fftconvolve(c, w / w.sum(), mode="same").astype(np.float32)


# ------------------------------------------------------------------------------------------------------------ footsteps
# body f: heel thump cut-off (Hz); tex: texture band (Hz); tg: texture level; td: texture decay (s); grit: gravel clicks 0..1
SURFACES = {
    "grass":  dict(f=105, tex=(500, 2600), tg=0.26, td=0.055, grit=0.0),
    "dirt":   dict(f=125, tex=(700, 3400), tg=0.34, td=0.050, grit=0.15),
    "gravel": dict(f=150, tex=(1200, 5500), tg=0.45, td=0.075, grit=1.0),
    "stone":  dict(f=165, tex=(1400, 5200), tg=0.40, td=0.030, grit=0.0),
    "wood":   dict(f=190, tex=(350, 1900), tg=0.22, td=0.045, grit=0.0),
    "sand":   dict(f=85, tex=(400, 1900), tg=0.24, td=0.060, grit=0.0),
    "snow":   dict(f=75, tex=(900, 4200), tg=0.30, td=0.090, grit=0.0),
}


def footstep(surface="grass", weight=1.0, run=False):
    """One footfall: soft heel thump (noise + falling sub), a contact tick, heel-then-toe surface texture, faint cloth. Every call is
    different (pitch, level, timing, texture) so a walk never sounds like one sample repeated. Peak <= 1."""
    s = SURFACES.get(surface, SURFACES["grass"])
    r = _rng
    n = int(SR * 0.42)
    t = np.arange(n) / SR
    pitch = r.uniform(0.9, 1.12)
    body = norm(lp(noise(n), s["f"] * 1.7 * pitch, 2) * ex(n, 0.004, 0.045 if run else 0.06))
    sub = np.sin(2 * np.pi * (62 * pitch) * t * (1 - 0.14 * np.minimum(t / 0.08, 1))) * ex(n, 0.003, 0.05)
    x = body * 0.9 + sub * 0.34 * weight
    tick = norm(bp(noise(n), 1600, 4200, 2) * ex(n, 0.0008, 0.006))
    x += tick * 0.10 * weight
    toe = int(SR * r.uniform(0.07, 0.11) * (0.8 if run else 1.0))
    for off, amp in ((0, 1.0), (toe, 0.55)):
        seg = norm(bp(noise(n - off), s["tex"][0], s["tex"][1], 2) * ex(n - off, 0.006, s["td"]))
        x[off:] += seg * amp * s["tg"] * 1.5
    if s["grit"] > 0:
        for _ in range(int(s["grit"] * r.integers(12, 26))):
            p = int(r.uniform(0.0, 0.16) * SR)
            L = int(0.0025 * SR)
            click = bp(noise(L + 128), 2200, 7000, 2)[64:64 + L] * np.hanning(L) * r.uniform(0.08, 0.35)
            x[p:p + L] += click
    cloth = norm(bp(noise(n), 900, 3200, 2) * np.hanning(n) ** 2) * 0.05
    x += cloth
    return norm(lp(x, 9000, 2) * (0.85 + 0.15 * weight))


# ----------------------------------------------------------------------------------------------------- impacts and swishes
def impact(heavy=1.0):
    """Body/ground thud: falling sub + low noise + a soft mid slap. No pure-sine 'boop'."""
    n = int(SR * 0.55)
    t = np.arange(n) / SR
    sub = np.sin(2 * np.pi * (90 - 45 * np.minimum(t / 0.15, 1)) * t) * ex(n, 0.002, 0.12)
    low = norm(lp(noise(n), 320, 2) * ex(n, 0.002, 0.08))
    slap = norm(bp(noise(n), 450, 2400, 2) * ex(n, 0.001, 0.022))
    return norm(sub * 0.9 + low * 0.7 + slap * 0.35) * heavy


def swish(vol=1.0):
    """Air/cloth swish rising into a hit (0.2 s)."""
    n = int(SR * 0.2)
    t = np.arange(n) / SR
    k = t / t[-1]
    lo = bp(noise(n), 350, 1500, 2) * (1 - k) ** 0.5
    hi = bp(noise(n), 1200, 4200, 2) * k ** 1.2
    return norm((lo + hi) * np.sin(math.pi * k) ** 2) * 0.5 * vol


def whoosh(dur=0.5, vol=1.0):
    n = int(SR * dur)
    k = np.arange(n) / n
    return norm(bp(noise(n), 250, 2200, 2) * np.sin(math.pi * k) ** 2) * 0.4 * vol


def fall(dur):
    """Wind rush that deepens then brightens as speed builds, then a heavy landing (thud + dust). Length dur + 0.7 s."""
    n = int(SR * dur)
    k = np.linspace(0, 1, n, dtype=np.float32)
    a, b, c = bp(noise(n), 120, 520, 2), bp(noise(n), 350, 1400, 2), bp(noise(n), 800, 3200, 2)
    rush = a * np.clip(1.4 - 2 * k, 0, 1) + b * np.clip(1 - np.abs(2 * k - 1), 0, 1) + c * np.clip(2 * k - 0.6, 0, 1)
    rush = norm(rush) * (0.08 + 0.92 * k ** 1.7) * 0.5
    land = int(SR * 0.9)
    thud = impact(1.0)
    thud = np.concatenate([thud, np.zeros(land - len(thud), np.float32)]) if len(thud) < land else thud[:land]
    dust = norm(bp(noise(land), 180, 1400, 2) * ex(land, 0.004, 0.22)) * 0.35
    out = np.concatenate([rush, np.zeros(land, np.float32)])
    out[n:n + land] += thud * 1.0 + dust
    return norm(out)


def engine(dur, speed):
    n = int(SR * dur)
    t = np.arange(n) / SR
    f = 52 + 22 * speed
    x = sum(np.sin(2 * math.pi * f * h * t + h) / h for h in (1, 2, 3, 4, 5)) * (0.65 + 0.35 * np.sin(2 * math.pi * 9 * t))
    return (norm(x) * 0.5 + norm(lp(noise(n), 300, 2)) * 0.3).astype(np.float32)


def water(dur):
    n = int(SR * dur)
    return norm(bp(noise(n), 200, 1200, 2) * (0.6 + 0.4 * np.sin(2 * math.pi * 0.7 * np.arange(n) / SR))) * 0.4


# ------------------------------------------------------------------------------------------------------------ ambience beds
def _slow(n, rate_hz, lo=0.0, hi=1.0):
    """Smooth random curve (0..1) varying at about rate_hz."""
    m = int(n / SR * 40) + 4
    s = signal.sosfilt(signal.butter(1, rate_hz, fs=40, output="sos"), _rng.standard_normal(m))
    s = (s - s.min()) / max(float(np.ptp(s)), 1e-9)
    return (lo + (hi - lo) * np.interp(np.linspace(0, m - 1, n), np.arange(m), s)).astype(np.float32)


def wind(n):
    """Low gusty air: 50-340 Hz only (nothing above that), slowly breathing."""
    x = norm(hp(lp(noise(n), 340, 4), 50, 2))
    return x * (0.25 + 0.75 * _slow(n, 0.22) ** 1.5)


def _chirp(f0, f1, dur, vib=0.0):
    t = np.arange(int(SR * dur)) / SR
    ph = 2 * np.pi * (f0 * t + (f1 - f0) * t ** 2 / (2 * dur) + vib * 30 * np.sin(2 * np.pi * 28 * t) / (2 * np.pi * 28))
    return (np.sin(ph) + 0.18 * np.sin(2 * ph)) * np.sin(np.pi * t / dur) ** 2


def birds(n):
    """Sparse soft songbird phrases (tonal chirps), stereo (2, n). Original synthesis."""
    out = np.zeros((2, n), np.float32)
    t = float(_rng.uniform(0.5, 3.0))
    while t < n / SR - 1:
        base = float(_rng.uniform(2600, 4600))
        up = _rng.random() < 0.5
        ph = []
        for _ in range(int(_rng.integers(3, 7))):
            d = float(_rng.uniform(0.06, 0.15))
            f0 = base * float(_rng.uniform(0.85, 1.15))
            ph.append(np.concatenate([_chirp(f0, f0 * (1.25 if up else 0.8), d, 0.2 * _rng.random()), np.zeros(int(SR * _rng.uniform(0.04, 0.09)))]))
        x = (np.concatenate(ph) * float(_rng.uniform(0.35, 1.0))).astype(np.float32)
        p = float(_rng.uniform(0.15, 0.85))
        i = int(t * SR)
        seg = x[:n - i]
        out[0, i:i + len(seg)] += seg * math.cos(p * math.pi / 2)
        out[1, i:i + len(seg)] += seg * math.sin(p * math.pi / 2)
        t += len(x) / SR + float(_rng.uniform(3.5, 11.0))
    return out


def crickets(n):
    """Night insects: a few detuned, pulsed tonal voices (2, n). Tonal, never broadband."""
    t = np.arange(n) / SR
    out = np.zeros((2, n), np.float32)
    for i in range(4):
        f = float(_rng.uniform(4300, 5100))
        rate = float(_rng.uniform(26, 34))
        burst = float(_rng.uniform(1.6, 2.6))
        gate = (np.sin(2 * np.pi * rate * t + _rng.uniform(0, 6)) > 0.15) * (np.sin(2 * np.pi * burst * t + _rng.uniform(0, 6)) > 0.35)
        g = lp(gate.astype(np.float32), 400, 2)
        v = (np.sin(2 * np.pi * f * t) * g).astype(np.float32)
        p = (i + 0.5) / 4
        out[0] += v * math.cos(p * math.pi / 2)
        out[1] += v * math.sin(p * math.pi / 2)
    return out


def bed(n, spans, wind_db=-43.0):
    """Continuous ambience (2, n) for the whole film. spans = [(t0, t1, 'day'|'night')]; layers cross-fade over 2 s, nothing restarts
    at shot cuts. Levels (dBFS rms): wind -43, birds peak ~ -42, crickets -50."""
    w = rnorm(wind(n), wind_db)
    out = np.stack([w, np.roll(w, 2311)])
    day = smooth_curve([(a, b, 1.0) for a, b, k in spans if k != "night"], n, 2.0)
    night = smooth_curve([(a, b, 1.0) for a, b, k in spans if k == "night"], n, 2.0)
    if day.any():
        out += norm(birds(n)) * day * db(-38.0)
    if night.any():
        out += norm(crickets(n)) * night * db(-34.0)
    return out.astype(np.float32)


# ------------------------------------------------------------------------------------------------------------------ reverb
def impulse(rt60=1.3, predelay=0.012, damp=6500, seed_=0):
    r = np.random.default_rng(1000 + seed_)
    n = int(SR * rt60 * 1.1)
    t = np.arange(n) / SR
    tail = lp(r.standard_normal(n).astype(np.float32), damp, 2) * np.exp(-6.91 * t / rt60)
    tail += lp(r.standard_normal(n).astype(np.float32), 900, 2) * np.exp(-6.91 * t / (rt60 * 1.4)) * 0.6
    for _ in range(14):
        i = int(r.uniform(0.004, 0.08) * SR)
        tail[i] += r.uniform(-1, 1) * 2.5 * math.exp(-i / SR / 0.05)
    ir = np.concatenate([np.zeros(int(predelay * SR), np.float32), tail])
    return (ir / math.sqrt(float(np.sum(ir.astype(np.float64) ** 2)))).astype(np.float32)


def reverb(x, rt60=1.3, wet=0.15, damp=6500):
    """Mono -> stereo room: dry + wet (two decorrelated impulse responses). Returns (2, len(x))."""
    n = len(x)
    out = np.zeros((2, n), np.float32)
    for c in range(2):
        ir = impulse(rt60, 0.010 + 0.004 * c, damp, c)
        out[c] = (1 - wet) * x + wet * signal.fftconvolve(x, ir)[:n].astype(np.float32)
    return out


# ------------------------------------------------------------------------------------------------------------------- music
CHORDS = [(110.00, (220.00, 261.63, 329.63)), (87.31, (174.61, 220.00, 261.63)),
          (130.81, (196.00, 261.63, 329.63)), (98.00, (196.00, 246.94, 293.66))]      # Am F C G
PENTA = [220.0, 261.63, 293.66, 329.63, 392.0, 440.0, 523.25, 587.33, 659.25]        # A minor pentatonic


def _pad(f, dur):
    n = int(SR * (dur + 2.4))
    t = np.arange(n) / SR
    x = np.zeros(n, np.float32)
    for cents in (-5, 5):
        fc = f * 2 ** (cents / 1200)
        ph = _rng.uniform(0, 6.28)
        for h, a in enumerate((1.0, 0.45, 0.22, 0.10, 0.05), 1):
            x += (a * np.sin(2 * np.pi * fc * h * t + ph * h)).astype(np.float32)
    env = np.minimum(t / 1.8, 1) * np.minimum((dur + 2.4 - t) / 2.2, 1).clip(0)
    return x * np.sin(np.pi / 2 * env) ** 2 * 0.2


def _bell(f, vel):
    n = int(SR * 4.0)
    t = np.arange(n) / SR
    x = np.zeros(n, np.float32)
    for h, a in enumerate((1.0, 0.42, 0.2, 0.09), 1):
        x += (a * np.sin(2 * np.pi * f * h * (1 + 0.0004 * h * h) * t) * np.exp(-t / (1.5 / (1 + 0.6 * (h - 1))))).astype(np.float32)
    return x * np.minimum(t / 0.004, 1) * vel * 0.5


def music(total, bpm=60):
    """Calm original underscore (2, n): slow detuned pads on Am-F-C-G (8 s per chord), a soft sub, sparse bell notes. Roughly -32 dBFS rms."""
    n = int(SR * total)
    out = np.zeros((2, n), np.float32)
    bar = 8.0
    for b in range(int(total / bar) + 1):
        root, notes = CHORDS[b % 4]
        s = int(b * bar * SR)
        if s >= n:
            break
        voices = [_pad(f, bar) for f in notes] + [_pad(root, bar) * 0.9]
        for i, v in enumerate(voices):
            m = min(len(v), n - s)
            p = (i + 0.7) / (len(voices) + 0.4)
            out[0, s:s + m] += v[:m] * math.cos(p * math.pi / 2)
            out[1, s:s + m] += v[:m] * math.sin(p * math.pi / 2)
    beat = 60.0 / bpm
    t = 2.0
    while t < total - 3:
        f = float(_rng.choice(PENTA))
        v = _bell(f, float(_rng.uniform(0.25, 0.8)))
        i = int(t * SR)
        p = float(_rng.uniform(0.25, 0.75))
        m = min(len(v), n - i)
        out[0, i:i + m] += v[:m] * math.cos(p * math.pi / 2)
        out[1, i:i + m] += v[:m] * math.sin(p * math.pi / 2)
        t += beat * float(_rng.choice([2, 3, 3, 4, 5]))
    fade = np.minimum(np.arange(n) / (3 * SR), 1) * np.minimum((n - np.arange(n)) / (3 * SR), 1)
    out *= fade
    wet = np.stack([reverb(out[0], 2.4, 0.35, 5000)[0], reverb(out[1], 2.4, 0.35, 5000)[1]])
    return rnorm(wet, -32.0)
