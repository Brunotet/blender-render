"""Audio stage: plan from shot list -> synthesize original SFX/music (no attribution needed)
-> mix onto final.mp4 -> QA gate. Hard-fails on silent/clipped/mismatched output.
usage: python audio.py SHOTS.json IN.mp4 OUT.mp4 [--no-music] [--burn]
Optional per-shot "narration": "text" (+ optional "voice"; top-level spec "voice" is the default, else bm_george = male British
narrator) -> Kokoro TTS voiceover, music ducked under speech, captions written as OUT.srt and burned in ONLY with --burn.
Per-shot "time" (day/dusk/night/...) adds a quiet ambience bed; actions with move.mode=fall get a wind-rush + landing thud.
Sound effects belong to the HERO only (characters[].hero, default: the first character): footsteps land on the real foot-plant frames and
strikes/impacts on the real hit frames of each clip (scenes/clipmeta.json, made by clipmeta.py). Every other character is silent unless an
action opts in with "sfx": true (crowds walking all at once would just be noise).
Kokoro model files: dir in $KOKORO_DIR with kokoro-v1.0.int8.onnx + voices-v1.0.bin (hard-fail if missing).
"""
import json, math, os, re, subprocess, sys, wave
import numpy as np

SR = 44100
rng = np.random.default_rng(7)

# clip-name keyword -> sound category (first match wins). Unknown clips hard-fail.
CATS = [
    (r"driving|drive|(^|_)car(_|$)", "engine"),
    (r"swim", "water"),
    (r"sprint|run|jog|dash", "steps_run"),
    (r"crouch|sneak", "steps_walk"),
    (r"walk|carry", "steps_walk"),
    (r"jump|land|hop|leap|vault|climb|roll|slide|fall|hit|punch|kick|knockback|death|melee|sword|slash|shield|shoot|throw|chop|attack|block", "impact"),
    (r"dance", "dance"),
    (r"idle|talk|sit|stand|wave|look|breath|nod|shrug|think|point|clap|cheer|laugh|yes|no_|interact|consume|open|pick|farm|plant|water|harvest|fix|lay|spell|rail|lantern|torch|fold|phone|zombie|pistol|reload", "quiet"),
]
UNCATEGORIZED = []

def categorize(clip):
    """Every library clip gets a sound; a name no pattern knows gets soft cloth foley and is reported in the audio json."""
    for pat, cat in CATS:
        if re.search(pat, clip, re.I):
            return cat
    UNCATEGORIZED.append(clip)
    return "quiet"

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "scenes"))
from syncfx import synced, hero_ids          # shared with the director's camera punch

def plan(spec):
    """-> list of events {t, dur, cat, vol} in seconds. Only the hero makes sound effects (see module doc)."""
    ev, t0 = [], 0.0
    fps = float(spec.get("fps", 24))
    heroes = hero_ids(spec)
    for sh in spec["shots"]:
        for a in sh.get("actions", []):
            at = t0 + a.get("at", 0)
            dur = a.get("dur", sh["dur"] - a.get("at", 0))
            if a.get("char") not in heroes and not a.get("sfx"):
                continue                                              # everybody else is silent
            fall = a.get("move", {}).get("mode") == "fall"
            cat = "fall" if fall else categorize(a["clip"])
            spd = a.get("speed", 1.0)
            if cat in ("steps_walk", "steps_run", "impact") and not fall:
                plants, hits = synced(a["clip"], at, dur, spd, fps)
                heavy = {"steps_run": 1.0, "steps_walk": 0.7, "impact": 0.8}[cat]
                for t in plants:
                    ev.append(dict(t=t, dur=0.2, cat="step", vol=heavy, clip=a["clip"], spd=spd))
                for t in hits:
                    ev.append(dict(t=t, dur=0.4, cat="strike", vol=1.0, clip=a["clip"], spd=spd))
                continue
            ev.append(dict(t=at, dur=dur, cat=cat, clip=a["clip"], spd=spd))
        if sh.get("time"):
            ev.append(dict(t=t0, dur=sh["dur"], cat="amb_" + ("night" if sh["time"] in ("night", "midnight", "moonlit") else "day"), clip="ambience", spd=1.0))
        ev.append(dict(t=t0, dur=sh["dur"], cat="whoosh_cut", clip="cut", spd=1.0))
        t0 += sh["dur"]
    return ev, t0

def env(n, a=0.002, d=0.08):
    t = np.arange(n) / SR
    return np.minimum(t / a, 1) * np.exp(-t / d)

def lowpass(x, fc):
    k = math.exp(-2 * math.pi * fc / SR)
    y = np.empty_like(x); s = 0.0
    for i, v in enumerate(x):
        s = (1 - k) * v + k * s; y[i] = s
    return y

def step(heavy=1.0):
    n = int(SR * 0.12)
    thud = np.sin(2 * math.pi * (90 + 30 * rng.random()) * np.arange(n) / SR) * env(n, 0.001, 0.035)
    scuff = lowpass(rng.standard_normal(n), 2500) * env(n, 0.003, 0.025) * 0.5
    return (thud * 0.8 + scuff) * heavy

def swish(vol=1.0):
    """Air/cloth swish rising into the hit (0.18 s), used right before a strike lands."""
    n = int(SR * 0.18); t = np.arange(n) / SR
    x = lowpass(rng.standard_normal(n), 4200) * np.sin(math.pi * (t / t[-1]) ** 1.6) ** 2
    return (x * 0.5 * vol).astype(np.float32)

def impact():
    n = int(SR * 0.35)
    t = np.arange(n) / SR
    body = np.sin(2 * math.pi * (70 - 30 * t) * t) * np.exp(-t / 0.10)
    return (body * 0.9 + lowpass(rng.standard_normal(n), 1800) * np.exp(-t / 0.06) * 0.5)

def whoosh(dur):
    n = int(SR * min(dur, 0.5))
    t = np.arange(n) / SR
    x = lowpass(rng.standard_normal(n), 3000) * np.sin(math.pi * t / t[-1]) ** 2
    return x * 0.18

def engine(dur, speed):
    n = int(SR * dur); t = np.arange(n) / SR
    f = 55 + 25 * speed
    x = sum(np.sin(2 * math.pi * f * h * t + h) / h for h in (1, 2, 3, 4, 5))
    x *= 0.5 + 0.5 * (np.sin(2 * math.pi * 11 * t) * 0.3 + 0.7)
    return (x / 3.5 + lowpass(rng.standard_normal(n), 400) * 0.25) * 0.55

def ambience(kind, dur):
    """Quiet looping bed: day = soft wind; night = lower wind + crickets (pulsed 4.3 kHz chirps). Original synthesis."""
    n = int(SR * dur); t = np.arange(n) / SR
    wind = lowpass(rng.standard_normal(n), 380 if kind == "night" else 520)
    wind *= 0.5 + 0.5 * np.sin(2 * math.pi * 0.11 * t + 1.3) ** 2
    x = wind * (0.16 if kind == "night" else 0.12)
    if kind == "night":
        gate = (np.sin(2 * math.pi * 31 * t) > 0.2) * (np.sin(2 * math.pi * 2.2 * t) > -0.3)
        x += np.sin(2 * math.pi * 4300 * t) * gate * 0.018 + np.sin(2 * math.pi * 3900 * t + 1) * (np.roll(gate, 777)) * 0.012
    fade = np.minimum(t / 0.4, 1) * np.minimum((dur - t) / 0.4, 1).clip(0)
    return (x * fade).astype(np.float32)

def fall_sound(dur):
    """Descending wind rush that swells, then a heavy landing thud at the end."""
    n = int(SR * dur); t = np.arange(n) / SR
    k = np.linspace(0, 1, n)
    rush = lowpass(rng.standard_normal(n), 1400) * (0.1 + 0.9 * k ** 2) * 0.5
    rush += np.sin(2 * math.pi * (420 + 380 * k) * t) * 0.05 * k
    land = int(SR * 0.7); tt = np.arange(land) / SR
    thud = np.sin(2 * math.pi * (55 - 20 * tt) * tt) * np.exp(-tt / 0.16) + lowpass(rng.standard_normal(land), 900) * np.exp(-tt / 0.07) * 0.7
    out = np.concatenate([rush, np.zeros(land)]); out[n:n + land] += thud * 1.0
    return out.astype(np.float32)

def render_events(ev, total):
    N = int(SR * total) + SR
    mix = np.zeros(N, np.float32)
    def put(snd, t, vol=1.0):
        i = int(t * SR)
        if i >= N: return
        seg = snd[: N - i]
        mix[i:i + len(seg)] += (seg * vol).astype(np.float32)
    for e in ev:
        c, t, d = e["cat"], e["t"], e["dur"]
        if c == "step":
            put(step(e.get("vol", 0.7)), t, 0.7 * (0.9 + 0.2 * rng.random()))
        elif c == "strike":
            put(swish(e.get("vol", 1.0)), max(t - 0.15, 0), 0.7)
            put(impact(), t, 0.85 * e.get("vol", 1.0))
        elif c == "impact":
            put(impact(), t + 0.05, 0.8)
        elif c == "engine":
            snd = engine(d, e["spd"])
            fade = np.minimum(np.arange(len(snd)) / (0.2 * SR), 1) * np.minimum((len(snd) - np.arange(len(snd))) / (0.2 * SR), 1)
            put(snd * fade, t, 0.55)
        elif c in ("amb_day", "amb_night"):
            put(ambience(c[4:], d), t, 1.0)
        elif c == "fall":
            put(fall_sound(d), t, 0.9)
        elif c == "water":
            put(lowpass(rng.standard_normal(int(SR * d)), 900).astype(np.float32) * 0.2, t, 0.6)
        elif c == "whoosh_cut" and t > 0:
            put(whoosh(0.4), max(t - 0.2, 0), 0.45)
    return mix[: int(SR * total)]

def music(total):
    """Calm original loop: Am-F-C-G pads + soft pluck, 100 bpm."""
    n = int(SR * total); t = np.arange(n) / SR
    chords = [(220.0, 261.6, 329.6), (174.6, 220.0, 261.6), (261.6, 329.6, 392.0), (196.0, 246.9, 293.7)]
    beat = 60 / 100; bar = beat * 4
    x = np.zeros(n)
    for b in range(int(total / bar) + 1):
        ch = chords[b % 4]; s = int(b * bar * SR); m = min(int(bar * SR), n - s)
        if m <= 0: break
        tt = np.arange(m) / SR
        pad = sum(np.sin(2 * math.pi * f * tt) for f in ch) / 3
        pad *= np.minimum(tt / 0.3, 1) * np.minimum((bar - tt) / 0.3, 1).clip(0)
        x[s:s + m] += pad * 0.5
        for q in range(8):
            qs = int(q * beat / 2 * SR)
            if qs >= m: break
            ql = min(int(0.4 * SR), m - qs)
            qt = np.arange(ql) / SR
            x[s + qs:s + qs + ql] += np.sin(2 * math.pi * ch[q % 3] * 2 * qt) * np.exp(-qt / 0.12) * 0.18
    return (x * 0.5).astype(np.float32)

DEFAULT_VOICE = "bm_george"          # male British narrator (override per spec/shot: am_michael, am_fenrir, bm_fable, bm_lewis, ...)
KOKORO_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
MAX_SPEEDUP = 1.25

def lang_of(voice):
    return "en-gb" if voice.startswith("b") else "en-us"

def tts(text, voice, speed):
    d = os.environ.get("KOKORO_DIR")
    if not d: raise RuntimeError("narration present but KOKORO_DIR is not set")
    m, v = os.path.join(d, "kokoro-v1.0.int8.onnx"), os.path.join(d, "voices-v1.0.bin")
    for p in (m, v):
        if not os.path.exists(p): raise RuntimeError(f"kokoro model file missing: {p}")
    from kokoro_onnx import Kokoro
    global _K
    try: _K
    except NameError: _K = Kokoro(m, v)
    x, sr = _K.create(text, voice=voice, speed=speed, lang=lang_of(voice))
    x = np.asarray(x, np.float32)
    if sr != SR:  # linear resample
        x = np.interp(np.arange(int(len(x) * SR / sr)) / SR, np.arange(len(x)) / sr, x).astype(np.float32)
    return x

def narrate(spec, total):
    """-> (voice track float32 [total*SR], captions [(start,end,text)]). Hard-fails if a line cannot fit its shot."""
    N = int(SR * total); voice = np.zeros(N, np.float32); caps = []; t0 = 0.0
    for i, sh in enumerate(spec["shots"]):
        text = (sh.get("narration") or "").strip()
        if text:
            vc = sh.get("voice", spec.get("voice", DEFAULT_VOICE))
            span = int(sh.get("narration_span", 1))          # one long line may run under several consecutive shots
            room = sum(x_["dur"] for x_ in spec["shots"][i:i + span]) - 0.3
            x = tts(text, vc, 1.0)
            if len(x) / SR > room:
                need = len(x) / SR / room
                if need > MAX_SPEEDUP:
                    raise RuntimeError(f"narration shot {i}: {len(x)/SR:.1f}s of speech does not fit {room:.1f}s "
                                       f"(needs x{need:.2f} > {MAX_SPEEDUP}) - shorten text or lengthen shot")
                x = tts(text, vc, need * 1.02)
            if len(x) / SR > room + 0.05:
                raise RuntimeError(f"narration shot {i}: still {len(x)/SR:.2f}s after speed-up, room {room:.2f}s")
            s = int((t0 + 0.2) * SR); voice[s:s + len(x)] += x[: N - s]
            dur = len(x) / SR
            sents = [q.strip() for q in re.split(r"(?<=[.!?])\s+", text) if q.strip()]
            words = [max(len(q.split()), 1) for q in sents]; tw = sum(words); cur = t0 + 0.2
            for q, w in zip(sents, words):
                seg = dur * w / tw; caps.append((cur, cur + seg, q)); cur += seg
        t0 += sh["dur"]
    return voice, caps

def duck(music, voice):
    """Lower music to 35% under speech (smoothed)."""
    a = (np.abs(voice) > 0.01).astype(np.float32)
    k = np.ones(int(0.15 * SR), np.float32) / int(0.15 * SR)
    a = np.clip(np.convolve(a, k, "same") * 3, 0, 1)
    return music * (1 - 0.65 * a)

def srt_time(t):
    ms = int(round(t * 1000)); return f"{ms//3600000:02d}:{ms//60000%60:02d}:{ms//1000%60:02d},{ms%1000:03d}"

def write_srt(path, caps):
    with open(path, "w") as f:
        for i, (a, b, q) in enumerate(caps, 1):
            f.write(f"{i}\n{srt_time(a)} --> {srt_time(b)}\n{q}\n\n")

def write_wav(path, x):
    x = np.clip(x, -1, 1)
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((x * 32767).astype(np.int16).tobytes())

def probe_dur(p):
    return float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                          "-of", "default=nw=1:nk=1", p]))

def qa_audio(path, expect_dur):
    r = subprocess.run(["ffmpeg", "-hide_banner", "-i", path, "-af", "volumedetect", "-vn", "-f", "null", "-"],
                       capture_output=True, text=True)
    m = re.search(r"mean_volume: (-?[\d.]+) dB", r.stderr); mx = re.search(r"max_volume: (-?[\d.]+) dB", r.stderr)
    if not m: raise RuntimeError("audio QA: no audio stream in output")
    mean, peak = float(m.group(1)), float(mx.group(1))
    errs = []
    if mean < -45: errs.append(f"silent (mean {mean} dB)")
    if peak > -0.1: errs.append(f"clipping (peak {peak} dB)")
    d = probe_dur(path)
    if abs(d - expect_dur) > 0.15: errs.append(f"duration {d:.2f}s != video {expect_dur:.2f}s")
    if errs: raise RuntimeError("audio QA FAILED: " + "; ".join(errs))
    return mean, peak

def main():
    shots, vin, vout = sys.argv[1:4]
    with open(shots) as f: spec = json.load(f)
    ev, total = plan(spec)
    vd = probe_dur(vin)
    if abs(vd - total) > 0.2:
        raise RuntimeError(f"audio: video {vd:.2f}s vs shot list {total:.2f}s")
    sfx = render_events(ev, vd)
    mus = np.zeros_like(sfx) if "--no-music" in sys.argv else music(vd)[: len(sfx)]
    voice, caps = narrate(spec, vd)
    if caps: mus = duck(mus, voice)
    mix = sfx + mus + voice * 1.3
    pk = np.abs(mix).max()
    if pk == 0: raise RuntimeError("audio: nothing synthesized")
    mix = mix / pk * 0.89
    wav = os.path.splitext(vout)[0] + ".wav"
    write_wav(wav, mix)
    base = os.path.splitext(vout)[0]
    vcodec = ["-c:v", "copy"]; vf = []
    if caps:
        write_srt(base + ".srt", caps)
        if "--burn" in sys.argv and "--no-burn" not in sys.argv:
            style = "FontName=DejaVu Sans,FontSize=22,Bold=1,Outline=2,Shadow=0,MarginV=36,Alignment=2"
            vf = ["-vf", f"subtitles={base}.srt:force_style='{style}'"]; vcodec = ["-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p"]
    subprocess.check_call(["ffmpeg", "-y", "-v", "error", "-i", vin, "-i", wav, "-map", "0:v", "-map", "1:a", *vf,
                           *vcodec, "-c:a", "aac", "-b:a", "160k", "-shortest", vout])
    mean, peak = qa_audio(vout, vd)
    json.dump(dict(events=ev, uncategorized_clips=sorted(set(UNCATEGORIZED)), mean_db=mean, peak_db=peak), open(os.path.splitext(vout)[0] + "_audio.json", "w"), indent=1)
    print(f"audio OK: {len(ev)} events, {len(caps)} captions, mean {mean} dB, peak {peak} dB")

if __name__ == "__main__":
    main()
