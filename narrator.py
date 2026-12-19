"""Narrator: script text -> a natural storytelling voice. Used by the story compiler (to time shots) and by audio.py (to mix) so that
picture and voice always agree.

Engines (permissive licences only, no attribution needed): `qwen` Qwen3-TTS (Apache-2.0; a narrator voice designed once from a
written description, then cloned for every line so it never changes), `chatterbox` (MIT), `kokoro` (Apache-2.0, CPU, the always-there
fallback). The chain in $NARRATOR_ENGINES (default below) is tried in order; a failed or implausible sentence moves to the next engine;
if all fail the run hard-fails with every reason (no silent shipping of a broken voice).

What makes it sound like a narrator and not a robot:
  * whole sentences are spoken in one go (continuous intonation); a sentence the director split over several shots is spoken whole and
    CUT at the quietest point near each split, so every piece keeps the natural flow of the full sentence;
  * pauses follow punctuation (longer after . ? !), never a fixed gap;
  * proper polyphase resampling (the first version used linear interpolation = radio-like aliasing);
  * a voice chain: warmth + presence EQ, gentle compression, level matched to a fixed speech loudness.
Sentence audio is cached ($TTS_CACHE) by (engine, voice, text) so re-renders never re-synthesize."""
import hashlib, json, math, os, re, subprocess, sys, tempfile
import numpy as np
import deps

deps.need("scipy")
from scipy import signal          # noqa: E402

SR = 44100
DEFAULT_ENGINES = "kokoro"
DEFAULT_KOKORO_VOICE = "bm_fable"
KOKORO_SPEED = 0.93
PERSONA = ("A mature male storyteller with a deep, warm, resonant baritone voice and a calm, measured, slightly husky delivery, like a "
           "documentary narrator or an audiobook reader. Slow, unhurried pace, natural pauses between clauses, gentle emphasis on "
           "key words, intimate close-microphone sound.")
REF_TEXT = ("The road ran on through the hills, and for a long time nothing moved on it at all. Then, far off, a single lantern "
            "appeared, swaying slowly, and the old man knew that somebody was coming home.")
PAUSE = {".": 0.55, "?": 0.6, "!": 0.5, "…": 0.65, ";": 0.4, ":": 0.4}
STRETCH_MAX = 1.25


# ------------------------------------------------------------------------------------------------------------------ dsp
def resample(x, sr):
    if sr == SR:
        return np.asarray(x, np.float32)
    g = math.gcd(int(sr), SR)
    return signal.resample_poly(np.asarray(x, np.float64), SR // g, int(sr) // g).astype(np.float32)


def _peq(x, f0, gain_db, q):
    A = 10 ** (gain_db / 40); w = 2 * math.pi * f0 / SR; al = math.sin(w) / (2 * q); c = math.cos(w)
    return signal.lfilter([1 + al * A, -2 * c, 1 - al * A], [1 + al / A, -2 * c, 1 - al / A], x)


def _shelf(x, f0, gain_db, high):
    A = 10 ** (gain_db / 40); w = 2 * math.pi * f0 / SR; c = math.cos(w); al = math.sin(w) / 2 * math.sqrt(2); s = 2 * math.sqrt(A) * al
    if not high:
        b = [A * ((A + 1) - (A - 1) * c + s), 2 * A * ((A - 1) - (A + 1) * c), A * ((A + 1) - (A - 1) * c - s)]
        a = [(A + 1) + (A - 1) * c + s, -2 * ((A - 1) + (A + 1) * c), (A + 1) + (A - 1) * c - s]
    else:
        b = [A * ((A + 1) + (A - 1) * c + s), -2 * A * ((A - 1) + (A + 1) * c), A * ((A + 1) + (A - 1) * c - s)]
        a = [(A + 1) - (A - 1) * c + s, 2 * ((A - 1) - (A + 1) * c), (A + 1) - (A - 1) * c - s]
    return signal.lfilter(b, a, x)


def _compress(x, thr_db=-27.0, ratio=2.2, tau=0.05):
    a = math.exp(-1.0 / (tau * SR))
    env = signal.lfilter([1 - a], [1, -a], np.square(x, dtype=np.float64))
    over = np.maximum(10 * np.log10(env + 1e-12) - thr_db, 0.0)
    return x * 10 ** (-over * (1 - 1 / ratio) / 20)


def active_rms_db(x, floor_db=-45.0):
    ax = np.abs(x)
    m = ax > 10 ** (floor_db / 20)
    return 20 * math.log10(float(np.sqrt(np.mean(np.square(x[m], dtype=np.float64)))) + 1e-12) if m.any() else -120.0


def voice_chain(x, target_db=-20.0):
    """EQ + gentle compression + loudness match. Input/output mono float32 at SR."""
    x = np.asarray(x, np.float64)
    x = signal.sosfilt(signal.butter(2, 70, "highpass", fs=SR, output="sos"), x)
    x = _shelf(x, 180, 2.5, False)                 # warmth
    x = _peq(x, 3200, 2.0, 0.9)                    # presence
    x = _peq(x, 420, -1.5, 1.0)                    # box
    x = _shelf(x, 9500, -2.0, True)                # soften the top
    x = _compress(x)
    x = x * 10 ** ((target_db - active_rms_db(x)) / 20)
    pk = float(np.abs(x).max())
    if pk > 0.9:                                   # soft limit
        x = np.tanh(x / pk * 1.2) / math.tanh(1.2) * 0.9
    return x.astype(np.float32)


def trim(x, keep=0.03, floor_db=-48.0):
    """Cut leading/trailing silence, leave `keep` s."""
    ax = np.abs(x)
    m = np.where(ax > max(float(ax.max()), 1e-9) * 10 ** (floor_db / 20))[0]
    if len(m) == 0:
        return x[:0]
    k = int(keep * SR)
    return x[max(m[0] - k, 0):m[-1] + k + 1]


def fade(x, ms=10):
    n = min(int(ms / 1000 * SR), len(x) // 2)
    if n > 1:
        x = x.copy(); w = np.linspace(0, 1, n, dtype=np.float32); x[:n] *= w; x[-n:] *= w[::-1]
    return x


def stretch(x, rate):
    """Tempo change without pitch change (ffmpeg atempo); rate > 1 = faster."""
    if abs(rate - 1) < 0.005:
        return x
    with tempfile.TemporaryDirectory() as d:
        a, b = os.path.join(d, "a.raw"), os.path.join(d, "b.raw")
        np.asarray(x, np.float32).tofile(a)
        subprocess.check_call(["ffmpeg", "-y", "-v", "error", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", a,
                               "-filter:a", f"atempo={rate:.4f}", "-f", "f32le", b])
        return np.fromfile(b, np.float32)


# ------------------------------------------------------------------------------------------------------------------ engines
class Kokoro:
    name = "kokoro"

    def __init__(self, voice=None, speed=None):
        d = os.environ.get("KOKORO_DIR")
        if not d:
            raise RuntimeError("KOKORO_DIR is not set")
        m, v = os.path.join(d, "kokoro-v1.0.int8.onnx"), os.path.join(d, "voices-v1.0.bin")
        for p in (m, v):
            if not os.path.exists(p):
                raise RuntimeError(f"kokoro model file missing: {p}")
        from kokoro_onnx import Kokoro as K
        self.k = K(m, v)
        self.voice, self.speed = voice or DEFAULT_KOKORO_VOICE, speed or KOKORO_SPEED
        self.id = f"kokoro:{self.voice}:{self.speed}"

    def speak(self, text):
        x, sr = self.k.create(text, voice=self.voice, speed=self.speed, lang="en-gb" if self.voice.startswith("b") else "en-us")
        return np.asarray(x, np.float32), sr


def _ref_path():
    here = os.path.dirname(os.path.abspath(__file__))
    return os.environ.get("NARRATOR_REF") or os.path.join(here, "assets", "voices", "narrator_ref.wav")


class Qwen:
    """Qwen3-TTS: design the narrator once from PERSONA (saved as assets/voices/narrator_ref.wav so the voice never changes between
    videos), then clone it for every sentence."""
    name = "qwen"

    def __init__(self, persona=None, **_):
        import torch
        from qwen_tts import Qwen3TTSModel
        import soundfile as sf
        self.torch = torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        cap = torch.cuda.get_device_capability()[0] if dev == "cuda" else 0
        dt = torch.bfloat16 if cap >= 8 else torch.float32
        load = lambda mid: Qwen3TTSModel.from_pretrained(mid, device_map=dev, dtype=dt)
        ref = _ref_path()
        if os.path.exists(ref):
            wav, sr = sf.read(ref, dtype="float32")
            txt = open(ref[:-4] + ".txt").read().strip() if os.path.exists(ref[:-4] + ".txt") else REF_TEXT
        else:
            m = load(os.environ.get("QWEN_DESIGN", "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"))
            w, sr = m.generate_voice_design(text=REF_TEXT, language="English", instruct=persona or PERSONA)
            wav, txt = np.asarray(w[0], np.float32), REF_TEXT
            os.makedirs(os.path.dirname(ref), exist_ok=True)
            sf.write(ref, wav, sr); open(ref[:-4] + ".txt", "w").write(txt)
            del m
            if dev == "cuda":
                torch.cuda.empty_cache()
        self.m = load(os.environ.get("QWEN_BASE", "Qwen/Qwen3-TTS-12Hz-1.7B-Base"))
        self.prompt = self.m.create_voice_clone_prompt(ref_audio=(wav, sr), ref_text=txt)
        self.id = "qwen:" + hashlib.sha1(np.asarray(wav, np.float32).tobytes()).hexdigest()[:10]

    def speak(self, text):
        self.torch.manual_seed(int(hashlib.sha1(text.encode()).hexdigest()[:8], 16))
        w, sr = self.m.generate_voice_clone(text=text, language="English", voice_clone_prompt=self.prompt)
        return np.asarray(w[0], np.float32), sr


class Chatterbox:
    name = "chatterbox"

    def __init__(self, **_):
        import torch
        from chatterbox.tts import ChatterboxTTS
        self.torch = torch
        self.m = ChatterboxTTS.from_pretrained(device="cuda" if torch.cuda.is_available() else "cpu")
        ref = _ref_path()
        self.ref = ref if os.path.exists(ref) else None
        self.id = "chatterbox:" + ("ref" if self.ref else "default")

    def speak(self, text):
        self.torch.manual_seed(int(hashlib.sha1(text.encode()).hexdigest()[:8], 16))
        w = self.m.generate(text, audio_prompt_path=self.ref, exaggeration=0.45, cfg_weight=0.3) if self.ref else \
            self.m.generate(text, exaggeration=0.45, cfg_weight=0.3)
        return w.squeeze().detach().cpu().numpy().astype(np.float32), self.m.sr


class Debug:
    """Speech-SHAPED test signal (syllable bursts with gaps at word boundaries). Tests only: needs NARRATOR_ENGINES=debug."""
    name = "debug"
    id = "debug"

    def __init__(self, **_):
        pass

    def speak(self, text):
        sr = 24000
        rng = np.random.default_rng(int(hashlib.sha1(text.encode()).hexdigest()[:8], 16))
        out = []
        for w in text.split():
            d = 0.07 * max(len(w), 2)
            t = np.arange(int(sr * d)) / sr
            f0 = 110 + 20 * rng.random()
            x = sum(np.sin(2 * np.pi * f0 * h * t) / h for h in range(1, 12)) * np.sin(np.pi * t / d) ** 2
            out += [x * 0.3, np.zeros(int(sr * (0.03 + (0.14 if w[-1] in ",;:" else 0.0))))]
        return np.concatenate(out).astype(np.float32), sr


ENGINES = {"kokoro": Kokoro, "qwen": Qwen, "chatterbox": Chatterbox, "debug": Debug}


# ------------------------------------------------------------------------------------------------------------------ narrator
def sentences(text):
    """Split into sentences, keeping closing quotes with their sentence."""
    out = [s.strip() for s in re.split(r"(?<=[.!?…])[\"”')\]]*\s+", text.strip()) if s.strip()]
    return out or [text.strip()]


TERMINAL = re.compile(r"[.!?…][\"”')\]]*$")


def groups(texts):
    """Indices of consecutive pieces that form one flowing sentence: a piece that does not end in . ! ? continues into the next one.
    Shared by the compiler (shot timing) and audio.py (mixing) so both cut the narration identically."""
    out, cur = [], []
    for i, t in enumerate(texts):
        cur.append(i)
        if TERMINAL.search(t.strip()):
            out.append(cur); cur = []
    if cur:
        out.append(cur)
    return out


def _plausible(x, text):
    if not np.isfinite(x).all() or len(x) == 0:
        return "no/NaN audio"
    secs = len(x) / SR
    rate = len(text) / max(secs, 1e-6)
    if rate < 5 or rate > 32:
        return f"implausible speaking rate {rate:.1f} chars/s"
    if active_rms_db(x) < -50:
        return "silent"
    return None


class Narrator:
    def __init__(self, engines=None, voice=None, cache=None):
        self.chain = [e.strip() for e in (engines or os.environ.get("NARRATOR_ENGINES", DEFAULT_ENGINES)).split(",") if e.strip()]
        self.voice = voice
        self.cache = cache or os.environ.get("TTS_CACHE")
        self._eng, self.notes = {}, []
        if self.cache:
            os.makedirs(self.cache, exist_ok=True)

    def _engine(self, name):
        if name not in self._eng:
            cls = ENGINES.get(name)
            if cls is None:
                raise RuntimeError(f"unknown narrator engine {name!r} (have {sorted(ENGINES)})")
            self._eng[name] = cls(voice=self.voice) if name == "kokoro" else cls()
        return self._eng[name]

    def _sentence(self, text):
        """Raw (unprocessed) audio of ONE sentence at SR: cache, else the first engine in the chain that gives a plausible result."""
        errs = []
        for name in self.chain:
            try:
                eng = self._engine(name)
                key = hashlib.sha1(f"{eng.id}|{text}".encode()).hexdigest()
                path = os.path.join(self.cache, key + ".npy") if self.cache else None
                if path and os.path.exists(path):
                    return np.load(path), eng.name
                x, sr = eng.speak(text)
                x = trim(resample(x, sr))
                bad = _plausible(x, text)
                if bad:
                    raise RuntimeError(bad)
                if path:
                    np.save(path, x)
                return x, eng.name
            except Exception as e:                                     # noqa: BLE001 - every reason is collected and reported
                errs.append(f"{name}: {type(e).__name__}: {e}")
                self.notes.append(f"sentence {text[:40]!r}: {errs[-1]}")
        raise RuntimeError("narrator: every engine failed - " + " | ".join(errs))

    def say(self, text):
        """One utterance (any number of sentences) -> processed mono float32 at SR, trimmed to the speech."""
        full, _ = self._join(sentences(text))
        return voice_chain(full)

    def _join(self, sents):
        parts, offs, t = [], [], 0
        for i, s in enumerate(sents):
            x, _ = self._sentence(s)
            offs.append((t, t + len(x)))
            parts.append(x); t += len(x)
            if i < len(sents) - 1:
                gap = np.zeros(int(PAUSE.get(s.rstrip("\"”')]")[-1:], 0.45) * SR), np.float32)
                parts.append(gap); t += len(gap)
        return np.concatenate(parts), offs

    def pieces(self, texts):
        """`texts` = consecutive pieces of one flowing narration (the director split it over shots). Speaks the whole text naturally and
        cuts it into len(texts) pieces at the quietest point near each split. Returns [float32 arrays], each trimmed to its speech."""
        texts = [t.strip() for t in texts]
        full_text = " ".join(t for t in texts if t)
        if not full_text:
            return [np.zeros(0, np.float32) for _ in texts]
        sents = sentences(full_text)
        full, offs = self._join(sents)
        full = voice_chain(full)
        # global character weights of each sentence and each piece boundary
        s_chars = np.cumsum([0] + [len(s) + 1 for s in sents])
        bounds, c = [], 0
        for t in texts[:-1]:
            c += len(t) + 1 if t else 0
            bounds.append(c)
        env = np.sqrt(signal.lfilter([0.02], [1, -0.98], np.square(full, dtype=np.float64)))
        cuts = []
        for b in bounds:
            j = int(np.searchsorted(s_chars, b, side="right") - 1)
            j = min(max(j, 0), len(sents) - 1)
            a0, a1 = offs[j]
            if abs(b - s_chars[j + 1]) <= 1 and j < len(sents) - 1:    # split at a sentence end: middle of the pause
                cuts.append((a1 + offs[j + 1][0]) // 2); continue
            if abs(b - s_chars[j]) <= 1 and j > 0:                     # split at a sentence start
                cuts.append((offs[j - 1][1] + a0) // 2); continue
            frac = (b - s_chars[j]) / max(s_chars[j + 1] - s_chars[j] - 1, 1)
            p = a0 + int(frac * (a1 - a0))
            lo, hi = max(a0 + int(0.2 * SR), p - int(0.18 * (a1 - a0))), min(a1 - int(0.2 * SR), p + int(0.18 * (a1 - a0)))
            if hi <= lo:
                cuts.append(p); continue
            seg = env[lo:hi] * (1 + 1.5 * np.abs(np.arange(lo, hi) - p) / max(hi - lo, 1))
            cuts.append(lo + int(np.argmin(seg)))
        edges = [0] + cuts + [len(full)]
        out = []
        for i, t in enumerate(texts):
            seg = full[edges[i]:edges[i + 1]]
            out.append(fade(trim(seg, 0.03), 12) if t else np.zeros(0, np.float32))
        return out


def durations(texts, narrator=None):
    """Seconds of speech per piece (what the compiler times shots with)."""
    n = narrator or Narrator()
    return [len(p) / SR for p in n.pieces(texts)]
