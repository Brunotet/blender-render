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
import hashlib, io, json, math, os, re, subprocess, sys, tempfile, urllib.error, urllib.request, wave
import numpy as np
import deps

deps.need("scipy")
from scipy import signal          # noqa: E402
from scipy.ndimage import uniform_filter1d          # noqa: E402

SR = 44100
DEFAULT_ENGINES = "qwen,kokoro"      # the first engine that can speak the WHOLE narration does; the rest are the backup
DEFAULT_KOKORO_VOICE = "bm_fable"
KOKORO_SPEED = 1.04                # brisk documentary pace (0.93 felt slow)
PERSONA = ("A mature male storyteller with a deep, warm, resonant baritone voice and a calm, measured, slightly husky delivery, like a "
           "documentary narrator or an audiobook reader. Slow, unhurried pace, natural pauses between clauses, gentle emphasis on "
           "key words, intimate close-microphone sound.")
REF_TEXT = ("The road ran on through the hills, and for a long time nothing moved on it at all. Then, far off, a single lantern "
            "appeared, swaying slowly, and the old man knew that somebody was coming home.")
PAUSE = {".": 0.4, "?": 0.45, "!": 0.38, "…": 0.5, ";": 0.3, ":": 0.3}
STRETCH_MAX = 1.25
PAUSE_DB = -32.0                                   # a cut only goes where the 60 ms level is this far below the speech peak (a real pause)
HERE = os.path.dirname(os.path.abspath(__file__))
VOICES = os.path.join(HERE, "assets", "voices")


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


def _json(path):
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return {}


def _sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def _fetch(url, tries=3):
    """Bytes of a URL; None when it does not exist (404); other failures are retried, then raised."""
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            err = e
        except Exception as e:                                            # noqa: BLE001
            err = e
        if k < tries - 1:
            import time; time.sleep(2 * (k + 1))
    raise err


def _ref():
    """-> (wav path, reference text, sha256) of the narrator's reference voice, or None. Order: $NARRATOR_REF (explicit file; the lab designs into
    it), assets/voices/narrator_ref.wav, else assets/voices/narrator_ref.json = {url, sha256, text} (downloaded once, checksum-verified)."""
    env = os.environ.get("NARRATOR_REF")
    local = env or os.path.join(VOICES, "narrator_ref.wav")
    txt = local[:-4] + ".txt"
    if os.path.exists(local):
        return local, (open(txt).read().strip() if os.path.exists(txt) else REF_TEXT), _sha256(local)
    man = _json(os.path.join(VOICES, "narrator_ref.json"))
    if man.get("url") and not env:
        path = os.path.join(os.environ.get("TTS_CACHE") or tempfile.gettempdir(), "narrator_ref_" + man["sha256"][:12] + ".wav")
        if not os.path.exists(path):
            b = _fetch(man["url"])
            if b is None or hashlib.sha256(b).hexdigest() != man["sha256"]:
                raise RuntimeError(f"narrator reference voice {man['url']} is missing or does not match its checksum")
            os.makedirs(os.path.dirname(path), exist_ok=True); open(path, "wb").write(b)
        return path, man.get("text", REF_TEXT), man["sha256"]
    return None


def _ref_path():
    r = None if os.environ.get("NARRATOR_REF") else _ref()
    return os.environ.get("NARRATOR_REF") or (r[0] if r else os.path.join(VOICES, "narrator_ref.wav"))


class Qwen:
    """Qwen3-TTS (Apache-2.0). The narrator is designed ONCE from PERSONA; that reference clip is pinned (assets/voices/narrator_ref.json) and cloned
    for every sentence, so the voice never changes between videos. The id (and so every sentence's cache/bank key) comes from the reference's
    checksum alone - a machine without a GPU can still look sentences up in the voice bank; the model is only loaded when a sentence must be spoken."""
    name = "qwen"

    def __init__(self, persona=None, **_):
        self.persona, self.m, self.prompt, self.dev, self.dt = persona or os.environ.get("NARRATOR_PERSONA"), None, None, None, None
        self.ref = _ref()

    @staticmethod
    def can_run():
        try:
            import torch, qwen_tts          # noqa: F401
            return bool(torch.cuda.is_available() or os.environ.get("QWEN_CPU") == "1")
        except Exception:                                                  # noqa: BLE001
            return False

    @property
    def id(self):
        if self.ref is None:
            self._design()
        return "qwen:" + self.ref[2][:10]

    def _load(self, mid):
        import torch
        from qwen_tts import Qwen3TTSModel
        if self.dev is None:
            self.dev = "cuda" if torch.cuda.is_available() else "cpu"
            cap = torch.cuda.get_device_capability()[0] if self.dev == "cuda" else 0
            self.dt = torch.bfloat16 if cap >= 8 else torch.float32
        return Qwen3TTSModel.from_pretrained(mid, device_map=self.dev, dtype=self.dt)

    def _design(self):
        if not (os.environ.get("NARRATOR_REF") or os.environ.get("NARRATOR_DESIGN") == "1"):
            raise RuntimeError("no narrator reference voice (assets/voices/narrator_ref.json); set NARRATOR_DESIGN=1 to design a new one (this changes the voice)")
        import torch
        import soundfile as sf
        m = self._load(os.environ.get("QWEN_DESIGN", "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"))
        w, sr = m.generate_voice_design(text=REF_TEXT, language="English", instruct=self.persona or PERSONA)
        path = _ref_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        sf.write(path, np.asarray(w[0], np.float32), sr); open(path[:-4] + ".txt", "w").write(REF_TEXT)
        del m
        if self.dev == "cuda":
            torch.cuda.empty_cache()
        self.ref = (path, REF_TEXT, _sha256(path))

    def _init_model(self):
        import soundfile as sf
        _ = self.id
        wav, sr = sf.read(self.ref[0], dtype="float32")
        self.m = self._load(os.environ.get("QWEN_BASE", "Qwen/Qwen3-TTS-12Hz-1.7B-Base"))
        self.prompt = self.m.create_voice_clone_prompt(ref_audio=(wav, sr), ref_text=self.ref[1])
        import torch
        self.torch = torch

    def speak(self, text):
        if self.m is None:
            self._init_model()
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


def _wav_bytes(b):
    with wave.open(io.BytesIO(b)) as w:
        if w.getsampwidth() != 2:
            raise RuntimeError("voice bank files must be 16-bit PCM")
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
        if w.getnchannels() > 1:
            x = x.reshape(-1, w.getnchannels()).mean(1)
        return x, w.getframerate()


def _norm(text):
    return " ".join(text.split())


class Narrator:
    """Speaks narration. Sentence audio comes from (in order) the local cache ($TTS_CACHE), the voice bank (directories/URLs in $TTS_BANK plus the
    release URLs listed in assets/voices/bank.json - sentences a GPU job already spoke), and only then from the engine itself."""

    def __init__(self, engines=None, voice=None, cache=None, bank=None):
        self.chain = [e.strip() for e in (engines or os.environ.get("NARRATOR_ENGINES", DEFAULT_ENGINES)).split(",") if e.strip()]
        self.voice = voice
        self.cache = cache or os.environ.get("TTS_CACHE")
        self.banks = list(bank or []) + [u for u in os.environ.get("TTS_BANK", "").split(",") if u.strip()] + list(_json(os.path.join(VOICES, "bank.json")).get("urls", []))
        self._eng, self._mem, self.notes = {}, {}, []
        if self.cache:
            os.makedirs(self.cache, exist_ok=True)

    def _engine(self, name):
        if name not in self._eng:
            cls = ENGINES.get(name)
            if cls is None:
                raise RuntimeError(f"unknown narrator engine {name!r} (have {sorted(ENGINES)})")
            self._eng[name] = cls(voice=self.voice) if name == "kokoro" else cls()
        return self._eng[name]

    @staticmethod
    def key(eng, text):
        return hashlib.sha1(f"{eng.id}|{_norm(text)}".encode()).hexdigest()

    def _lookup(self, key):
        """Audio of a sentence that was spoken before (cache or voice bank), else None."""
        if key in self._mem:
            return self._mem[key]
        path = os.path.join(self.cache, key + ".npy") if self.cache else None
        x = np.load(path) if path and os.path.exists(path) else None
        if x is None:
            for src in self.banks:
                try:
                    if src.startswith(("http://", "https://")):
                        b = _fetch(src.rstrip("/") + "/" + key + ".wav")
                    else:
                        f = os.path.join(src, key + ".wav")
                        b = open(f, "rb").read() if os.path.exists(f) else None
                    if b:
                        w, sr = _wav_bytes(b)
                        x = resample(w, sr)
                        if path:
                            np.save(path, x)
                        break
                except Exception as e:                                       # noqa: BLE001 - a bank that cannot be read is skipped, the next source is tried
                    self.notes.append(f"voice bank {src}: {type(e).__name__}: {e}")
        self._mem[key] = x
        return x

    def prepare(self, texts):
        """Decide ONCE which engine speaks the WHOLE narration (never a mix of voices within one video): the first engine of the chain that either
        has every sentence already (cache / voice bank) or can synthesize here. Records why earlier engines were skipped. Hard-fails if none can."""
        sents = list(dict.fromkeys(s for t in texts if t and t.strip() for s in sentences(_norm(t))))
        why = []
        for name in self.chain:
            try:
                eng = self._engine(name)
                missing = [s for s in sents if self._lookup(self.key(eng, s)) is None]
                if not missing or getattr(type(eng), "can_run", lambda: True)():
                    self.chain = [name]
                    if why:
                        msg = f"narrator: {'; '.join(why)} -> {name} speaks the whole narration"
                        self.notes.append(msg); print("WARNING " + msg, file=sys.stderr)
                    return name
                why.append(f"{name}: {len(missing)} of {len(sents)} sentences are not in the voice bank and there is no GPU here")
            except Exception as e:                                           # noqa: BLE001
                why.append(f"{name}: {type(e).__name__}: {e}")
        raise RuntimeError("narrator: no engine can speak the whole narration - " + " | ".join(why))

    @property
    def engine_id(self):
        return self._engine(self.chain[0]).id

    def _sentence(self, text):
        """Raw (unprocessed) audio of ONE sentence at SR: cache/bank, else the first engine in the chain that gives a plausible result."""
        text = _norm(text)
        errs = []
        for name in self.chain:
            try:
                eng = self._engine(name)
                key = self.key(eng, text)
                x = self._lookup(key)
                if x is not None:
                    return x, eng.name
                x, sr = eng.speak(text)
                x = trim(resample(x, sr))
                bad = _plausible(x, text)
                if bad:
                    raise RuntimeError(bad)
                self._mem[key] = x
                if self.cache:
                    np.save(os.path.join(self.cache, key + ".npy"), x)
                return x, eng.name
            except Exception as e:                                     # noqa: BLE001 - every reason is collected and reported
                errs.append(f"{name}: {type(e).__name__}: {e}")
                self.notes.append(f"sentence {text[:40]!r}: {errs[-1]}")
        raise RuntimeError("narrator: every engine failed - " + " | ".join(errs))

    def export(self, texts, outdir):
        """Speak every sentence of `texts` and write them as <key>.wav (16-bit, SR) + bank.json: a voice bank other machines can use."""
        os.makedirs(outdir, exist_ok=True)
        eng = self._engine(self.chain[0])
        done = {}
        for t in texts:
            for s in sentences(_norm(t)) if t and t.strip() else []:
                if s in done:
                    continue
                x, _ = self._sentence(s)
                key = self.key(self._engine(self.chain[0]), s)
                with wave.open(os.path.join(outdir, key + ".wav"), "wb") as w:
                    w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
                    w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())
                done[s] = key
        json.dump({"engine": eng.id, "sr": SR, "sentences": {k: s for s, k in done.items()}}, open(os.path.join(outdir, "bank.json"), "w"), indent=1)
        return done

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
        cuts it into pieces ONLY at real pauses (comma/sentence breaks) near each split. Where the voice does not pause at a split (it
        flows through the comma), the piece is glued to the previous one: it comes back as an empty array and its words are inside the
        previous piece's audio (never a cut through a word). Returns [float32 arrays], each trimmed to its speech."""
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
        hop = max(int(0.01 * SR), 1)
        x64 = full.astype(np.float64)
        sm = np.sqrt(uniform_filter1d(x64 * x64, max(int(0.06 * SR), 1)) + 1e-12)     # 60 ms level: a stop consonant is smeared out, a real pause is not
        sm_db = 20 * np.log10(sm + 1e-9)
        sm_db -= np.percentile(sm_db, 95)
        dd = sm_db[::hop]
        live = np.where(sm_db > -35.0)[0]                              # the speech itself: a pause is only a pause between words, not the silence around them
        s0, s1 = (int(live[0]), int(live[-1])) if len(live) else (0, len(full))
        scores = []
        cuts = []                                                      # sample index of the cut, or None = no pause there -> glue
        for b in bounds:
            j = int(np.searchsorted(s_chars, b, side="right") - 1)
            j = min(max(j, 0), len(sents) - 1)
            a0, a1 = offs[j]
            if abs(b - s_chars[j + 1]) <= 1 and j < len(sents) - 1:    # split at a sentence end: middle of the pause
                cuts.append((a1 + offs[j + 1][0]) // 2); scores.append(-99.0); continue
            if abs(b - s_chars[j]) <= 1 and j > 0:                     # split at a sentence start
                cuts.append((offs[j - 1][1] + a0) // 2); scores.append(-99.0); continue
            frac = (b - s_chars[j]) / max(s_chars[j + 1] - s_chars[j] - 1, 1)
            p = a0 + int(frac * (a1 - a0))
            half = max(int(0.30 * (a1 - a0)), int(0.5 * SR))
            lo, hi = max(a0 + int(0.15 * SR), s0 + int(0.25 * SR), p - half), min(a1 - int(0.15 * SR), s1 - int(0.25 * SR), p + half)
            best = None
            for qi in range(max(lo // hop, 0), min(hi // hop, len(dd) - 1) + 1):
                v = dd[qi]
                if v < PAUSE_DB and v <= dd[max(qi - 6, 0):qi + 7].min() + 1e-9:       # a local minimum deep enough to be a pause
                    score = v + 14.0 * abs(qi * hop - p) / max(half, 1)
                    if best is None or score < best[0]:
                        best = (score, qi * hop)
            if best is None:
                cuts.append(None); scores.append(0.0); continue
            q = best[1]; floor = sm_db[q] + 6.0                         # centre of the quiet stretch around the minimum
            l = q
            while l > lo and sm_db[l - 1] < floor: l -= 1
            r = q
            while r < hi and sm_db[r + 1] < floor: r += 1
            cuts.append((l + r) // 2); scores.append(best[0])
        for k in range(1, len(cuts)):                                    # one pause serves one split: the better-matching boundary keeps it, the other is glued
            if cuts[k] is None:
                continue
            for m_ in range(k - 1, -1, -1):
                if cuts[m_] is not None:
                    if cuts[k] - cuts[m_] < int(0.3 * SR):
                        if scores[k] < scores[m_]: cuts[m_] = None
                        else: cuts[k] = None
                    break
                
        out, start, run = [], 0, 0
        edges = [0] + [c_ for c_ in cuts if c_ is not None] + [len(full)]
        for i, t in enumerate(texts):
            if i > 0 and cuts[i - 1] is None:                          # glued to the previous piece
                out.append(np.zeros(0, np.float32)); continue
            seg = full[edges[run]:edges[run + 1]]; run += 1
            out.append(fade(trim(seg, 0.03), 12) if t else np.zeros(0, np.float32))
        return out


def durations(texts, narrator=None):
    """Seconds of speech per piece (what the compiler times shots with)."""
    n = narrator or Narrator()
    return [len(p) / SR for p in n.pieces(texts)]
