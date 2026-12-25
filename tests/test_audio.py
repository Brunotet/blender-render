"""Offline tests (no bpy, no TTS model): sound design, narrator piece-cutting, noise-floor gate, whole audio stage with a speech-shaped test voice.
    python tests/test_audio.py"""
import json, math, os, shutil, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
for p in (ROOT, os.path.join(ROOT, "scenes")):
    sys.path.insert(0, p)
os.environ["NARRATOR_ENGINES"] = "debug"
import numpy as np
from scipy import signal
import audio, narrator as nar, sfx

fails = []


def ensure_ffmpeg():
    """The audio stage shells out to ffmpeg/ffprobe. A bare CI runner has neither: install them (the machine heals itself); still missing = hard fail."""
    if shutil.which("ffmpeg") and shutil.which("ffprobe"):
        return
    for cmd in (["apt-get", "update", "-qq"], ["apt-get", "install", "-y", "-qq", "ffmpeg"]):
        for pre in (["sudo", "-n"], []):
            try:
                if subprocess.run(pre + cmd, capture_output=True, timeout=600).returncode == 0:
                    break
            except (OSError, subprocess.TimeoutExpired):
                continue
    if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        sys.exit("ffmpeg/ffprobe are not installed and could not be installed")


ensure_ffmpeg()


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  {info}" if info and not ok else ""))
    if not ok:
        fails.append(name)


SR = sfx.SR
# ---- 1. sound design: footsteps differ every time, stay soft, have no hiss; ambience has nothing above ~500 Hz except tonal birds/crickets
sfx.seed(3)
a, b = sfx.footstep("grass"), sfx.footstep("grass")
n = min(len(a), len(b))
check("two footsteps are never identical", float(np.abs(a[:n] - b[:n]).max()) > 0.05)
for s in sfx.SURFACES:
    x = sfx.footstep(s, 1.0)
    S = np.abs(np.fft.rfft(x)) ** 2; f = np.fft.rfftfreq(len(x), 1 / SR)
    hi = S[f > 8000].sum() / S.sum()
    check(f"footstep {s}: peak <= 1 and little energy above 8 kHz", np.abs(x).max() <= 1.0001 and hi < 0.02, f"hi={hi:.4f}")
sfx.seed(5)
w = sfx.wind(SR * 10)
S = np.abs(np.fft.rfft(w)) ** 2; f = np.fft.rfftfreq(len(w), 1 / SR)
check("wind has no energy above 1 kHz (no hiss)", S[f > 1000].sum() / S.sum() < 0.002, str(S[f > 1000].sum() / S.sum()))
bed = sfx.bed(SR * 20, [(0, 10, "day"), (10, 20, "night")])
check("ambience bed is stereo, finite and quiet", bed.shape == (2, SR * 20) and np.isfinite(bed).all() and sfx.rms_db(bed) < -36, str(sfx.rms_db(bed)))
sfx.seed(9); m1 = sfx.bed(SR * 5, [(0, 5, "day")]); sfx.seed(9); m2 = sfx.bed(SR * 5, [(0, 5, "day")])
check("sound synthesis is deterministic for a seed", np.array_equal(m1, m2))

# ---- 2. narration groups and piece cutting
spec = json.load(open(os.path.join(ROOT, "scenes", "shots", "cob_real.json")))
groups = audio.narration_groups(spec)
flat = [[i for i, _, _ in g] for g in groups]
check("pieces of one sentence are grouped over their shots (in order, at least one multi-shot sentence)", any(len(g) >= 2 for g in flat) and all(g == sorted(g) for g in flat), str(flat))
pcs = ["He remembers the saying,", '"in the country of the blind,', 'the one-eyed man is king," and expects to rule them.']
n_ = nar.Narrator()
out = n_.pieces(pcs)
full = n_.say(" ".join(pcs))
check("no piece is longer than the whole sentence; a piece is either spoken or glued to the one before (empty)", all(len(x) > SR * 0.4 or (len(x) == 0 and k_ > 0) for k_, x in enumerate(out)) and all(len(x) < len(full) for x in out) and len(out[0]) > 0)
check("pieces together cover the sentence (cuts lose nothing but pauses)", abs(sum(len(x) for x in out) - len(full)) < SR * 0.6, f"{sum(len(x) for x in out) / SR:.2f} vs {len(full) / SR:.2f}")
w1 = n_.pieces(["He is wrong. They are blind."])
w2 = n_.pieces(["He is wrong.", "They are blind."])
check("a split at a sentence end keeps both sentences intact", len(w2) == 2 and abs((len(w2[0]) + len(w2[1])) - len(w1[0])) < SR * 0.8, f"{[len(x) / SR for x in w2]} {len(w1[0]) / SR}")
v = nar.voice_chain(np.random.default_rng(1).standard_normal(SR * 2).astype(np.float32) * 0.1)
check("voice chain levels speech to -20 dBFS active rms", abs(nar.active_rms_db(v) + 20) < 1.5, str(nar.active_rms_db(v)))
r = nar.resample(np.sin(2 * np.pi * 1000 * np.arange(24000) / 24000).astype(np.float32), 24000)
check("resampling keeps a 1 kHz tone clean (no linear-interpolation images)", len(r) == SR and 20 * math.log10(np.abs(np.fft.rfft(r)[:20000]).max() / (np.sort(np.abs(np.fft.rfft(r)))[-30] + 1e-9)) > 50)

# ---- 3. the gate catches a constant hiss (the original bug) and passes the clean bed
tmp = tempfile.mkdtemp()
dur = 20.0
ev = []
def gate_case(x):
    p = os.path.join(tmp, "m.wav")
    audio.write_wav(p, x)
    stems = dict(g=np.zeros(x.shape[1], np.float32), voice=np.zeros(x.shape[1], np.float32), others=x)
    audio.master(p, os.path.join(tmp, "o.wav"), audio.TARGET_LUFS_NOVO)
    return audio.qa(os.path.join(tmp, "o.wav"), stems, ev, dur, False, dur, os.path.join(tmp, "o.wav"))
rng = np.random.default_rng(2)
hiss = rng.standard_normal(int(SR * dur)).astype(np.float32)
k = math.exp(-2 * math.pi * 520 / SR)
hiss = signal.lfilter([1 - k], [1, -k], hiss).astype(np.float32) * 0.5          # the old 'wind': one-pole filtered white noise
m_bad, e_bad = gate_case(np.stack([hiss, hiss]))
check("noise-floor gate flags the old one-pole 'wind' hiss", any("noise floor" in e for e in e_bad), str(m_bad))
sfx.seed(7)
clean = sfx.bed(int(SR * dur), [(0, dur, "day")]) + sfx.music(dur)
m_ok, e_ok = gate_case(clean)
check("noise-floor gate passes the new ambience + music", not any("noise floor" in e for e in e_ok), f"{m_ok} {e_ok}")

# ---- 4. whole audio stage on a short slice of the real shot list
short = dict(spec, shots=spec["shots"][:3], narrator={"engine": "debug"})
sp = os.path.join(tmp, "s.json"); json.dump(short, open(sp, "w"))
total = sum(s["dur"] for s in short["shots"])
subprocess.check_call(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"color=c=black:s=160x90:r=24:d={total}", "-pix_fmt", "yuv420p", os.path.join(tmp, "v.mp4")])
r = subprocess.run([sys.executable, os.path.join(ROOT, "audio.py"), sp, os.path.join(tmp, "v.mp4"), os.path.join(tmp, "o.mp4")], capture_output=True, text=True,
                   env=dict(os.environ, NARRATOR_ENGINES="debug"))
check("audio stage runs end to end and passes its own QA", r.returncode == 0 and "audio OK" in r.stdout, (r.stdout + r.stderr)[-600:])
if r.returncode == 0:
    j = json.load(open(os.path.join(tmp, "o_audio.json")))
    mm = j["history"][-1]["metrics"]
    check("final loudness -16 LUFS, peak below -1 dBFS, voice well above the bed", abs(mm["lufs"] + 16) < 1.5 and mm["true_peak"] < -1.0 and mm.get("voice_over_bed_db", 99) >= 14, str(mm))
    check("an SRT was written", os.path.exists(os.path.join(tmp, "o.srt")))

# ---- 4b. a sentence split over a very long shot is never broken by a long silence; no piece is cut through a word
long_spec = dict(narrator={"engine": "debug"}, shots=[
    {"dur": 34.0, "narration": "He remembers the saying,"}, {"dur": 3.0, "narration": '"in the country of the blind,'},
    {"dur": 5.0, "narration": 'the one-eyed man is king," and expects to rule them.'}, {"dur": 5.0}, {"dur": 4.0, "narration": "He is wrong."}, {"dur": 3.0}])
dn = nar.Narrator(engines="debug", bank=[]); dn.banks = []
v_, caps_, notes_ = audio.narrate(long_spec, sum(s_["dur"] for s_ in long_spec["shots"]), narrator=dn)
gaps_ = [caps_[k + 1][0] - caps_[k][1] for k in range(len(caps_) - 2)]                      # captions 0..2 are one sentence; the last is a new sentence
check("a sentence split over a 34 s shot is spoken in one go (no long silence inside it)", len(caps_) == 4 and all(g_ < audio.GLUE_GAP + 0.6 for g_ in gaps_), f"{[(round(a, 1), round(b, 1)) for a, b, _ in caps_]}")
check("the next sentence still starts with its own shot", abs(caps_[3][0] - (34 + 3 + 5 + 5 + 0.15)) < 0.5, str(caps_[3]))

# ---- 4c. narration_delay: the voice is held back until the picture shows what its first verb says
dl_spec = dict(narrator={"engine": "debug"}, shots=[{"dur": 8.0, "narration": "He falls.", "narration_delay": 2.0}, {"dur": 4.0}])
dl0 = dict(dl_spec, shots=[dict(dl_spec["shots"][0], narration_delay=0.0), dl_spec["shots"][1]])
dn2 = nar.Narrator(engines="debug", bank=[]); dn2.banks = []
v_d, c_d, _ = audio.narrate(dl_spec, 12.0, narrator=dn2)
dn3 = nar.Narrator(engines="debug", bank=[]); dn3.banks = []
v_0, c_0, _ = audio.narrate(dl0, 12.0, narrator=dn3)
on = lambda v: int(next(i for i, x in enumerate(v) if abs(x) > 1e-4)) / audio.SR
check("a narration_delay of 2 s moves the voice 2 s later", abs((on(v_d) - on(v_0)) - 2.0) < 0.05, f"{on(v_d):.2f} vs {on(v_0):.2f}")


# ---- 3. one voice per video: voice bank, engine choice, pinned narrator reference ---------------------------------------------------------
import hashlib, wave


class FakeQ:                                         # an engine that cannot synthesize on this machine (like Qwen on a CPU runner)
    name = "fake"
    id = "fake:1"
    def __init__(self, **_): pass
    @staticmethod
    def can_run(): return False
    def speak(self, text): raise RuntimeError("cannot synthesize here")


nar.ENGINES["fake"] = FakeQ
txt = "He is wrong. They are blind."
bank = tempfile.mkdtemp()
n1 = nar.Narrator(engines="fake,debug", bank=[]); n1.banks = []
check("no bank: the whole narration falls back to the next engine, and says so", n1.prepare([txt]) == "debug" and n1.chain == ["debug"] and any("fake" in q for q in n1.notes), str(n1.notes))
deb = nar.Narrator(engines="debug", bank=[]); deb.banks = []
deb.export([txt], bank)
spoken = json.load(open(os.path.join(bank, "bank.json")))
check("export writes one wav per sentence and a manifest", len(spoken["sentences"]) == 2 and all(os.path.exists(os.path.join(bank, k + ".wav")) for k in spoken["sentences"]))
for k, q in spoken["sentences"].items():             # re-key the debug audio as if the fake engine had spoken it
    os.replace(os.path.join(bank, k + ".wav"), os.path.join(bank, nar.Narrator.key(FakeQ(), q) + ".wav"))
n2 = nar.Narrator(engines="fake,debug", bank=[bank]); n2.banks = [bank]
check("every sentence in the voice bank: the bank engine speaks, no synthesis needed", n2.prepare([txt]) == "fake" and n2.chain == ["fake"])
a_, b_ = n2.say(txt), deb.say(txt)
check("bank audio is what was exported", len(a_) == len(b_) and float(np.corrcoef(a_, b_)[0, 1]) > 0.999, f"{len(a_)} {len(b_)}")
part = tempfile.mkdtemp()
k0 = nar.Narrator.key(FakeQ(), "He is wrong.")
import shutil; shutil.copy(os.path.join(bank, k0 + ".wav"), os.path.join(part, k0 + ".wav"))
n3 = nar.Narrator(engines="fake,debug", bank=[part]); n3.banks = [part]
check("one sentence missing from the bank: the bank engine is NOT chosen (no mixed voices)", n3.prepare([txt]) == "debug")
try:
    nar.Narrator(engines="fake", bank=[]).prepare([txt]); check("no engine can speak it: hard-fail", False)
except RuntimeError as e:
    check("no engine can speak it: hard-fail with the reason", "fake" in str(e) and "voice bank" in str(e), str(e))
check("whitespace does not change a sentence's key", nar.Narrator.key(FakeQ(), "He  is\nwrong.") == nar.Narrator.key(FakeQ(), "He is wrong."))
ref = os.path.join(tempfile.mkdtemp(), "r.wav")
with wave.open(ref, "wb") as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000); w.writeframes(np.zeros(2400, np.int16).tobytes())
os.environ["NARRATOR_REF"] = ref
q = nar.Qwen()
check("Qwen's id comes from the reference voice alone (no GPU/model needed to look sentences up)", q.id == "qwen:" + hashlib.sha256(open(ref, "rb").read()).hexdigest()[:10])
del os.environ["NARRATOR_REF"]
man = json.load(open(os.path.join(ROOT, "assets", "voices", "narrator_ref.json")))
check("the pinned narrator reference has a url, a checksum and its text", man["url"].startswith("https://") and len(man["sha256"]) == 64 and man["text"] == nar.REF_TEXT)

print("ALL PASS" if not fails else f"FAILED: {fails}")
sys.exit(1 if fails else 0)
