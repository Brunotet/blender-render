"""Narrator lab (GPU): speaks the real narration of a shot list with each candidate engine/voice, every engine in its own venv (their
dependency pins conflict), then scores them: speed, UTMOS naturalness estimate, pitch liveliness. Outputs: one WAV per candidate,
narrator_ref.wav (the designed Qwen narrator, to be committed under assets/voices/), lab.json.
args: {"shots": "scenes/shots/cob_real.json", "runs": [["kokoro","bm_fable"], ["qwen","-"], ["chatterbox","ref"], ...]}"""
import glob, json, os, subprocess, sys, time, traceback, wave
import numpy as np

OUT = os.environ.get("OUT_DIR", "/kaggle/working/out")
A = json.loads(os.environ.get("JOB_ARGS", "{}"))
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TMP = "/tmp/k"
os.makedirs(OUT, exist_ok=True); os.makedirs(TMP, exist_ok=True)
RUNS = A.get("runs") or [["kokoro", "bm_fable"], ["kokoro", "bm_george"], ["kokoro", "am_michael"], ["qwen", "-"], ["chatterbox", "ref"], ["chatterbox", "default"]]
LOG = open(OUT + "/tts_lab.log", "a")


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + "\n"); LOG.flush()


def sh(cmd, check=True, env=None):
    """Run a shell command, streaming its output into the lab log; on failure raise with the last lines of output."""
    log("+", cmd)
    p = subprocess.Popen(cmd, shell=True, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    tail = []
    for line in p.stdout:
        print(line, end="", flush=True); LOG.write(line); tail.append(line); tail = tail[-25:]
    LOG.flush()
    rc = p.wait()
    if check and rc:
        raise RuntimeError("FAILED(%d): %s\n%s" % (rc, cmd, "".join(tail)))
    return rc


def make_venv(path):
    """A venv that has pip: stdlib venv when it works (it needs ensurepip, which Debian images often lack), else virtualenv."""
    if sh(f"{sys.executable} -m venv --system-site-packages {path}", check=False) == 0 and os.path.exists(path + "/bin/pip"):
        return
    sh(f"rm -rf {path}", check=False)
    sh(f"{sys.executable} -m pip install -q virtualenv")
    sh(f"{sys.executable} -m virtualenv -q --system-site-packages {path}")


shots = json.load(open(os.path.join(ROOT, A.get("shots", "scenes/shots/cob_real.json"))))
text = " ".join((s.get("narration") or "").strip() for s in shots["shots"] if s.get("narration"))
if A.get("max_chars") and len(text) > A["max_chars"]:                 # a shorter passage for quick voice auditions (cut at a sentence end)
    cut = text[:A["max_chars"]]; i = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
    text = cut[:i + 1] if i > 40 else cut
open(TMP + "/text.txt", "w").write(text)
log("lab text:", len(text), "chars:", text[:120], "...")

# kokoro (system python, CPU onnx)
sh("pip install -q kokoro-onnx soundfile scipy", check=False)
os.makedirs(TMP + "/kokoro", exist_ok=True)
for f in (("kokoro-v1.0.int8.onnx", "voices-v1.0.bin") if any(r[0] == "kokoro" for r in RUNS) else ()):
    sh(f"curl -fsSL --retry 4 -o {TMP}/kokoro/{f} https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/{f}", check=False)
VENV = {"kokoro": sys.executable}
for name, pkgs in (("qwen", "qwen-tts soundfile scipy"), ("chatterbox", "chatterbox-tts soundfile scipy")):
    if any(r[0] == name for r in RUNS):
        try:
            make_venv(f"{TMP}/v_{name}")
            sh(f"{TMP}/v_{name}/bin/python -m pip install -q {pkgs}")
            VENV[name] = f"{TMP}/v_{name}/bin/python"
        except Exception:
            log("venv setup failed for", name); log(traceback.format_exc())

results = []
for engine, voice, *rest in RUNS:
    label = rest[0] if rest else ""                                   # [engine, voice, label]: label names a persona in args["personas"] (Qwen designs that voice)
    py = VENV.get(engine)
    if not py:
        results.append(dict(engine=engine, voice=voice, error="no environment")); continue
    name = f"{engine}_{voice.replace('-', 'design')}" + (f"_{label}" if label else "")
    wav = f"{OUT}/{name}.wav"
    ref = OUT + "/narrator_ref" + (f"_{label}" if label else "") + ".wav"
    env = dict(os.environ, LAB_TEXT_FILE=TMP + "/text.txt", TTS_CACHE=TMP + "/cache_" + (label or "x"), KOKORO_DIR=TMP + "/kokoro", NARRATOR_REF=ref if voice != "default" else "/nonexistent/ref.wav")
    if label:
        env["NARRATOR_PERSONA"] = A["personas"][label]
    try:
        sh(f"{py} {ROOT}/gpu/jobs/tts_lab_engine.py {engine} {voice} {wav}", env=env)
        r = json.load(open(wav + ".json")); r["wav"] = name + ".wav"; r["label"] = label
        results.append(r)
    except Exception as e:
        log("RUN FAILED", engine, voice, e); results.append(dict(engine=engine, voice=voice, error=str(e)))


# ---- scoring: UTMOS naturalness estimate + pitch liveliness (std of f0 in semitones) + pause share
def load(p):
    with wave.open(p) as w:
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768, w.getframerate()


def f0_stats(x, sr):
    hop, win = int(0.02 * sr), int(0.04 * sr)
    f0 = []
    for i in range(0, len(x) - win, hop):
        s = x[i:i + win]
        if np.sqrt(np.mean(s ** 2)) < 0.02:
            continue
        s = s - s.mean()
        ac = np.correlate(s, s, "full")[win - 1:]
        lo, hi = int(sr / 300), int(sr / 70)
        k = lo + int(np.argmax(ac[lo:hi]))
        if ac[k] > 0.45 * ac[0]:
            f0.append(sr / k)
    if len(f0) < 20:
        return None
    st = 12 * np.log2(np.array(f0) / np.median(f0))
    return dict(f0_median=round(float(np.median(f0)), 1), f0_std_semitones=round(float(st.std()), 2), f0_range_semitones=round(float(np.percentile(st, 95) - np.percentile(st, 5)), 2))


try:
    import torch
    from scipy import signal
    pred = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True)
except Exception:
    pred = None; log("UTMOS unavailable"); traceback.print_exc()
for r in results:
    if "wav" not in r:
        continue
    x, sr = load(f"{OUT}/{r['wav']}")
    r.update(f0_stats(x, sr) or {})
    act = np.abs(x) > 0.01
    r["silence_share"] = round(float(1 - act.mean()), 2)
    if pred is not None:
        try:
            y = signal.resample_poly(x, 160, 441).astype(np.float32)
            r["utmos"] = round(float(pred(torch.from_numpy(y)[None], 16000).mean()), 3)
        except Exception:
            traceback.print_exc()
json.dump(dict(text=text, results=results), open(OUT + "/lab.json", "w"), indent=1)
log(json.dumps(results, indent=1))
sys.exit(0 if any("wav" in r for r in results) else 1)
