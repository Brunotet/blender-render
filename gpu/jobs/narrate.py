"""Voice-bank job (GPU): speaks every sentence of a shot list with Qwen3-TTS (the narrator pinned in assets/voices/narrator_ref.json) and writes
<key>.wav + bank.json to the output folder, which the runner publishes as release `gpu-narrate-<n>`. Add that release's download URL to the "urls"
list of assets/voices/bank.json and every CPU machine (story compile, render audio) speaks with the same voice without needing a GPU.
args: {"shots": "scenes/shots/cob_real.json"}  or  {"texts": ["sentence one. sentence two.", ...]}
Runs its own venv for qwen-tts (its dependency pins conflict with the system packages); `--inner` is the part that runs inside it."""
import json, os, subprocess, sys, traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.environ.get("OUT_DIR", "/kaggle/working/out")
TMP = "/tmp/k"
A = json.loads(os.environ.get("JOB_ARGS", "{}") or "{}")
os.makedirs(OUT, exist_ok=True); os.makedirs(TMP, exist_ok=True)
LOG = open(OUT + "/narrate.log", "a")


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + "\n"); LOG.flush()


def sh(cmd, check=True, env=None):
    log("+", cmd)
    p = subprocess.Popen(cmd, shell=True, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    tail = []
    for line in p.stdout:
        print(line, end="", flush=True); LOG.write(line); tail = (tail + [line])[-25:]
    LOG.flush()
    rc = p.wait()
    if check and rc:
        raise RuntimeError("FAILED(%d): %s\n%s" % (rc, cmd, "".join(tail)))
    return rc


def make_venv(path):
    if sh(f"{sys.executable} -m venv --system-site-packages {path}", check=False) == 0 and os.path.exists(path + "/bin/pip"):
        return
    sh(f"rm -rf {path}", check=False)
    sh(f"{sys.executable} -m pip install -q virtualenv")
    sh(f"{sys.executable} -m virtualenv -q --system-site-packages {path}")


def texts_of(args):
    if args.get("texts"):
        return list(args["texts"])
    sys.path.insert(0, ROOT)
    import audio
    spec = json.load(open(os.path.join(ROOT, args.get("shots", "scenes/shots/cob_real.json"))))
    return [" ".join(q[1] for q in g) for g in audio.narration_groups(spec)]      # exactly the units audio.py speaks


def inner():
    sys.path.insert(0, ROOT)
    import narrator
    texts = texts_of(A)
    log("texts:", len(texts), "units;", sum(len(t) for t in texts), "chars")
    n = narrator.Narrator(engines="qwen", cache=TMP + "/cache", bank=[])
    n.banks = []                                                                     # never read a bank while making one
    done = n.export(texts, OUT)
    log("voice bank:", len(done), "sentences ->", OUT, "engine", n.engine_id)
    if n.notes:
        log("notes:", n.notes)


if __name__ == "__main__":
    if "--inner" in sys.argv:
        inner()
    else:
        try:
            make_venv(TMP + "/v_qwen")
            sh(f"{TMP}/v_qwen/bin/python -m pip install -q qwen-tts soundfile scipy")
            env = dict(os.environ, TTS_CACHE=TMP + "/cache")
            sh(f"{TMP}/v_qwen/bin/python {os.path.abspath(__file__)} --inner", env=env)
        except Exception:
            log(traceback.format_exc()); sys.exit(1)
