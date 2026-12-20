"""One narrator engine/voice speaking the lab text (run inside that engine's own venv by tts_lab.py).
usage: tts_lab_engine.py ENGINE VOICE OUT.wav   (env: LAB_TEXT_FILE, TTS_CACHE, NARRATOR_REF, KOKORO_DIR)"""
import json, os, sys, time, wave
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
import narrator

engine, voice, out = sys.argv[1], sys.argv[2], sys.argv[3]
text = open(os.environ["LAB_TEXT_FILE"]).read().strip()
n = narrator.Narrator(engines=engine, voice=None if voice in ("-", "ref", "default") else voice)
t = time.time()
x = n.say(text)
took = time.time() - t
secs = len(x) / narrator.SR
with wave.open(out, "wb") as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(narrator.SR)
    w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())
json.dump(dict(engine=engine, voice=voice, secs=round(secs, 2), took=round(took, 1), rtf=round(took / max(secs, 1e-6), 2), notes=n.notes), open(out + ".json", "w"))
print("ok", engine, voice, secs, "s in", round(took, 1), "s")
