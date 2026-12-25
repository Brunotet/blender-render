"""Audio stage: plan from the shot list -> synthesize original SFX/ambience/music (sfx.py) + narrator voice (narrator.py) -> stereo mix with
ducking and room reverb -> loudness mastering -> mux onto the silent video -> QA gate (hard-fails, with automatic remedies first).
usage: python audio.py SHOTS.json IN.mp4 OUT.mp4 [--no-music] [--burn]
Per-shot "narration": "text" (+ optional "narration_span": n shots, "narration_delay": seconds the voice waits after the shot starts). Narration pieces that continue one sentence across shots are spoken as
ONE flowing sentence and cut at the split points (narrator.py), so the delivery stays natural.
Spec/shot hints: "voice" (Kokoro voice), "surface" (grass|dirt|gravel|stone|wood|sand|snow; default from terrain kind), shot "time"
(day/dusk/night -> birds or crickets), actions with move.mode=fall get wind-rush + landing. Sound effects belong to the HERO only
(characters[].hero, default the first character); others stay silent unless an action opts in with "sfx": true.
Quality gates on the FINAL audio: integrated loudness, true peak, duration, voice-over-bed ratio and the noise floor (no constant hiss:
4-16 kHz level in quiet moments). A failing noise floor / ratio is retried with a quieter bed before the run is failed."""
import json, math, os, re, subprocess, sys, wave
import numpy as np
import deps

deps.need("scipy")
from scipy import ndimage, signal          # noqa: E402

import sfx
import narrator as nar

SR = sfx.SR
TARGET_LUFS_VO, TARGET_LUFS_NOVO = -16.0, -21.0
HF_MEDIAN_MAX, HF_P90_MAX = -62.0, -52.0           # dBFS, 4-16 kHz in bed-only windows
VOICE_OVER_BED_MIN = 14.0                          # dB, speech vs everything else while speaking
SURFACE_BY_TERRAIN = {"flat": "grass", "hills": "grass", "valley": "grass", "cliff_valley": "grass", "mountain": "gravel"}

# clip-name keyword -> sound category (first match wins). A name nothing knows gets soft cloth foley and is reported in the json.
CATS = [
    (r"driving|drive|(^|_)car(_|$)", "engine"),
    (r"swim", "water"),
    (r"sprint|run|jog|dash", "steps_run"),
    (r"crouch|sneak", "steps_sneak"),
    (r"walk|carry", "steps_walk"),
    (r"jump|land|hop|leap|vault|climb|roll|slide|fall|hit|punch|kick|knockback|death|melee|sword|slash|shield|shoot|throw|chop|attack|block", "impact"),
    (r"dance", "dance"),
    (r"idle|talk|sit|stand|wave|look|breath|nod|shrug|think|point|clap|cheer|laugh|yes|no_|interact|consume|open|pick|farm|plant|water|harvest|fix|lay|spell|rail|lantern|torch|fold|phone|zombie|pistol|reload", "quiet"),
]
UNCATEGORIZED = []
WEIGHT = {"steps_run": 1.0, "steps_walk": 0.7, "steps_sneak": 0.45, "impact": 0.8}
STEP_GAIN = {1.0: 0.13, 0.7: 0.095, 0.45: 0.055, 0.8: 0.11}


def categorize(clip):
    for pat, cat in CATS:
        if re.search(pat, clip, re.I):
            return cat
    UNCATEGORIZED.append(clip)
    return "quiet"


sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "scenes"))
from syncfx import synced, hero_ids          # shared with the director's camera punch


def surface_of(spec, shot):
    return shot.get("surface") or spec.get("surface") or SURFACE_BY_TERRAIN.get((spec.get("terrain") or {}).get("kind", ""), "grass")


def plan(spec):
    """-> (events, total seconds). Event: {t, dur, cat, vol, clip, spd, surf}. Only the hero makes sound effects."""
    ev, t0 = [], 0.0
    fps = float(spec.get("fps", 24))
    heroes = hero_ids(spec)
    for sh in spec["shots"]:
        surf = surface_of(spec, sh)
        for a in sh.get("actions", []):
            at = t0 + a.get("at", 0)
            dur = a.get("dur", sh["dur"] - a.get("at", 0))
            if a.get("char") not in heroes and not a.get("sfx"):
                continue
            fall = a.get("move", {}).get("mode") == "fall"
            cat = "fall" if fall else categorize(a["clip"])
            spd = a.get("speed", 1.0)
            if cat in ("steps_walk", "steps_run", "steps_sneak", "impact") and not fall:
                plants, hits = synced(a["clip"], at, dur, spd, fps)
                w = WEIGHT[cat]
                for t in plants:
                    ev.append(dict(t=t, dur=0.2, cat="step", vol=w, clip=a["clip"], spd=spd, surf=surf, run=cat == "steps_run"))
                for t in hits:
                    ev.append(dict(t=t, dur=0.4, cat="strike", vol=1.0, clip=a["clip"], spd=spd, surf=surf))
                continue
            ev.append(dict(t=at, dur=dur, cat=cat, clip=a["clip"], spd=spd, surf=surf))
        if sh.get("time"):
            ev.append(dict(t=t0, dur=sh["dur"], cat="amb_" + ("night" if sh["time"] in ("night", "midnight", "moonlit") else "day"),
                           clip="ambience", spd=1.0, surf=surf))
        if spec.get("whoosh_cuts"):
            ev.append(dict(t=t0, dur=sh["dur"], cat="whoosh_cut", clip="cut", spd=1.0, surf=surf))
        t0 += sh["dur"]
    return ev, t0


# ------------------------------------------------------------------------------------------------------------- narration
def narration_groups(spec):
    """Group narrated shots into flowing sentences: [[(shot_index, text, span), ...], ...]. A piece that does not end a sentence
    continues into the next narrated shot."""
    items = [(i, (sh.get("narration") or "").strip(), int(sh.get("narration_span", 1))) for i, sh in enumerate(spec["shots"])]
    items = [it for it in items if it[1]]
    return [[items[k] for k in g] for g in nar.groups([it[1] for it in items])]


GLUE_GAP = 1.2                                                                  # seconds a continuing piece may wait for its own shot before it is pulled in


def narrate(spec, total, narrator=None):
    """-> (voice float32 [total*SR], captions [(start, end, text)], notes). Hard-fails if a piece cannot fit before the next one starts."""
    N = int(SR * total)
    voice = np.zeros(N, np.float32)
    caps = []
    starts, t = [], 0.0
    for sh in spec["shots"]:
        starts.append(t); t += sh["dur"]
    narr = narrator
    if narr is None:                                                            # the engine the compiler timed the shots with speaks them (no mixing of voices)
        narr = nar.Narrator(engines=(spec.get("narrator") or {}).get("engine"), voice=spec.get("voice"))
        narr.prepare([" ".join(q[1] for q in g) for g in narration_groups(spec)])
    runs = []                                                                   # one run = audio spoken in one go (a piece, plus the pieces glued to it where the voice does not pause)
    for gi, g in enumerate(narration_groups(spec)):
        first = True
        for (i, text, span), x in zip(g, narr.pieces([q[1] for q in g])):
            if len(x) == 0 and not first and runs:
                runs[-1]["frags"].append((i, text)); continue
            runs.append(dict(i=i, x=x, frags=[(i, text)], cont=not first)); first = False
    prev_end = None
    for k, r in enumerate(runs):
        i, x = r["i"], r["x"]
        t0 = starts[i] + 0.15 + float(spec["shots"][i].get("narration_delay", 0.0))       # (held back until the picture shows what the first verb says)
        if r["cont"] and prev_end is not None and t0 - prev_end > GLUE_GAP:      # never leave a long silence inside one sentence
            narr.notes.append(f"shot {i}: sentence continues {t0 - prev_end:.0f}s before its shot - spoken right after the previous piece instead")
            t0 = prev_end + 0.35
        nxt = starts[runs[k + 1]["i"]] - 0.1 if k + 1 < len(runs) else total
        room = nxt - t0                                                         # may run on into following silent shots, never into the next line
        dur = len(x) / SR
        if dur > room:
            need = dur / room
            if need > nar.STRETCH_MAX:
                raise RuntimeError(f"narration shot {i}: {dur:.1f}s of speech does not fit {room:.1f}s (needs x{need:.2f} > {nar.STRETCH_MAX}) "
                                   "- shorten the text or lengthen the shot")
            x = nar.stretch(x, need * 1.02); dur = len(x) / SR
            if dur > room + 0.05:
                raise RuntimeError(f"narration shot {i}: still {dur:.2f}s after speed-up, room {room:.2f}s")
        s = int(t0 * SR)
        voice[s:s + len(x)] += x[:N - s]
        prev_end = t0 + dur
        tc = sum(max(len(t), 1) for _, t in r["frags"]); cur = t0                 # captions: the run's time shared out by text length
        for _, text in r["frags"]:
            fdur = dur * max(len(text), 1) / tc
            sents = [q.strip() for q in re.split(r"(?<=[.!?])\s+", text) if q.strip()]
            words = [max(len(q.split()), 1) for q in sents]; tw = sum(words); c0 = cur
            for q, w in zip(sents, words):
                seg = fdur * w / tw; caps.append((c0, c0 + seg, q)); c0 += seg
            cur += fdur
    narr.notes.append("engine " + narr.engine_id)
    return voice, caps, narr.notes


def tts(text, voice, speed=1.0):
    """Compatibility for older callers: one utterance as mono float32 at SR."""
    x = nar.Narrator(voice=voice).say(text)
    return nar.stretch(x, speed) if abs(speed - 1) > 0.005 else x


# ------------------------------------------------------------------------------------------------------------------- mix
def _put(stem, snd, t, gain=1.0, pan=0.0):
    i = int(t * SR)
    n = stem.shape[1]
    if i >= n or i < 0:
        return
    seg = snd[: n - i]
    stem[0, i:i + len(seg)] += seg * gain * math.cos((pan + 1) * math.pi / 4)
    stem[1, i:i + len(seg)] += seg * gain * math.sin((pan + 1) * math.pi / 4)


def render_events(ev, total, rng):
    """-> (sfx stem (2,N), spans of ambience [(t0,t1,kind)]). Footsteps and hits are mono-ish sources with a small left/right alternation."""
    N = int(SR * total) + SR
    stem = np.zeros((2, N), np.float32)
    spans, side = [], 1
    for e in ev:
        c, t, d = e["cat"], e["t"], e["dur"]
        if c == "step":
            g = STEP_GAIN.get(round(e.get("vol", 0.7), 2), 0.095) * sfx.db(rng.uniform(-2.0, 2.0))
            side = -side
            _put(stem, sfx.footstep(e.get("surf", "grass"), e.get("vol", 0.7), e.get("run", False)), max(t + rng.uniform(-0.004, 0.004), 0), g, 0.12 * side)
        elif c == "strike":
            _put(stem, sfx.swish(e.get("vol", 1.0)), max(t - 0.15, 0), 0.16)
            _put(stem, sfx.impact(1.0), t, 0.30 * e.get("vol", 1.0))
        elif c == "impact":
            _put(stem, sfx.impact(0.9), t + 0.05, 0.26)
        elif c == "engine":
            snd = sfx.engine(d, e["spd"])
            f = np.minimum(np.arange(len(snd)) / (0.3 * SR), 1) * np.minimum((len(snd) - np.arange(len(snd))) / (0.3 * SR), 1)
            _put(stem, snd * f, t, 0.12)
        elif c == "fall":
            _put(stem, sfx.fall(d), t, 0.30)
        elif c == "water":
            _put(stem, sfx.water(d), t, 0.1)
        elif c == "whoosh_cut" and t > 0:
            _put(stem, sfx.whoosh(0.5), max(t - 0.25, 0), 0.07)
        elif c in ("amb_day", "amb_night"):
            spans.append((t, t + d, c[4:]))
    return stem[:, : int(SR * total)], spans


def _gate(voice, hold=0.35, tau=0.2):
    g = ndimage.maximum_filter1d((np.abs(voice) > 0.004).astype(np.float32), int(hold * SR))
    a = math.exp(-1.0 / (tau * SR))
    return np.clip(signal.lfilter([1 - a], [1, -a], g[::-1])[::-1] * 0.5 + signal.lfilter([1 - a], [1, -a], g) * 0.5, 0, 1).astype(np.float32)


def mix(spec, ev, total, voice, attempt=0, music_on=True):
    """-> (stereo float32 (2,N), stems dict for QA). `attempt` > 0 makes the bed quieter (remedy for a failing noise-floor/ratio check)."""
    sfx.seed(7)
    rng = np.random.default_rng(11)
    N = int(SR * total)
    stem, spans = render_events(ev, total, rng)
    amb = sfx.bed(N, spans or [(0, total, "day")], wind_db=-43.0 - 6 * attempt) if attempt < 2 else np.zeros((2, N), np.float32)
    if attempt == 1:
        amb *= 0.7
    mus = sfx.music(total) * sfx.db(-6.0 * max(attempt - 1, 0)) if music_on else np.zeros((2, N), np.float32)
    mus = mus[:, :N]
    g = _gate(voice)
    mus = mus * (1 - 0.62 * g)
    amb = amb[:, :N] * (1 - 0.35 * g)
    stem = stem * (1 - 0.22 * g)
    stem_r = (stem * 0.7 + sfx.reverb(stem.mean(0), 1.6, 1.0)[:, :N] * 0.3) if stem.any() else stem
    vo = sfx.reverb(voice, 1.0, 0.14)[:, :N] if voice.any() else np.zeros((2, N), np.float32)
    out = vo + stem_r + mus + amb
    return out.astype(np.float32), dict(voice=voice, g=g, others=(stem_r + mus + amb))


# ---------------------------------------------------------------------------------------------------------------- mastering
def write_wav(path, x):
    x = np.clip(x, -1, 1)
    with wave.open(path, "wb") as w:
        w.setnchannels(x.shape[0]); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((x.T * 32767).astype(np.int16).tobytes())


def probe_dur(p):
    return float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", p]))


def master(mix_wav, out_wav, lufs):
    """Two-pass EBU R128 loudness normalisation (linear) with a true-peak ceiling at -1.5 dB."""
    tgt = f"I={lufs}:TP=-1.5:LRA=11"
    r = subprocess.run(["ffmpeg", "-hide_banner", "-y", "-i", mix_wav, "-af", f"highpass=f=30,loudnorm={tgt}:print_format=json", "-f", "null", "-"],
                       capture_output=True, text=True)
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", r.stderr, re.S)
    if not m:
        raise RuntimeError("master: loudnorm measurement failed: " + r.stderr[-400:])
    j = json.loads(m.group(0))
    af = (f"highpass=f=30,loudnorm={tgt}:measured_I={j['input_i']}:measured_LRA={j['input_lra']}:measured_TP={j['input_tp']}:"
          f"measured_thresh={j['input_thresh']}:offset={j['target_offset']}:linear=true,alimiter=limit=0.84:level=false")
    subprocess.check_call(["ffmpeg", "-y", "-v", "error", "-i", mix_wav, "-af", af, "-ar", str(SR), "-c:a", "pcm_s16le", out_wav])


def read_wav(path):
    with wave.open(path) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
        return x.reshape(-1, w.getnchannels()).T


def lufs_of(path):
    r = subprocess.run(["ffmpeg", "-hide_banner", "-i", path, "-af", "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True)
    i = re.findall(r"\n\s+I:\s+(-?[\d.]+) LUFS", r.stderr)
    p = re.findall(r"Peak:\s+(-?[\d.]+) dBFS", r.stderr)
    if not i:
        raise RuntimeError("audio QA: could not measure loudness: " + r.stderr[-300:])
    return float(i[-1]), float(p[-1]) if p else 0.0


def qa(master_wav, stems, ev, total, has_voice, expect_dur, out_path):
    """-> metrics dict, list of errors. The noise-floor check is what catches a constant hiss."""
    errs = []
    x = read_wav(master_wav).mean(0)
    lufs, peak = lufs_of(master_wav)
    want = TARGET_LUFS_VO if has_voice else TARGET_LUFS_NOVO
    if abs(lufs - want) > 1.5:
        errs.append(f"loudness {lufs:.1f} LUFS, wanted {want} +-1.5")
    if peak > -1.0:
        errs.append(f"true peak {peak:.1f} dBFS above -1.0")
    d = probe_dur(out_path)
    if abs(d - expect_dur) > 0.15:
        errs.append(f"duration {d:.2f}s != video {expect_dur:.2f}s")
    # bed-only windows: no speech, no sound event within [t-0.2, t+0.6]
    hop = int(0.5 * SR)
    busy = np.zeros(len(x) // hop + 1, bool)
    for e in ev:
        if e["cat"] in ("step", "strike", "impact", "fall", "engine", "water", "dance", "whoosh_cut"):
            a, b = e["t"] - 0.2, e["t"] + max(e["dur"], 0.4) + 0.2
            busy[max(int(a * 2), 0):int(b * 2) + 1] = True
    sos = signal.butter(4, (4000, 16000), "bandpass", fs=SR, output="sos")
    hf = signal.sosfilt(sos, x)
    vg = stems["g"]
    levels = []
    for k in range(len(x) // hop):
        s = slice(k * hop, (k + 1) * hop)
        if busy[k] or vg[s].max() > 0.02:
            continue
        levels.append(20 * math.log10(float(np.sqrt(np.mean(hf[s] ** 2))) + 1e-9))
    m = dict(lufs=round(lufs, 1), true_peak=round(peak, 1), quiet_windows=len(levels))
    if len(levels) >= 4:
        med, p90 = float(np.median(levels)), float(np.percentile(levels, 90))
        m.update(hf_median_db=round(med, 1), hf_p90_db=round(p90, 1))
        if med > HF_MEDIAN_MAX or p90 > HF_P90_MAX:
            errs.append(f"noise floor: 4-16 kHz median {med:.1f} / p90 {p90:.1f} dBFS in quiet moments (limits {HF_MEDIAN_MAX} / {HF_P90_MAX}) - audible hiss")
    if has_voice:
        sp = stems["g"] > 0.5
        v = stems["voice"][sp]
        o = stems["others"][:, sp].mean(0)
        if len(v) > SR:
            ratio = 20 * math.log10(float(np.sqrt(np.mean(v ** 2))) + 1e-9) - 20 * math.log10(float(np.sqrt(np.mean(o ** 2))) + 1e-9)
            m["voice_over_bed_db"] = round(ratio, 1)
            if ratio < VOICE_OVER_BED_MIN:
                errs.append(f"voice only {ratio:.1f} dB above the bed while speaking (need >= {VOICE_OVER_BED_MIN})")
    return m, errs


def srt_time(t):
    ms = int(round(t * 1000)); return f"{ms//3600000:02d}:{ms//60000%60:02d}:{ms//1000%60:02d},{ms%1000:03d}"


def write_srt(path, caps):
    with open(path, "w") as f:
        for i, (a, b, q) in enumerate(caps, 1):
            f.write(f"{i}\n{srt_time(a)} --> {srt_time(b)}\n{q}\n\n")


def main():
    shots, vin, vout = sys.argv[1:4]
    with open(shots) as f:
        spec = json.load(f)
    ev, total = plan(spec)
    vd = probe_dur(vin)
    if abs(vd - total) > 0.2:
        raise RuntimeError(f"audio: video {vd:.2f}s vs shot list {total:.2f}s")
    voice, caps, notes = narrate(spec, vd)
    base = os.path.splitext(vout)[0]
    history, last_errs = [], []
    for attempt in range(3):
        sfx.seed(7)
        m, stems = mix(spec, ev, vd, voice, attempt, music_on="--no-music" not in sys.argv)
        if not m.any():
            raise RuntimeError("audio: nothing synthesized")
        write_wav(base + "_mix.wav", m)
        master(base + "_mix.wav", base + ".wav", TARGET_LUFS_VO if caps else TARGET_LUFS_NOVO)
        subprocess.check_call(["ffmpeg", "-y", "-v", "error", "-i", base + ".wav", "-c:a", "aac", "-b:a", "192k", base + "_probe.m4a"])
        metrics, errs = qa(base + ".wav", stems, ev, vd, bool(caps), vd, base + ".wav")
        metrics["attempt"] = attempt
        history.append(dict(metrics=metrics, errors=errs))
        print(f"audio attempt {attempt}: {metrics} {'OK' if not errs else 'FAIL ' + '; '.join(errs)}")
        last_errs = errs
        if not errs:
            break
    for p in (base + "_mix.wav", base + "_probe.m4a"):
        if os.path.exists(p):
            os.remove(p)
    json.dump(dict(events=ev, uncategorized_clips=sorted(set(UNCATEGORIZED)), narration_notes=notes, history=history), open(base + "_audio.json", "w"), indent=1)
    if last_errs:
        raise RuntimeError("audio QA FAILED after remedies: " + "; ".join(last_errs))
    vcodec, vf = ["-c:v", "copy"], []
    if caps:
        write_srt(base + ".srt", caps)
        if "--burn" in sys.argv and "--no-burn" not in sys.argv:
            style = "FontName=DejaVu Sans,FontSize=22,Bold=1,Outline=2,Shadow=0,MarginV=36,Alignment=2"
            vf = ["-vf", f"subtitles={base}.srt:force_style='{style}'"]
            vcodec = ["-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p"]
    subprocess.check_call(["ffmpeg", "-y", "-v", "error", "-i", vin, "-i", base + ".wav", "-map", "0:v", "-map", "1:a", *vf, *vcodec,
                           "-c:a", "aac", "-b:a", "192k", "-shortest", vout])
    final = history[-1]["metrics"]
    print(f"audio OK: {len(ev)} events, {len(caps)} captions, {final['lufs']} LUFS, peak {final['true_peak']} dBFS, narrator {sorted(set(n.split(':')[0] for n in notes)) or 'ok'}")


if __name__ == "__main__":
    main()
