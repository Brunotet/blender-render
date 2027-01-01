"""Builds every agent-designed prop of a shot list inside real Blender, one fresh scene each, and reports what happened.

    python scenes/propcheck.py scenes/shots/<name>.json out.json [prop id]

The story compiler cannot run Blender, so code the agent wrote for a prop is only *validated* there. This is the other half: it RUNS the code with the very
same call the renderer makes (propgen.build, same seed and sizes) and writes [{"id", "ok", "error", "faces", "bbox", "notes"}, ...] for story/propcheck.py,
which sends the failures back to the agent and, when it cannot be repaired, swaps in the catalogue model. Exit code 0 whenever the check itself ran."""
import json
import os
import sys
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def check_all(bpy, props, only=None):
    import propgen
    out, seen = [], {}
    for p in props:
        b = p.get("build")
        if not isinstance(b, dict) or (only is not None and p.get("id") != only):
            continue
        code = b.get("code")
        seed = int(p["seed"]) if "seed" in p else zlib.crc32(str(p.get("id", str(code)[:60])).encode())
        sig = json.dumps([code, seed, p.get("height"), p.get("length"), p.get("width"), b.get("anchors")], sort_keys=True, default=str)
        if sig in seen:                                            # the same builder, seed and size again: one build answers for all
            out.append({**seen[sig], "id": p.get("id")})
            continue
        bpy.ops.wm.read_factory_settings(use_empty=True)
        rec = {"id": p.get("id"), "ok": False, "error": "", "faces": 0, "bbox": None, "notes": []}
        try:
            if not isinstance(code, str):
                raise RuntimeError("\"build\" has no code")
            top, anchors, rep = propgen.build(bpy, code, height=p.get("height"), length=p.get("length"), width=p.get("width"), seed=seed, anchors=b.get("anchors"))
            rec.update(ok=True, faces=int(rep.get("faces", 0)), bbox=rep.get("bbox"), notes=list(rep.get("notes", []))[:8], anchors=sorted(anchors or {}))
        except Exception as e:                                     # the whole point: whatever the code does wrong is reported, not raised
            rec["error"] = f"{type(e).__name__}: {str(e)[:900]}"
        seen[sig] = rec
        out.append(rec)
    return out


def main():
    import bpy
    spec = json.load(open(sys.argv[1]))
    res = check_all(bpy, spec.get("props", []), only=sys.argv[3] if len(sys.argv) > 3 else None)
    json.dump(res, open(sys.argv[2], "w"), indent=1, default=str)
    bad = [r for r in res if not r["ok"]]
    print(f"propcheck: {len(res)} designed props, {len(bad)} failed", flush=True)
    for r in bad:
        print(f"  FAIL {r['id']}: {r['error'][:300]}", flush=True)


if __name__ == "__main__":
    main()
