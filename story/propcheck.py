"""Blender-side check of the agent's props, with a repair loop and a catalogue backup.

    python story/propcheck.py scenes/shots/<name>.json [--report story/<name>.propcheck.json] [--rounds 3]

The story compiler only VALIDATES the builder code the agent writes for a prop (it has no Blender). Here every designed prop is BUILT in real Blender
(scenes/propcheck.py); a crash goes back to the agent together with Blender's own error and the offending line (prop_design.repair_runtime), the corrected
design replaces the broken one in the shot list and in story/propcache, and the check runs again. A prop that is still broken after the last round is
swapped for the catalogue model the compiler embedded as "fallback" (reported, and the platform that needed its deck is dropped). With no backup the step
hard-fails: a broken prop never reaches the GPU render. Exit 0 = every designed prop builds (repaired or replaced), 1 = something could not be fixed."""
import argparse
import concurrent.futures as cf
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "scenes"))


def blender_check(shots_path, out_path="/tmp/propcheck_out.json"):
    """Run scenes/propcheck.py (real Blender) over the shot list. One crashing process falls back to one process per prop, so a hard crash is pinned on its prop."""
    script = os.path.join(ROOT, "scenes", "propcheck.py")
    if os.path.exists(out_path):
        os.remove(out_path)
    r = subprocess.run([sys.executable, script, shots_path, out_path], capture_output=True, text=True, timeout=1200)
    print((r.stdout or "").strip()[-2000:], flush=True)
    if os.path.exists(out_path):
        return json.load(open(out_path))
    print("propcheck: Blender died during the batch; checking the props one by one\n" + (r.stderr or "")[-800:], flush=True)
    spec = json.load(open(shots_path))
    out = []
    for p in spec.get("props", []):
        if not isinstance(p.get("build"), dict):
            continue
        if os.path.exists(out_path):
            os.remove(out_path)
        r = subprocess.run([sys.executable, script, shots_path, out_path, str(p.get("id"))], capture_output=True, text=True, timeout=600)
        if os.path.exists(out_path):
            out.extend(json.load(open(out_path)))
        else:
            out.append({"id": p.get("id"), "ok": False, "error": f"Blender crashed while building this prop (exit {r.returncode}): {(r.stderr or r.stdout)[-400:]}"})
    return out


def _props_of(spec):
    return {p["id"]: p for p in spec.get("props", []) if isinstance(p.get("build"), dict)}


def run(shots_path, rounds=3, check=blender_check, repair=None, workers=4, find_cached=None):
    """Returns the report dict (ok, repaired, fallbacks, failed, rounds); rewrites shots_path when something changed."""
    import prop_design
    repair = repair or prop_design.repair_runtime
    find_cached = find_cached or prop_design.find_cached
    spec = json.load(open(shots_path))
    rep = {"checked": len(_props_of(spec)), "repaired": [], "fallbacks": [], "failed": [], "rounds": 0}
    if not rep["checked"]:
        return {**rep, "ok": True}
    dead = set()                                            # builder codes the agent could not repair: not asked again
    changed = False
    bad = []
    for rnd in range(rounds + 1):
        results = check(shots_path)
        bad = [r for r in results if not r.get("ok")]
        rep["rounds"] = rnd
        if not bad:
            break
        for r in bad:
            print(f"round {rnd}: {r['id']} FAILED: {str(r.get('error'))[:300]}", flush=True)
        if rnd == rounds:
            break
        by_id = _props_of(spec)
        groups = {}
        for r in bad:
            p = by_id.get(r["id"])
            if p and p["build"]["code"] not in dead:
                groups.setdefault(p["build"]["code"], []).append(r)
        if not groups:
            break

        def fix(item):
            code, rs = item
            hit = find_cached(code)
            if not hit:
                return code, None, "no cached design holds this code, so there is nothing to repair"
            try:
                return code, repair(dict(hit[1]), rs[0]["error"]), None
            except Exception as e:                           # AgentError / PropDesignError: reported, then the backup takes over
                return code, None, f"{type(e).__name__}: {str(e)[:300]}"

        with cf.ThreadPoolExecutor(max_workers=max(1, min(workers, len(groups)))) as ex:
            outcomes = list(ex.map(fix, groups.items()))
        progress = False
        for code, new, err in outcomes:
            ids = [r["id"] for r in groups[code]]
            if new is None:
                dead.add(code)
                print(f"round {rnd}: repair of {ids} impossible: {err}", flush=True)
                continue
            for p in spec["props"]:
                if isinstance(p.get("build"), dict) and p["build"].get("code") == code:
                    p["build"]["code"] = new["code"]
            changed = progress = True
            rep["repaired"].append({"ids": ids, "round": rnd + 1, "error": str(groups[code][0]["error"])[:300], "model": new.get("model", "")})
            print(f"round {rnd}: the agent rewrote the builder for {ids}", flush=True)
        if not progress:                                    # the agent could not help with anything: no point in building the same code again
            break
        json.dump(spec, open(shots_path, "w"), indent=1)

    by_id = _props_of(spec)
    for r in bad:                                           # whatever is still broken: the catalogue backup, or a hard fail
        p = by_id.get(r["id"])
        fb = (p or {}).get("fallback")
        if p and fb and fb.get("asset"):
            p.pop("build", None)
            p.pop("fallback", None)
            p["asset"] = fb["asset"]
            spec["platforms"] = [q for q in spec.get("platforms", []) if q.get("prop") != p["id"]]
            rep["fallbacks"].append({"id": p["id"], "asset": fb["asset"], "error": str(r.get("error"))[:300]})
            changed = True
            print(f"FALLBACK {p['id']}: catalogue model {fb['asset']['kit']}/{fb['asset']['n']} stands in (designed builder: {str(r.get('error'))[:200]})", flush=True)
        else:
            rep["failed"].append({"id": r["id"], "error": str(r.get("error"))[:600]})
    if changed:
        json.dump(spec, open(shots_path, "w"), indent=1)
    rep["ok"] = not rep["failed"]
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("shots")
    ap.add_argument("--report", default="")
    ap.add_argument("--rounds", type=int, default=3)
    a = ap.parse_args()
    rep = run(a.shots, rounds=a.rounds)
    if a.report:
        json.dump(rep, open(a.report, "w"), indent=1)
    print(json.dumps(rep, indent=1))
    if rep["failed"]:
        print(f"::error::{len(rep['failed'])} designed props cannot be built and have no catalogue backup", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
