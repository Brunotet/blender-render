"""Hard-fail if any asset is missing from assets/LICENSES.json or has a license that needs attribution.
Fetched skies (assets/sky/*.hdr) are gated by assets/sky/PROVENANCE.json: every file needs a CC0-1.0 entry."""
import json, os, sys
m = json.load(open("assets/LICENSES.json"))
ok, bad = set(m["allowed"]), []
listed = {a["path"] for a in m["assets"]}
for a in m["assets"]:
    if a["license"] not in ok: bad.append(f"{a['path']}: license {a['license']} not allowed")
    if not os.path.exists(a["path"]) and not a["path"].startswith("scenes/"): bad.append(f"{a['path']}: listed but missing")
sky_prov = {}
if os.path.isdir("assets/sky"):
    pp = "assets/sky/PROVENANCE.json"
    if not os.path.exists(pp):
        bad.append("assets/sky: files present but PROVENANCE.json missing")
    else:
        sky_prov = {v["file"]: v for v in json.load(open(pp)).values()}
for root in ("assets",):          # scenes/ is our own code (Original) and needs no entry
    for d, _, fs in os.walk(root):
        for f in fs:
            p = os.path.join(d, f).replace("\\", "/")
            if f.endswith((".pyc", "LICENSES.json")) or "__pycache__" in p: continue
            if p.startswith("assets/sky/"):
                if f == "PROVENANCE.json": continue
                e = sky_prov.get(p)
                if not e: bad.append(f"{p}: not in sky PROVENANCE.json")
                elif e.get("license") not in ok: bad.append(f"{p}: license {e.get('license')} not allowed")
                continue
            if p not in listed: bad.append(f"{p}: not in LICENSES.json")
if bad:
    sys.exit("FATAL license check:\n" + "\n".join(bad))
print("license check ok:", len(listed), "assets,", len(sky_prov), "skies")
