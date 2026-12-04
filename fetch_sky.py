"""Fetch CC0 HDRI skies listed in gen/sky.json into assets/sky/<name>.hdr and write assets/sky/PROVENANCE.json
(slug, author, license, source URL, sha256, bytes). Hard-fails on HTTP error, non-HDR payload, or non-CC0 license."""
import hashlib, json, os, subprocess, sys, time
spec = json.load(open("gen/sky.json"))
if spec["license"] != "CC0-1.0":
    sys.exit("FATAL: only CC0-1.0 skies are allowed")
os.makedirs("assets/sky", exist_ok=True)
prov = {}
for name, e in spec["skies"].items():
    url = f"https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/{e['res']}/{e['slug']}_{e['res']}.hdr"
    dst = f"assets/sky/{name}.hdr"; last = None
    for a in range(1, 4):
        r = subprocess.run(["curl", "-fL", "--retry", "2", "-o", dst, url])
        if r.returncode == 0 and os.path.exists(dst) and open(dst, "rb").read(10).startswith(b"#?"):
            last = None; break
        last = f"curl rc={r.returncode} or not a Radiance .hdr: {url}"; time.sleep(2 * a)
    if last:
        sys.exit("FATAL: " + last)
    b = open(dst, "rb").read()
    prov[name] = {"file": dst, "slug": e["slug"], "author": e["author"], "license": "CC0-1.0",
                  "license_url": spec["license_url"], "url": url, "sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b)}
json.dump(prov, open("assets/sky/PROVENANCE.json", "w"), indent=1)
print("fetched skies", sorted(prov))
