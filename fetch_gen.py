"""Download GPU-generated assets (hard-fails on any problem, retries transient errors):
 - gen/organs.json -> gen/organs/<name>.glb + manifest.json
 - gen/props.json  -> gen/props/<prompt_with_underscores>.glb   (used by {"gen": prompt} props; optional file)"""
import json, os, subprocess, sys, time

def get(repo, ent, dst):
    url = f"https://github.com/{repo}/releases/download/{ent['release']}/{ent['file']}"
    last = None
    for attempt in range(1, 4):
        r = subprocess.run(["curl", "-fL", "--retry", "3", "-o", dst, url])
        if r.returncode == 0 and os.path.exists(dst):
            head = open(dst, "rb").read(4)
            if os.path.getsize(dst) >= 1000 and head == b"glTF":
                return
            last = f"{dst}: not a GLB or too small ({os.path.getsize(dst)} bytes)"
        else:
            last = f"curl rc={r.returncode} for {url}"
        time.sleep(2 * attempt)
    sys.exit(f"FATAL: {last}")

spec = json.load(open("gen/organs.json"))
os.makedirs("gen/organs", exist_ok=True)
man = {}
for name, ent in spec["organs"].items():
    get(spec["repo"], ent, f"gen/organs/{name}.glb")
    man[name] = {"file": f"{name}.glb", "rot": ent.get("rot", [0, 0, 0])}
    for k in ("holder", "replaces", "mirror"):
        if k in ent:
            man[name][k] = ent[k]
json.dump(man, open("gen/organs/manifest.json", "w"))
print("fetched organs", sorted(man))

if os.path.exists("gen/props.json"):
    ps = json.load(open("gen/props.json"))
    os.makedirs("gen/props", exist_ok=True)
    for prompt, ent in ps["props"].items():
        get(ps["repo"], ent, "gen/props/" + prompt.replace(" ", "_") + ".glb")
    print("fetched props", sorted(ps["props"]))
