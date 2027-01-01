"""props._get_texture: an optional map (normal/roughness/...) that every mirror lacks is skipped with a report; colour textures and transient failures stay hard errors."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "scenes"))
import props

fails = []
def check(name, ok):
    print(("PASS " if ok else "FAIL ") + name)
    if not ok: fails.append(name)

props.catalog = lambda: {"repos": {"repo": "sha"}}
it = {"kit": "K", "n": "N", "r": "repo"}
def gone(urls, dst): raise RuntimeError("asset fetch failed after retries: u (2 mirror(s), 2 without the file): HTTP Error 404: Not Found")
def flaky(urls, dst): raise RuntimeError("asset fetch failed after retries: u (2 mirror(s), 0 without the file): HTTP Error 503")
props._get = gone
try:
    props._get_texture(it, "a/T_Trim_Furniture_Normal.png", "/tmp/x"); check("a normal map missing on every mirror is skipped", True)
except RuntimeError:
    check("a normal map missing on every mirror is skipped", False)
try:
    props._get_texture(it, "a/T_Trim_Furniture_BaseColor.png", "/tmp/x"); check("a missing colour texture is still a hard error", False)
except RuntimeError:
    check("a missing colour texture is still a hard error", True)
props._get = flaky
try:
    props._get_texture(it, "a/T_x_Normal.png", "/tmp/x"); check("a transient network failure is still a hard error", False)
except RuntimeError:
    check("a transient network failure is still a hard error", True)

print("ALL PASS" if not fails else f"FAILED: {fails}")
sys.exit(1 if fails else 0)
