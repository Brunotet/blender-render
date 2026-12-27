"""Offline tests of the asset downloader (fake network, fake clock).   python tests/test_netget.py"""
import os, sys, tempfile, urllib.error
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scenes"))
import netget

fails = []
def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  {info}" if info and not ok else ""))
    if not ok:
        fails.append(name)

def http(code):
    return urllib.error.HTTPError("u", code, "x", {}, None)

class Net:
    def __init__(self, script): self.script, self.calls = script, []
    def __call__(self, url):
        self.calls.append(url); r = self.script.get(url, [b"data"]); r = r.pop(0) if len(r) > 1 else r[0]
        if isinstance(r, Exception): raise r
        return r

tmp = tempfile.mkdtemp(); naps = []
nap = naps.append
A, B = "https://a/x.glb", "https://b/x.glb"

net = Net({A: [http(503), http(503), http(503), b"ok"]})
used = netget.get(A, os.path.join(tmp, "1", "x.glb"), opener=net, sleep=nap, jitter=lambda: 0.5)
check("a mirror that answers 503 for a while is retried until it answers", used == A and open(os.path.join(tmp, "1", "x.glb"), "rb").read() == b"ok" and len(net.calls) == 4, str(net.calls))
check("it waits longer after each failed round (backoff)", naps[:3] == [1.0, 2.0, 4.0], str(naps))
naps.clear()
net = Net({A: [http(503)], B: [b"fine"]})
used = netget.get([A, B], os.path.join(tmp, "2", "x.glb"), opener=net, sleep=nap, jitter=lambda: 0.5)
check("when the first mirror is down the second one serves it, at once", used == B and net.calls == [A, B] and not naps)
net = Net({A: [http(404)], B: [http(503), b"fine"]})
used = netget.get([A, B], os.path.join(tmp, "3", "x.glb"), opener=net, sleep=nap, jitter=lambda: 0.5)
check("a mirror without the file (404) is dropped from the later rounds", used == B and net.calls == [A, B, B], str(net.calls))
net = Net({A: [http(404)], B: [http(404)]})
try:
    netget.get([A, B], os.path.join(tmp, "4", "x.glb"), opener=net, sleep=nap); ok = False
except RuntimeError as e:
    ok = "asset fetch failed" in str(e)
check("a file nobody has is a hard failure, at once (no endless waiting)", ok and len(net.calls) == 2)
net = Net({A: [http(503)], B: [OSError("reset")]})
naps.clear()
try:
    netget.get([A, B], os.path.join(tmp, "5", "x.glb"), rounds=5, opener=net, sleep=nap); ok = False
except RuntimeError as e:
    ok = "reset" in str(e) or "503" in str(e)
check("when every mirror keeps failing it hard-fails after the rounds, naming the cause", ok and len(net.calls) == 10 and len(naps) == 5, f"{len(net.calls)} {len(naps)}")
net = Net({A: [b""]})
try:
    netget.get(A, os.path.join(tmp, "6", "x.glb"), rounds=2, opener=net, sleep=nap); ok = False
except RuntimeError as e:
    ok = "empty body" in str(e)
check("an empty answer is a failure, never a file", ok and not os.path.exists(os.path.join(tmp, "6", "x.glb")))
net = Net({A: [b"new"]})
netget.get(A, os.path.join(tmp, "1", "x.glb"), opener=net, sleep=nap)
check("a file that is already there is a cache hit (no download)", not net.calls and open(os.path.join(tmp, "1", "x.glb"), "rb").read() == b"ok")
import random
js = {netget.random.random() for _ in range(5)}
check("jitter is random by default (parallel jobs do not retry in lockstep)", len(js) > 1)
print("ALL PASS" if not fails else f"FAILED: {fails}")
sys.exit(1 if fails else 0)
