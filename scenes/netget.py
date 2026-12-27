"""Asset download that survives a hiccup.  Pure python (no bpy), proven by tests/test_netget.py.

Fourteen render chunks start together and all fetch the same files; a mirror that answers 503 ("max_conn reached") for a moment must not kill a three-hour render.
So: every mirror is tried in turn, rounds repeat with exponential backoff and random jitter (parallel jobs must not retry in lockstep), a file that is permanently
gone on one mirror (403/404) is dropped from the rounds, and only when every mirror has failed for the whole time does it hard-fail (never a silent fallback)."""
import os, random, time, urllib.error, urllib.request


def _open(url):
    req = urllib.request.Request(url, headers={"User-Agent": "blender-render"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def get(urls, dst, rounds=8, opener=None, sleep=time.sleep, jitter=random.random):
    """Download the first mirror in `urls` that answers into `dst` (atomically); returns the url used.  A non-empty `dst` is a cache hit."""
    urls = [urls] if isinstance(urls, str) else list(urls)
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return None
    fetch, dead, last = opener or _open, set(), None
    for rnd in range(rounds):
        for u in urls:
            if u in dead:
                continue
            try:
                data = fetch(u)
                if not data:
                    raise RuntimeError("empty body")
                tmp = dst + ".part"
                with open(tmp, "wb") as f:
                    f.write(data)
                os.replace(tmp, dst)
                return u
            except Exception as e:
                last = e
                if isinstance(e, urllib.error.HTTPError) and e.code in (403, 404):
                    dead.add(u)                                   # permanent on this mirror: the next one may still have it
        if len(dead) == len(urls):
            break
        sleep(min(2 ** rnd, 20) * (0.5 + jitter()))
    raise RuntimeError(f"asset fetch failed after retries: {urls[0]} ({len(urls)} mirror(s), {len(dead)} without the file): {last}")
