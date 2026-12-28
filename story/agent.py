#!/usr/bin/env python3
"""The Joj agent: an extra, smarter model that the story machine asks FIRST and double-checks.

It is reached through the n8n "LLM Relay" webhook (the agent's key lives in n8n only, never in this repo):

    env: STORY_LLM_URL, STORY_LLM_KEY      (already set in the workflows)   STORY_AGENT=0 switches the agent off everywhere

A request with {"agent": true} is tried on the agent first; the relay falls back to its Groq / Hugging Face models by itself when the agent is down,
slow, or its reply is not valid JSON (for JSON requests). `call` therefore returns WHO answered, so every report can say so.

The agent's text is ADVICE or DATA. Nothing here ever executes it: callers validate it against the live vocabulary and the compiler judges the result.
"""
import json, os, time, urllib.error, urllib.request

AGENT_MODEL = "joj-agent"


class AgentError(Exception):
    pass


def enabled():
    return bool(os.environ.get("STORY_LLM_URL") and os.environ.get("STORY_LLM_KEY")) and os.environ.get("STORY_AGENT", "1") != "0"


def _post(url, key, body, timeout):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"content-type": "application/json", "x-relay-key": key, "user-agent": "story-agent"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


post = _post            # tests replace this


def call(system, user, json_mode=True, max_tokens=3000, tries=2, timeout=290, sleep=time.sleep):
    """-> (text, model). `model` is AGENT_MODEL when the agent answered, else the fallback model the relay used.
    Raises AgentError when nobody answered (after `tries` attempts) or the relay refuses the key."""
    url, key = os.environ.get("STORY_LLM_URL"), os.environ.get("STORY_LLM_KEY")
    if not url or not key:
        raise AgentError("STORY_LLM_URL / STORY_LLM_KEY are not set")
    body = {"system": system, "prompt": user, "json": json_mode, "max_tokens": max_tokens, "temperature": 0.4, "agent": True}
    err, wait = "", 10
    for n in range(tries):
        t0 = time.time()
        try:
            d = post(url, key, body, timeout)
            if d.get("ok") and d.get("text"):
                return d["text"], str(d.get("model") or "")
            err = str(d.get("error") or "empty reply")
        except urllib.error.HTTPError as e:
            if e.code in (400, 401, 403, 404):
                raise AgentError(f"relay refused the request (HTTP {e.code})")
            err = f"HTTP {e.code}"
        except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError, OSError) as e:
            err = repr(e)
        print(f"  agent attempt {n + 1}/{tries} failed after {time.time() - t0:.0f}s ({err})", flush=True)
        if n + 1 < tries:
            sleep(wait)
            wait *= 2
    raise AgentError(f"no model answered after {tries} attempts: {err}")


def extract_json(text):
    import re
    t = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text.strip())
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        pass
    a, b = t.find("{"), t.rfind("}")
    if a < 0 or b <= a:
        raise ValueError("no JSON object in the reply")
    return json.loads(t[a:b + 1])


if __name__ == "__main__":                      # python story/agent.py "question" [--json]   (a one-shot probe, used by the agent-test workflow)
    import sys
    q = " ".join(a for a in sys.argv[1:] if a != "--json")
    t0 = time.time()
    txt, who = call("", q, json_mode="--json" in sys.argv, tries=1)
    print(f"answered by {who} in {time.time() - t0:.0f}s\n{txt}")
