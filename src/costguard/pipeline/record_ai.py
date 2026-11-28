"""Send every judge prompt the demo builds to a real model once, and record the answers.

The public page cannot hold an API key, so the real answers are recorded here and baked into the page.
The key is read from the environment and never written anywhere.

    DEEPSEEK_API_KEY=... python pipeline/record_ai.py            # data/ai_prompts.json -> data/ai_recorded.json
"""
import json
import os
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
URL, MODEL = "https://api.deepseek.com/chat/completions", "deepseek-chat"


def call(key, sys_prompt, user):
    body = json.dumps({"model": MODEL, "temperature": 0, "response_format": {"type": "json_object"},
                       "messages": [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user}]}).encode()
    req = urllib.request.Request(URL, data=body, headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=120) as r:
        d = json.loads(r.read())
    return d, round(time.time() - t0, 2)


def main():
    key = os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        sys.exit("set DEEPSEEK_API_KEY")
    prompts = json.loads((ROOT / "data" / "ai_prompts.json").read_text())
    out = {"model": MODEL, "provider": "DeepSeek API", "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "temperature": 0, "answers": {}}
    for p in prompts:
        d, secs = call(key, p["sys"], p["user"])
        text = d["choices"][0]["message"]["content"]
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = None
        u = d.get("usage", {})
        out["answers"][p["key"]] = {"raw": text, "parsed": parsed, "model": d.get("model", MODEL), "seconds": secs,
                                    "input_tokens": u.get("prompt_tokens"), "output_tokens": u.get("completion_tokens"),
                                    "cached_tokens": u.get("prompt_cache_hit_tokens")}
        pa = parsed or {}
        print(f"{p['key']:22s} {pa.get('verdict')!s:9s} {pa.get('action')!s:6s} conf={pa.get('confidence')}  "
              f"{u.get('prompt_tokens')}/{u.get('completion_tokens')} tok {secs}s")
    (ROOT / "data" / "ai_recorded.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
