"""Natural-language input: a local LLM (Ollama, open weights) fills the problem profile.

The model only proposes values for the twelve profile fields; the user confirms them
before anything is recommended. Responses are cached by a hash of (model, prompt,
options), so the same description always yields the same profile.
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.request

from .problems import dimensions
from .sources import RESULTS

MODEL = "ministral-3:8b"
URL = "http://127.0.0.1:11434/api/chat"
CACHE = RESULTS / "llm_cache.jsonl"


def parse_prompt(text: str) -> str:
    dims = dimensions()
    spec = "\n".join(f"- {d}: one of {vals}" for d, vals in dims.items())
    return ("Characterise the optimisation problem below. For every field choose exactly one allowed value. "
            "real_time is true only if decisions are needed within seconds or less, continuously. "
            "Answer with JSON only, one key per field.\n" + spec + f"\n\nProblem: {text}\n")


def parse_schema() -> dict:
    dims = dimensions()
    return {"type": "object", "properties": {d: {"enum": v} for d, v in dims.items()}, "required": list(dims)}


def _load_cache() -> dict:
    out = {}
    if CACHE.exists():
        for line in CACHE.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                out[r["key"]] = r
    return out


_CACHE = None


def chat(prompt: str, schema: dict, temperature: float = 0.0, seed: int = 0, num_predict: int = 900) -> dict:
    global _CACHE
    if _CACHE is None:
        _CACHE = _load_cache()
    opts = {"temperature": temperature, "seed": seed, "num_ctx": 8192, "num_predict": num_predict}
    key = hashlib.sha256(json.dumps([MODEL, prompt, opts, schema], sort_keys=True).encode()).hexdigest()
    if key in _CACHE:
        return _CACHE[key]
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "format": schema,
            "stream": False, "options": opts}
    t0 = time.time()
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    d = json.loads(urllib.request.urlopen(req, timeout=1200).read())
    rec = {"key": key, "model": MODEL, "options": opts, "content": d["message"]["content"],
           "eval_count": d.get("eval_count"), "seconds": round(time.time() - t0, 1)}
    RESULTS.mkdir(exist_ok=True)
    with open(CACHE, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")
    _CACHE[key] = rec
    return rec
