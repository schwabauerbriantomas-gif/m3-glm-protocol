"""Minimal OpenAI-compatible chat + embeddings client (stdlib only)."""
import json
import urllib.request

from .config import cfg


class LLMError(Exception):
    pass


def chat(prompt: str, max_tokens: int = 700, temperature: float = 0.2) -> str:
    c = cfg()
    if not c["base_url"] or not c["api_key"]:
        raise LLMError("GLM_BASE_URL / GLM_API_KEY not set")
    body = json.dumps({
        "model": c["model"],
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }).encode()
    req = urllib.request.Request(
        f"{c['base_url']}/chat/completions", body,
        {"Content-Type": "application/json",
         "Authorization": f"Bearer {c['api_key']}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        resp = json.loads(r.read())
    try:
        return resp["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError) as e:
        raise LLMError(f"unexpected response shape: {e}: {str(resp)[:200]}") from e


def embed(text: str) -> list:
    c = cfg()
    if not c["embed_url"]:
        raise LLMError("EMBED_URL not set")
    body = json.dumps({"input": [text], "model": c["embed_model"],
                       "prompt_name": "Retrieval-query"}).encode()
    req = urllib.request.Request(
        c["embed_url"], body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())["data"][0]["embedding"]
