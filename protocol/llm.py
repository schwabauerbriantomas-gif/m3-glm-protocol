"""Minimal OpenAI-compatible chat + embeddings client (stdlib only).

Design rules — each one is a regression test in tests/test_protocol.py:
  * an empty completion is never handed back as if it were an answer: the call is
    retried with reasoning off and a growing budget, then raises EmptyAnswer;
  * a persistent HTTP 4xx fails immediately carrying the provider's message;
  * transport errors, 429 and 5xx are retried with backoff;
  * token usage is accounted per thread, so a bench can attribute it per question.
"""
from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request

from .config import cfg

RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}
# texts per embeddings request. Queries are single short texts; a DOCUMENT is
# up to ~2,000 tokens and costs ~0.45 GB of GPU memory per text on the server,
# so 64 in one request exhausted a 24 GB card (measured 2026-11-26).
EMBED_BATCH = 16
_EMPTY = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}


class LLMError(Exception):
    """A chat/embedding call failed."""


class EmptyAnswer(LLMError):
    """The model produced no visible content."""


_usage = threading.local()


def reset_usage() -> None:
    _usage.n = dict(_EMPTY)


def take_usage() -> dict:
    """Usage of the current thread since the last reset; resets the counter."""
    n = dict(getattr(_usage, "n", None) or _EMPTY)
    reset_usage()
    return n


def _account(d: dict) -> None:
    n = getattr(_usage, "n", None)
    if n is None:
        reset_usage()
        n = _usage.n
    u = d.get("usage") or {}
    n["calls"] += 1
    n["prompt_tokens"] += int(u.get("prompt_tokens") or 0)
    n["completion_tokens"] += int(u.get("completion_tokens") or 0)


def _call(url: str, body: dict, headers: dict | None, timeout: int) -> dict:
    req = urllib.request.Request(url, json.dumps(body).encode(),
                                 headers or {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def chat(prompt: str, max_tokens: int = 700, temperature: float | None = None,
         thinking: bool | None = None, model: str | None = None,
         retries: int | None = None) -> str:
    """One user turn; returns the visible content (stripped), never "".

    thinking=None follows M3_THINKING. When the content comes back empty the
    ladder is: as asked → reasoning off → reasoning off with 2x budget → 4x.
    """
    c = cfg()
    if not c["base_url"] or not c["api_key"]:
        raise LLMError("GLM_BASE_URL / GLM_API_KEY not set")
    temperature = c["temperature"] if temperature is None else temperature
    think = c["thinking"] if thinking is None else thinking
    model = model or c["model"]
    attempts = max(1, c["retries"] if retries is None else retries)
    url = f"{c['base_url']}/chat/completions"
    headers = {"Content-Type": "application/json",
               "Authorization": f"Bearer {c['api_key']}"}
    last = "no attempt made"
    for attempt in range(attempts):
        budget = max_tokens * (2 ** max(0, attempt - 1))
        if attempt >= 1:
            think = False
        body = {"model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": budget, "temperature": temperature}
        if not think:
            body["thinking"] = {"type": "disabled"}
        try:
            d = _call(url, body, headers, c["timeout"])
        except urllib.error.HTTPError as e:
            detail = e.read()[:300].decode("utf-8", "replace")
            last = f"HTTP {e.code}: {detail}"
            if e.code not in RETRYABLE_STATUS:
                raise LLMError(f"{model}: {last}") from e
        except (urllib.error.URLError, OSError, ValueError) as e:
            last = f"{type(e).__name__}: {e}"
        else:
            _account(d)
            try:
                choice = d["choices"][0]
                content = (choice["message"].get("content") or "").strip()
                finish = choice.get("finish_reason")
            except (KeyError, IndexError, TypeError, AttributeError) as e:
                raise LLMError(
                    f"unexpected response shape: {e}: {str(d)[:200]}") from e
            if content:
                return content
            last = (f"empty content (finish_reason={finish}, max_tokens={budget}, "
                    f"thinking={'on' if think else 'off'})")
        time.sleep(min(2 * (attempt + 1), 10))
    raise EmptyAnswer(f"{model}: {last} after {attempts} attempt(s)")


def embed(texts: list[str], prompt_name: str | None = "Retrieval-query",
          model: str | None = None) -> list[list[float]]:
    """Embed a list of texts (batched). prompt_name=None embeds documents
    without the asymmetric query prompt."""
    c = cfg()
    if not c["embed_url"]:
        raise LLMError("EMBED_URL not set")
    out: list[list[float]] = []
    for i in range(0, len(texts), EMBED_BATCH):
        out.extend(_embed_chunk(texts[i:i + EMBED_BATCH], prompt_name,
                                model or c["embed_model"]))
    return out


def _embed_chunk(texts: list[str], prompt_name: str | None, model: str,
                 attempts: int = 3) -> list[list[float]]:
    c = cfg()
    body = {"input": texts, "model": model}
    if prompt_name:
        body["prompt_name"] = prompt_name
    err = None
    for attempt in range(attempts):
        try:
            d = _call(c["embed_url"], body, None, 120)
            vecs = [item["embedding"] for item in d["data"]]
            if len(vecs) != len(texts):
                raise LLMError(f"embedding count mismatch: {len(vecs)} != {len(texts)}")
            return vecs
        except urllib.error.HTTPError as e:
            err = f"HTTP {e.code}: {e.read()[:200].decode('utf-8', 'replace')}"
            if e.code not in RETRYABLE_STATUS:
                raise LLMError(f"embedding request rejected: {err}") from e
        except (urllib.error.URLError, OSError, ValueError, KeyError,
                TypeError, LLMError) as e:
            err = f"{type(e).__name__}: {e}"
        time.sleep(2 * (attempt + 1))
    if len(texts) > 1:  # one bad text must not sink the batch: bisect
        mid = len(texts) // 2
        return (_embed_chunk(texts[:mid], prompt_name, model)
                + _embed_chunk(texts[mid:], prompt_name, model))
    raise LLMError(f"embedding failed for {texts[0][:80]!r}: {err}")
