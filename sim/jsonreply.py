"""First JSON object in a model reply.

Models wrap JSON in fences, add prose, or emit the object twice; taking from the
first `{` to the last `}` spans them all and fails with "Extra data".
`raw_decode` returns the first complete object and ignores the rest.
"""
import json


def first_json(text: str) -> dict:
    start = text.find("{")
    if start < 0:
        raise ValueError(f"no JSON object in reply: {text[:120]!r}")
    obj, _ = json.JSONDecoder().raw_decode(text, start)
    return obj if isinstance(obj, dict) else _not_object(text)


def _not_object(text: str) -> dict:
    raise ValueError(f"reply is not a JSON object: {text[:120]!r}")
