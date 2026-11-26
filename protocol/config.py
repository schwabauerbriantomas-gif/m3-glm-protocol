"""Configuration via environment — no keys in code.

GLM_BASE_URL / GLM_API_KEY / GLM_MODEL : OpenAI-compatible chat endpoint
JUDGE_MODEL (optional)                 : model used by the judge (default: GLM_MODEL)
EMBED_URL  / EMBED_MODEL               : OpenAI-compatible embeddings endpoint

Protocol knobs (defaults are the configuration that was measured — see
results/RESULTS.md):
  M3_THINKING=off|on      reasoning mode of every chat call (default off)
  M3_TEMPERATURE          sampling temperature (default 0.2)
  M3_RETRIES              attempts per chat call, transport errors included (default 4)
  M3_TIMEOUT              per-request timeout in seconds (default 180)
  M3_MAX_ROUNDS           phase-2 action-loop rounds (default 5)
  M3_MAX_PROMPT_CHARS     hard cap on a formatted prompt, knowledge included (default 24000)
  M3_BLOCK_MAX_TURNS      session block: first N turns (default 14)
  M3_BLOCK_MAX_CHARS      session block: chars per turn (default 400)
  M3_FULL_MAX_CHARS       [Full] tool: hard cap on a whole session (default 16000)
  M3_INITIAL_K            sessions retrieved for phase 1 (default 5)
  M3_COMMIT_MAX_TOKENS    forced-commit budget in tokens (default 700)
  M3_LOOP_MAX_TOKENS      action-loop budget in tokens per round (default 1000)
  M3_LADDER_POLICY        commit | keep-refusal — what phase 2 returns when the tools
                          found nothing new (default commit)
"""
import os


def _flag(name: str, default: bool) -> bool:
    return os.environ.get(name, "on" if default else "off").strip().lower() in (
        "1", "on", "true", "yes")


def cfg() -> dict:
    return {
        "base_url": os.environ.get("GLM_BASE_URL", "").rstrip("/"),
        "api_key": os.environ.get("GLM_API_KEY", ""),
        "model": os.environ.get("GLM_MODEL", "glm-5.3-flash"),
        "judge_model": os.environ.get("JUDGE_MODEL", ""),
        "embed_url": os.environ.get("EMBED_URL", ""),
        "embed_model": os.environ.get("EMBED_MODEL", "embeddinggemma-2"),
        "thinking": _flag("M3_THINKING", False),
        "temperature": float(os.environ.get("M3_TEMPERATURE", "0.2")),
        "retries": int(os.environ.get("M3_RETRIES", "4")),
        "timeout": int(os.environ.get("M3_TIMEOUT", "180")),
        "max_rounds": int(os.environ.get("M3_MAX_ROUNDS", "5")),
        "max_prompt_chars": int(os.environ.get("M3_MAX_PROMPT_CHARS", "24000")),
        "block_max_turns": int(os.environ.get("M3_BLOCK_MAX_TURNS", "14")),
        "block_max_chars": int(os.environ.get("M3_BLOCK_MAX_CHARS", "400")),
        "full_max_chars": int(os.environ.get("M3_FULL_MAX_CHARS", "16000")),
        "initial_k": int(os.environ.get("M3_INITIAL_K", "5")),
        "commit_max_tokens": int(os.environ.get("M3_COMMIT_MAX_TOKENS", "700")),
        "loop_max_tokens": int(os.environ.get("M3_LOOP_MAX_TOKENS", "1000")),
        "ladder_policy": os.environ.get("M3_LADDER_POLICY", "commit").strip().lower(),
    }
