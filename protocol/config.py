"""Configuration via environment — no keys in code.

GLM_BASE_URL / GLM_API_KEY / GLM_MODEL : OpenAI-compatible chat endpoint
EMBED_URL  / EMBED_MODEL               : OpenAI-compatible embeddings endpoint
"""
import os


def cfg() -> dict:
    return {
        "base_url": os.environ.get("GLM_BASE_URL", "").rstrip("/"),
        "api_key": os.environ.get("GLM_API_KEY", ""),
        "model": os.environ.get("GLM_MODEL", "glm-4.6"),
        "embed_url": os.environ.get("EMBED_URL", ""),
        "embed_model": os.environ.get("EMBED_MODEL", "embeddinggemma-2"),
        "max_rounds": int(os.environ.get("M3_MAX_ROUNDS", "5")),
        "max_knowledge_chars": int(os.environ.get("M3_MAX_KNOWLEDGE_CHARS", "24000")),
        # hay_block caps: sessions are rendered with these limits (measured:
        # median session = 12 turns; >24K chars of knowledge breaks some APIs)
        "block_max_turns": int(os.environ.get("M3_BLOCK_MAX_TURNS", "14")),
        "block_max_chars": int(os.environ.get("M3_BLOCK_MAX_CHARS", "400")),
    }
