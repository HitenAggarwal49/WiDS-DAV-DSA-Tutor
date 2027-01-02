"""A thin wrapper around any OpenAI-compatible chat API.

Every LLM call in this project goes through `chat()`. Keeping it in one place means
that later we can log cost/latency, cache answers or swap providers in one line.
"""
from __future__ import annotations

from openai import RateLimitError

import time

from tutor import config

_client = None


def get_client():
    """Create the API client once and reuse it."""
    global _client
    if _client is None:
        from openai import OpenAI

        if not config.LLM_API_KEY and "localhost" not in config.LLM_BASE_URL:
            raise RuntimeError(
                "LLM_API_KEY is not set. Copy .env.example to .env and fill it in "
                "(see setup/setup_guide.md)."
            )
        _client = OpenAI(base_url=config.LLM_BASE_URL, api_key=config.LLM_API_KEY or "ollama", max_retries=0)
    return _client


def chat(messages: list[dict], model: str | None = None, temperature: float = 0.0,
         max_tokens: int = 3000, retries: int = 3) -> str:
    
    for i in range(retries):
        model = model or config.LLM_MODEL
        if not model:
            raise RuntimeError("LLM_MODEL is not set in your .env")
        
        client = get_client()
        try:
            response = client.chat.completions.create(model = model, messages = messages, temperature=temperature, max_tokens = max_tokens)
            return response.choices[0].message.content or ""
        except RateLimitError:
            time.sleep(30)
    return ""


def ask(question: str, system: str = "You are a helpful tutor for data structures and algorithms.") -> str:
    """Convenience: one question in, one answer out."""
    return chat([{"role": "system", "content": system}, {"role": "user", "content": question}])
