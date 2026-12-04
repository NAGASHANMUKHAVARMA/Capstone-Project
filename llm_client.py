"""llm_client.py -- Reliable chat-completion client wrapping mock_llm (or a live OpenAI-compatible endpoint).

Supports exponential-backoff retries on HTTP 429, fail-fast errors on
400/401/404, finish_reason='length' tracking, and optional live mode via
LLM_MODE=live with API credentials read strictly from environment variables.
"""
import logging
import os
import time
from typing import Any

import requests

import mock_llm

BASE_DELAY = 0.05
MAX_RETRIES = 3
DEFAULT_MODEL = "openai/gpt-4o-mini"

logger = logging.getLogger(__name__)

_client_stats = {
    "rate_limits_recovered": 0,
    "truncated_responses": 0,
    "last_finish_reason": None,
}


def reset_stats() -> None:
    """Reset client-side retry and truncation counters."""
    _client_stats["rate_limits_recovered"] = 0
    _client_stats["truncated_responses"] = 0
    _client_stats["last_finish_reason"] = None


def get_stats() -> dict[str, Any]:
    """Return a copy of the client's retry and truncation statistics."""
    return dict(_client_stats)


def _post_request(url: str, headers: dict[str, str], payload: dict[str, Any]):
    """Dispatch the HTTP POST request to mock_llm or a live endpoint based on LLM_MODE."""
    if os.environ.get("LLM_MODE", "").lower() == "live":
        live_url = os.environ.get("LLM_URL", mock_llm.URL)
        return requests.post(live_url, headers=headers, json=payload, timeout=30)
    return mock_llm.post(url, headers=headers, json=payload)


def call_llm(
    messages: list[dict[str, str]],
    temperature: float = 0.0,
    max_tokens: int = 300,
    model: str = DEFAULT_MODEL,
) -> str:
    """Send chat messages to the LLM endpoint with retry on 429 and strict error handling.

    Raises RuntimeError on 400, 401, 404, unexpected status codes, or exhausted
    429 retries. Records finish_reason='length' warnings in client stats.
    """
    if os.environ.get("LLM_MODE", "").lower() == "live":
        api_key = os.environ.get("OPENROUTER_API_KEY") or os.environ.get("LLM_API_KEY", "")
        if not api_key:
            raise RuntimeError("LLM_MODE=live requires OPENROUTER_API_KEY or LLM_API_KEY in environment.")
    else:
        api_key = "mock-offline-token"

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    retries = 0
    for attempt in range(MAX_RETRIES + 1):
        resp = _post_request(mock_llm.URL, headers=headers, payload=payload)
        if resp.status_code == 200:
            data = resp.json()
            choice = data["choices"][0]
            finish_reason = choice.get("finish_reason", "stop")
            _client_stats["last_finish_reason"] = finish_reason
            if finish_reason == "length":
                _client_stats["truncated_responses"] += 1
                logger.warning("LLM response truncated (finish_reason='length', max_tokens=%s).", max_tokens)
            _client_stats["rate_limits_recovered"] += retries
            return choice["message"]["content"]

        if resp.status_code == 429:
            if attempt < MAX_RETRIES:
                retries += 1
                time.sleep(BASE_DELAY * (2 ** attempt))
                continue
            raise RuntimeError(f"Rate limit (429) persisted after {MAX_RETRIES} retries.")

        if resp.status_code in (400, 401, 404):
            err_msg = resp.json().get("error", {}).get("message", resp.text)
            raise RuntimeError(f"HTTP {resp.status_code} error (non-retryable): {err_msg}")

        raise RuntimeError(f"Unexpected HTTP {resp.status_code}: {resp.text}")

    raise RuntimeError("Failed to obtain response from LLM.")
