"""
Minimal OpenAI Responses API client used for prompt refinement.

All LLM-backed prompt generation in ShellMaker (door entrances, windows,
wall/roof texture labels, roof ornaments) goes through
:func:`request_openai_responses_text`.  The transport uses plain
``urllib`` so no OpenAI SDK dependency is required, and every caller
falls back to template prompts when the request fails or no API key is
set.
"""

from __future__ import annotations

import json
import logging
import re
import urllib.error
import urllib.request
from typing import Any, List

logger = logging.getLogger(__name__)

OPENAI_RESPONSES_URL = "https://api.openai.com/v1/responses"


def request_openai_responses_text(
    *,
    api_key: str,
    model: str,
    system_msg: str,
    user_msg: str,
    max_output_tokens: int = 2048,
    temperature: float = 0.4,
    timeout: float = 15.0,
) -> str:
    """Call the OpenAI Responses API and return the raw text output.

    The response is requested in JSON-object format.  Raises
    ``RuntimeError`` on API errors or unparseable responses so callers
    can fall back to template prompts.
    """
    payload: dict = {
        "model": model,
        "input": [
            {"role": "system", "content": [{"type": "input_text", "text": system_msg}]},
            {"role": "user", "content": [{"type": "input_text", "text": user_msg}]},
        ],
        "text": {"format": {"type": "json_object"}},
        "max_output_tokens": max_output_tokens,
    }
    # GPT-5 family models do not accept temperature on Responses API calls
    # but support reasoning effort control.
    if (model or "").lower().startswith("gpt-5"):
        payload["reasoning"] = {"effort": "low"}
    else:
        payload["temperature"] = temperature

    req = urllib.request.Request(
        url=OPENAI_RESPONSES_URL,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"HTTP {exc.code}: {body[:300]}") from exc

    data = json.loads(raw)
    logger.debug("OpenAI Responses API response keys: %s", list(data.keys()))

    # Surface API-level errors immediately.
    if data.get("error"):
        raise RuntimeError(f"Responses API error: {data['error']}")
    if data.get("status") not in (None, "completed"):
        raise RuntimeError(
            f"Responses API status={data['status']}, "
            f"incomplete_details={data.get('incomplete_details')}"
        )

    if isinstance(data.get("output_text"), str) and data["output_text"].strip():
        return data["output_text"]

    chunks: List[str] = []
    for block in data.get("output", []):
        for content in block.get("content", []):
            text = content.get("text")
            if isinstance(text, str):
                chunks.append(text)
            elif isinstance(text, dict) and isinstance(text.get("value"), str):
                chunks.append(text["value"])

    # Fallback: some response shapes put text in choices[].message.content
    # (Chat Completions style — returned by some model proxies).
    if not chunks:
        for choice in data.get("choices", []):
            msg = choice.get("message", {})
            c = msg.get("content")
            if isinstance(c, str) and c.strip():
                chunks.append(c)

    merged = "\n".join(chunks).strip()
    if merged:
        return merged

    snippet = json.dumps(data, indent=2)[:600]
    logger.debug("Full response snippet:\n%s", snippet)
    raise RuntimeError(
        f"Responses API returned no parseable text content. "
        f"Top-level keys: {list(data.keys())}; "
        f"output_text type: {type(data.get('output_text')).__name__}"
    )


def parse_json_loose(text: str) -> Any:
    """Parse *text* as JSON, extracting the first embedded object/array
    when the response carries extra tokens around the JSON payload."""
    cleaned = (text or "").strip()
    if not cleaned:
        raise ValueError("empty response")
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        obj_match = re.search(r"\{[\s\S]*\}", cleaned)
        arr_match = re.search(r"\[[\s\S]*\]", cleaned)
        if obj_match:
            return json.loads(obj_match.group(0))
        if arr_match:
            return json.loads(arr_match.group(0))
        raise
