"""Groq chat-completions stream. Ignore reasoning and never log request bodies."""

import json
import time
from collections.abc import Iterator

import httpx

from .config import Config, Problem
from .context_builder import Context

URL = "https://api.groq.com/openai/v1/chat/completions"


def response(ctx: Context, c: Config, key: str, usage: dict, transport=None) -> Iterator[str]:
    if not key.strip():
        raise Problem("Set GROQ_API_KEY to generate answers or select evidence only.")
    payload = {
        "model": c.groq_model,
        "messages": ctx.messages(),
        "stream": True,
        "temperature": c.temperature,
        "max_completion_tokens": c.output_tokens,
    }
    if c.groq_model.startswith("openai/gpt-oss"):
        payload.update(reasoning_effort="low", include_reasoning=False)
    headers = {"Authorization": f"Bearer {key.strip()}"}
    started = False
    message = "Groq unavailable. Please retry later."
    deadline = time.monotonic() + c.timeout * (c.retries + 1)
    with httpx.Client(timeout=c.timeout, transport=transport) as client:
        for attempt in range(c.retries + 1):
            delay = float(2**attempt)
            try:
                with client.stream("POST", URL, headers=headers, json=payload) as result:
                    status = result.status_code
                    if status in (401, 403):
                        raise Problem("Groq rejected the key or model access.")
                    if status == 429:
                        message = "Groq rate limit reached. Please retry later."
                        wait = result.headers.get("retry-after", "")
                        if wait.isdigit():
                            if int(wait) > c.timeout:
                                raise Problem(message)
                            delay = max(delay, float(wait))
                    elif status >= 500 or status == 408:
                        message = "Groq temporarily unavailable."
                    elif status != 200:
                        raise Problem(
                            "Groq rejected the request. Check model and context settings."
                        )
                    else:
                        for raw in result.iter_lines():
                            if time.monotonic() > deadline:
                                raise Problem("Generation timed out.")
                            if not raw.startswith("data:"):
                                continue
                            body = raw[5:].strip()
                            if body == "[DONE]":
                                if not started:
                                    raise Problem("Groq returned no answer text.")
                                return
                            event = json.loads(body)
                            if "error" in event:
                                raise Problem("Generation failed. Try again.")
                            stats = (
                                event.get("usage") or (event.get("x_groq") or {}).get("usage") or {}
                            )
                            for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
                                if isinstance(stats.get(k), int):
                                    usage[k] = stats[k]
                            for choice in event.get("choices", []):
                                content = choice["delta"].get("content")
                                if choice.get("finish_reason") == "length":
                                    raise Problem("Answer truncated. Increase the output budget.")
                                if content:
                                    if not isinstance(content, str):
                                        raise Problem("Invalid response content.")
                                    started = True
                                    yield content
                        message = "Groq stream ended early."
            except httpx.TransportError:
                message = "Network error or timeout contacting Groq."
            except Problem:
                raise
            except (KeyError, TypeError, ValueError, AttributeError):
                raise Problem("Invalid response from Groq.") from None
            if started or attempt == c.retries:
                raise Problem(message)
            time.sleep(min(delay, c.timeout))
