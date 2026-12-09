"""Minimal async client for scoring a cat image with the Claude Messages API.

The model is asked for a single integer 0-100: how likely the cat carries prey.
Pure helpers (request body, response parsing, cost) are kept separate from the
network call so they can be unit tested without aiohttp.
"""
from __future__ import annotations

import base64
import logging
import re
import time
from dataclasses import dataclass

logger = logging.getLogger(__name__)

API_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION = "2023-06-01"

# Same prompt that reached AUC 0.93 (Haiku) / 0.97 (Sonnet) on the Roboflow test set.
SCORE_PROMPT = (
    "This image comes from an infrared night camera in front of a cat flap (grayscale or purple "
    "tint, often blurry or overexposed). A cat is approaching. In infrared images, prey usually "
    "shows up as a small dark or bright blob held in or hanging from the mouth, sometimes with a "
    "thin tail, legs or feathers visible below the chin.\n\n"
    "How likely is it that the cat is carrying prey (mouse, rat, bird or other small animal) in "
    "its mouth? Answer with a single integer from 0 (certainly no prey) to 100 (certainly prey), "
    "nothing else."
)


@dataclass
class ScoreResult:
    model: str
    score: int | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    raw_text: str = ""
    error: str = ""


def build_request_body(model: str, image_b64: str, max_tokens: int, effort: str | None,
                       prompt: str = SCORE_PROMPT) -> dict:
    body = {
        "model": model,
        "max_tokens": max_tokens,  # thinking tokens count towards this limit (Haiku 5.5)
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": image_b64}},
                {"type": "text", "text": prompt},
            ],
        }],
    }
    if effort:
        body["output_config"] = {"effort": effort}
    return body


def parse_score(text: str) -> int | None:
    """First integer 0-100 in the answer, else None."""
    m = re.search(r"\b(\d{1,3})\b", text or "")
    if not m:
        return None
    value = int(m.group(1))
    return value if 0 <= value <= 100 else None


def extract_text(response: dict) -> str:
    return "".join(c.get("text", "") for c in response.get("content", []) if c.get("type") == "text").strip()


def estimate_cost(input_tokens: int, output_tokens: int, model: str,
                  prices: dict[str, tuple[float, float]]) -> float:
    """USD cost from token counts. Unknown models fall back to the most expensive known price."""
    if model in prices:
        p_in, p_out = prices[model]
    else:
        p_in, p_out = max(prices.values())
    return input_tokens / 1e6 * p_in + output_tokens / 1e6 * p_out


async def score_image(session, api_key: str, model: str, jpeg_bytes: bytes, *, max_tokens: int,
                      effort: str | None, timeout_s: float) -> ScoreResult:
    """Ask one model for a prey score. Never raises; errors end up in ScoreResult.error.

    `session` is an aiohttp.ClientSession (passed in so callers can share it).
    """
    import aiohttp  # imported lazily so the pure helpers above work without aiohttp

    result = ScoreResult(model=model)
    body = build_request_body(model, base64.b64encode(jpeg_bytes).decode(), max_tokens, effort)
    headers = {"x-api-key": api_key, "anthropic-version": ANTHROPIC_VERSION, "content-type": "application/json"}
    start = time.perf_counter()
    for attempt in range(3):
        result.error = ""
        try:
            async with session.post(API_URL, json=body, headers=headers,
                                    timeout=aiohttp.ClientTimeout(total=timeout_s)) as resp:
                if resp.status in (429, 500, 502, 503, 529) and attempt < 2:
                    logger.warning(f"Claude API {resp.status} for {model}, retrying")
                    await _sleep(1.5 * (attempt + 1))
                    continue
                data = await resp.json(content_type=None)
                if resp.status != 200:
                    result.error = f"HTTP {resp.status}: {str(data)[:200]}"
                    break
                usage = data.get("usage", {})
                result.input_tokens = usage.get("input_tokens", 0)
                result.output_tokens = usage.get("output_tokens", 0)
                result.raw_text = extract_text(data)
                result.score = parse_score(result.raw_text)
                if result.score is None:
                    result.error = f"unparseable answer (stop_reason={data.get('stop_reason')})"
                break
        except Exception as e:  # network errors, timeouts
            result.error = f"{type(e).__name__}: {e}"
            if attempt < 2:
                await _sleep(1.5 * (attempt + 1))
                continue
    result.latency_s = time.perf_counter() - start
    if result.error:
        logger.warning(f"Claude scoring failed for {model}: {result.error}")
    return result


async def _sleep(seconds: float) -> None:
    import asyncio
    await asyncio.sleep(seconds)
