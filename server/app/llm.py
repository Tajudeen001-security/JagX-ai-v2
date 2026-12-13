"""JagX v13 — OpenAI-compatible LLM client with native tool calling and streaming.

**Local-first.** The provider chain in ``config.py`` puts Ollama, llama.cpp and
vLLM ahead of every hosted endpoint, so a machine with a local runtime never
needs a third-party API key. All of them speak the same ``/chat/completions``
protocol, so this one client covers all of them.
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Iterator, Optional

import httpx

from .config import ProviderConfig, settings

logger = logging.getLogger("jagx.llm")


class LLMError(RuntimeError):
    """Raised when no provider could serve the request."""


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class LLMResult:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    provider: str = ""
    model: str = ""
    finish_reason: str = ""


def _resolve_provider(preferred: str = "") -> ProviderConfig:
    providers = settings.providers()
    if not providers:
        raise LLMError(
            "No LLM provider is reachable. JagX is local-first: start a local runtime "
            "(e.g. `ollama serve` with `ollama pull qwen2.5:7b`) and it will be picked up "
            "automatically — no API key needed."
        )
    if preferred:
        for p in providers:
            if p.name == preferred or p.model == preferred:
                return p
    return providers[0]


def _provider_chain(preferred: str = "") -> list[ProviderConfig]:
    """Return configured providers with the requested provider first, then failover order."""
    providers = settings.providers()
    if preferred:
        selected = next((p for p in providers if p.name == preferred or p.model == preferred), None)
        if selected:
            return [selected] + [p for p in providers if p.name != selected.name]
    return providers


def _is_retryable_status(status_code: int) -> bool:
    return status_code == 429 or status_code >= 500


def _is_model_unavailable(status_code: int, body_text: str) -> bool:
    """Treat unavailable/degraded model endpoints as provider failover, not fatal config errors."""
    text = (body_text or "").lower()
    if status_code == 404:
        return any(marker in text for marker in (
            "model is unavailable", "model_not_found", "no endpoints found",
            "not available for free", "provider returned error",
        ))
    # NVIDIA can report a temporarily degraded serverless function as HTTP 400.
    # This is an endpoint availability condition, not a malformed JagX request;
    # allow the configured provider chain (Groq/OpenRouter/local) to continue.
    if status_code == 400:
        return any(marker in text for marker in (
            "degraded function cannot be invoked",
            "function is degraded",
            "function status is degraded",
            "endpoint is degraded",
            "temporarily unavailable",
        ))
    return False


def _provider_failure(provider: ProviderConfig, reason: str) -> LLMError:
    return LLMError(f"{provider.name}: {reason}")


def _headers(provider: ProviderConfig) -> dict:
    headers = {"Content-Type": "application/json"}
    if provider.api_key:
        headers["Authorization"] = f"Bearer {provider.api_key}"
    if provider.name == "openrouter":
        headers["HTTP-Referer"] = "https://github.com/Tajudeen001-security/JagX-ai-v2"
        headers["X-Title"] = "JagX AI"
    return headers


def _payload(
    provider: ProviderConfig,
    messages: list[dict],
    *,
    tools: Optional[list[dict]],
    temperature: float,
    max_tokens: int,
    stream: bool,
) -> dict:
    # Groq's free/on-demand TPM allowance is easy to exhaust when the
    # response reservation is large. Keep its output reservation bounded;
    # other providers retain the configured limit.
    effective_max_tokens = min(max_tokens, 1024) if provider.name == "groq" else max_tokens
    body: dict[str, Any] = {
        "model": provider.model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": effective_max_tokens,
        "stream": stream,
    }
    if tools:
        body["tools"] = tools
        body["tool_choice"] = "auto"
    return body


def _rate_limit_delay(response: httpx.Response, body_text: str) -> float:
    """Read the provider's suggested cooldown, with a safe bounded fallback."""
    retry_after = response.headers.get("retry-after", "").strip()
    if retry_after:
        try:
            return max(0.5, min(float(retry_after), 30.0))
        except ValueError:
            pass
    match = re.search(r"try again in\s+([0-9]+(?:\.[0-9]+)?)\s*s", body_text, re.IGNORECASE)
    if match:
        return max(0.5, min(float(match.group(1)), 30.0))
    return 3.0


def _rate_limit_error(provider: ProviderConfig) -> LLMError:
    return LLMError(
        f"{provider.name} is temporarily rate-limited. JagX waited and retried once, "
        "but the limit is still active. Please try again shortly."
    )


def _parse_arguments(raw: Any) -> dict:
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    except (json.JSONDecodeError, TypeError):
        return {"_raw": str(raw)[:2000]}


def complete(
    messages: list[dict],
    *,
    tools: Optional[list[dict]] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    model: str = "",
) -> LLMResult:
    """Try the preferred provider, then automatically fail over through configured providers."""
    providers = _provider_chain(model)
    if not providers:
        raise LLMError("No LLM provider is configured. Add a provider API key or start a local model.")
    failures: list[str] = []
    for provider in providers:
        body = _payload(
            provider, messages, tools=tools,
            temperature=settings.temperature if temperature is None else temperature,
            max_tokens=max_tokens or settings.max_tokens, stream=False,
        )
        url = f"{provider.base_url.rstrip('/')}/chat/completions"
        try:
            with httpx.Client(timeout=settings.request_timeout) as client:
                resp = None
                for attempt in range(2):
                    resp = client.post(url, headers=_headers(provider), json=body)
                    if resp.status_code == 429 and attempt == 0:
                        delay = _rate_limit_delay(resp, resp.text)
                        logger.warning("%s rate limited; retrying once after %.1fs", provider.name, delay)
                        time.sleep(delay)
                        continue
                    break
        except httpx.HTTPError as exc:
            failures.append(f"{provider.name}: network/timeout error ({type(exc).__name__})")
            logger.warning("Provider %s failed; trying next configured provider", provider.name)
            continue

        if resp is None:
            failures.append(f"{provider.name}: no response")
            continue
        if resp.status_code >= 400:
            if _is_retryable_status(resp.status_code) or _is_model_unavailable(resp.status_code, resp.text):
                failures.append(f"{provider.name}: HTTP {resp.status_code} (model unavailable or provider busy)")
                logger.warning("Provider %s returned HTTP %s; trying next configured provider", provider.name, resp.status_code)
                continue
            # Authentication, invalid request, and permission errors are configuration
            # problems; silently switching can hide a broken deployment.
            raise LLMError(f"{provider.name} returned HTTP {resp.status_code}: {resp.text[:400]}")

        try:
            data = resp.json()
            choice = (data.get("choices") or [{}])[0]
            message = choice.get("message") or {}
        except (ValueError, IndexError, AttributeError) as exc:
            failures.append(f"{provider.name}: malformed response")
            logger.warning("Provider %s returned malformed JSON; trying next provider", provider.name)
            continue

        calls: list[ToolCall] = []
        for i, raw in enumerate(message.get("tool_calls") or []):
            fn = raw.get("function") or {}
            name = fn.get("name")
            if name:
                calls.append(ToolCall(
                    id=raw.get("id") or f"call_{i}",
                    name=name,
                    arguments=_parse_arguments(fn.get("arguments")),
                ))
        content = message.get("content") or ""
        if isinstance(content, list):
            content = "".join(str(p.get("text", "")) for p in content if isinstance(p, dict))
        logger.info("JagX AI served request using provider=%s model=%s", provider.name, provider.model)
        return LLMResult(
            content=content.strip(), tool_calls=calls, provider=provider.name,
            model=provider.model, finish_reason=choice.get("finish_reason") or "",
        )

    detail = "; ".join(failures[-4:])
    raise LLMError("All configured AI providers are currently unavailable or rate-limited. " + detail)

def stream_turn(
    messages: list[dict],
    *,
    tools: Optional[list[dict]] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    model: str = "",
) -> Iterator[dict]:
    """Stream from the first available provider; fail over before any output is emitted."""
    providers = _provider_chain(model)
    if not providers:
        raise LLMError("No LLM provider is configured. Add a provider API key or start a local model.")
    failures: list[str] = []
    for provider in providers:
        body = _payload(
            provider, messages, tools=tools,
            temperature=settings.temperature if temperature is None else temperature,
            max_tokens=max_tokens or settings.max_tokens, stream=True,
        )
        url = f"{provider.base_url.rstrip('/')}/chat/completions"
        content_parts: list[str] = []
        pending: dict[int, dict] = {}
        try:
            with httpx.Client(timeout=settings.request_timeout) as client:
                for attempt in range(2):
                    retry_delay = None
                    with client.stream("POST", url, headers=_headers(provider), json=body) as resp:
                        if resp.status_code == 429:
                            error_text = resp.read().decode("utf-8", "replace")[:1000]
                            if attempt == 0:
                                retry_delay = _rate_limit_delay(resp, error_text)
                                logger.warning("%s stream rate limited; retrying once after %.1fs", provider.name, retry_delay)
                            else:
                                failures.append(f"{provider.name}: HTTP 429 rate limit")
                        elif resp.status_code >= 400:
                            error_text = resp.read().decode("utf-8", "replace")[:400]
                            if _is_retryable_status(resp.status_code) or _is_model_unavailable(resp.status_code, error_text):
                                failures.append(f"{provider.name}: HTTP {resp.status_code} (model unavailable or provider busy)")
                            else:
                                raise LLMError(f"{provider.name} returned HTTP {resp.status_code}: {error_text}")
                        else:
                            for line in resp.iter_lines():
                                if not line:
                                    continue
                                if line.startswith("data:"):
                                    line = line[5:].strip()
                                if line == "[DONE]":
                                    break
                                try:
                                    chunk = json.loads(line)
                                except json.JSONDecodeError:
                                    continue
                                choices = chunk.get("choices") or []
                                if not choices:
                                    continue
                                delta = choices[0].get("delta") or {}
                                piece = delta.get("content")
                                if isinstance(piece, str) and piece:
                                    content_parts.append(piece)
                                    yield {"type": "token", "text": piece}
                                for raw in delta.get("tool_calls") or []:
                                    idx = raw.get("index", 0)
                                    slot = pending.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                                    if raw.get("id"):
                                        slot["id"] = raw["id"]
                                    fn = raw.get("function") or {}
                                    if fn.get("name"):
                                        slot["name"] = fn["name"]
                                    if fn.get("arguments"):
                                        slot["arguments"] += fn["arguments"]
                            calls = [
                                ToolCall(id=slot["id"] or f"call_{idx}", name=slot["name"],
                                         arguments=_parse_arguments(slot["arguments"]))
                                for idx, slot in sorted(pending.items()) if slot["name"]
                            ]
                            logger.info("JagX AI stream served by provider=%s model=%s", provider.name, provider.model)
                            yield {"type": "end", "content": "".join(content_parts).strip(),
                                   "tool_calls": calls, "provider": provider.name, "model": provider.model}
                            return
                    if retry_delay is not None:
                        time.sleep(retry_delay)
                    elif failures and failures[-1].startswith(provider.name + ":"):
                        break
        except httpx.HTTPError as exc:
            if content_parts:
                raise LLMError(f"{provider.name} stream disconnected after output began ({type(exc).__name__})") from exc
            failures.append(f"{provider.name}: network/timeout error ({type(exc).__name__})")
        if content_parts:
            # Never restart on another provider after exposing partial output to the user.
            raise LLMError(f"{provider.name} stream failed after partial output; please retry.")
        logger.warning("Provider %s unavailable; trying next configured provider", provider.name)

    detail = "; ".join(failures[-4:])
    raise LLMError("All configured AI providers are currently unavailable or rate-limited. " + detail)

def health() -> dict:
    providers = settings.providers()
    local = [p for p in providers if p.local]
    return {
        "configured": bool(providers),
        "local_first": bool(local),
        "providers": [
            {"name": p.name, "model": p.model, "local": p.local} for p in providers
        ],
        "active": providers[0].name if providers else None,
        "note": (
            "Running on a local open-weight runtime — no third-party API key in use."
            if local and providers and providers[0].local
            else "No local runtime detected; a hosted endpoint is configured."
            if providers
            else "No provider reachable. Start Ollama (or vLLM / llama.cpp) — no key required."
        ),
    }
