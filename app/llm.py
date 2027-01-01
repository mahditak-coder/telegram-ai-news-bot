"""OpenAI-compatible LLM client with retries and a provider/model fallback chain."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Mapping, Sequence

import openai
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    InternalServerError,
    RateLimitError,
)

from .config import Settings

log = logging.getLogger(__name__)

RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}


class LLMError(Exception):
    """Base error for LLM calls."""


class AllModelsFailed(LLMError):
    """Every model in the fallback chain failed."""

    def __init__(self, message: str, errors: Sequence[str] | None = None) -> None:
        super().__init__(message)
        self.errors = list(errors or [])


@dataclass(frozen=True)
class LLMTarget:
    provider_id: str
    model: str
    base_url: str
    api_key: str = field(repr=False)
    retries_per_model: int = 2
    timeout_seconds: float = 90.0
    scoring_max_tokens: int = 2000
    rewrite_max_tokens: int = 2500
    probe_max_tokens: int = 500
    extra_headers: Mapping[str, str] = field(default_factory=dict)
    extra_body: Mapping[str, Any] = field(default_factory=dict)
    temperature: float | None = None

    @property
    def label(self) -> str:
        return f"{self.provider_id}/{self.model}"


@dataclass
class LLMResult:
    text: str
    provider_id: str
    model: str
    target: LLMTarget
    attempts: int = 1

    @property
    def label(self) -> str:
        return f"{self.provider_id}/{self.model}"


def build_targets(settings: Settings) -> list[LLMTarget]:
    targets: list[LLMTarget] = []
    for provider in settings.chain:
        for model in provider.models:
            targets.append(
                LLMTarget(
                    provider_id=provider.id,
                    model=model,
                    base_url=provider.base_url,
                    api_key=provider.api_key,
                    retries_per_model=provider.retries_per_model,
                    timeout_seconds=provider.timeout_seconds,
                    scoring_max_tokens=provider.scoring_max_tokens,
                    rewrite_max_tokens=provider.rewrite_max_tokens,
                    probe_max_tokens=provider.probe_max_tokens,
                    extra_headers=dict(provider.extra_headers),
                    extra_body=dict(provider.extra_body),
                    temperature=provider.temperature,
                )
            )
    return targets


def extract_json(text: str) -> Any:
    """Extract the first JSON object/array from model output (tolerates code fences)."""
    if not text:
        raise ValueError("empty model output")
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(cleaned):
        if ch in "{[":
            try:
                obj, _end = decoder.raw_decode(cleaned[idx:])
                return obj
            except json.JSONDecodeError:
                continue
    raise ValueError("no valid JSON found in model output")


def is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, (RateLimitError, APITimeoutError, APIConnectionError, InternalServerError, asyncio.TimeoutError)):
        return True
    if isinstance(exc, APIStatusError):
        return exc.status_code in RETRYABLE_STATUS
    return False


def _describe_error(exc: BaseException) -> str:
    """Short error description safe for logs/messages (never includes request headers)."""
    if isinstance(exc, APIStatusError):
        return f"{type(exc).__name__} (HTTP {exc.status_code})"
    return f"{type(exc).__name__}: {str(exc)[:160]}"


class LLMClient:
    def __init__(
        self,
        targets: Sequence[LLMTarget],
        *,
        retry_base_seconds: float = 3.0,
        retry_max_seconds: float = 30.0,
        sleep_fn: Callable[[float], Awaitable[Any]] | None = None,
        client_factory: Callable[[LLMTarget], Any] | None = None,
        on_request: Callable[[str, str], None] | None = None,
        on_error: Callable[[str, str], None] | None = None,
    ) -> None:
        self.targets = list(targets)
        self.retry_base_seconds = max(0.0, retry_base_seconds)
        self.retry_max_seconds = max(self.retry_base_seconds, retry_max_seconds)
        self._sleep = sleep_fn or asyncio.sleep
        self._client_factory = client_factory or self._default_client
        self._clients: dict[str, Any] = {}
        self._on_request = on_request
        self._on_error = on_error

    def _notify_request(self, provider_id: str, model: str) -> None:
        if self._on_request is None:
            return
        try:
            self._on_request(provider_id, model)
        except Exception:  # noqa: BLE001 - stats must never break the LLM call
            log.debug("on_request callback failed", exc_info=True)

    def _notify_error(self, label: str, detail: str) -> None:
        if self._on_error is None:
            return
        try:
            self._on_error(label, detail)
        except Exception:  # noqa: BLE001
            log.debug("on_error callback failed", exc_info=True)

    @classmethod
    def from_settings(cls, settings: Settings, **kwargs: Any) -> "LLMClient":
        kwargs.setdefault("retry_base_seconds", settings.llm_retry_base_seconds)
        kwargs.setdefault("retry_max_seconds", settings.llm_retry_max_seconds)
        return cls(build_targets(settings), **kwargs)

    @staticmethod
    def _default_client(target: LLMTarget) -> AsyncOpenAI:
        headers = dict(target.extra_headers) if target.extra_headers else None
        return AsyncOpenAI(
            api_key=target.api_key,
            base_url=target.base_url,
            timeout=target.timeout_seconds,
            max_retries=0,  # retries are handled here across the chain
            default_headers=headers,
        )

    def _client(self, target: LLMTarget) -> Any:
        key = f"{target.base_url}|{target.provider_id}"
        if key not in self._clients:
            self._clients[key] = self._client_factory(target)
        return self._clients[key]

    def _max_tokens(self, target: LLMTarget, purpose: str, override: int | None) -> int:
        if override:
            return int(override)
        if purpose == "scoring":
            return target.scoring_max_tokens
        if purpose in ("rewrite", "auto_review"):
            return target.rewrite_max_tokens
        return target.probe_max_tokens

    def _backoff(self, attempt: int) -> float:
        return min(self.retry_max_seconds, self.retry_base_seconds * (2 ** (attempt - 1)))

    async def _call(self, target: LLMTarget, messages: Sequence[Mapping[str, str]], max_tokens: int) -> str:
        client = self._client(target)
        kwargs: dict[str, Any] = {
            "model": target.model,
            "messages": list(messages),
            "max_tokens": max_tokens,
        }
        if target.temperature is not None:
            kwargs["temperature"] = target.temperature
        if target.extra_body:
            kwargs["extra_body"] = dict(target.extra_body)
        response = await client.chat.completions.create(**kwargs)
        if not getattr(response, "choices", None):
            raise LLMError("empty choices in response")
        choice = response.choices[0]
        message = choice.message
        content = getattr(message, "content", None)
        if isinstance(content, list):
            parts: list[str] = []
            for part in content:
                if isinstance(part, dict):
                    parts.append(str(part.get("text") or ""))
                else:
                    parts.append(str(getattr(part, "text", "") or ""))
            content = "".join(parts)
        if not content:
            finish = getattr(choice, "finish_reason", None)
            raise LLMError(f"empty content (finish_reason={finish})")
        return str(content)

    async def probe(self, target: LLMTarget) -> tuple[bool, str]:
        """Single lightweight request to check one target (doctor)."""
        started = time.monotonic()
        try:
            text = await self._call(
                target,
                [
                    {"role": "system", "content": "You are a connectivity probe. Reply with the single word OK."},
                    {"role": "user", "content": "Reply with OK."},
                ],
                target.probe_max_tokens,
            )
            elapsed = time.monotonic() - started
            preview = re.sub(r"\s+", " ", text).strip()[:60]
            return True, f"پاسخ دریافت شد ({elapsed:.1f} ثانیه): {preview!r}"
        except Exception as exc:  # noqa: BLE001
            log.warning("LLM probe failed for %s: %s", target.label, _describe_error(exc))
            return False, _describe_error(exc)

    async def complete_raw(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        purpose: str = "probe",
        max_tokens: int | None = None,
        context: str = "",
    ) -> LLMResult:
        if not self.targets:
            raise AllModelsFailed("no LLM targets configured")
        errors: list[str] = []
        total_attempts = 0
        last_label = ""
        last_desc = ""
        for target in self.targets:
            tokens = self._max_tokens(target, purpose, max_tokens)
            attempts_allowed = 1 + max(0, target.retries_per_model)
            for attempt in range(1, attempts_allowed + 1):
                total_attempts += 1
                started = time.monotonic()
                self._notify_request(target.provider_id, target.model)
                try:
                    text = await self._call(target, messages, tokens)
                    elapsed = time.monotonic() - started
                    log.info(
                        "LLM ok provider=%s model=%s purpose=%s attempt=%d %.1fs%s",
                        target.provider_id, target.model, purpose, attempt, elapsed,
                        f" ctx={context}" if context else "",
                    )
                    return LLMResult(text=text, provider_id=target.provider_id, model=target.model,
                                     target=target, attempts=attempt)
                except Exception as exc:  # noqa: BLE001
                    desc = _describe_error(exc)
                    last_label, last_desc = target.label, desc
                    errors.append(f"{target.label}: {desc}")
                    retryable = is_retryable(exc) or isinstance(exc, LLMError)
                    if retryable and attempt < attempts_allowed:
                        delay = self._backoff(attempt)
                        log.warning(
                            "LLM error on %s (%s), retrying in %.1fs (attempt %d/%d)",
                            target.label, desc, delay, attempt, attempts_allowed,
                        )
                        if delay > 0:
                            await self._sleep(delay)
                        continue
                    log.warning(
                        "LLM target %s failed (%s); switching to next target", target.label, desc,
                    )
                    break
        self._notify_error(last_label or "llm", last_desc or "all targets failed")
        raise AllModelsFailed("all LLM targets failed: " + "; ".join(errors[-4:]), errors)

    async def generate_json(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        purpose: str = "rewrite",
        validator: Callable[[Any], Any] | None = None,
        max_tokens: int | None = None,
        context: str = "",
    ) -> tuple[Any, LLMResult]:
        """Call the chain and parse JSON; invalid JSON counts as a retryable failure."""
        if not self.targets:
            raise AllModelsFailed("no LLM targets configured")
        errors: list[str] = []
        last_label = ""
        last_desc = ""
        for target in self.targets:
            tokens = self._max_tokens(target, purpose, max_tokens)
            attempts_allowed = 1 + max(0, target.retries_per_model)
            for attempt in range(1, attempts_allowed + 1):
                started = time.monotonic()
                self._notify_request(target.provider_id, target.model)
                try:
                    text = await self._call(target, messages, tokens)
                    parsed = extract_json(text)
                    if validator is not None:
                        parsed = validator(parsed)
                    elapsed = time.monotonic() - started
                    log.info(
                        "LLM json ok provider=%s model=%s purpose=%s attempt=%d %.1fs%s",
                        target.provider_id, target.model, purpose, attempt, elapsed,
                        f" ctx={context}" if context else "",
                    )
                    return parsed, LLMResult(text=text, provider_id=target.provider_id, model=target.model,
                                             target=target, attempts=attempt)
                except Exception as exc:  # noqa: BLE001
                    desc = _describe_error(exc) if not isinstance(exc, ValueError) else f"invalid output: {exc}"
                    last_label, last_desc = target.label, desc
                    errors.append(f"{target.label}: {desc}")
                    retryable = isinstance(exc, ValueError) or is_retryable(exc) or isinstance(exc, LLMError)
                    if retryable and attempt < attempts_allowed:
                        delay = self._backoff(attempt)
                        log.warning(
                            "LLM output error on %s (%s), retrying in %.1fs (attempt %d/%d)",
                            target.label, desc, delay, attempt, attempts_allowed,
                        )
                        if delay > 0:
                            await self._sleep(delay)
                        continue
                    log.warning("LLM target %s failed (%s); switching to next target", target.label, desc)
                    break
        self._notify_error(last_label or "llm", last_desc or "all targets failed")
        raise AllModelsFailed("all LLM targets failed: " + "; ".join(errors[-4:]), errors)
