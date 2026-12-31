from __future__ import annotations

import json

import httpx
import pytest
from openai import AsyncOpenAI

from app.llm import AllModelsFailed, LLMClient, LLMTarget, extract_json


def make_target(provider_id: str, model: str, base_url: str, retries: int = 1) -> LLMTarget:
    return LLMTarget(
        provider_id=provider_id,
        model=model,
        base_url=base_url,
        api_key="sk-test-secret",
        retries_per_model=retries,
        timeout_seconds=5,
        probe_max_tokens=100,
        scoring_max_tokens=200,
        rewrite_max_tokens=300,
    )


def completion(content: str | None) -> dict:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 0,
        "model": "mock",
        "choices": [
            {"index": 0, "finish_reason": "stop" if content is not None else "length",
             "message": {"role": "assistant", "content": content}}
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


def error_response(status: int, code: str, message: str) -> httpx.Response:
    return httpx.Response(status, json={"error": {"message": message, "type": code, "param": None, "code": code}})


class MockBackend:
    """Routes requests by target base_url and records calls."""

    def __init__(self, routes: dict[str, list[httpx.Response | Exception]]) -> None:
        self.routes = {k: list(v) for k, v in routes.items()}
        self.calls: dict[str, int] = {k: 0 for k in routes}

    def factory(self, target: LLMTarget):
        def handler(request: httpx.Request) -> httpx.Response:
            key = None
            for candidate in self.routes:
                if str(request.url).startswith(candidate.rstrip("/")):
                    key = candidate
                    break
            assert key is not None, f"unexpected url {request.url}"
            self.calls[key] += 1
            queue = self.routes[key]
            action = queue[min(self.calls[key] - 1, len(queue) - 1)]
            if isinstance(action, Exception):
                raise action
            if callable(action):
                return action(request)
            return action

        http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        return AsyncOpenAI(api_key=target.api_key, base_url=target.base_url, max_retries=0, http_client=http_client)


class SleepRecorder:
    def __init__(self) -> None:
        self.delays: list[float] = []

    async def __call__(self, delay: float) -> None:
        self.delays.append(delay)


@pytest.mark.asyncio
async def test_429_retries_with_backoff_then_falls_back_to_next_model():
    backend = MockBackend({
        "https://one.test/v1": [error_response(429, "rate_limit_exceeded", "Rate limit reached")],
        "https://two.test/v1": [httpx.Response(200, json=completion('{"ok": true}'))],
    })
    sleep = SleepRecorder()
    client = LLMClient(
        [make_target("p1", "model-a", "https://one.test/v1", retries=1),
         make_target("p2", "model-b", "https://two.test/v1", retries=1)],
        retry_base_seconds=2.0, retry_max_seconds=10.0, sleep_fn=sleep,
        client_factory=backend.factory,
    )
    result = await client.complete_raw([{"role": "user", "content": "hi"}], purpose="scoring")
    assert result.provider_id == "p2" and result.model == "model-b"
    assert result.text == '{"ok": true}'
    assert backend.calls["https://one.test/v1"] == 2   # 1 try + 1 retry
    assert backend.calls["https://two.test/v1"] == 1
    assert sleep.delays == [2.0]


@pytest.mark.asyncio
async def test_auth_error_skips_provider_without_retry_or_sleep():
    backend = MockBackend({
        "https://one.test/v1": [error_response(401, "invalid_api_key", "Incorrect API key")],
        "https://two.test/v1": [httpx.Response(200, json=completion("OK"))],
    })
    sleep = SleepRecorder()
    client = LLMClient(
        [make_target("p1", "model-a", "https://one.test/v1", retries=3),
         make_target("p2", "model-b", "https://two.test/v1", retries=1)],
        retry_base_seconds=2.0, sleep_fn=sleep, client_factory=backend.factory,
    )
    result = await client.complete_raw([{"role": "user", "content": "hi"}])
    assert result.model == "model-b"
    assert backend.calls["https://one.test/v1"] == 1
    assert sleep.delays == []


@pytest.mark.asyncio
async def test_all_models_fail_raises_all_models_failed():
    backend = MockBackend({
        "https://one.test/v1": [error_response(429, "rate_limit_exceeded", "slow down")],
        "https://two.test/v1": [error_response(503, "server_error", "unavailable")],
    })
    client = LLMClient(
        [make_target("p1", "model-a", "https://one.test/v1", retries=1),
         make_target("p2", "model-b", "https://two.test/v1", retries=1)],
        retry_base_seconds=0.0, sleep_fn=SleepRecorder(), client_factory=backend.factory,
    )
    with pytest.raises(AllModelsFailed) as info:
        await client.complete_raw([{"role": "user", "content": "hi"}])
    assert len(info.value.errors) == 4  # 2 attempts per model


@pytest.mark.asyncio
async def test_invalid_json_output_falls_back_to_next_model():
    backend = MockBackend({
        "https://one.test/v1": [httpx.Response(200, json=completion("not json at all"))],
        "https://two.test/v1": [httpx.Response(200, json=completion('```json\n{"value": 5}\n```'))],
    })
    client = LLMClient(
        [make_target("p1", "model-a", "https://one.test/v1", retries=0),
         make_target("p2", "model-b", "https://two.test/v1", retries=0)],
        retry_base_seconds=0.0, sleep_fn=SleepRecorder(), client_factory=backend.factory,
    )
    parsed, result = await client.generate_json([{"role": "user", "content": "give json"}])
    assert parsed == {"value": 5}
    assert result.provider_id == "p2"
    assert backend.calls["https://one.test/v1"] == 1


@pytest.mark.asyncio
async def test_validator_failure_is_retried_then_falls_back():
    responses_first = [
        httpx.Response(200, json=completion('{"value": 1}')),
        httpx.Response(200, json=completion('{"value": 2}')),
    ]
    backend = MockBackend({
        "https://one.test/v1": responses_first,
        "https://two.test/v1": [httpx.Response(200, json=completion('{"value": 3}'))],
    })
    client = LLMClient(
        [make_target("p1", "model-a", "https://one.test/v1", retries=1),
         make_target("p2", "model-b", "https://two.test/v1", retries=0)],
        retry_base_seconds=0.0, sleep_fn=SleepRecorder(), client_factory=backend.factory,
    )

    def validator(obj):
        if obj["value"] < 3:
            raise ValueError("value too small")
        return obj

    parsed, result = await client.generate_json([{"role": "user", "content": "x"}], validator=validator)
    assert parsed == {"value": 3}
    assert result.provider_id == "p2"
    assert backend.calls["https://one.test/v1"] == 2


def test_extract_json_tolerates_fences_and_surrounding_text():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Here you go: {"a": [1, 2, {"b": "x"}]} thanks') == {"a": [1, 2, {"b": "x"}]}
    assert extract_json('[{"id": 1}]') == [{"id": 1}]
    with pytest.raises(ValueError):
        extract_json("no json here")


def test_target_repr_hides_api_key():
    t = make_target("p1", "model-a", "https://one.test/v1")
    assert "sk-test-secret" not in repr(t)


@pytest.mark.asyncio
async def test_request_and_error_callbacks_fire_for_stats_and_last_error():
    backend = MockBackend({
        "https://one.test/v1": [
            error_response(503, "server_error", "unavailable"),
            httpx.Response(200, json=completion("OK")),
        ],
    })
    requests: list[tuple[str, str]] = []
    errors: list[tuple[str, str]] = []
    client = LLMClient(
        [make_target("p1", "model-a", "https://one.test/v1", retries=1)],
        retry_base_seconds=0.0, sleep_fn=SleepRecorder(), client_factory=backend.factory,
        on_request=lambda provider, model: requests.append((provider, model)),
        on_error=lambda label, detail: errors.append((label, detail)),
    )
    result = await client.complete_raw([{"role": "user", "content": "hi"}])
    assert result.text == "OK"
    assert requests == [("p1", "model-a"), ("p1", "model-a")]  # counted per actual attempt
    assert errors == []

    failing_backend = MockBackend({
        "https://one.test/v1": [error_response(503, "server_error", "unavailable")],
    })
    failing = LLMClient(
        [make_target("p1", "model-a", "https://one.test/v1", retries=0)],
        retry_base_seconds=0.0, sleep_fn=SleepRecorder(), client_factory=failing_backend.factory,
        on_request=lambda provider, model: requests.append((provider, model)),
        on_error=lambda label, detail: errors.append((label, detail)),
    )
    with pytest.raises(AllModelsFailed):
        await failing.complete_raw([{"role": "user", "content": "hi"}])
    assert len(requests) == 3
    assert errors and errors[-1][0] == "p1/model-a" and "503" in errors[-1][1]
