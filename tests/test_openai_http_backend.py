"""Contract tests for the OpenAI-compatible HTTP backend against fake transports."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from guardedcascade.backends import BackendError, OpenAIHTTPBackend, build_backend
from guardedcascade.backends.openai_http import Flavor
from guardedcascade.config import StageConfig
from guardedcascade.types import ChatMessage, GenerationRequest, HealthState, SamplingParams

MSGS = (ChatMessage(role="user", content="2+2?"),)


def sse(chunks: list[dict[str, Any]]) -> bytes:
    body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
    return body.encode()


def lp(tok: str, v: float) -> dict[str, Any]:
    return {"token": tok, "logprob": v, "top_logprobs": [{"token": tok, "logprob": v}]}


def fake_stream(n: int) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    for i in range(n):
        chunks.append(
            {
                "choices": [
                    {
                        "index": i,
                        "delta": {"content": "The answer"},
                        "logprobs": {"content": [lp("The", -0.1), lp(" answer", -0.2)]},
                    }
                ]
            }
        )
        chunks.append(
            {
                "choices": [
                    {
                        "index": i,
                        "delta": {"content": f" is {4 + i}."},
                        "logprobs": {"content": [lp(" is", -0.01), lp(f" {4 + i}.", -0.5)]},
                        "finish_reason": "stop",
                    }
                ]
            }
        )
    chunks.append({"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": 4 * n}})
    return chunks


def make(handler: Any, flavor: Flavor = "vllm", retries: int = 1) -> OpenAIHTTPBackend:
    client = httpx.AsyncClient(base_url="http://fake", transport=httpx.MockTransport(handler))
    return OpenAIHTTPBackend(
        "s",
        base_url="http://fake",
        model_id="m",
        flavor=flavor,
        client=client,
        max_retries=retries,
    )


async def test_vllm_stream_parsing_and_payload() -> None:
    seen: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        seen.append(body)
        return httpx.Response(200, content=sse(fake_stream(body["n"])))

    b = make(handler)
    res = await b.generate(
        GenerationRequest(
            messages=MSGS, params=SamplingParams(n=2, temperature=0.7, top_logprobs=3)
        )
    )
    assert [c.text for c in res.completions] == ["The answer is 4.", "The answer is 5."]
    assert res.completions[0].tokens[3].logprob == -0.5
    assert res.prompt_tokens == 7
    assert res.completion_tokens == 8
    assert res.timing.ttft_s is not None
    assert seen[0]["logprobs"] is True
    assert seen[0]["top_logprobs"] == 3
    assert seen[0]["stream"] is True
    assert len(seen) == 1  # vLLM: n samples in one request


async def test_llamacpp_issues_one_request_per_sample() -> None:
    seeds: list[int] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        seeds.append(body["seed"])
        chunks = fake_stream(1)[:-1]  # no usage chunk
        return httpx.Response(200, content=sse(chunks))

    b = make(handler, flavor="llamacpp")
    res = await b.generate(
        GenerationRequest(messages=MSGS, params=SamplingParams(n=3, seed=10, temperature=1.0))
    )
    assert len(res.completions) == 3
    assert seeds == [10, 11, 12]
    assert res.completion_tokens == 12  # counted from logprobs


async def test_retry_then_success() -> None:
    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(503, text="overloaded")
        return httpx.Response(200, content=sse(fake_stream(1)))

    res = await make(handler).generate(GenerationRequest(messages=MSGS))
    assert res.text == "The answer is 4."
    assert calls["n"] == 2


async def test_client_error_not_retried() -> None:
    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(400, text="bad request")

    with pytest.raises(BackendError) as e:
        await make(handler, retries=3).generate(GenerationRequest(messages=MSGS))
    assert not e.value.retryable
    assert calls["n"] == 1


async def test_transport_error_maps_to_backend_error() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    with pytest.raises(BackendError) as e:
        await make(handler, retries=0).generate(GenerationRequest(messages=MSGS))
    assert e.value.retryable


async def test_health_states() -> None:
    for code, state in (
        (200, HealthState.OK),
        (503, HealthState.DEGRADED),
        (500, HealthState.DOWN),
    ):
        b = make(lambda _r, c=code: httpx.Response(c))
        assert (await b.health()).state == state

    def boom(_r: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down")

    assert (await make(boom).health()).state == HealthState.DOWN


def test_factory_builds_http_backend() -> None:
    st = StageConfig(
        name="qwen-small",
        backend="vllm",
        model_id="Qwen/x",
        revision="0123456789abcdef0123456789abcdef01234567",
        base_url="http://h:8001",
    )
    assert isinstance(build_backend(st), OpenAIHTTPBackend)


async def test_health_detects_served_model_mismatch() -> None:
    def served(ids: list[str]) -> Any:
        def handler(r: httpx.Request) -> httpx.Response:
            if r.url.path == "/v1/models":
                return httpx.Response(200, json={"data": [{"id": i} for i in ids]})
            return httpx.Response(200)

        return handler

    assert (await make(served(["m", "alias"])).health()).state == HealthState.OK
    bad = await make(served(["other"])).health()
    assert bad.state == HealthState.DEGRADED
    assert "served-model-name" in (bad.detail or "")
    # llama.cpp ignores the model field, so no check there.
    assert (await make(served(["other"]), flavor="llamacpp").health()).state == HealthState.OK
