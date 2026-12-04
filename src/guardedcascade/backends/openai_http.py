"""Backend for OpenAI-compatible inference servers: vLLM and llama.cpp ``llama-server``.

Requests are streamed (SSE) so that time-to-first-token can be measured. Token logprobs are
requested via the standard ``logprobs`` / ``top_logprobs`` fields.

Engine differences handled here:

* **vLLM** supports ``n > 1`` in one request and reports usage in the final stream chunk
  (``stream_options.include_usage``).
* **llama.cpp** ignores ``n``, so samples are issued as ``n`` sequential requests with
  distinct seeds. Usage may be absent, in which case completion tokens are counted from
  the logprobs.

``logprobs(messages, completion)`` (teacher-forced scoring) is not exposed uniformly by
these servers, so it raises :class:`BackendError`. None of the default difficulty signals
need it.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import httpx

from guardedcascade.backends.base import Backend, BackendError
from guardedcascade.types import (
    ChatMessage,
    Completion,
    GenerationRequest,
    GenerationResult,
    HealthState,
    HealthStatus,
    Timing,
    TokenLogprob,
)

Flavor = Literal["vllm", "llamacpp"]


@dataclass
class _ChoiceAcc:
    text: list[str] = field(default_factory=list)
    tokens: list[TokenLogprob] = field(default_factory=list)
    finish: str | None = None


def _parse_logprobs(lp: dict[str, Any] | None, top_k: int) -> list[TokenLogprob]:
    if not lp:
        return []
    out = []
    for item in lp.get("content") or []:
        top = tuple(
            (str(t["token"]), min(float(t["logprob"]), 0.0))
            for t in (item.get("top_logprobs") or [])[:top_k]
        )
        out.append(
            TokenLogprob(
                token=str(item["token"]), logprob=min(float(item["logprob"]), 0.0), top=top
            )
        )
    return out


class OpenAIHTTPBackend(Backend):
    def __init__(
        self,
        name: str,
        *,
        base_url: str,
        model_id: str,
        flavor: Flavor = "vllm",
        timeout_s: float = 60.0,
        max_retries: int = 1,
        api_key: str | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.name = name
        self.model_id = model_id
        self.flavor: Flavor = flavor
        self.max_retries = max_retries
        self.timeout_s = timeout_s
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = client or httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            timeout=httpx.Timeout(timeout_s, connect=min(10.0, timeout_s)),
            headers=headers,
        )

    # --------------------------------------------------------------------------- helpers

    def _payload(self, req: GenerationRequest, n: int, seed: int | None) -> dict[str, Any]:
        p = req.params
        body: dict[str, Any] = {
            "model": self.model_id,
            "messages": [m.model_dump() for m in req.messages],
            "max_tokens": p.max_tokens,
            "temperature": p.temperature,
            "top_p": p.top_p,
            "n": n,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if seed is not None:
            body["seed"] = seed
        if p.stop:
            body["stop"] = list(p.stop)
        if p.logprobs:
            body["logprobs"] = True
            body["top_logprobs"] = p.top_logprobs
        return body

    async def _sse(self, body: dict[str, Any]) -> AsyncIterator[dict[str, Any]]:
        async with self._client.stream("POST", "/v1/chat/completions", json=body) as resp:
            if resp.status_code >= 400:
                detail = (await resp.aread()).decode("utf-8", errors="replace")[:500]
                raise BackendError(
                    self.name,
                    f"HTTP {resp.status_code}: {detail}",
                    retryable=resp.status_code >= 500 or resp.status_code == 429,
                )
            async for raw in resp.aiter_lines():
                line = raw.strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    yield json.loads(data)
                except json.JSONDecodeError as e:
                    raise BackendError(self.name, f"malformed SSE chunk: {data[:200]}") from e

    async def _one_call(
        self, req: GenerationRequest, n: int, seed: int | None
    ) -> tuple[list[_ChoiceAcc], int | None, int | None, float | None]:
        accs: dict[int, _ChoiceAcc] = {}
        usage: dict[str, Any] | None = None
        t0 = time.perf_counter()
        ttft: float | None = None
        async for chunk in self._sse(self._payload(req, n, seed)):
            if chunk.get("usage"):
                usage = chunk["usage"]
            for ch in chunk.get("choices") or []:
                acc = accs.setdefault(int(ch.get("index", 0)), _ChoiceAcc())
                piece = (ch.get("delta") or {}).get("content")
                if piece:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    acc.text.append(piece)
                acc.tokens.extend(_parse_logprobs(ch.get("logprobs"), req.params.top_logprobs))
                if ch.get("finish_reason"):
                    acc.finish = ch["finish_reason"]
        if not accs:
            raise BackendError(self.name, "empty response (no choices)", retryable=True)
        ordered = [accs[i] for i in sorted(accs)]
        pt = int(usage["prompt_tokens"]) if usage else None
        ct = int(usage["completion_tokens"]) if usage else None
        return ordered, pt, ct, ttft

    async def _with_retries(
        self, req: GenerationRequest, n: int, seed: int | None
    ) -> tuple[list[_ChoiceAcc], int | None, int | None, float | None]:
        attempt = 0
        while True:
            try:
                return await self._one_call(req, n, seed)
            except httpx.TimeoutException as e:
                err = BackendError(self.name, f"timeout after {self.timeout_s}s", retryable=True)
                err.__cause__ = e
            except httpx.TransportError as e:
                err = BackendError(self.name, f"transport error: {e!r}", retryable=True)
                err.__cause__ = e
            except BackendError as e:
                err = e
            if not err.retryable or attempt >= self.max_retries:
                raise err
            attempt += 1
            await asyncio.sleep(min(0.25 * 2**attempt, 2.0))

    # --------------------------------------------------------------------------- Backend

    async def generate(self, request: GenerationRequest) -> GenerationResult:
        p = request.params
        t0 = time.perf_counter()
        if self.flavor == "vllm" or p.n == 1:
            calls = [await self._with_retries(request, p.n, p.seed)]
        else:  # llama.cpp: one request per sample, distinct seeds
            base = p.seed if p.seed is not None else 0
            calls = [await self._with_retries(request, 1, base + i) for i in range(p.n)]
        total = time.perf_counter() - t0

        completions: list[Completion] = []
        prompt_tokens = 0
        completion_tokens = 0
        for accs, pt, ct, _ in calls:
            prompt_tokens = pt if pt is not None else prompt_tokens
            for a in accs:
                finish = a.finish if a.finish in ("stop", "length") else "stop"
                completions.append(
                    Completion(text="".join(a.text), tokens=tuple(a.tokens), finish_reason=finish)
                )
            completion_tokens += ct if ct is not None else sum(len(a.tokens) for a in accs)
        return GenerationResult(
            model=self.name,
            completions=tuple(completions),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            timing=Timing(ttft_s=calls[0][3], total_s=total),
        )

    async def logprobs(
        self,
        messages: Sequence[ChatMessage],  # noqa: ARG002 - interface signature
        completion: str,  # noqa: ARG002
    ) -> tuple[TokenLogprob, ...]:
        raise BackendError(self.name, f"teacher-forced scoring not supported for {self.flavor}")

    async def health(self) -> HealthStatus:
        try:
            r = await self._client.get("/health", timeout=5.0)
        except httpx.HTTPError as e:
            return HealthStatus(state=HealthState.DOWN, model=self.name, detail=repr(e)[:200])
        if r.status_code == 200:
            served = await self._served_models() if self.flavor == "vllm" else None
            if served is not None and self.model_id not in served:
                # vLLM rejects requests whose "model" is not a served name: surface it here
                # (via /ready) instead of failing every request.
                return HealthStatus(
                    state=HealthState.DEGRADED,
                    model=self.name,
                    detail=f"server serves {sorted(served)}, not {self.model_id!r}; "
                    "launch vLLM with --served-model-name <model_id>",
                )
            return HealthStatus(state=HealthState.OK, model=self.name)
        if r.status_code == 503:  # llama.cpp: model still loading
            return HealthStatus(state=HealthState.DEGRADED, model=self.name, detail="loading")
        return HealthStatus(state=HealthState.DOWN, model=self.name, detail=f"HTTP {r.status_code}")

    async def _served_models(self) -> set[str] | None:
        """Model ids listed by ``/v1/models``, or None if the endpoint gives no usable answer."""
        try:
            r = await self._client.get("/v1/models", timeout=5.0)
            data = r.json().get("data") if r.status_code == 200 else None
        except (httpx.HTTPError, ValueError, AttributeError):
            return None
        if not isinstance(data, list):
            return None
        return {str(m["id"]) for m in data if isinstance(m, dict) and "id" in m}

    async def aclose(self) -> None:
        await self._client.aclose()
