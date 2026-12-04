"""FastAPI application: OpenAI-compatible ``/v1/chat/completions`` over the cascade.

Run with ``guardedcascade serve`` or ``uvicorn guardedcascade.api.app:create_app --factory``.
"""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field, ValidationError

from guardedcascade import __version__
from guardedcascade.api import logs
from guardedcascade.api.metrics import Metrics
from guardedcascade.api.schemas import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    Choice,
    GCMetadata,
    StageTraceOut,
    Usage,
)
from guardedcascade.api.service import build_router
from guardedcascade.config import CascadeConfig, ServerSettings
from guardedcascade.monitoring import ShiftMonitor
from guardedcascade.router import CascadeRouter, CascadeUnavailableError, RoutedResult
from guardedcascade.types import ChatMessage, GenerationRequest, HealthState, SamplingParams

log = logging.getLogger("guardedcascade.api")


class FeedbackIn(BaseModel):
    profile: str
    loss: float = Field(ge=0.0)


async def _sse_chunks(out: ChatCompletionResponse) -> AsyncIterator[str]:
    """OpenAI-style ``chat.completion.chunk`` events for an already-routed answer.

    The cascade must finish scoring a stage before it knows which answer to return, so the
    answer is complete when streaming starts: this provides client compatibility, not a
    lower time-to-first-token. The last chunk carries usage and ``guardedcascade`` metadata.
    """
    choice = out.choices[0]
    base = {"id": out.id, "object": "chat.completion.chunk", "created": out.created,
            "model": out.model}  # fmt: skip
    deltas: list[dict[str, Any]] = [
        {"index": 0, "delta": {"role": "assistant"}, "finish_reason": None},
        {"index": 0, "delta": {"content": choice.message["content"]}, "finish_reason": None},
    ]
    for d in deltas:
        yield f"data: {json.dumps({**base, 'choices': [d]})}\n\n"
    final = {
        **base,
        "choices": [{"index": 0, "delta": {}, "finish_reason": choice.finish_reason}],
        "usage": out.usage.model_dump(),
        "guardedcascade": json.loads(out.guardedcascade.model_dump_json()),
    }
    yield f"data: {json.dumps(final)}\n\n"
    yield "data: [DONE]\n\n"


def _error(status: int, message: str, kind: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"message": message, "type": kind}})


def _float_header(request: Request, name: str) -> float | None:
    v = request.headers.get(name)
    if v is None:
        return None
    try:
        return float(v)
    except ValueError:
        return None


def create_app(
    settings: ServerSettings | None = None, router: CascadeRouter | None = None
) -> FastAPI:
    st = settings or ServerSettings()
    metrics = Metrics()
    monitors: dict[str, ShiftMonitor] = {}
    state: dict[str, Any] = {"router": router}

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        logs.configure(st.log_level)
        if state["router"] is None:
            cfg = CascadeConfig.from_yaml(st.cascade_config)
            state["router"] = build_router(cfg, st.calibration_dir)
        r: CascadeRouter = state["router"]
        log.info(
            "router ready",
            extra={
                "stages": r.stage_names,
                "profiles": sorted(r.profiles),
                "energy": r.energy.source,
            },
        )
        yield
        for s in r.stages:
            await s.backend.aclose()

    app = FastAPI(title="GuardedCascade", version=__version__, lifespan=lifespan)
    keys = [k.encode() for k in st.api_key_list]

    @app.middleware("http")
    async def auth(request: Request, call_next: Any) -> Response:
        if keys and request.url.path.startswith("/v1/"):
            header = request.headers.get("authorization", "")
            token = header[7:].encode() if header.lower().startswith("bearer ") else b""
            if not any(hmac.compare_digest(token, k) for k in keys):
                metrics.failures.labels("unauthorized").inc()
                return _error(401, "missing or invalid API key", "authentication_error")
        response: Response = await call_next(request)
        return response

    def get_router() -> CascadeRouter:
        r = state["router"]
        assert r is not None
        return r  # type: ignore[no-any-return]

    def monitor_for(r: CascadeRouter, profile: str) -> ShiftMonitor | None:
        if profile not in r.profiles:
            return None
        m = monitors.get(profile)
        if m is None or m.profile is not r.profiles[profile]:
            m = ShiftMonitor(r.profiles[profile])
            monitors[profile] = m
            metrics.target_alpha.labels(profile).set(m.profile.target.alpha)
        return m

    def observe(routed: RoutedResult, r: CascadeRouter) -> None:
        metrics.requests.labels(routed.stage_name, routed.profile, str(routed.degraded)).inc()
        metrics.latency.labels(routed.profile).observe(routed.latency_s)
        if routed.joules is not None:
            metrics.energy.labels(routed.profile, r.energy.source).observe(routed.joules)
        stage_time = 0.0
        for t in routed.trace:
            stage_time += t.latency_s
            if t.decision in ("escalate", "error"):
                metrics.escalations.labels(t.stage).inc()
            if t.decision == "error":
                metrics.backend_errors.labels(t.stage).inc()
            if t.ttft_s is not None:
                metrics.stage_ttft.labels(t.stage).observe(t.ttft_s)
        metrics.router_overhead.observe(max(0.0, routed.latency_s - stage_time))
        if not routed.degraded:
            mon = monitor_for(r, routed.profile)
            if mon is not None:
                mon.record_stage(routed.stage_index)
                status = mon.status()
                metrics.drift_alert.labels(routed.profile).set(float(status.alert))
                for k, rate in enumerate(status.observed_pass_rates):
                    metrics.pass_rate.labels(routed.profile, r.stage_names[k]).set(rate)

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Response:
        raw = await request.body()
        if len(raw) > st.max_request_bytes:
            metrics.failures.labels("too_large").inc()
            return _error(
                413, f"request body exceeds {st.max_request_bytes} bytes", "invalid_request"
            )
        try:
            body = ChatCompletionRequest.model_validate_json(raw)
        except ValidationError as e:
            metrics.failures.labels("invalid").inc()
            return _error(422, e.json(include_url=False), "invalid_request")
        r = get_router()
        name = body.gc_profile or request.headers.get("x-gc-profile")
        alpha = body.gc_risk_alpha or _float_header(request, "x-gc-risk-alpha")
        delta = body.gc_risk_delta or _float_header(request, "x-gc-risk-delta")
        if name is None and alpha is None and st.default_profile in r.profiles:
            name = st.default_profile
        try:
            profile = r.select_profile(name, alpha, delta)
        except KeyError:
            metrics.failures.labels("unknown_profile").inc()
            return _error(404, f"unknown profile {name!r}", "invalid_request")

        stop = (body.stop,) if isinstance(body.stop, str) else tuple(body.stop or ())
        params = SamplingParams(
            max_tokens=body.max_completion_tokens or body.max_tokens or 512,
            temperature=0.0,  # the cascade decides on greedy answers; see docs
            seed=body.seed,
            stop=stop,
        )
        req_id = f"chatcmpl-{uuid.uuid4().hex}"
        gen = GenerationRequest(
            messages=tuple(ChatMessage(role=m.role, content=m.content) for m in body.messages),
            params=params,
            request_id=req_id,
        )
        try:
            routed = await asyncio.wait_for(r.route(gen, profile), timeout=st.request_timeout_s)
        except TimeoutError:
            metrics.failures.labels("timeout").inc()
            return _error(504, f"cascade timed out after {st.request_timeout_s}s", "timeout")
        except CascadeUnavailableError as e:
            metrics.failures.labels("unavailable").inc()
            log.error("cascade unavailable", extra={"request_id": req_id, "error": str(e)})
            return _error(503, "all cascade stages failed", "backend_unavailable")

        observe(routed, r)
        res = routed.result
        comp = res.completions[0]
        meta = GCMetadata(
            answered_by=routed.stage_name,
            stage_index=routed.stage_index,
            profile=routed.profile,
            guarantee=None if routed.degraded or profile is None else profile.guarantee,
            degraded=routed.degraded,
            escalations=routed.escalations,
            energy_joules=routed.joules,
            energy_source=r.energy.source,
            latency_s=routed.latency_s,
            trace=[StageTraceOut(**t.__dict__) for t in routed.trace],
        )
        out = ChatCompletionResponse(
            id=req_id,
            created=int(time.time()),
            model=routed.stage_name,
            choices=[
                Choice(
                    message={"role": "assistant", "content": comp.text},
                    finish_reason=comp.finish_reason,
                )
            ],
            usage=Usage(
                prompt_tokens=sum(t.prompt_tokens for t in routed.trace),
                completion_tokens=sum(t.completion_tokens for t in routed.trace),
                total_tokens=sum(t.prompt_tokens + t.completion_tokens for t in routed.trace),
            ),
            guardedcascade=meta,
        )
        log.info(
            "request",
            extra={
                "request_id": req_id,
                "profile": routed.profile,
                "stage": routed.stage_name,
                "escalations": routed.escalations,
                "degraded": routed.degraded,
                "latency_s": round(routed.latency_s, 4),
                "joules": routed.joules,
            },
        )
        headers = {"X-GC-Stage": routed.stage_name, "X-GC-Profile": routed.profile}
        if routed.joules is not None:
            headers["X-GC-Energy-J"] = f"{routed.joules:.4f}"
        if body.stream:
            return StreamingResponse(
                _sse_chunks(out), media_type="text/event-stream", headers=headers
            )
        return Response(
            content=out.model_dump_json(), media_type="application/json", headers=headers
        )

    @app.get("/v1/models")
    async def models() -> dict[str, Any]:
        r = get_router()
        data = [{"id": "guardedcascade", "object": "model", "owned_by": "guardedcascade"}]
        data += [{"id": n, "object": "model", "owned_by": "guardedcascade"} for n in r.stage_names]
        return {"object": "list", "data": data}

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/ready")
    async def ready() -> JSONResponse:
        r = get_router()
        statuses = await asyncio.gather(*(s.backend.health() for s in r.stages))
        body = {s.model: s.state.value for s in statuses}
        # Ready if at least one stage is up: the router degrades gracefully around the rest.
        up = any(s.state != HealthState.DOWN for s in statuses)
        details = {s.model: s.detail for s in statuses if s.detail}
        return JSONResponse(
            status_code=200 if up else 503, content={"stages": body, "details": details}
        )

    @app.get("/metrics")
    async def prom() -> Response:
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    @app.get("/v1/gc/profiles")
    async def profiles() -> Response:
        r = get_router()
        items = ",".join(p.model_dump_json() for p in r.profiles.values())
        return Response(content=f'{{"profiles":[{items}]}}', media_type="application/json")

    @app.get("/v1/gc/monitor")
    async def monitor() -> dict[str, Any]:
        return {name: m.status().__dict__ for name, m in monitors.items()}

    @app.post("/v1/gc/feedback")
    async def feedback(fb: FeedbackIn) -> JSONResponse:
        r = get_router()
        mon = monitor_for(r, fb.profile)
        if mon is None:
            return _error(404, f"unknown profile {fb.profile!r}", "invalid_request")
        try:
            mon.record_loss(fb.loss)
        except ValueError as e:
            return _error(422, str(e), "invalid_request")
        status = mon.status()
        if status.loss_lcb is not None:
            metrics.loss_lcb.labels(fb.profile).set(status.loss_lcb)
        metrics.drift_alert.labels(fb.profile).set(float(status.alert))
        return JSONResponse(content={"recorded": True, "alert": status.alert})

    return app
