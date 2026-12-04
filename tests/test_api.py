"""End-to-end API tests: calibrate the mock cascade, then serve and query it."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from guardedcascade.api.app import create_app
from guardedcascade.api.service import build_router
from guardedcascade.backends import MockBackend
from guardedcascade.cli import main as cli_main
from guardedcascade.config import CascadeConfig, ServerSettings

REPO = Path(__file__).resolve().parents[1]
MOCK_CFG = REPO / "configs" / "cascade.mock.yaml"


@pytest.fixture(scope="module")
def calib_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("calib")
    cli_main(["calibrate-mock", "--config", str(MOCK_CFG), "--out", str(out), "--n", "1500"])
    return out


@pytest.fixture
def client(calib_dir: Path) -> TestClient:
    st = ServerSettings(
        cascade_config=MOCK_CFG, calibration_dir=calib_dir, default_profile="a0.1-d0.1"
    )
    return TestClient(create_app(st))


def chat(c: TestClient, text: str, **extra: object) -> dict:  # type: ignore[type-arg]
    r = c.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": text}], **extra},
    )
    assert r.status_code == 200, r.text
    return r.json()  # type: ignore[no-any-return]


def test_calibrate_mock_wrote_profiles(calib_dir: Path) -> None:
    names = sorted(p.stem for p in (calib_dir / "profiles").glob("*.json"))
    assert names == ["a0.05-crc", "a0.05-d0.1", "a0.1-crc", "a0.1-d0.1"]
    assert (calib_dir / "scorers.json").exists()


def test_chat_completion_openai_shape_and_metadata(client: TestClient) -> None:
    with client as c:
        body = chat(c, "what is 2+2?")
        assert body["object"] == "chat.completion"
        assert body["choices"][0]["message"]["role"] == "assistant"
        gc = body["guardedcascade"]
        assert gc["profile"] == "a0.1-d0.1"
        assert gc["answered_by"] in ("mock-small", "mock-medium", "mock-large")
        assert gc["energy_source"] == "simulated"
        assert gc["energy_joules"] > 0
        assert "LTT" in gc["guarantee"]
        assert len(gc["trace"]) == gc["stage_index"] + 1


def test_profile_selection_via_header_and_body(client: TestClient) -> None:
    with client as c:
        r = c.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "x"}]},
            headers={"X-GC-Risk-Alpha": "0.05"},
        )
        assert r.headers["X-GC-Profile"].startswith("a0.05")
        assert chat(c, "x", gc_profile="a0.1-crc")["guardedcascade"]["profile"] == "a0.1-crc"
        r = c.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "x"}], "gc_profile": "nope"},
        )
        assert r.status_code == 404


def test_escalation_happens_and_saves_energy_vs_largest(client: TestClient) -> None:
    with client as c:
        stages, joules = [], []
        for i in range(150):
            gc = chat(c, f"question {i}")["guardedcascade"]
            stages.append(gc["answered_by"])
            joules.append(gc["energy_joules"])
        assert len(set(stages)) >= 2  # some queries answered early, some escalated
        large = [
            chat(c, f"question {i}", gc_risk_alpha=0.0001)["guardedcascade"]["energy_joules"]
            for i in range(20)
        ]
        assert sum(joules) / len(joules) < sum(large) / len(large)


def test_validation_and_limits(client: TestClient) -> None:
    with client as c:
        assert c.post("/v1/chat/completions", json={"messages": []}).status_code == 422
        assert c.post("/v1/chat/completions", content=b"not json").status_code == 422
        big = "x" * 1_100_000
        r = c.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": big}]})
        assert r.status_code == 413


def test_ops_endpoints(client: TestClient) -> None:
    with client as c:
        chat(c, "warmup")
        assert c.get("/health").json() == {"status": "ok"}
        ready = c.get("/ready")
        assert ready.status_code == 200
        assert set(ready.json()["stages"]) == {"mock-small", "mock-medium", "mock-large"}
        m = c.get("/metrics").text
        assert "gc_requests_total" in m
        assert "gc_request_energy_joules" in m
        assert len(c.get("/v1/gc/profiles").json()["profiles"]) == 4
        assert "a0.1-d0.1" in c.get("/v1/gc/monitor").json()
        fb = c.post("/v1/gc/feedback", json={"profile": "a0.1-d0.1", "loss": 0.0})
        assert fb.json() == {"recorded": True, "alert": False}
        ids = [m["id"] for m in c.get("/v1/models").json()["data"]]
        assert "guardedcascade" in ids


def test_degradation_and_unavailable(calib_dir: Path) -> None:
    router = build_router(CascadeConfig.from_yaml(MOCK_CFG), calib_dir)
    large = router.stages[-1].backend
    assert isinstance(large, MockBackend)
    large.fail_mode = "down"
    st = ServerSettings(cascade_config=MOCK_CFG, calibration_dir=calib_dir)
    with TestClient(create_app(st, router=router)) as c:
        gc = chat(c, "q", gc_risk_alpha=0.0001)["guardedcascade"]  # forces escalation
        assert gc["degraded"] is True
        assert gc["guarantee"] is None
        for s in router.stages:
            assert isinstance(s.backend, MockBackend)
            s.backend.fail_mode = "down"
        r = c.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "q"}]})
        assert r.status_code == 503
        assert c.get("/ready").status_code == 503


def test_api_key_auth(calib_dir: Path) -> None:
    st = ServerSettings(cascade_config=MOCK_CFG, calibration_dir=calib_dir, api_keys="k1, k2")
    body = {"messages": [{"role": "user", "content": "x"}]}
    with TestClient(create_app(st)) as c:
        assert c.post("/v1/chat/completions", json=body).status_code == 401
        bad = {"Authorization": "Bearer nope"}
        assert c.post("/v1/chat/completions", json=body, headers=bad).status_code == 401
        ok = {"Authorization": "Bearer k2"}
        assert c.post("/v1/chat/completions", json=body, headers=ok).status_code == 200
        assert c.get("/health").status_code == 200  # open for orchestrators
        assert c.get("/metrics").status_code == 200


def test_streaming_matches_non_streaming(client: TestClient) -> None:
    msg = {"messages": [{"role": "user", "content": "What is 2+2?"}], "seed": 3}
    with client as c:
        plain = c.post("/v1/chat/completions", json=msg).json()
        r = c.post("/v1/chat/completions", json={**msg, "stream": True})
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        events = [line[6:] for line in r.text.splitlines() if line.startswith("data: ")]
        assert events[-1] == "[DONE]"
        chunks = [json.loads(e) for e in events[:-1]]
        assert all(ch["object"] == "chat.completion.chunk" for ch in chunks)
        assert chunks[0]["choices"][0]["delta"] == {"role": "assistant"}
        text = "".join(ch["choices"][0]["delta"].get("content", "") for ch in chunks)
        assert text == plain["choices"][0]["message"]["content"]
        final = chunks[-1]
        assert final["choices"][0]["finish_reason"] in {"stop", "length"}
        assert final["guardedcascade"]["answered_by"] == plain["guardedcascade"]["answered_by"]
        assert final["usage"]["total_tokens"] > 0
