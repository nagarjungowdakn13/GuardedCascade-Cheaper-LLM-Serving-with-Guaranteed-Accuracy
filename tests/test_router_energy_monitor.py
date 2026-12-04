from __future__ import annotations

import numpy as np
import pytest

from guardedcascade.backends import MockBackend
from guardedcascade.calibration import CalibrationProfile, CascadeData, RiskTarget, calibrate
from guardedcascade.calibration.synthetic import SyntheticCascade
from guardedcascade.energy import SimulatedAccountant
from guardedcascade.energy.meters import EnergyLedger
from guardedcascade.monitoring import ShiftMonitor, recalibrate
from guardedcascade.router import CascadeRouter, CascadeUnavailableError, StageRuntime
from guardedcascade.signals import Scorer
from guardedcascade.types import ChatMessage, GenerationRequest

ID = Scorer.identity("mean_logprob")


def req(text: str) -> GenerationRequest:
    return GenerationRequest(messages=(ChatMessage(role="user", content=text),))


def profile_for(names: tuple[str, ...], thresholds: tuple[float, ...]) -> CalibrationProfile:
    data = SyntheticCascade(
        qualities=tuple(np.linspace(0.4, 0.85, len(names))),
        costs=tuple(float(3**i) for i in range(len(names))),
    ).sample(400, np.random.default_rng(0))
    prof = calibrate(data, RiskTarget(alpha=0.1), stage_names=names, name="p")
    return prof.model_copy(update={"thresholds": thresholds})


def stages(*specs: tuple[str, float, str]) -> list[StageRuntime]:
    return [
        StageRuntime(MockBackend(n, quality=q, fail_mode=f), ID)  # type: ignore[arg-type]
        for n, q, f in specs
    ]


async def test_thresholds_control_routing() -> None:
    st = stages(("s", 0.4, "none"), ("l", 0.9, "none"))
    names = ("s", "l")
    always_small = CascadeRouter(st, {"p": profile_for(names, (-np.inf,))})
    always_large = CascadeRouter(st, {"p": profile_for(names, (np.inf,))})
    r1 = await always_small.route(req("q"), always_small.profiles["p"])
    r2 = await always_large.route(req("q"), always_large.profiles["p"])
    assert (r1.stage_name, r1.escalations) == ("s", 0)
    assert (r2.stage_name, r2.escalations) == ("l", 1)
    assert r2.trace[0].decision == "escalate"
    # No profile => always-largest.
    r3 = await always_small.route(req("q"), None)
    assert r3.stage_name == "l"
    assert r3.profile == "always-largest"


async def test_failed_stage_is_skipped_and_final_failure_degrades() -> None:
    st = stages(("s", 0.4, "down"), ("m", 0.6, "none"), ("l", 0.9, "down"))
    names = ("s", "m", "l")
    r = CascadeRouter(st, {"p": profile_for(names, (np.inf, np.inf))})
    out = await r.route(req("q"), r.profiles["p"])
    assert out.degraded
    assert out.stage_name == "m"
    assert [t.decision for t in out.trace] == ["error", "escalate", "error"]


async def test_all_down_raises() -> None:
    st = stages(("s", 0.4, "down"), ("l", 0.9, "down"))
    r = CascadeRouter(st, {})
    with pytest.raises(CascadeUnavailableError):
        await r.route(req("q"), None)


def test_profile_stage_mismatch_rejected() -> None:
    with pytest.raises(ValueError, match="calibrated for stages"):
        CascadeRouter(
            stages(("s", 0.4, "none"), ("l", 0.9, "none")),
            {"p": profile_for(("x", "y"), (0.0,))},
        )


def test_select_profile() -> None:
    names = ("s", "l")
    st = stages(("s", 0.4, "none"), ("l", 0.9, "none"))
    p1 = profile_for(names, (0.0,)).model_copy(
        update={"name": "loose", "target": RiskTarget(alpha=0.1, delta=0.1), "emp_cost_cert": 1.0}
    )
    p2 = profile_for(names, (1.0,)).model_copy(
        update={"name": "tight", "target": RiskTarget(alpha=0.02, delta=0.05), "emp_cost_cert": 5.0}
    )
    r = CascadeRouter(st, {"loose": p1, "tight": p2})
    assert r.select_profile("tight") is p2
    assert r.select_profile(None, alpha=0.1, delta=0.1) is p1  # cheapest qualifying
    assert r.select_profile(None, alpha=0.05) is p2
    assert r.select_profile(None, alpha=0.01) is None
    with pytest.raises(KeyError):
        r.select_profile("nope")


async def test_simulated_energy_and_self_consistency_cost() -> None:
    be = MockBackend("s", quality=0.5)
    st = [
        StageRuntime(be, ID, self_consistency_k=3),
        StageRuntime(MockBackend("l", quality=0.9), ID),
    ]
    r = CascadeRouter(st, {}, energy=SimulatedAccountant({"s": 1.0, "l": 10.0}))
    out = await r.route(req("hello world"), None)
    s_tr, l_tr = out.trace
    # Stage s ran greedy + 3 samples; joules = tokens x 1 J/token.
    assert s_tr.joules == pytest.approx(float(s_tr.prompt_tokens + s_tr.completion_tokens))
    assert l_tr.joules == pytest.approx(10.0 * (l_tr.prompt_tokens + l_tr.completion_tokens))
    assert s_tr.joules is not None
    assert l_tr.joules is not None
    assert out.joules == pytest.approx(s_tr.joules + l_tr.joules)


# ------------------------------------------------------------------------------ ledger


class FakeReader:
    source = "fake"

    def __init__(self, clock: list[float], watts: float) -> None:
        self.clock, self.watts = clock, watts

    def read_joules(self) -> float:
        return self.clock[0] * self.watts


def test_ledger_single_request_gets_all_energy() -> None:
    now = [0.0]
    led = EnergyLedger(FakeReader(now, 100.0), clock=lambda: now[0])
    led.begin("a")
    for t in (0.5, 1.0, 1.5):
        now[0] = t
        led.sample()
    now[0] = 2.0
    assert led.end("a", tokens=100) == pytest.approx(200.0)


def test_ledger_token_share_under_overlap() -> None:
    now = [0.0]
    led = EnergyLedger(FakeReader(now, 100.0), clock=lambda: now[0])
    led.begin("a")
    led.begin("b")
    for t in np.arange(0.1, 1.0, 0.1):
        now[0] = float(t)
        led.sample()
    now[0] = 1.0
    ja = led.end("a", tokens=300)  # b still running: assumed same rate => half each
    jb = led.end("b", tokens=100)  # a finished at 300 tok/s vs b's 100 tok/s => b gets 1/4
    assert ja == pytest.approx(50.0)
    assert jb == pytest.approx(25.0)


# ----------------------------------------------------------------------------- monitor


def _prof() -> tuple[CalibrationProfile, CascadeData]:
    data = SyntheticCascade().sample(2000, np.random.default_rng(1))
    return calibrate(data, RiskTarget(alpha=0.1, delta=0.1), name="p"), data


def test_monitor_no_alert_in_distribution_and_alert_under_shift() -> None:
    prof, _ = _prof()
    rng = np.random.default_rng(0)
    rates = np.asarray(prof.stage_answer_rates)
    m = ShiftMonitor(prof, window=1000)
    for s in rng.choice(len(rates), size=1000, p=rates / rates.sum()):
        m.record_stage(int(s))
    assert not m.status().escalation_alert
    shifted = ShiftMonitor(prof, window=1000)
    for _ in range(1000):
        shifted.record_stage(len(rates) - 1)  # everything escalates to the largest
    st = shifted.status()
    assert st.escalation_alert
    assert st.escalation_p_value is not None


def test_monitor_loss_alert() -> None:
    prof, _ = _prof()
    m = ShiftMonitor(prof, window=500)
    rng = np.random.default_rng(0)
    for x in rng.random(500) < 0.05:  # realized loss 5% < alpha=10%
        m.record_loss(float(x))
    assert not m.status().loss_alert
    for x in rng.random(500) < 0.25:  # 25% >> alpha
        m.record_loss(float(x))
    assert m.status().loss_alert


def test_recalibrate_keeps_identity() -> None:
    prof, _ = _prof()
    fresh = SyntheticCascade(qualities=(0.3, 0.5, 0.85)).sample(2000, np.random.default_rng(5))
    new = recalibrate(prof, fresh)
    assert (new.name, new.target, new.stage_names) == (prof.name, prof.target, prof.stage_names)
    assert new.data_sha256 != prof.data_sha256
