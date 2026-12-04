"""High-level calibration entry point and the persisted calibration profile.

``calibrate`` splits the calibration data into two disjoint parts:

* the **selection split** (``select_frac``): builds the threshold grid, picks the
  energy-minimizing CRC path, or orders LTT hypotheses along the empirical risk–cost Pareto
  front;
* the **certification split** (the rest): the only data the guarantee is computed on.

Because the selection split is independent of the certification split, all
data-dependent design choices are legitimate and the stated guarantee is preserved.
"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from typing import Literal

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field, model_validator

from guardedcascade.calibration.cascade import CascadeData, evaluate, final_stage
from guardedcascade.calibration.crc import crc_calibrate_path
from guardedcascade.calibration.grid import (
    default_paths,
    pareto_order,
    product_configs,
    quantile_grid,
)
from guardedcascade.calibration.ltt import FWERMethod, ltt_calibrate
from guardedcascade.calibration.pvalues import PValueMethod

FloatArray = npt.NDArray[np.float64]


class RiskTarget(BaseModel):
    """Operator target, e.g. ``alpha=0.02, delta=0.05``: loss ≤ 2% with prob ≥ 95%.

    ``delta=None`` asks for the (weaker, tighter) expected-loss guarantee via CRC.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    alpha: float = Field(gt=0.0, lt=1.0)
    delta: float | None = Field(default=None, gt=0.0, lt=1.0)

    @property
    def method(self) -> Literal["crc", "ltt"]:
        return "crc" if self.delta is None else "ltt"


class CalibrationSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    grid_size: int = Field(default=20, ge=3, le=200)
    select_frac: float = Field(default=0.3, gt=0.0, lt=1.0)
    pvalue: PValueMethod = "hb"
    fwer: FWERMethod = "fixed_sequence"
    num_offsets: int = Field(default=3, ge=1, le=10)
    max_configs: int = Field(default=200_000, ge=1)
    seed: int = 0


class CalibrationProfile(BaseModel):
    """Everything the router needs, plus provenance. Serializes to JSON (inf as string)."""

    model_config = ConfigDict(frozen=True, extra="forbid", ser_json_inf_nan="strings")

    name: str
    stage_names: tuple[str, ...]
    target: RiskTarget
    method: Literal["crc", "ltt"]
    thresholds: tuple[float, ...]
    feasible: bool
    guarantee: str
    n_selection: int
    n_certification: int
    emp_risk_cert: float
    emp_cost_cert: float
    stage_answer_rates: tuple[float, ...]  # fraction answered at each stage (cert split)
    settings: CalibrationSettings
    data_sha256: str
    created_utc: str

    @model_validator(mode="after")
    def _check_shape(self) -> CalibrationProfile:
        if len(self.thresholds) != len(self.stage_names) - 1:
            raise ValueError("need exactly one threshold per non-final stage")
        if len(self.stage_answer_rates) != len(self.stage_names):
            raise ValueError("need one answer rate per stage")
        return self


def _guarantee_text(target: RiskTarget, bound: float) -> str:
    if target.delta is None:
        return (
            f"CRC (expected loss): E[loss] <= {target.alpha} over the draw of calibration "
            f"and test data, assuming calibration and test queries are exchangeable; "
            f"loss bounded by {bound}."
        )
    return (
        f"LTT (high probability): with probability >= {1 - target.delta} over the "
        f"calibration data, the test-distribution risk E[loss] <= {target.alpha}, assuming "
        f"calibration and test queries are i.i.d. from the same distribution; loss bounded "
        f"by {bound}."
    )


def data_fingerprint(data: CascadeData) -> str:
    h = hashlib.sha256()
    for a in (data.scores, data.stage_loss, data.stage_cost):
        h.update(np.ascontiguousarray(a).tobytes())
    h.update(repr(data.bound).encode())
    return h.hexdigest()


def calibrate(
    data: CascadeData,
    target: RiskTarget,
    *,
    settings: CalibrationSettings | None = None,
    stage_names: tuple[str, ...] | None = None,
    name: str = "default",
) -> CalibrationProfile:
    """Calibrate cascade thresholds for ``target``, minimizing expected cost."""
    st = settings or CalibrationSettings()
    names = stage_names or tuple(f"stage{k}" for k in range(data.num_stages))
    if len(names) != data.num_stages:
        raise ValueError("stage_names length must equal number of stages")

    rng = np.random.default_rng(st.seed)
    perm = rng.permutation(data.n)
    n_sel = round(st.select_frac * data.n)
    if n_sel < 1 or data.n - n_sel < 1:
        raise ValueError(f"not enough data to split (n={data.n})")
    sel, cert = data.subset(perm[:n_sel]), data.subset(perm[n_sel:])
    grid = quantile_grid(sel.scores, st.grid_size)

    if target.method == "crc":
        paths = default_paths(grid, st.num_offsets)
        on_sel = [crc_calibrate_path(sel, p, target.alpha) for p in paths]
        # Prefer feasible paths, then lowest selection-split cost.
        best = min(range(len(paths)), key=lambda j: (not on_sel[j].feasible, on_sel[j].emp_cost))
        res = crc_calibrate_path(cert, paths[best], target.alpha)
        thresholds, feasible = res.thresholds, res.feasible
    else:
        assert target.delta is not None
        configs = product_configs(grid)
        if configs.shape[0] > st.max_configs:
            raise ValueError(
                f"{configs.shape[0]} configs exceed max_configs={st.max_configs}; reduce grid_size"
            )
        if st.fwer == "fixed_sequence":
            loss_s, cost_s = evaluate(sel, configs)
            front = pareto_order(loss_s.mean(axis=0), cost_s.mean(axis=0))
            configs = configs[front]
            order: npt.NDArray[np.int64] | None = np.arange(configs.shape[0])
        else:
            order = None
        lres = ltt_calibrate(
            cert, configs, target.alpha, target.delta, pvalue=st.pvalue, fwer=st.fwer, order=order
        )
        thresholds, feasible = lres.thresholds, lres.feasible

    loss_c, cost_c = evaluate(cert, thresholds)
    answered = final_stage(cert.scores, np.atleast_2d(thresholds))[:, 0]
    rates = np.bincount(answered, minlength=data.num_stages) / cert.n
    return CalibrationProfile(
        name=name,
        stage_names=names,
        target=target,
        method=target.method,
        thresholds=tuple(float(x) for x in thresholds),
        feasible=feasible,
        guarantee=_guarantee_text(target, data.bound),
        n_selection=sel.n,
        n_certification=cert.n,
        emp_risk_cert=float(loss_c.mean()),
        emp_cost_cert=float(cost_c.mean()),
        stage_answer_rates=tuple(float(r) for r in rates),
        settings=st,
        data_sha256=data_fingerprint(data),
        created_utc=datetime.now(UTC).isoformat(timespec="seconds"),
    )
