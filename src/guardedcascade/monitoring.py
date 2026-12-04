"""Online shift monitoring and recalibration.

The guarantees assume calibration and production queries come from the same distribution.
Two online checks flag when that assumption looks wrong:

1. **Escalation drift (label-free).** Calibration fixes the expected fraction of queries
   that pass beyond each stage. Over a sliding window, a two-sided exact binomial test
   compares the observed fraction with the expected one, Bonferroni-corrected across stages.
   A significant change shows the score distribution has shifted. It does not prove the
   risk is violated, but it means the guarantee should no longer be trusted blindly.
2. **Realized loss (needs labels).** When feedback labels arrive (e.g. from audited
   requests), we compute a one-sided lower confidence bound on the mean loss over a window
   (Clopper-Pearson for 0/1 losses, Hoeffding otherwise). An alert fires if the LCB exceeds
   α, which is statistically significant evidence the target is being violated.

Mitigation: :func:`recalibrate` reruns calibration on fresh labelled data, e.g. a recent
audited sample where every stage was run, and returns a new profile to hot-swap into the
router. Recalibration on recent data restores validity only if the recent data is
exchangeable with future traffic (slowly varying shift).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import stats

from guardedcascade.calibration.api import (
    CalibrationProfile,
    calibrate,
)
from guardedcascade.calibration.cascade import CascadeData


@dataclass
class MonitorStatus:
    profile: str
    window: int
    observed_pass_rates: list[float]
    expected_pass_rates: list[float]
    escalation_p_value: float | None
    escalation_alert: bool
    labeled: int
    realized_loss: float | None
    loss_lcb: float | None
    loss_alert: bool

    @property
    def alert(self) -> bool:
        return self.escalation_alert or self.loss_alert


class ShiftMonitor:
    def __init__(
        self,
        profile: CalibrationProfile,
        *,
        window: int = 500,
        min_samples: int = 100,
        escalation_level: float = 1e-3,
        loss_level: float = 0.05,
        loss_bound: float = 1.0,
    ) -> None:
        self.profile = profile
        self.min_samples = min_samples
        self.escalation_level = escalation_level
        self.loss_level = loss_level
        self.loss_bound = loss_bound
        self._stages: deque[int] = deque(maxlen=window)
        self._losses: deque[float] = deque(maxlen=window)

    @property
    def expected_pass_rates(self) -> list[float]:
        """P(query goes beyond stage k), for each non-final stage k."""
        r = self.profile.stage_answer_rates
        return [float(sum(r[k + 1 :])) for k in range(len(r) - 1)]

    def record_stage(self, stage_index: int) -> None:
        self._stages.append(stage_index)

    def record_loss(self, loss: float) -> None:
        if not 0.0 <= loss <= self.loss_bound:
            raise ValueError(f"loss must be in [0, {self.loss_bound}]")
        self._losses.append(loss)

    def _escalation_test(self) -> tuple[list[float], float | None]:
        n = len(self._stages)
        arr = np.fromiter(self._stages, dtype=np.int64, count=n)
        observed = [
            float((arr > k).mean()) if n else 0.0 for k in range(len(self.expected_pass_rates))
        ]
        if n < self.min_samples:
            return observed, None
        pvals = []
        for k, p0 in enumerate(self.expected_pass_rates):
            x = int((arr > k).sum())
            if p0 <= 0.0 or p0 >= 1.0:
                # Degenerate expectation: any deviation is impossible under the null.
                pvals.append(0.0 if (x > 0 if p0 <= 0.0 else x < n) else 1.0)
            else:
                pvals.append(float(stats.binomtest(x, n, p0).pvalue))
        return observed, min(1.0, min(pvals) * len(pvals))  # Bonferroni

    def _loss_lcb(self) -> tuple[float | None, float | None]:
        n = len(self._losses)
        if n < self.min_samples:
            return (float(np.mean(self._losses)) if n else None), None
        arr = np.fromiter(self._losses, dtype=np.float64, count=n) / self.loss_bound
        mean = float(arr.mean())
        if np.isin(arr, (0.0, 1.0)).all():
            k = int(arr.sum())
            lcb = 0.0 if k == 0 else float(stats.beta.ppf(self.loss_level, k, n - k + 1))
        else:
            lcb = max(0.0, mean - math.sqrt(math.log(1 / self.loss_level) / (2 * n)))
        return mean * self.loss_bound, lcb * self.loss_bound

    def status(self) -> MonitorStatus:
        observed, p = self._escalation_test()
        mean, lcb = self._loss_lcb()
        return MonitorStatus(
            profile=self.profile.name,
            window=len(self._stages),
            observed_pass_rates=observed,
            expected_pass_rates=self.expected_pass_rates,
            escalation_p_value=p,
            escalation_alert=p is not None and p < self.escalation_level,
            labeled=len(self._losses),
            realized_loss=mean,
            loss_lcb=lcb,
            loss_alert=lcb is not None and lcb > self.profile.target.alpha,
        )


def recalibrate(profile: CalibrationProfile, fresh: CascadeData, **kw: Any) -> CalibrationProfile:
    """Re-run calibration with the same target/settings on fresh labelled data."""
    return calibrate(
        fresh,
        profile.target,
        settings=kw.pop("settings", profile.settings),
        stage_names=profile.stage_names,
        name=profile.name,
    )
