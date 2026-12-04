"""Calibration of cascade escalation thresholds with statistical guarantees.

Two modes, chosen by :class:`RiskTarget`:

* ``delta is None``: **Conformal Risk Control**, ``E[loss] ≤ α`` (marginal over calibration
  and test data; requires exchangeability).
* ``delta`` set: **Learn-then-Test**, ``P(R(λ̂) ≤ α) ≥ 1 − δ`` over the calibration data
  (requires i.i.d. calibration and test data).

See ``docs/guarantees.md`` for precise statements and assumptions.
"""

from guardedcascade.calibration.api import (
    CalibrationProfile,
    CalibrationSettings,
    RiskTarget,
    calibrate,
)
from guardedcascade.calibration.cascade import CascadeData, evaluate, final_stage, vs_largest_loss

__all__ = [
    "CalibrationProfile",
    "CalibrationSettings",
    "CascadeData",
    "RiskTarget",
    "calibrate",
    "evaluate",
    "final_stage",
    "vs_largest_loss",
]
