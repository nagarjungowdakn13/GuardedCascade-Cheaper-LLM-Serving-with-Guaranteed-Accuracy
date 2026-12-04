"""Baselines the guaranteed cascade is compared against.

Every baseline is fit on the calibration side only and evaluated on held-out test queries.
**None of them carries a statistical guarantee**, which is the point of the comparison.

* ``always_smallest`` / ``always_largest``: fixed configurations.
* ``uncalibrated_threshold``: answer at a stage when its scorer's P(correct) ≥ τ (default
  0.5). This is the common "trust confident answers" heuristic.
* ``empirical_threshold``: the cheapest configuration whose *empirical* calibration risk is
  ≤ α, with no finite-sample correction. This is the naive version of our method.
* ``frugal_cascade``: FrugalGPT-style (Chen et al. 2023). It uses the same learned per-stage
  scorers, with thresholds chosen to *maximize calibration accuracy* subject to an average
  cost budget. The original uses a fine-tuned DistilBERT scorer over (query, answer);
  ours uses our signal scorers. Documented as an approximation.
* ``random_routing``: send each query directly to the smallest or the largest model at
  random, with the mixing probability set to match a target average cost.
* ``prompt_router``: RouteLLM-style (Ong et al. 2024). A classifier on the *prompt only*
  (hashed word uni/bigrams + logistic regression, standing in for RouteLLM's learned
  routers) predicts whether the small model suffices. It routes directly to small or large,
  with the threshold set to match a target average cost on calibration data.
"""

from __future__ import annotations

import itertools
import re
import zlib
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from guardedcascade._logistic import fit_logistic, sigmoid, standardize
from guardedcascade.calibration.cascade import CascadeData, evaluate, final_stage

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]


@dataclass(frozen=True)
class MethodResult:
    """Per-test-query outcomes of one routing method."""

    name: str
    loss: FloatArray
    cost: FloatArray
    correct: BoolArray
    stage: npt.NDArray[np.int64]
    meta: dict[str, float | str | None] = field(default_factory=dict)

    def summary(self) -> dict[str, float | str | None]:
        k = int(self.stage.max()) + 1 if self.stage.size else 0
        out: dict[str, float | str | None] = {
            "method": self.name,
            "risk": float(self.loss.mean()),
            "accuracy": float(self.correct.mean()),
            "cost": float(self.cost.mean()),
        }
        for j in range(k):
            out[f"frac_stage{j}"] = float((self.stage == j).mean())
        out.update(self.meta)
        return out


def run_config(
    name: str,
    test: CascadeData,
    correct: BoolArray,
    config: npt.ArrayLike,
    **meta: float | str | None,
) -> MethodResult:
    cfg = np.atleast_2d(np.asarray(config, dtype=np.float64))
    k = final_stage(test.scores, cfg)[:, 0]
    loss, cost = evaluate(test, cfg)
    rows = np.arange(test.n)
    return MethodResult(name, loss[:, 0], cost[:, 0], correct[rows, k], k, dict(meta))


def always_smallest(test: CascadeData, correct: BoolArray) -> MethodResult:
    return run_config("always_smallest", test, correct, np.full(test.num_stages - 1, -np.inf))


def always_largest(test: CascadeData, correct: BoolArray) -> MethodResult:
    return run_config("always_largest", test, correct, np.full(test.num_stages - 1, np.inf))


def uncalibrated_threshold(test: CascadeData, correct: BoolArray, tau: float = 0.5) -> MethodResult:
    return run_config(
        f"uncalibrated_tau{tau:g}", test, correct, np.full(test.num_stages - 1, tau), tau=tau
    )


def empirical_threshold(
    cal: CascadeData, test: CascadeData, correct: BoolArray, configs: FloatArray, alpha: float
) -> MethodResult:
    loss, cost = evaluate(cal, configs)
    ok = np.flatnonzero(loss.mean(axis=0) <= alpha)
    best = configs[ok[np.argmin(cost.mean(axis=0)[ok])]] if ok.size else configs[-1]
    return run_config("empirical_threshold", test, correct, best, alpha=alpha)


def frugal_cascade(
    cal: CascadeData,
    cal_correct: BoolArray,
    test: CascadeData,
    correct: BoolArray,
    configs: FloatArray,
    budget: float,
) -> MethodResult:
    k = final_stage(cal.scores, configs)  # (n, m)
    acc = np.take_along_axis(cal_correct, k, axis=1).mean(axis=0)
    _, cost = evaluate(cal, configs)
    feasible = cost.mean(axis=0) <= budget
    if feasible.any():
        cand = np.flatnonzero(feasible)
        best = int(cand[np.argmax(acc[cand])])
    else:
        best = int(np.argmin(cost.mean(axis=0)))
    return run_config("frugal_cascade", test, correct, configs[best], budget=budget)


def _direct_cost(test: CascadeData, stage: int) -> FloatArray:
    """Cost of sending a query straight to one stage (no earlier stages run)."""
    return np.asarray(test.stage_cost[:, stage], dtype=np.float64)


def random_routing(
    cal: CascadeData,
    test: CascadeData,
    correct: BoolArray,
    target_cost: float,
    rng: np.random.Generator,
) -> MethodResult:
    """Mixing probability set from calibration-side costs, then applied to test queries."""
    c_small, c_large = _direct_cost(cal, 0).mean(), _direct_cost(cal, -1).mean()
    p = float(np.clip((target_cost - c_small) / max(c_large - c_small, 1e-12), 0.0, 1.0))
    to_large = rng.random(test.n) < p
    stage = np.where(to_large, test.num_stages - 1, 0).astype(np.int64)
    rows = np.arange(test.n)
    return MethodResult(
        "random_routing",
        test.stage_loss[rows, stage],
        np.where(to_large, _direct_cost(test, -1), _direct_cost(test, 0)),
        correct[rows, stage],
        stage,
        {"p_large": p, "target_cost": target_cost},
    )


# ------------------------------------------------------------------ prompt-only router

_TOKEN = re.compile(r"[a-z0-9]+")


def hashed_features(prompts: Sequence[str], dim: int = 512) -> FloatArray:
    """Hashed bag of unigrams + bigrams (log-scaled counts), stable across platforms."""
    x = np.zeros((len(prompts), dim + 1))
    for i, p in enumerate(prompts):
        toks = _TOKEN.findall(p.lower())
        grams = toks + [f"{a}_{b}" for a, b in itertools.pairwise(toks)]
        for g in grams:
            x[i, zlib.crc32(g.encode()) % dim] += 1.0
        x[i, dim] = len(toks)
    return np.log1p(x)


@dataclass(frozen=True)
class PromptRouter:
    mean: FloatArray
    scale: FloatArray
    coef: FloatArray
    bias: float
    dim: int

    @classmethod
    def fit(
        cls, prompts: Sequence[str], small_ok: npt.ArrayLike, dim: int = 512, l2: float = 10.0
    ) -> PromptRouter:
        x = hashed_features(prompts, dim)
        mu, sd = standardize(x)
        coef, bias = fit_logistic((x - mu) / sd, small_ok, l2=l2)
        return cls(mu, sd, coef, bias, dim)

    def predict(self, prompts: Sequence[str]) -> FloatArray:
        x = (hashed_features(prompts, self.dim) - self.mean) / self.scale
        return sigmoid(x @ self.coef + self.bias)


def prompt_router(
    fit: CascadeData,
    fit_prompts: Sequence[str],
    tune: CascadeData,
    tune_prompts: Sequence[str],
    test: CascadeData,
    test_prompts: Sequence[str],
    correct: BoolArray,
    target_cost: float,
) -> MethodResult:
    """Fit the classifier on ``fit``; pick the cost-matching threshold on held-out ``tune``.

    Choosing the threshold on the training data would use overconfident in-sample
    probabilities and miss the cost target on new queries.
    """
    small_ok = fit.stage_loss[:, 0] == 0  # small answer costs nothing vs. largest
    router = PromptRouter.fit(fit_prompts, small_ok)
    p_tune = router.predict(tune_prompts)
    taus = np.unique(np.concatenate([[-np.inf, np.inf], p_tune]))
    cs, cl = _direct_cost(tune, 0), _direct_cost(tune, -1)
    costs = np.array([np.where(p_tune >= t, cs, cl).mean() for t in taus])
    tau = float(taus[np.argmin(np.abs(costs - target_cost))])
    to_small = router.predict(test_prompts) >= tau
    stage = np.where(to_small, 0, test.num_stages - 1).astype(np.int64)
    rows = np.arange(test.n)
    return MethodResult(
        "prompt_router",
        test.stage_loss[rows, stage],
        np.where(to_small, _direct_cost(test, 0), _direct_cost(test, -1)),
        correct[rows, stage],
        stage,
        {"tau": tau, "target_cost": target_cost},
    )
