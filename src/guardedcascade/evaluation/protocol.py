"""Evaluation protocol for experiments (a)-(d). See ``docs/experiments.md``.

Data roles (all fixed by per-example hashes, never by looking at outcomes):

* **scorer split**: a ``scorer_frac`` slice of the *calibration* split, used only to fit
  the per-stage scorers (and the prompt-router baseline).
* **calibration pool**: the rest of the calibration split.
* **test split**: never used for fitting or choosing anything.

Experiment (a) re-splits ``calibration pool ∪ test`` at random many times to estimate the
distribution of the realized risk. This tunes nothing: scorers and settings are fixed
before any re-split, as in the standard conformal evaluation protocol. Experiment (b)
uses the fixed calibration-pool → test split.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from guardedcascade.calibration.api import CalibrationSettings, RiskTarget, calibrate
from guardedcascade.calibration.cascade import CascadeData, evaluate, final_stage
from guardedcascade.calibration.grid import diagonal_path, product_configs, quantile_grid
from guardedcascade.calibration.weighted import evaluate_weighted, fit_density_ratio
from guardedcascade.evaluation import baselines as bl
from guardedcascade.evaluation.records import RecordArrays, stable_fraction
from guardedcascade.monitoring import ShiftMonitor
from guardedcascade.signals.scorer import Scorer, signal_matrix

DEFAULT_SIGNALS = ("mean_logprob", "min_logprob", "neg_entropy")


@dataclass(frozen=True)
class Roles:
    scorer: RecordArrays
    pool: RecordArrays
    test: RecordArrays


def assign_roles(rec: RecordArrays, scorer_frac: float, salt: str = "scorer") -> Roles:
    is_cal = np.array([s == "calibration" for s in rec.splits])
    is_sc = np.array([stable_fraction(u, salt) < scorer_frac for u in rec.uids]) & is_cal
    return Roles(
        scorer=rec.subset(np.flatnonzero(is_sc)),
        pool=rec.subset(np.flatnonzero(is_cal & ~is_sc)),
        test=rec.subset(np.flatnonzero(~is_cal)),
    )


def fit_scorers(rec: RecordArrays, signals: Sequence[str]) -> dict[str, Scorer]:
    out = {}
    for j, name in enumerate(rec.stage_names[:-1]):
        present = [s for s in signals if s in rec.signals[j][0]]
        if not present:
            raise ValueError(f"none of {list(signals)} recorded for stage {name}")
        out[name] = Scorer.fit_logistic(rec.signals[j], rec.correct[:, j], present)
    return out


def targets_from(cfg: dict[str, Any]) -> list[RiskTarget]:
    t = [RiskTarget(alpha=a) for a in cfg.get("crc_alphas", [])]
    t += [RiskTarget(alpha=a, delta=d) for a, d in cfg.get("ltt", [])]
    return t


def _secondary(rec: RecordArrays, stage: npt.NDArray[np.int64], direct: bool) -> dict[str, float]:
    """Mean energy / latency / tokens actually incurred for the chosen stages."""
    rows = np.arange(rec.n)
    out = {}
    for kind in ("joules", "latency", "tokens"):
        try:
            c = rec.stage_cost(kind, include_sc=True)
        except ValueError:
            continue
        per = c[rows, stage] if direct else np.cumsum(c, axis=1)[rows, stage]
        out[f"mean_{kind}"] = float(per.mean())
    return out


# ------------------------------------------------------------------------ experiment (a)


def experiment_guarantee(
    roles: Roles,
    scorers: dict[str, Scorer],
    targets: Sequence[RiskTarget],
    *,
    trials: int,
    cal_frac: float,
    cost: str,
    include_sc: bool,
    settings: CalibrationSettings,
    seed: int,
) -> list[dict[str, Any]]:
    pool_idx = np.arange(roles.pool.n + roles.test.n)
    data = _concat(
        roles.pool.cascade_data(scorers, cost, include_sc),
        roles.test.cascade_data(scorers, cost, include_sc),
    )
    rows = []
    for t in range(trials):
        rng = np.random.default_rng(seed * 1_000_003 + t)
        perm = rng.permutation(pool_idx)
        n_cal = int(cal_frac * len(perm))
        cal, test = data.subset(perm[:n_cal]), data.subset(perm[n_cal:])
        for target in targets:
            prof = calibrate(cal, target, settings=settings.model_copy(update={"seed": int(t)}))
            loss, c = evaluate(test, np.asarray(prof.thresholds))
            rows.append(
                {
                    "trial": t,
                    "method": target.method,
                    "alpha": target.alpha,
                    "delta": target.delta,
                    "feasible": prof.feasible,
                    "risk": float(loss.mean()),
                    "cost": float(c.mean()),
                    "n_cal": cal.n,
                    "n_test": test.n,
                }
            )
    return rows


def _concat(a: CascadeData, b: CascadeData) -> CascadeData:
    return CascadeData(
        np.vstack([a.scores, b.scores]),
        np.vstack([a.stage_loss, b.stage_loss]),
        np.vstack([a.stage_cost, b.stage_cost]),
        a.bound,
    )


# ------------------------------------------------------------------------ experiment (b)


def experiment_tradeoff(
    roles: Roles,
    scorers: dict[str, Scorer],
    targets: Sequence[RiskTarget],
    *,
    cost: str,
    include_sc: bool,
    settings: CalibrationSettings,
    seed: int,
    uncalibrated_taus: Sequence[float] = (0.5, 0.8),
) -> list[dict[str, Any]]:
    cal = roles.pool.cascade_data(scorers, cost, include_sc)
    test = roles.test.cascade_data(scorers, cost, include_sc)
    corr_c, corr_t = roles.pool.correct, roles.test.correct
    configs = product_configs(quantile_grid(cal.scores, settings.grid_size))
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []

    def add(res: bl.MethodResult, direct: bool, **extra: Any) -> None:
        rows.append({**res.summary(), **_secondary(roles.test, res.stage, direct), **extra})

    add(bl.always_smallest(test, corr_t), False)
    add(bl.always_largest(test, corr_t), False)
    for tau in uncalibrated_taus:
        add(bl.uncalibrated_threshold(test, corr_t, tau), False)

    for target in targets:
        prof = calibrate(cal, target, settings=settings, stage_names=roles.pool.stage_names)
        gc = bl.run_config(
            f"guardedcascade_{target.method}",
            test,
            corr_t,
            prof.thresholds,
            feasible=str(prof.feasible),
        )
        tag = {"alpha": target.alpha, "delta": target.delta}
        add(gc, False, **tag)
        # Cost-match the baselines using CALIBRATION-side cost only (never the test split).
        budget = float(evaluate(cal, np.asarray(prof.thresholds))[1].mean())
        add(bl.empirical_threshold(cal, test, corr_t, configs, target.alpha), False, **tag)
        add(bl.frugal_cascade(cal, corr_c, test, corr_t, configs, budget), False, **tag)
        add(bl.random_routing(cal, test, corr_t, budget, rng), True, **tag)
        add(
            bl.prompt_router(
                roles.scorer.cascade_data(scorers, cost, include_sc),
                roles.scorer.prompts,
                cal,
                roles.pool.prompts,
                test,
                roles.test.prompts,
                corr_t,
                budget,
            ),
            True,
            **tag,
        )
    return rows


# ------------------------------------------------------------------------ experiment (d)


def experiment_ablation(
    roles: Roles,
    signal_sets: dict[str, Sequence[str]],
    targets: Sequence[RiskTarget],
    *,
    cost: str,
    settings: CalibrationSettings,
    trials: int,
    seed: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for set_name, sigs in signal_sets.items():
        try:
            scorers = fit_scorers(roles.scorer, sigs)
        except ValueError as e:
            rows.append({"signals": set_name, "error": str(e)})
            continue
        include_sc = "self_consistency" in sigs
        for r in experiment_guarantee(
            roles, scorers, targets, trials=trials, cal_frac=0.5, cost=cost,
            include_sc=include_sc, settings=settings, seed=seed,
        ):  # fmt: skip
            rows.append({"signals": set_name, "include_sc_cost": include_sc, **r})
    return rows


# ------------------------------------------------------------------------ experiment (c)


def _stage0_covariates(rec: RecordArrays) -> npt.NDArray[np.float64]:
    names = [s for s in DEFAULT_SIGNALS if s in rec.signals[0][0]]
    return signal_matrix(rec.signals[0], names)


def experiment_shift(
    source: Roles,
    target: Roles,
    risk: RiskTarget,
    *,
    signals: Sequence[str],
    cost: str,
    settings: CalibrationSettings,
    recal_sizes: Sequence[int],
    trials: int,
    seed: int,
    monitor_window: int = 300,
) -> list[dict[str, Any]]:
    """Calibrate on ``source``, deploy on ``target``; compare mitigations."""
    scorers = fit_scorers(source.scorer, signals)
    src_cal = source.pool.cascade_data(scorers, cost, False)
    tgt_test = target.test.cascade_data(scorers, cost, False)
    tgt_pool = target.pool.cascade_data(scorers, cost, False)  # unlabelled for weighting
    rows: list[dict[str, Any]] = []
    base = {"alpha": risk.alpha, "delta": risk.delta}

    def rec(
        method: str, loss: npt.NDArray[np.float64], c: npt.NDArray[np.float64], t: int, **kw: Any
    ) -> None:
        rows.append(
            {
                **base,
                "method": method,
                "trial": t,
                "risk": float(loss.mean()),
                "cost": float(c.mean()),
                **kw,
            }
        )

    in_dist = source.test.cascade_data(scorers, cost, False)
    for t in range(trials):
        st = settings.model_copy(update={"seed": int(seed + t)})
        prof = calibrate(src_cal, risk, settings=st)
        rec("source_calibrated_in_distribution", *evaluate(in_dist, np.asarray(prof.thresholds)), t)
        loss, c = evaluate(tgt_test, np.asarray(prof.thresholds))
        rec("source_calibrated_shifted", loss, c, t)

        # Mitigation 1: weighted CRC with an estimated density ratio (expected-loss target).
        if risk.delta is None:
            ratio = fit_density_ratio(
                _stage0_covariates(source.pool), _stage0_covariates(target.pool)
            )
            path = diagonal_path(
                quantile_grid(src_cal.scores, settings.grid_size), [0] * (src_cal.num_stages - 1)
            )
            lw, cw = evaluate_weighted(
                src_cal, tgt_test, path,
                ratio(_stage0_covariates(source.pool)), ratio(_stage0_covariates(target.test)),
                risk.alpha,
            )  # fmt: skip
            rec("weighted_crc", lw, cw, t)

        # Mitigation 2: recalibrate on m labelled target-domain queries.
        rng = np.random.default_rng(seed * 7919 + t)
        for m in recal_sizes:
            if m > tgt_pool.n:
                continue
            fresh = tgt_pool.subset(rng.choice(tgt_pool.n, size=m, replace=False))
            try:
                p2 = calibrate(fresh, risk, settings=st)
            except ValueError:
                continue
            rec(
                "recalibrated",
                *evaluate(tgt_test, np.asarray(p2.thresholds)),
                t,
                m=m,
                feasible=p2.feasible,
            )

    # Drift detection delay: stream in-distribution traffic, then shifted traffic.
    prof = calibrate(src_cal, risk, settings=settings)
    mon = ShiftMonitor(prof, window=monitor_window, min_samples=min(100, monitor_window))
    k_in = final_stage(in_dist.scores, np.atleast_2d(prof.thresholds))[:, 0]
    k_sh = final_stage(tgt_test.scores, np.atleast_2d(prof.thresholds))[:, 0]
    false_alarm = False
    for k in k_in[:monitor_window]:
        mon.record_stage(int(k))
        false_alarm |= mon.status().escalation_alert
    delay = None
    for i, k in enumerate(k_sh):
        mon.record_stage(int(k))
        if mon.status().escalation_alert:
            delay = i + 1
            break
    rows.append(
        {
            **base,
            "method": "monitor",
            "false_alarm_in_distribution": false_alarm,
            "detection_delay": delay,
        }
    )
    return rows
