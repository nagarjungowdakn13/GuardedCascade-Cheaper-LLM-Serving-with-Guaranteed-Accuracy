"""Experiments (a) guarantee over random splits, (b) energy/latency trade-off vs baselines,
(d) signal ablation, all from collected records.

    uv run python experiments/run_main.py configs/experiments/main.yaml --records <collect dir>

Writes guarantee.jsonl, tradeoff.jsonl, ablation.jsonl, summary.json, scorers.json, meta.json.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from guardedcascade.calibration.api import CalibrationSettings
from guardedcascade.evaluation.io import load_yaml, run_dir
from guardedcascade.evaluation.protocol import (
    assign_roles,
    experiment_ablation,
    experiment_guarantee,
    experiment_tradeoff,
    fit_scorers,
    targets_from,
)
from guardedcascade.evaluation.records import RecordArrays, dump_json, records_from_jsonl_dir


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, default=float) + "\n")


def summarize_guarantee(
    rows: list[dict[str, Any]], key: tuple[str, ...] = ()
) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if "risk" in r:
            groups[(*(r[k] for k in key), r["method"], r["alpha"], r["delta"])].append(r)
    out = []
    for g, rs in sorted(groups.items(), key=lambda kv: str(kv[0])):
        risk = np.array([r["risk"] for r in rs])
        out.append(
            {
                **dict(zip((*key, "method", "alpha", "delta"), g, strict=True)),
                "trials": len(rs),
                "mean_risk": float(risk.mean()),
                "violation_rate": float((risk > rs[0]["alpha"]).mean()),
                "mean_cost": float(np.mean([r["cost"] for r in rs])),
                "infeasible_rate": float(np.mean([not r["feasible"] for r in rs])),
            }
        )
    return out


def run(cfg: dict[str, Any], records_dir: Path, base: Path | None) -> Path:
    recs = records_from_jsonl_dir(records_dir)
    arrays = RecordArrays.from_records(recs)
    if cfg.get("tasks"):
        keep = [i for i, t in enumerate(arrays.tasks) if t in cfg["tasks"]]
        arrays = arrays.subset(keep)
    mock = any(t.startswith("mock") for t in arrays.tasks)
    out = run_dir(base, "main", mock=mock, config={**cfg, "records": str(records_dir)})

    roles = assign_roles(arrays, cfg["scorer_frac"])
    settings = CalibrationSettings(**cfg.get("settings", {}))
    targets = targets_from(cfg["targets"])
    cost, include_sc, seed = cfg["cost"], cfg.get("include_sc", False), cfg["seed"]
    scorers = fit_scorers(roles.scorer, cfg["signals"])
    dump_json(out / "scorers.json", {k: v.model_dump(mode="json") for k, v in scorers.items()})

    summary: dict[str, Any] = {
        "n_records": len(recs),
        "dropped_incomplete": arrays.dropped,
        "n_scorer": roles.scorer.n,
        "n_pool": roles.pool.n,
        "n_test": roles.test.n,
        "stage_names": arrays.stage_names,
        "stage_accuracy_test": dict(
            zip(arrays.stage_names, roles.test.correct.mean(axis=0).tolist(), strict=True)
        ),
        "cost_kind": cost,
    }
    exps = cfg.get("experiments", ["guarantee", "tradeoff", "ablation"])
    if "guarantee" in exps:
        g = experiment_guarantee(
            roles, scorers, targets, trials=cfg["guarantee_trials"], cal_frac=cfg["cal_frac"],
            cost=cost, include_sc=include_sc, settings=settings, seed=seed,
        )  # fmt: skip
        write_jsonl(out / "guarantee.jsonl", g)
        summary["guarantee"] = summarize_guarantee(g)
    if "tradeoff" in exps:
        t = experiment_tradeoff(
            roles, scorers, targets, cost=cost, include_sc=include_sc, settings=settings, seed=seed
        )
        write_jsonl(out / "tradeoff.jsonl", t)
        summary["tradeoff"] = t
    if "ablation" in exps:
        a = experiment_ablation(
            roles, cfg["ablation"]["signal_sets"], targets_from(cfg["ablation"]["targets"]),
            cost=cost, settings=settings, trials=cfg["ablation"]["trials"], seed=seed,
        )  # fmt: skip
        write_jsonl(out / "ablation.jsonl", a)
        summary["ablation"] = summarize_guarantee(a, key=("signals",))
    dump_json(out / "summary.json", summary)
    print(out)
    return out


def main(argv: list[str] | None = None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("config", type=Path)
    ap.add_argument("--records", type=Path, required=True, help="collect run directory")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    return run(load_yaml(args.config), args.records, args.out)


if __name__ == "__main__":
    main()
