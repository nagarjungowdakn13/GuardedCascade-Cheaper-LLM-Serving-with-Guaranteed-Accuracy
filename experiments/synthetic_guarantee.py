"""Synthetic validation of the CRC and LTT guarantees.

Usage:
    uv run python experiments/synthetic_guarantee.py configs/experiments/synthetic_guarantee.yaml

Writes ``results/synthetic_guarantee/<UTC timestamp>/{raw.jsonl, meta.json, summary.json}``.
Each raw line is one calibration trial, with its true (large-test-set) risk and cost.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from guardedcascade import provenance
from guardedcascade.calibration import CalibrationSettings, RiskTarget, calibrate, evaluate
from guardedcascade.calibration.synthetic import SyntheticCascade


def run(cfg: dict[str, Any], out_dir: Path) -> Path:
    settings_kw = cfg.get("settings", {})
    rows: list[dict[str, Any]] = []
    for name, sc in cfg["scenarios"].items():
        gen = SyntheticCascade(qualities=tuple(sc["qualities"]), costs=tuple(sc["costs"]))
        test = gen.sample(cfg["n_test"], np.random.default_rng(cfg["seed"] + 10_000_019))
        largest_cost = float(np.cumsum(test.stage_cost, axis=1)[:, -1].mean())
        targets = [RiskTarget(alpha=a) for a in cfg["alphas"]] + [
            RiskTarget(alpha=a, delta=d) for a in cfg["alphas"] for d in cfg["deltas"]
        ]
        for target in targets:
            for t in range(cfg["trials"]):
                trial_seed = cfg["seed"] * 1_000_003 + t
                data = gen.sample(cfg["n_calibration"], np.random.default_rng(trial_seed))
                prof = calibrate(
                    data, target, settings=CalibrationSettings(seed=trial_seed, **settings_kw)
                )
                loss, cost = evaluate(test, np.asarray(prof.thresholds))
                rows.append(
                    {
                        "scenario": name,
                        "method": prof.method,
                        "alpha": target.alpha,
                        "delta": target.delta,
                        "trial": t,
                        "feasible": prof.feasible,
                        "thresholds": [None if np.isinf(x) else x for x in prof.thresholds],
                        "true_risk": float(loss.mean()),
                        "true_cost": float(cost.mean()),
                        "always_largest_cost": largest_cost,
                    }
                )
            print(f"done {name} {target.method} alpha={target.alpha} delta={target.delta}")

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "raw.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    (out_dir / "summary.json").write_text(
        json.dumps(summarize(rows), indent=2), encoding="utf-8", newline="\n"
    )
    return out_dir


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[(r["scenario"], r["method"], r["alpha"], r["delta"])].append(r)
    out = []
    for (sc, m, a, d), rs in sorted(groups.items(), key=lambda kv: str(kv[0])):
        risk = np.array([r["true_risk"] for r in rs])
        cost = np.array([r["true_cost"] for r in rs])
        out.append(
            {
                "scenario": sc,
                "method": m,
                "alpha": a,
                "delta": d,
                "trials": len(rs),
                "mean_true_risk": float(risk.mean()),
                "violation_rate": float((risk > a).mean()),
                "mean_cost_frac_of_largest": float(cost.mean() / rs[0]["always_largest_cost"]),
                "infeasible_rate": float(np.mean([not r["feasible"] for r in rs])),
            }
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config", type=Path)
    ap.add_argument("--out", type=Path, default=Path("results/synthetic_guarantee"))
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    out_dir = args.out / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    provenance.write(out_dir / "meta.json", cfg)
    run(cfg, out_dir)
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
