"""Experiment (c): calibrate on one task, deploy on another; evaluate mitigations.

    uv run python experiments/run_shift.py configs/experiments/shift.yaml --records <collect dir>

For each (source -> target) pair and each risk target, reports the realized risk on the
target's test split for: source-calibrated (in distribution and shifted), weighted CRC with
an estimated density ratio (CRC targets only), and recalibration on m labelled target
queries. It also reports drift-detection delay and false alarms of the shift monitor.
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
from guardedcascade.evaluation.protocol import assign_roles, experiment_shift, targets_from
from guardedcascade.evaluation.records import RecordArrays, dump_json, records_from_jsonl_dir


def run(cfg: dict[str, Any], records_dir: Path, base: Path | None) -> Path:
    arrays = RecordArrays.from_records(records_from_jsonl_dir(records_dir))
    mock = any(t.startswith("mock") for t in arrays.tasks)
    out = run_dir(base, "shift", mock=mock, config={**cfg, "records": str(records_dir)})
    settings = CalibrationSettings(**cfg.get("settings", {}))

    def roles_for(task: str):  # type: ignore[no-untyped-def]
        idx = [i for i, t in enumerate(arrays.tasks) if t == task]
        if not idx:
            raise SystemExit(f"no records for task {task!r}")
        return assign_roles(arrays.subset(idx), cfg["scorer_frac"])

    rows: list[dict[str, Any]] = []
    for src, tgt in cfg["pairs"]:
        rs, rt = roles_for(src), roles_for(tgt)
        for risk in targets_from(cfg["targets"]):
            for r in experiment_shift(
                rs, rt, risk, signals=cfg["signals"], cost=cfg["cost"], settings=settings,
                recal_sizes=cfg["recal_sizes"], trials=cfg["trials"], seed=cfg["seed"],
                monitor_window=cfg.get("monitor_window", 300),
            ):  # fmt: skip
                rows.append({"source": src, "target": tgt, **r})
    with (out / "shift.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, default=float) + "\n")

    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if "risk" in r:
            groups[
                (r["source"], r["target"], r["method"], r.get("m"), r["alpha"], r["delta"])
            ].append(r)
    summary = []
    for (s, t, m, size, a, d), rs in sorted(groups.items(), key=lambda kv: str(kv[0])):
        vals = np.array([x["risk"] for x in rs])
        summary.append(
            {
                "source": s, "target": t, "method": m, "m": size, "alpha": a, "delta": d,
                "trials": len(rs), "mean_risk": float(vals.mean()),
                "violation_rate": float((vals > a).mean()),
                "mean_cost": float(np.mean([x["cost"] for x in rs])),
            }
        )  # fmt: skip
    summary += [r for r in rows if r["method"] == "monitor"]
    dump_json(out / "summary.json", summary)
    print(out)
    return out


def main(argv: list[str] | None = None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("config", type=Path)
    ap.add_argument("--records", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    return run(load_yaml(args.config), args.records, args.out)


if __name__ == "__main__":
    main()
