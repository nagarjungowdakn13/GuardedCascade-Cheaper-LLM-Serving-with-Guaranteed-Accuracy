"""Build serving artifacts (scorers.json + profiles/*.json) from collected records.

    uv run python experiments/export_profiles.py --records <collect dir> \
        --out calibration/<cascade-name> --targets 0.02:0.05 0.05:0.05 0.05 0.1

Scorers are fit on the scorer slice of the calibration split, and profiles are certified on
the rest of the calibration split. The test split is not touched.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from guardedcascade.api.service import save_profile, save_scorers
from guardedcascade.calibration.api import CalibrationSettings, RiskTarget, calibrate
from guardedcascade.evaluation.protocol import DEFAULT_SIGNALS, assign_roles, fit_scorers
from guardedcascade.evaluation.records import RecordArrays, records_from_jsonl_dir


def parse_target(s: str) -> RiskTarget:
    a, _, d = s.partition(":")
    return RiskTarget(alpha=float(a), delta=float(d) if d else None)


def name_of(t: RiskTarget) -> str:
    return f"a{t.alpha:g}-d{t.delta:g}" if t.delta is not None else f"a{t.alpha:g}-crc"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--records", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--targets", nargs="+", default=["0.02:0.05", "0.05:0.05", "0.05", "0.1"])
    ap.add_argument("--signals", nargs="+", default=list(DEFAULT_SIGNALS))
    ap.add_argument("--cost", default="joules", choices=["joules", "latency", "tokens"])
    ap.add_argument("--scorer-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    arrays = RecordArrays.from_records(records_from_jsonl_dir(args.records))
    roles = assign_roles(arrays, args.scorer_frac)
    scorers = fit_scorers(roles.scorer, args.signals)
    save_scorers(args.out, scorers)
    include_sc = "self_consistency" in args.signals
    data = roles.pool.cascade_data(scorers, args.cost, include_sc)
    for t in map(parse_target, args.targets):
        prof = calibrate(
            data, t, settings=CalibrationSettings(seed=args.seed),
            stage_names=arrays.stage_names, name=name_of(t),
        )  # fmt: skip
        print(f"{prof.name}: feasible={prof.feasible} -> {save_profile(args.out, prof)}")


if __name__ == "__main__":
    main()
