"""Generate paper/generated/*.tex from results files. The paper never contains typed numbers.

    uv run python paper/make_numbers.py                  # latest non-mock run of each experiment
    uv run python paper/make_numbers.py --main results/main/<UTC> ...

Every number becomes a macro used as ``\\gcnum{key}``. If an experiment has not been run,
its keys expand to a bold **[not run]** marker, so a draft can never silently show a number
that does not exist. Mock runs (``config.mock`` in meta.json) are rejected.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "paper" / "generated"
Row = dict[str, Any]

# Targets the paper text refers to. Changing them changes only which rows are quoted.
HEADLINE = {"alpha": 0.05, "delta": 0.05}
SYN_ALPHAS = (0.02, 0.05, 0.1)


# ----------------------------------------------------------------------------- helpers


def latest_run(experiment: str) -> Path | None:
    root = REPO / "results" / experiment
    if not root.is_dir():
        return None
    for d in sorted((p for p in root.iterdir() if p.is_dir()), reverse=True):
        meta = d / "meta.json"
        if meta.exists() and not is_mock(d):
            return d
    return None


def load_meta(run: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    return data


def is_mock(run: Path) -> bool:
    return bool(load_meta(run).get("config", {}).get("mock", False))


def load(run: Path, name: str) -> Any:
    return json.loads((run / name).read_text(encoding="utf-8"))


def fmt(x: float | None, digits: int = 3) -> str:
    return "--" if x is None else f"{x:.{digits}f}"


def pct(x: float | None, digits: int = 1) -> str:
    return "--" if x is None else f"{100 * x:.{digits}f}\\%"


def tex_escape(s: str) -> str:
    return s.replace("\\", r"\textbackslash{}").replace("_", r"\_").replace("%", r"\%")


def find(rows: Iterable[Row], **kw: Any) -> Row | None:
    for r in rows:
        if all(r.get(k) == v for k, v in kw.items()):
            return r
    return None


class Numbers:
    def __init__(self) -> None:
        self.values: dict[str, str] = {}
        self.sources: list[str] = []

    def put(self, key: str, value: str) -> None:
        self.values[key] = value

    def not_run(self, keys: Iterable[str]) -> None:
        for k in keys:
            self.values.setdefault(k, r"\notrun")

    def source(self, label: str, run: Path | None) -> None:
        if run is None:
            self.sources.append(f"% {label}: NOT RUN")
            return
        meta = load_meta(run)
        git = meta.get("git", {})
        dirty = " (DIRTY TREE)" if git.get("dirty") else ""
        r = run.resolve()
        rel = r.relative_to(REPO).as_posix() if r.is_relative_to(REPO) else r.as_posix()
        self.sources.append(f"% {label}: {rel} @ {git.get('commit', '?')}{dirty}")


# -------------------------------------------------------------------------- extractors

SYN_KEYS = [f"syn.crc.a{a:g}.risk" for a in SYN_ALPHAS] + [
    "syn.ltt.maxviol",
    "syn.crc.trials",
    "syn.cost.min",
    "syn.cost.max",
]


def synthetic(nums: Numbers, run: Path | None) -> None:
    nums.source("synthetic_guarantee", run)
    if run is None:
        nums.not_run(SYN_KEYS)
        return
    rows: list[Row] = load(run, "summary.json")
    three = [r for r in rows if r["scenario"] == "three_stage"]
    for a in SYN_ALPHAS:
        r = find(three, method="crc", alpha=a)
        nums.put(f"syn.crc.a{a:g}.risk", fmt(r["mean_true_risk"], 4) if r else r"\notrun")
    ltt = [r for r in rows if r["method"] == "ltt"]
    nums.put("syn.ltt.maxviol", pct(max(r["violation_rate"] for r in ltt)))
    nums.put("syn.crc.trials", str(three[0]["trials"]))
    costs = [r["mean_cost_frac_of_largest"] for r in rows]
    nums.put("syn.cost.min", pct(min(costs), 0))
    nums.put("syn.cost.max", pct(max(costs), 0))


MAIN_KEYS = [
    "main.ntest", "main.ltt.maxviol", "main.crc.maxriskratio",
    "main.headline.saving", "main.headline.accdrop", "main.headline.latency",
    "main.largest.acc", "main.smallest.acc",
]  # fmt: skip


def main_results(nums: Numbers, run: Path | None) -> None:
    nums.source("main (a, b, d)", run)
    if run is None:
        nums.not_run(MAIN_KEYS)
        write_table("tradeoff", None)
        return
    s: dict[str, Any] = load(run, "summary.json")
    nums.put("main.ntest", str(s["n_test"]))
    g = s["guarantee"]
    ltt = [r for r in g if r["method"] == "ltt"]
    crc = [r for r in g if r["method"] == "crc"]
    nums.put("main.ltt.maxviol", pct(max(r["violation_rate"] for r in ltt)) if ltt else r"\notrun")
    nums.put(
        "main.crc.maxriskratio",
        fmt(max(r["mean_risk"] / r["alpha"] for r in crc), 2) if crc else r"\notrun",
    )
    t = s["tradeoff"]
    largest = find(t, method="always_largest")
    smallest = find(t, method="always_smallest")
    head = find(t, method="guardedcascade_ltt", **HEADLINE)
    metric = "mean_joules" if largest and "mean_joules" in largest else "cost"
    if largest and smallest:
        nums.put("main.largest.acc", pct(largest["accuracy"]))
        nums.put("main.smallest.acc", pct(smallest["accuracy"]))
    if largest and head:
        nums.put("main.headline.saving", pct(1 - head[metric] / largest[metric]))
        nums.put("main.headline.accdrop", fmt(100 * (largest["accuracy"] - head["accuracy"]), 1))
        if "mean_latency" in head:
            nums.put(
                "main.headline.latency", pct(1 - head["mean_latency"] / largest["mean_latency"])
            )
    nums.not_run(MAIN_KEYS)
    write_table("tradeoff", tradeoff_table(t, metric))


def tradeoff_table(rows: list[Row], metric: str) -> str:
    largest = find(rows, method="always_largest")
    assert largest is not None
    want = [
        "guardedcascade_ltt", "empirical_threshold", "frugal_cascade",
        "random_routing", "prompt_router",
    ]  # fmt: skip
    lines = [
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"Method & Accuracy & Risk & Energy (\% of largest) \\",
        r"\midrule",
    ]
    for name in ("always_largest", "always_smallest"):
        r = find(rows, method=name)
        if r:
            lines.append(
                f"{tex_escape(name)} & {pct(r['accuracy'])} & {fmt(r['risk'])} & "
                f"{pct(r[metric] / largest[metric], 0)} \\\\"
            )
    lines.append(r"\midrule")
    for name in want:
        r = find(rows, method=name, **HEADLINE)
        if r:
            lines.append(
                f"{tex_escape(name)} & {pct(r['accuracy'])} & {fmt(r['risk'])} & "
                f"{pct(r[metric] / largest[metric], 0)} \\\\"
            )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


SHIFT_KEYS = ["shift.worst.risk", "shift.worst.pair", "shift.recal.risk", "shift.monitor.delay"]


def shift_results(nums: Numbers, run: Path | None) -> None:
    nums.source("shift (c)", run)
    if run is None:
        nums.not_run(SHIFT_KEYS)
        return
    rows: list[Row] = load(run, "summary.json")
    shifted = [r for r in rows if r["method"] == "source_calibrated_shifted"]
    if shifted:
        worst = max(shifted, key=lambda r: r["mean_risk"] / r["alpha"])
        nums.put("shift.worst.risk", fmt(worst["mean_risk"], 3))
        nums.put("shift.worst.pair", tex_escape(f"{worst['source']} -> {worst['target']}"))
    recal = [r for r in rows if r["method"] == "recalibrated"]
    if recal:
        nums.put("shift.recal.risk", fmt(max(r["mean_risk"] for r in recal), 3))
    delays = [r["detection_delay"] for r in rows if r["method"] == "monitor"]
    found = [d for d in delays if d is not None]
    nums.put("shift.monitor.delay", str(max(found)) if found else r"\notdetected")
    nums.not_run(SHIFT_KEYS)


OVERHEAD_KEYS = ["overhead.p50", "overhead.p99", "overhead.frac"]


def overhead_results(nums: Numbers, run: Path | None) -> None:
    nums.source("overhead (e1)", run)
    if run is None:
        nums.not_run(OVERHEAD_KEYS)
        return
    o: dict[str, Any] = load(run, "overhead.json")
    nums.put("overhead.p50", fmt(o["overhead_ms"]["p50"], 2))
    nums.put("overhead.p99", fmt(o["overhead_ms"]["p99"], 2))
    nums.put("overhead.frac", pct(o["overhead_fraction_of_total_mean"], 2))


# ------------------------------------------------------------------------------ output


def write_table(name: str, body: str | None) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    text = body if body is not None else r"\fbox{\notrun: experiment not run yet}"
    (OUT / f"table_{name}.tex").write_text(text + "\n", encoding="utf-8", newline="\n")


def write_numbers(nums: Numbers) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    lines = [
        "% GENERATED by paper/make_numbers.py; do not edit. Sources:",
        *nums.sources,
        r"\providecommand{\notrun}{\textbf{[not run]}}",
        r"\providecommand{\notdetected}{\textbf{[not detected]}}",
        r"\providecommand{\gcnum}[1]{\ifcsname gc@#1\endcsname\csname gc@#1\endcsname"
        r"\else\textbf{[missing: #1]}\fi}",
    ]
    for k in sorted(nums.values):
        lines.append(rf"\expandafter\def\csname gc@{k}\endcsname{{{nums.values[k]}}}")
    path = OUT / "numbers.tex"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return path


def main(argv: list[str] | None = None) -> dict[str, str]:
    ap = argparse.ArgumentParser(description=__doc__)
    for exp in ("synthetic", "main", "shift", "overhead"):
        ap.add_argument(f"--{exp}", type=Path, default=None, help=f"{exp} run directory")
    ap.add_argument("--out", type=Path, default=None, help="output dir (default paper/generated)")
    ap.add_argument("--allow-mock", action="store_true", help=argparse.SUPPRESS)  # tests only
    args = ap.parse_args(argv)
    global OUT  # noqa: PLW0603 - single-script output location
    if args.out is not None:
        OUT = args.out
    default_dirs = {
        "synthetic": "synthetic_guarantee", "main": "main", "shift": "shift",
        "overhead": "overhead",
    }  # fmt: skip
    nums = Numbers()
    steps: dict[str, Callable[[Numbers, Path | None], None]] = {
        "synthetic": synthetic,
        "main": main_results,
        "shift": shift_results,
        "overhead": overhead_results,
    }
    for exp, fn in steps.items():
        run: Path | None = getattr(args, exp) or latest_run(default_dirs[exp])
        if run is not None and is_mock(run) and not args.allow_mock:
            raise SystemExit(f"{run} is a mock run; mock output is never a result")
        fn(nums, run)
    path = write_numbers(nums)
    print(path)
    print("\n".join(nums.sources))
    return nums.values


if __name__ == "__main__":
    main()
