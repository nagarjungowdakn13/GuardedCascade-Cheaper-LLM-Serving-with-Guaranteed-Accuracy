"""Generate every figure from saved raw results (never from in-memory runs).

    uv run python experiments/plots.py <run dir> [<run dir> ...]

Detects the run type from its files (guarantee/tradeoff/ablation, shift, overhead,
synthetic_guarantee). Writes ``figures/*.png`` plus a ``figures/*.csv`` table of the exact
plotted values next to the raw data. Mock runs get a "MOCK DATA - NOT A RESULT" stamp.

Palette: the dataviz reference categorical palette, slots 1-6 in fixed order (validated:
CVD-adjacent ΔE >= 11.8). Four of the six colors fall below 3:1 contrast on white, so every
series also has a distinct marker and a legend, and a CSV table accompanies each figure.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
MARKERS = ["o", "s", "^", "D", "v", "P"]
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 200,
        "font.size": 9,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "axes.titlesize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "legend.frameon": False,
        "lines.linewidth": 2.0,
        "lines.markersize": 6,
    }
)


def read_jsonl(p: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def is_mock(run: Path) -> bool:
    meta = run / "meta.json"
    return bool(
        meta.exists() and json.loads(meta.read_text(encoding="utf-8")).get("config", {}).get("mock")
    )


def finish(fig: Any, run: Path, name: str, rows: list[dict[str, Any]], tight: bool = True) -> None:
    out = run / "figures"
    out.mkdir(exist_ok=True)
    if is_mock(run):
        fig.text(
            0.5,
            0.5,
            "MOCK DATA - NOT A RESULT",
            ha="center",
            va="center",
            fontsize=20,
            color="#c0c0c0",
            alpha=0.6,
            rotation=20,
        )
    if tight:
        fig.tight_layout()
    fig.savefig(out / f"{name}.png", bbox_inches="tight")
    plt.close(fig)
    if rows:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with (out / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    print(out / f"{name}.png")


def _style(i: int) -> dict[str, Any]:
    return {"color": SERIES[i % len(SERIES)], "marker": MARKERS[i % len(MARKERS)]}


# ------------------------------------------------------------------ (a) guarantee


def plot_guarantee(run: Path, rows: list[dict[str, Any]], name: str = "a_risk_vs_target") -> None:
    groups: dict[tuple[str, Any], dict[float, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if "risk" in r:
            groups[(r["method"], r.get("delta"))][r["alpha"]].append(r["risk"])
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
    table = []
    lim = max(a for g in groups.values() for a in g) * 1.15
    for i, ((method, delta), by_a) in enumerate(sorted(groups.items(), key=str)):
        alphas = np.array(sorted(by_a))
        means = np.array([np.mean(by_a[a]) for a in alphas])
        q90 = np.array([np.quantile(by_a[a], 0.9) for a in alphas])
        viol = np.array([np.mean(np.array(by_a[a]) > a) for a in alphas])
        label = method.upper() if delta is None else f"{method.upper()} (δ={delta:g})"
        axes[0].plot(alphas, means, label=f"{label} mean", **_style(i))
        axes[0].plot(alphas, q90, linestyle=":", linewidth=1.5, color=SERIES[i % 6])
        axes[1].plot(alphas, viol, label=label, **_style(i))
        if delta is not None:
            axes[1].axhline(
                delta,
                color=SERIES[i % 6],
                linewidth=1,
                linestyle="--",
                label=f"δ = {delta:g} (LTT bound)",
            )
        table += [
            {
                "method": method,
                "delta": delta,
                "alpha": float(a),
                "mean_risk": float(m),
                "q90_risk": float(q),
                "violation_rate": float(v),
                "trials": len(by_a[a]),
            }
            for a, m, q, v in zip(alphas, means, q90, viol, strict=True)
        ]
    axes[0].plot([0, lim], [0, lim], color=INK2, linewidth=1, linestyle="--", label="risk = target")
    axes[0].set(
        xlim=(0, lim),
        ylim=(0, lim),
        xlabel="target α",
        ylabel="realized test risk",
        title="Realized risk (dotted: 90th pct.)",
    )
    axes[1].set(
        xlabel="target α",
        ylabel="P(risk > α)",
        title="Violation frequency",
        ylim=(0, max(0.3, axes[1].get_ylim()[1])),
    )
    axes[0].legend(fontsize=7)
    axes[1].legend(fontsize=7)
    finish(fig, run, name, table)


# ------------------------------------------------------------------ (b) trade-off


def plot_tradeoff(run: Path, rows: list[dict[str, Any]]) -> None:
    """One figure per guarantee family; baselines are cost-matched to that family's targets."""
    metric = "mean_joules" if any("mean_joules" in r for r in rows) else "cost"
    largest = next(r for r in rows if r["method"] == "always_largest")
    smallest = next(r for r in rows if r["method"] == "always_smallest")
    baselines = ["empirical_threshold", "frugal_cascade", "random_routing", "prompt_router"]
    for family in ("ltt", "crc"):
        gc = f"guardedcascade_{family}"
        in_family = [
            r for r in rows if "alpha" in r and ((r.get("delta") is None) == (family == "crc"))
        ]
        if not any(r["method"] == gc for r in in_family):
            continue
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6))
        table = []
        for i, m in enumerate([gc, *baselines]):
            rs = sorted((r for r in in_family if r["method"] == m), key=lambda r: r["alpha"])
            if not rs:
                continue
            a = [r["alpha"] for r in rs]
            axes[0].plot(a, [100 * r[metric] / largest[metric] for r in rs], label=m, **_style(i))
            axes[1].plot(a, [100 * (largest["accuracy"] - r["accuracy"]) for r in rs], **_style(i))
            table += [
                {
                    "method": m,
                    "alpha": r["alpha"],
                    "delta": r.get("delta"),
                    metric: r[metric],
                    "accuracy": r["accuracy"],
                    "risk": r["risk"],
                }
                for r in rs
            ]
        ref = 100 * smallest[metric] / largest[metric]
        axes[0].axhline(ref, color=INK2, linestyle="--", linewidth=1)
        axes[0].annotate(
            "always-smallest",
            (1.0, ref),
            xycoords=("axes fraction", "data"),
            ha="right",
            va="bottom",
            fontsize=7,
            color=INK2,
        )
        axes[0].set(
            xlabel="target α",
            ylabel=f"{metric.replace('mean_', '')} (% of always-largest)",
            title="Cost vs. target",
            ylim=(0, None),
        )
        axes[1].axhline(0, color=INK2, linewidth=1)
        axes[1].set(
            xlabel="target α", ylabel="accuracy drop vs. largest (pp)", title="Accuracy cost"
        )
        fig.suptitle(
            f"{family.upper()} targets; baselines cost-matched to GuardedCascade", fontsize=9
        )
        fig.legend(loc="lower center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, -0.02))
        fig.subplots_adjust(bottom=0.3)
        table += [
            {"method": r["method"], metric: r[metric], "accuracy": r["accuracy"]}
            for r in (largest, smallest)
        ]
        finish(fig, run, f"b_tradeoff_{family}", table, tight=False)


# ------------------------------------------------------------------ (c) shift


def plot_shift(run: Path, summary: list[dict[str, Any]]) -> None:
    rows = [r for r in summary if "mean_risk" in r]
    pairs = sorted({(r["source"], r["target"], r["alpha"], r["delta"]) for r in rows}, key=str)
    if not pairs:
        return
    fig, axes = plt.subplots(1, len(pairs), figsize=(4.4 * len(pairs), 3.2), squeeze=False)
    for ax, (s, t, a, d) in zip(axes[0], pairs, strict=True):
        rs = [r for r in rows if (r["source"], r["target"], r["alpha"], r["delta"]) == (s, t, a, d)]
        labels = [r["method"] + (f" m={r['m']}" if r.get("m") else "") for r in rs]
        y = np.arange(len(rs))
        ax.hlines(y, 0, [r["mean_risk"] for r in rs], color=GRID, linewidth=2)
        ax.scatter([r["mean_risk"] for r in rs], y, color=SERIES[0], zorder=3, s=36)
        ax.axvline(a, color=INK2, linestyle="--", linewidth=1)
        ax.set_yticks(y, labels, fontsize=7)
        hi = max([a * 1.5] + [r["mean_risk"] * 1.1 for r in rs])
        tgt = f"α={a:g}, δ={d:g}" if d else f"α={a:g} (CRC)"
        ax.set(xlabel="mean realized risk on target", xlim=(0, hi), title=f"{s} → {t}\n{tgt}")
    finish(fig, run, "c_shift", rows)


# ------------------------------------------------------------------ (d) ablation


def plot_ablation(run: Path, rows: list[dict[str, Any]]) -> None:
    agg: dict[tuple[str, float, Any], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if "risk" in r:
            agg[(r["signals"], r["alpha"], r.get("delta"))].append(r)
    keys = sorted(agg, key=str)
    if not keys:
        return
    fig, ax = plt.subplots(figsize=(5.0, 0.35 * len(keys) + 1.2))
    table = []
    y = np.arange(len(keys))
    costs = [float(np.mean([x["cost"] for x in agg[k]])) for k in keys]
    ax.barh(y, costs, color=SERIES[0], height=0.6)
    ax.set_yticks(y, [f"{s}  (α={a:g}, δ={d})" for s, a, d in keys], fontsize=7)
    ax.set(xlabel="mean cost at certified thresholds", title="Signal ablation (lower is better)")
    for k, c in zip(keys, costs, strict=True):
        risk = np.array([x["risk"] for x in agg[k]])
        table.append(
            {
                "signals": k[0],
                "alpha": k[1],
                "delta": k[2],
                "mean_cost": c,
                "mean_risk": float(risk.mean()),
                "violation_rate": float((risk > k[1]).mean()),
            }
        )
    finish(fig, run, "d_ablation", table)


# ------------------------------------------------------------------ (e) overhead


def plot_overhead(run: Path, res: dict[str, Any]) -> None:
    o = 1e3 * np.array(res["raw_overhead_s"])
    fig, ax = plt.subplots(figsize=(4.5, 3.0))
    ax.hist(o, bins=40, color=SERIES[0], edgecolor="white", linewidth=0.5)
    for q, ls in ((50, "--"), (99, ":")):
        v = float(np.percentile(o, q))
        ax.axvline(v, color=INK, linestyle=ls, linewidth=1)
        ax.text(v, ax.get_ylim()[1] * 0.95, f" p{q} {v:.2f} ms", fontsize=7, color=INK)
    ax.set(xlabel="router overhead per request (ms)", ylabel="requests", title="Router overhead")
    finish(
        fig,
        run,
        "e_overhead",
        [
            {
                "p50_ms": res["overhead_ms"]["p50"],
                "p99_ms": res["overhead_ms"]["p99"],
                "mean_ms": res["overhead_ms"]["mean"],
                "n": res["n"],
            }
        ],
    )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    for run in ap.parse_args(argv).runs:
        if (run / "guarantee.jsonl").exists():
            plot_guarantee(run, read_jsonl(run / "guarantee.jsonl"))
        if (run / "tradeoff.jsonl").exists():
            plot_tradeoff(run, read_jsonl(run / "tradeoff.jsonl"))
        if (run / "ablation.jsonl").exists():
            plot_ablation(run, read_jsonl(run / "ablation.jsonl"))
        if (run / "shift.jsonl").exists():
            plot_shift(run, json.loads((run / "summary.json").read_text(encoding="utf-8")))
        if (run / "overhead.json").exists():
            plot_overhead(run, json.loads((run / "overhead.json").read_text(encoding="utf-8")))
        if (run / "raw.jsonl").exists():  # synthetic_guarantee
            rows = [{**r, "risk": r["true_risk"]} for r in read_jsonl(run / "raw.jsonl")]
            for sc in sorted({r["scenario"] for r in rows}):
                plot_guarantee(
                    run, [r for r in rows if r["scenario"] == sc], name=f"synthetic_{sc}"
                )


if __name__ == "__main__":
    main()
