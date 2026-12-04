"""Collect all-stage records: run every cascade stage on every example.

Real run (on the GPU host, servers launched with scripts/remote/launch_vllm.sh):
    uv run python experiments/collect.py --cascade configs/cascade.yaml \
        --datasets configs/datasets.yaml --tasks gsm8k mmlu arc_challenge mbpp

Mock smoke test (writes to scratch/, never results/):
    uv run python experiments/collect.py --cascade configs/cascade.mock.yaml --mock 400

Requests are issued one at a time (concurrency 1), so the NVML energy attributed to each
call is the exact counter delta for that call. Runs are resumable: examples already present
in ``<out>/<task>.jsonl`` are skipped when ``--resume <dir>`` is given.
"""

from __future__ import annotations

import argparse
import asyncio
import functools
import sys
from pathlib import Path
from typing import Any

from guardedcascade.api.service import build_stages, make_energy
from guardedcascade.collect import ExampleRecord, collect_example, summarize_records
from guardedcascade.config import CascadeConfig
from guardedcascade.data.tasks import assign_split, extract_answer, grade, load_examples
from guardedcascade.evaluation.io import load_yaml, run_dir
from guardedcascade.evaluation.mocktasks import collect_mock
from guardedcascade.evaluation.records import dump_json, load_records

MOCK_TASKS = ("mock_easy", "mock_hard")


async def collect_real(
    cfg: CascadeConfig,
    ds_cfg: dict[str, Any],
    tasks: list[str],
    limit: int | None,
    out: Path,
    max_tokens: int,
) -> None:
    stages = build_stages(cfg, {})
    energy = make_energy(cfg)
    split = ds_cfg["split"]
    for task in tasks:
        spec = ds_cfg["datasets"][task]
        examples = load_examples(
            task,  # type: ignore[arg-type]
            hf_path=spec["hf_path"],
            hf_name=spec.get("hf_name"),
            hf_split=spec["hf_split"],
            revision=spec["revision"],
            limit=limit or spec.get("subset", {}).get("max_examples"),
        )
        path = out / f"{task}.jsonl"
        done = {r.uid for r in load_records(path)} if path.exists() else set()
        with path.open("a", encoding="utf-8", newline="\n") as f:
            for i, ex in enumerate(examples):
                if ex.uid in done:
                    continue
                rec = await collect_example(
                    ex.uid,
                    assign_split(ex.uid, split["seed"], split["calibration_frac"]),
                    ex.messages,
                    stages,
                    grade=functools.partial(grade, ex),
                    extract=functools.partial(extract_answer, ex),
                    energy=energy,
                    max_tokens=max_tokens,
                    task=task,
                )
                f.write(rec.model_dump_json() + "\n")
                f.flush()
                if i % 50 == 0:
                    print(f"[{task}] {i + 1}/{len(examples)}", file=sys.stderr, flush=True)
        dump_json(out / f"{task}.summary.json", summarize_records(load_records(path)))
    for s in stages:
        await s.backend.aclose()


async def collect_mock_all(cfg: CascadeConfig, n: int, out: Path) -> None:
    stages = build_stages(cfg, {})
    energy = make_energy(cfg)
    for task in MOCK_TASKS:
        recs: list[ExampleRecord] = await collect_mock(task, n, stages, energy)
        with (out / f"{task}.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            for r in recs:
                f.write(r.model_dump_json() + "\n")
        dump_json(out / f"{task}.summary.json", summarize_records(recs))


def main(argv: list[str] | None = None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--cascade", type=Path, required=True)
    ap.add_argument("--datasets", type=Path, default=Path("configs/datasets.yaml"))
    ap.add_argument("--tasks", nargs="+", default=["gsm8k", "mmlu", "arc_challenge", "mbpp"])
    ap.add_argument("--limit", type=int, default=None, help="max examples per task")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--mock", type=int, default=0, help="N mock examples per mock task")
    ap.add_argument("--out", type=Path, default=None, help="base output dir")
    ap.add_argument("--resume", type=Path, default=None, help="existing run dir to resume")
    args = ap.parse_args(argv)

    cfg = CascadeConfig.from_yaml(args.cascade)
    mock = args.mock > 0
    if mock and any(s.backend != "mock" for s in cfg.stages):
        raise SystemExit("--mock requires an all-mock cascade")
    if not mock and any(s.backend == "mock" for s in cfg.stages):
        raise SystemExit("mock stages in a real collection run; use --mock")
    config = {"cascade": cfg.model_dump(mode="json"), "tasks": args.tasks, "limit": args.limit}
    out = args.resume or run_dir(args.out, "collect", mock=mock, config=config)
    if mock:
        asyncio.run(collect_mock_all(cfg, args.mock, out))
    else:
        ds_cfg = load_yaml(args.datasets)
        asyncio.run(collect_real(cfg, ds_cfg, args.tasks, args.limit, out, args.max_tokens))
    print(out)
    return out


if __name__ == "__main__":
    main()
