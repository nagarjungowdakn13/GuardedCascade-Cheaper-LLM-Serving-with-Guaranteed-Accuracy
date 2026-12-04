"""Smoke test: every experiment script runs end to end on the mock cascade.

Mock outputs go to a temp dir. The test also checks that mock runs are refused under results/.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest
import yaml

from guardedcascade.cli import main as cli_main
from guardedcascade.evaluation.io import RESULTS_DIR, MockResultsError, run_dir

REPO = Path(__file__).resolve().parents[1]
pytest.importorskip("matplotlib")


def load(name: str, folder: str = "experiments") -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, REPO / folder / f"{name}.py")
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_mock_runs_refused_under_results() -> None:
    with pytest.raises(MockResultsError):
        run_dir(RESULTS_DIR, "x", mock=True, config={})


@pytest.mark.slow
def test_full_pipeline_on_mock(tmp_path: Path) -> None:
    collect = load("collect").main(
        [
            "--cascade",
            str(REPO / "configs/cascade.mock.collect.yaml"),
            "--mock",
            "300",
            "--out",
            str(tmp_path),
        ]
    )
    assert {p.name for p in collect.glob("*.jsonl")} == {"mock_easy.jsonl", "mock_hard.jsonl"}

    main_cfg = yaml.safe_load((REPO / "configs/experiments/main.yaml").read_text(encoding="utf-8"))
    main_cfg.update(cost="joules", guarantee_trials=3)
    main_cfg["ablation"]["trials"] = 2
    cfg_path = tmp_path / "main.yaml"
    cfg_path.write_text(yaml.safe_dump(main_cfg), encoding="utf-8")
    main_run = load("run_main").main(
        [str(cfg_path), "--records", str(collect), "--out", str(tmp_path)]
    )
    summary = json.loads((main_run / "summary.json").read_text(encoding="utf-8"))
    methods = {r["method"] for r in summary["tradeoff"]}
    assert {"guardedcascade_ltt", "guardedcascade_crc", "frugal_cascade", "random_routing",
            "prompt_router", "empirical_threshold", "always_largest"} <= methods  # fmt: skip
    assert summary["guarantee"]
    assert any(r["signals"] == "all_with_sc" for r in summary["ablation"])

    shift_cfg = yaml.safe_load(
        (REPO / "configs/experiments/shift.yaml").read_text(encoding="utf-8")
    )
    shift_cfg.update(
        pairs=[["mock_easy", "mock_hard"]], trials=2, recal_sizes=[50], monitor_window=100
    )
    sp = tmp_path / "shift.yaml"
    sp.write_text(yaml.safe_dump(shift_cfg), encoding="utf-8")
    shift_run = load("run_shift").main([str(sp), "--records", str(collect), "--out", str(tmp_path)])
    ssum = json.loads((shift_run / "summary.json").read_text(encoding="utf-8"))
    got = {r["method"] for r in ssum}
    assert {"source_calibrated_shifted", "weighted_crc", "recalibrated", "monitor"} <= got

    calib = tmp_path / "calib"
    load("export_profiles").main(["--records", str(collect), "--out", str(calib)])
    assert len(list((calib / "profiles").glob("*.json"))) == 4

    cli_main(["calibrate-mock", "--config", str(REPO / "configs/cascade.mock.yaml"),
              "--out", str(tmp_path / "mockcal"), "--n", "400"])  # fmt: skip
    over = load("bench_overhead").main(
        ["--cascade", str(REPO / "configs/cascade.mock.yaml"), "--calibration-dir",
         str(tmp_path / "mockcal"), "--profile", "a0.1-d0.1", "--n", "50", "--out", str(tmp_path)]
    )  # fmt: skip
    assert (over / "overhead.json").exists()

    load("plots").main([str(main_run), str(shift_run), str(over)])
    figs = {p.name for p in (main_run / "figures").glob("*.png")}
    assert {
        "a_risk_vs_target.png",
        "b_tradeoff_ltt.png",
        "b_tradeoff_crc.png",
        "d_ablation.png",
    } <= figs
    assert (shift_run / "figures" / "c_shift.png").exists()
    assert (over / "figures" / "e_overhead.png").exists()

    # Paper numbers: mock runs are refused; extraction itself works (forced, tests only).
    paper = load("make_numbers", folder="paper")
    gen = tmp_path / "gen"
    args = ["--main", str(main_run), "--shift", str(shift_run), "--overhead", str(over)]
    with pytest.raises(SystemExit, match="mock"):
        paper.main([*args, "--out", str(gen)])
    values = paper.main([*args, "--out", str(gen), "--allow-mock"])
    assert values["main.ntest"].isdigit()
    assert values["overhead.p50"] != r"\notrun"
    assert "tabular" in (gen / "table_tradeoff.tex").read_text(encoding="utf-8")
