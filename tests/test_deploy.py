"""Deployment files stay consistent with the code (metric names, model names, revisions)."""

from __future__ import annotations

import importlib.util
import json
import re
import shlex
from pathlib import Path

import pytest
import yaml

from guardedcascade.api.metrics import Metrics
from guardedcascade.config import CascadeConfig

REPO = Path(__file__).resolve().parents[1]


def exported_metric_names() -> set[str]:
    """Series names as exposed (labelled metrics emit no samples until used, so use families)."""
    suffixes = {"counter": ["_total"], "histogram": ["_bucket", "_sum", "_count"], "gauge": [""]}
    return {
        fam.name + sfx
        for fam in Metrics().registry.collect()
        for sfx in suffixes.get(fam.type, [""])
    }


def referenced_metrics(text: str) -> set[str]:
    return set(re.findall(r"\bgc_[a-z_]+", text))


@pytest.mark.parametrize(
    "path", ["deploy/prometheus/alerts.yml", "deploy/grafana/dashboards/guardedcascade.json"]
)
def test_monitoring_uses_only_exported_metrics(path: str) -> None:
    missing = referenced_metrics((REPO / path).read_text(encoding="utf-8")) - (
        exported_metric_names()
    )
    assert not missing, f"{path} references unknown metrics: {missing}"


def test_alert_rules_are_well_formed() -> None:
    doc = yaml.safe_load((REPO / "deploy/prometheus/alerts.yml").read_text(encoding="utf-8"))
    rules = [r for g in doc["groups"] for r in g["rules"]]
    assert rules
    for r in rules:
        assert {"alert", "expr", "labels", "annotations"} <= r.keys()
        assert r["labels"]["severity"] in {"info", "warning", "critical"}


def test_dashboard_json_is_regenerated() -> None:
    spec = importlib.util.spec_from_file_location("bd", REPO / "deploy/grafana/build_dashboard.py")
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    on_disk = json.loads(
        (REPO / "deploy/grafana/dashboards/guardedcascade.json").read_text("utf-8")
    )
    assert on_disk == mod.build(), "run: uv run python deploy/grafana/build_dashboard.py"


@pytest.mark.parametrize("path", sorted((REPO / "configs").glob("cascade*.yaml")))
def test_all_cascade_configs_validate(path: Path) -> None:
    CascadeConfig.from_yaml(path)


def test_compose_vllm_matches_docker_cascade() -> None:
    compose = yaml.safe_load((REPO / "docker-compose.yml").read_text(encoding="utf-8"))
    served: dict[str, tuple[str, list[str]]] = {}
    for name, svc in compose["services"].items():
        if not name.startswith("vllm-"):
            continue
        args = shlex.split(svc["command"])
        model = args[args.index("--model") + 1]
        rev = args[args.index("--revision") + 1]
        i = args.index("--served-model-name") + 1
        names = []
        while i < len(args) and not args[i].startswith("--"):
            names.append(args[i])
            i += 1
        served[f"http://{name}:8000/"] = (rev, [model, *names])
    cfg = CascadeConfig.from_yaml(REPO / "configs/cascade.docker.yaml")
    total_frac = 0.0
    for st in cfg.stages:
        rev, names = served[str(st.base_url)]
        assert rev == st.revision, st.name
        # The client sends model_id; vLLM must serve under that name.
        assert st.model_id in names, st.name
    for svc in compose["services"].values():
        if "--gpu-memory-utilization" in str(svc.get("command", "")):
            args = shlex.split(svc["command"])
            total_frac += float(args[args.index("--gpu-memory-utilization") + 1])
    assert total_frac <= 0.5 + 1e-9, "shared-server rule: <= half the GPU without approval"


def test_docker_cascade_matches_template() -> None:
    a = CascadeConfig.from_yaml(REPO / "configs/cascade.docker.yaml")
    b = CascadeConfig.from_yaml(REPO / "configs/cascade.qwen2.5.template.yaml")
    assert [(s.model_id, s.revision) for s in a.stages] == [
        (s.model_id, s.revision) for s in b.stages
    ]


def test_launch_script_serves_model_id() -> None:
    text = (REPO / "scripts/remote/launch_vllm.sh").read_text(encoding="utf-8")
    assert "--served-model-name '$model'" in text
