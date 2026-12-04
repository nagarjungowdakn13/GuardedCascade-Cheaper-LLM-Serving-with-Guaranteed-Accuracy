"""Generate deploy/grafana/dashboards/guardedcascade.json (run after changing metrics).

uv run python deploy/grafana/build_dashboard.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

OUT = Path(__file__).parent / "dashboards" / "guardedcascade.json"
DS = {"type": "prometheus", "uid": "prometheus"}


def panel(
    pid: int, title: str, exprs: list[tuple[str, str]], x: int, y: int, *, w: int = 12,
    h: int = 8, kind: str = "timeseries", unit: str = "short", description: str = "",
) -> dict[str, Any]:  # fmt: skip
    return {
        "id": pid,
        "type": kind,
        "title": title,
        "description": description,
        "datasource": DS,
        "gridPos": {"x": x, "y": y, "w": w, "h": h},
        "fieldConfig": {"defaults": {"unit": unit}, "overrides": []},
        "options": {"legend": {"displayMode": "list", "placement": "bottom"}},
        "targets": [
            {"refId": chr(65 + i), "datasource": DS, "expr": e, "legendFormat": leg}
            for i, (e, leg) in enumerate(exprs)
        ],
    }


def q(p: float, metric: str, by: str = "") -> str:
    grp = f"le{', ' + by if by else ''}"
    return f"histogram_quantile({p}, sum by ({grp}) (rate({metric}_bucket[5m])))"


def build() -> dict[str, Any]:
    panels = [
        panel(1, "Requests/s by answering stage",
              [("sum by (stage) (rate(gc_requests_total[5m]))", "{{stage}}")], 0, 0, unit="reqps"),
        panel(2, "Escalations/s out of each stage",
              [("sum by (from_stage) (rate(gc_escalations_total[5m]))", "{{from_stage}}")], 12, 0,
              unit="reqps"),
        panel(3, "Energy per request (J)",
              [(q(0.5, "gc_request_energy_joules", "profile"), "p50 {{profile}}"),
               (q(0.95, "gc_request_energy_joules", "profile"), "p95 {{profile}}")], 0, 8,
              unit="joule",
              description="Attributed GPU energy (NVML; token-share under batching). "
                          "Mock deployments report simulated values."),
        panel(4, "End-to-end latency",
              [(q(0.5, "gc_request_latency_seconds"), "p50"),
               (q(0.95, "gc_request_latency_seconds"), "p95"),
               (q(0.99, "gc_request_latency_seconds"), "p99")], 12, 8, unit="s"),
        panel(5, "Pass-through rate vs. calibration (window)",
              [("gc_window_pass_rate", "{{profile}} beyond {{stage}}")], 0, 16, unit="percentunit",
              description="Fraction of requests passing beyond each stage in the monitor "
                          "window; compare with the profile's calibrated rates."),
        panel(6, "Drift alert", [("max by (profile) (gc_drift_alert)", "{{profile}}")], 12, 16,
              w=6, kind="stat"),
        panel(7, "Realized loss LCB vs. alpha",
              [("gc_realized_loss_lcb", "LCB {{profile}}"),
               ("gc_profile_target_alpha", "alpha {{profile}}")], 18, 16, w=6),
        panel(8, "Backend errors/s by stage",
              [("sum by (stage) (rate(gc_backend_errors_total[5m]))", "{{stage}}")], 0, 24,
              unit="reqps"),
        panel(9, "Failures/s by reason",
              [("sum by (reason) (rate(gc_request_failures_total[5m]))", "{{reason}}")], 12, 24,
              unit="reqps"),
        panel(10, "Router overhead",
              [(q(0.5, "gc_router_overhead_seconds"), "p50"),
               (q(0.99, "gc_router_overhead_seconds"), "p99")], 0, 32, unit="s"),
        panel(11, "Stage time to first token",
              [(q(0.5, "gc_stage_ttft_seconds", "stage"), "p50 {{stage}}")], 12, 32, unit="s"),
    ]  # fmt: skip
    return {
        "uid": "guardedcascade",
        "title": "GuardedCascade",
        "tags": ["guardedcascade", "llm"],
        "timezone": "browser",
        "schemaVersion": 39,
        "version": 1,
        "refresh": "10s",
        "time": {"from": "now-1h", "to": "now"},
        "panels": panels,
    }


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(build(), indent=2) + "\n", encoding="utf-8", newline="\n")
    print(OUT)
