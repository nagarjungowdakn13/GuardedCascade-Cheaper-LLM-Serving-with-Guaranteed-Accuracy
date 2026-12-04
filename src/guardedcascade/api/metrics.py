"""Prometheus metrics. A dedicated registry per app keeps tests isolated."""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

_LATENCY_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64)
_ENERGY_BUCKETS = (1, 5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000)


class Metrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        r = self.registry
        self.requests = Counter(
            "gc_requests_total",
            "Completed requests by answering stage and profile",
            ["stage", "profile", "degraded"],
            registry=r,
        )
        self.failures = Counter(
            "gc_request_failures_total", "Requests that failed", ["reason"], registry=r
        )
        self.escalations = Counter(
            "gc_escalations_total", "Escalations out of a stage", ["from_stage"], registry=r
        )
        self.backend_errors = Counter(
            "gc_backend_errors_total", "Backend errors by stage", ["stage"], registry=r
        )
        self.latency = Histogram(
            "gc_request_latency_seconds",
            "End-to-end request latency",
            ["profile"],
            buckets=_LATENCY_BUCKETS,
            registry=r,
        )
        self.stage_ttft = Histogram(
            "gc_stage_ttft_seconds",
            "Time to first token per stage call",
            ["stage"],
            buckets=_LATENCY_BUCKETS,
            registry=r,
        )
        self.energy = Histogram(
            "gc_request_energy_joules",
            "Attributed energy per request",
            ["profile", "source"],
            buckets=_ENERGY_BUCKETS,
            registry=r,
        )
        self.router_overhead = Histogram(
            "gc_router_overhead_seconds",
            "Router time not spent waiting on backends",
            buckets=(1e-4, 5e-4, 1e-3, 5e-3, 0.01, 0.05, 0.1),
            registry=r,
        )
        self.pass_rate = Gauge(
            "gc_window_pass_rate",
            "Windowed fraction of requests passing beyond a stage",
            ["profile", "stage"],
            registry=r,
        )
        self.drift_alert = Gauge(
            "gc_drift_alert", "1 if the shift monitor raises an alert", ["profile"], registry=r
        )
        self.target_alpha = Gauge(
            "gc_profile_target_alpha", "Risk target alpha of each profile", ["profile"], registry=r
        )
        self.loss_lcb = Gauge(
            "gc_realized_loss_lcb",
            "Lower confidence bound on realized loss",
            ["profile"],
            registry=r,
        )
