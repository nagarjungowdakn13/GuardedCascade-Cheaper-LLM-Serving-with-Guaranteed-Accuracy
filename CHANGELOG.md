# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.0] - 2026-12-04
First public version. Tested on CPU with a mock backend; **not yet run on real LLMs**.

### Added
- Calibration: conformal risk control along monotone threshold paths (per-sample
  monotonization), Learn-then-Test (Hoeffding, binomial, Hoeffding–Bentkus; Bonferroni and
  fixed-sequence), weighted CRC for covariate shift, disjoint selection/certification
  splits. Guarantees validated on synthetic data.
- Cascade router with per-stage scorers over log-prob, entropy and self-consistency
  signals, profile selection per request, and graceful degradation.
- Backends: deterministic mock, streaming OpenAI-compatible client for vLLM/llama.cpp.
- Energy: NVML total-energy counter, power-sampling fallback, token-share attribution.
- OpenAI-compatible FastAPI service (streaming and non-streaming) with optional bearer auth, Prometheus metrics, JSON
  logs, shift monitor and feedback endpoint.
- Sandboxed code grading (process and container backends).
- Experiment pipeline (collection, guarantee, trade-off vs. six baselines, shift, ablation,
  overhead), plots with CSV tables, paper-number generation.
- Docker image, compose stack with Prometheus/Grafana and alert rules, locust load test.
