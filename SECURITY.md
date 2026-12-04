# Security policy

## Reporting a vulnerability

Please **do not open a public issue** for security problems. Use GitHub's private
vulnerability reporting instead (repository → *Security* → *Report a vulnerability*).
Include the affected version or commit, a description, and reproduction steps.

We aim to acknowledge reports within 7 days. This is a research project maintained on a
best-effort basis, with no bug bounty.

## Scope

In scope:
- escapes from the code-execution sandbox (`guardedcascade.grading.sandbox`), especially
  the container backend
- authentication bypass, request smuggling or denial of service in the HTTP API
- unsafe defaults in the Docker image, compose stack or remote scripts

Out of scope: vulnerabilities in vLLM, llama.cpp, model weights or other third-party
components (report those upstream), and "guarantee violations" caused by
non-exchangeable or adversarial traffic, which is a documented limitation.

The threat model and hardening guidance are in [docs/security.md](docs/security.md).
