# Security model

GuardedCascade has two security-relevant surfaces: the **HTTP API** that serves user
queries, and the **code-execution grader** that runs model-written Python during
calibration and evaluation (MBPP / HumanEval). This document states what each one defends
against, what it does not, and how to deploy it safely. To report a vulnerability, see
[SECURITY.md](../SECURITY.md).

## 1. Code-execution sandbox (`guardedcascade.grading.sandbox`)

### Threat model

The grader runs Python that an LLM generated for benchmark prompts. The expected threat is
**buggy or overreaching code**: infinite loops, memory blow-ups, fork bombs, writing or
deleting files, or opening network connections, because models do all of these by
accident. The **process** backend is *not* designed to stop a determined human attacker who
controls the prompt and aims to escape. Use the **container** backend in any setting where
untrusted users can influence the executed code.

The sandbox only runs during offline collection (`experiments/collect.py`) and grading. The
serving path (`guardedcascade serve`) **never executes model output**.

### Process backend (default, `GC_SANDBOX=process`)

| Layer | Mechanism | Linux | Windows (dev only) |
|---|---|---|---|
| Isolation | separate process, its own session/process group | ✓ | ✓ |
| Time | wall-clock timeout; whole process group killed (`killpg`) | ✓ | ✓ (direct child only) |
| Network | `unshare --net --map-root-user` (no interfaces) when unprivileged user namespaces work; `socket` disabled in the prelude in any case | ✓ / prelude | prelude only |
| Resources | `RLIMIT_AS`, `RLIMIT_CPU`, `RLIMIT_FSIZE`, `RLIMIT_NOFILE`, no core dumps | ✓ | — |
| Prelude guard | blocks `os.system`, `fork`, `exec*`, `spawn*`, `kill`, file deletion/rename/chmod, `shutil.rmtree/move`, `subprocess.*`; makes `ctypes`, `multiprocessing`, `resource`, `psutil` unimportable | ✓ | ✓ |
| Environment | fresh temp dir as cwd and `HOME`, minimal env, `python -I` (isolated mode: no user site, no `PYTHON*` vars) | ✓ | ✓ |
| Output | stdout/stderr to size-capped files | ✓ | ✓ |

Each result records `network_isolated`, so a run can show whether the namespace layer was
active. **Known limits:** the prelude is a Python-level guard and determined code can get
around it (e.g. by reaching the original functions through object introspection). The
rlimits and the network namespace are the real OS-level boundaries, and the process still
runs as the calling user with that user's filesystem permissions. That is why collection on
the shared college server runs inside the project folder, as an unprivileged user.

### Container backend (`GC_SANDBOX=docker` or `run_python(..., backend="docker")`)

Each program runs in a fresh, throwaway container:

- `--network none`: no network at all
- `--read-only` root filesystem, plus a 16 MB `noexec,nosuid` tmpfs at `/tmp`
- the program is bind-mounted **read-only**
- `--memory` = `--memory-swap` (no swap), `--pids-limit 64` (fork bombs), `--cpus 1`
- `--cap-drop ALL`, `--security-opt no-new-privileges`, user `65534` (nobody)
- time limit enforced *inside* the container with `timeout -s KILL`. If the client
  itself times out, the named container is force-removed.

Image: `GC_SANDBOX_IMAGE` (default `python:3.12-slim`; pin it by digest in production).
The CI `docker` job runs integration tests checking that the network is unreachable, the
filesystem is read-only, and runaway loops are killed. For stronger isolation, run the
Docker daemon with a user-namespace remap or use gVisor (`--runtime=runsc`).

## 2. HTTP API

| Concern | Mitigation |
|---|---|
| Authentication | Optional bearer tokens: `GC_API_KEYS="k1,k2"` protects `/v1/*` (compared in constant time). `/health`, `/ready`, `/metrics` stay open for orchestrators; restrict them at the network layer. |
| Transport | The server speaks plain HTTP and binds to `127.0.0.1` by default; compose publishes ports on localhost only. Terminate TLS in a reverse proxy (nginx, Caddy, Traefik). |
| Request size | `GC_MAX_REQUEST_BYTES` (default 1 MB) is checked before parsing. |
| Resource use | `max_tokens` bounded per stage; `GC_REQUEST_TIMEOUT_S` (default 120 s) per request. |
| Input validation | Pydantic models (unknown OpenAI fields are ignored, not executed); risk targets range-checked (invalid → 400); unknown profile → 404. |
| Rate limiting | **Not built in.** Use the reverse proxy (e.g. nginx `limit_req`). |
| Logging | JSON logs record metadata (stage, energy, latency, profile), **not prompt or completion text**. |
| Model servers | vLLM / llama.cpp should listen on `127.0.0.1` (as `scripts/remote/launch_vllm.sh` does) or on an internal Docker network only. |
| Containers | Non-root user, read-only root filesystem, all capabilities dropped, `no-new-privileges`. |
| Supply chain | `uv.lock` pins every Python dependency; model weights are pinned to commit SHAs; Dependabot tracks updates. |

## 3. Statistical "security"

The risk guarantee is a statistical statement under an **exchangeability** assumption (see
[guarantees.md](guarantees.md)). An adversary who controls the query distribution can break
exchangeability, for example by sending queries the small model is confidently wrong
about. The shift monitor (escalation-rate drift test, realized-loss lower confidence bound
from labelled feedback) detects distribution changes. It cannot detect an adversary who
keeps the score distribution unchanged. For adversarial settings, use the `always-largest`
fallback or recalibrate on traffic you trust.
