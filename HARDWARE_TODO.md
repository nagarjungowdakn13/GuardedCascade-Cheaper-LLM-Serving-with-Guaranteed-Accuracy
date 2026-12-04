# HARDWARE_TODO: everything that needs the GPU host

The software is complete and tested on CPU. Every remaining step needs SSH access to the
college server (or another Linux GPU host). Work through the steps in order, tick each box,
and record outcomes in PROGRESS.md. **Nothing below has been run yet.**

Shared-server rules (CLAUDE.md): work only inside `$GC_REMOTE_DIR`; don't use sudo or
install global packages; use **≤ 50% of GPU memory in total** unless the owner approves;
never kill processes you didn't start; run long jobs in tmux with logs under `logs/`.

## Decisions needed from you (before H3)
- [ ] SSH host, user and key (or jump host) for `college-server`
- [ ] `DEV_FOLDER_PATH` on the server → `GC_REMOTE_DIR=<DEV_FOLDER_PATH>/guardedcascade`
- [ ] GPU memory budget: is more than 50% allowed? (default: no)
- [ ] Is Docker usable by your user on the server? (H11 only; never install it yourself)

---

## H1. SSH access (home server, Windows)
```powershell
ssh-keygen -t ed25519 -f $HOME\.ssh\college_server -C guardedcascade
type $HOME\.ssh\college_server.pub | ssh <user>@<host> "mkdir -p ~/.ssh && cat >> ~/.ssh/authorized_keys"
```
Add to `~\.ssh\config`:
```
Host college-server
    HostName <host>
    User <user>
    IdentityFile ~/.ssh/college_server
    # ProxyJump <jump-host>        # if the server is behind a gateway
```
- [ ] **Accept:** `ssh college-server 'hostname; whoami'` works without a password prompt.

## H2. Project folder and code
```bash
export GC_REMOTE_DIR=<DEV_FOLDER_PATH>/guardedcascade
ssh college-server "mkdir -p $GC_REMOTE_DIR && git clone https://github.com/<owner>/<repo>.git $GC_REMOTE_DIR"
# or, without GitHub:  git archive HEAD | ssh college-server "tar -x -C $GC_REMOTE_DIR"
```
- [ ] Record the path in CLAUDE.md and PROGRESS.md (it is still listed as unconfirmed there).

## H3. Hardware report and model choice
```bash
mkdir -p results/hardware
ssh college-server "bash -s" -- "$GC_REMOTE_DIR" < scripts/hw_report.sh > results/hardware/college-$(date -u +%Y%m%dT%H%M%SZ).txt
```
- [ ] Commit the report (GPU model, memory, driver, CUDA, co-tenant processes, free disk).
- [ ] Choose the cascade so that the **sum** of `--gpu-memory-utilization` values ≤ 0.5.
      Approximate bf16 weight sizes (add ≥ 2 GB KV cache and ~1.5 GB overhead per server):
      Qwen2.5-0.5B ≈ 1 GB · 1.5B ≈ 3 GB · 3B ≈ 6 GB · 7B ≈ 15 GB. *(Estimates for
      planning only; check against the real memory use in the vLLM logs.)*
      - budget ≥ ~28 GB → 0.5B / 1.5B / 7B (`configs/cascade.qwen2.5.template.yaml`)
      - smaller budget → 0.5B / 1.5B / 3B (3B revision is in the template's comments), or ask for approval
- [ ] `cp configs/cascade.qwen2.5.template.yaml configs/cascade.yaml`, edit it, and set the
      same fractions in `docker-compose.yml` if you use H11.
      `uv run pytest tests/test_deploy.py` must pass.
- [ ] Disk: expect roughly 20 GB of weights plus about 10 GB of venv (torch/vLLM) inside `$GC_REMOTE_DIR` (estimate).

## H4. Environment (no sudo; every cache inside the project folder)
```bash
ssh college-server
cd $GC_REMOTE_DIR && GC_REMOTE_DIR=$PWD bash scripts/remote/setup.sh
```
- [ ] **Accept:** it prints `vllm <version>` and `setup complete`; `du -sh .cache .venv` is inside the folder; `~/.cache` did not grow.

## H5. GPU energy check (NVML)
```bash
source scripts/remote/env.sh
uv run python -c "from guardedcascade.energy.meters import best_reader as b; r=b(); print(r and r.source)"
nvidia-smi        # note other users' processes: energy is whole-GPU
```
- [ ] **Accept:** prints `nvml_counter` (or `nvml_power_sampling`, which also works but is less exact). `None` means pynvml or the driver is missing; stop and report.

## H6. Launch model servers + contract tests
```bash
bash scripts/remote/launch_vllm.sh qwen2.5-0.5b Qwen/Qwen2.5-0.5B-Instruct 7ae557604adf67be50417f59c2c2f167def9a775 8001 0.08
bash scripts/remote/launch_vllm.sh qwen2.5-1.5b Qwen/Qwen2.5-1.5B-Instruct 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 8002 0.12
bash scripts/remote/launch_vllm.sh qwen2.5-7b   Qwen/Qwen2.5-7B-Instruct   a09a35458c702b33eeacc393d103063234e8bc28 8003 0.30
# launch one at a time; wait for "Application startup complete" in logs/vllm-*.log
curl -s 127.0.0.1:8001/v1/models
GC_TEST_CASCADE=configs/cascade.yaml uv run pytest -m gpu -v tests/test_gpu_contract.py | tee logs/gpu-contract.txt
```
- [ ] **Accept:** all gpu tests pass: health OK with the right model served, deterministic
      greedy output, token and top-k logprobs, TTFT, self-consistency samples, and an
      energy counter that increases.
- [ ] `nvidia-smi` shows our processes using ≤ 50% of memory.
- Stop: `tmux kill-session -t gc-vllm-<name>` (only `gc-*` sessions, which are ours).

## H7. Sandbox on Linux
```bash
uv run pytest -v tests/test_grading.py
```
- [ ] **Accept:** passes with no skips; the rlimit and network tests run (they need `unshare`
      with unprivileged user namespaces). If `network_isolated` is False, the prelude
      guard still applies; note this in PROGRESS.md.

## H8. Collection (the expensive step)
```bash
# smoke first: 5 examples per task
uv run python experiments/collect.py --cascade configs/cascade.yaml --limit 5 --out scratch
# full run in tmux
tmux new -d -s gc-collect "cd $GC_REMOTE_DIR && source scripts/remote/env.sh && \
  uv run python experiments/collect.py --cascade configs/cascade.yaml \
  --tasks gsm8k mmlu arc_challenge mbpp 2>&1 | tee logs/collect-\$(date -u +%Y%m%dT%H%M%SZ).log"
# if interrupted:  ... collect.py --cascade configs/cascade.yaml --resume results/collect/<UTC>
```
- [ ] Smoke records look right (answers, signals, joules > 0, correctness plausible).
- [ ] Full run completed; `results/collect/<UTC>/` contains `*.jsonl`, `summary.json` and `meta.json` with a **clean** git tree.
- Run while the GPU is otherwise idle if possible, since co-tenants inflate the energy numbers.

## H9. Experiments (a)–(d) (CPU only, minutes)
```bash
R=results/collect/<UTC>
uv run python experiments/run_main.py  configs/experiments/main.yaml  --records $R
uv run python experiments/run_shift.py configs/experiments/shift.yaml --records $R
```
- [ ] Outputs under `results/main/<UTC>` and `results/shift/<UTC>`. **Don't change configs
      after looking at test results.** If you must, re-run everything and say so.

## H10. Profiles, overhead, load test (e)
```bash
uv run python experiments/export_profiles.py --records $R --out calibration/real
GC_CASCADE_CONFIG=configs/cascade.yaml GC_CALIBRATION_DIR=calibration/real \
  GC_DEFAULT_PROFILE=a0.05-d0.05 uv run guardedcascade serve &      # our process; stop it after
curl -s 127.0.0.1:8000/ready
uv run python experiments/bench_overhead.py --cascade configs/cascade.yaml \
  --calibration-dir calibration/real --profile a0.05-d0.05
uv sync --extra loadtest
mkdir -p results/loadtest/$(date -u +%Y%m%dT%H%M%SZ) && cd $_ && \
  uv run python -c "from guardedcascade import provenance as p; p.write(__import__('pathlib').Path('meta.json'), {'experiment':'loadtest','users':32,'duration':'5m'})" && \
  uv run locust -f $GC_REMOTE_DIR/loadtest/locustfile.py --host http://127.0.0.1:8000 \
    --headless -u 32 -r 4 -t 5m --csv locust --html locust.html; cd $GC_REMOTE_DIR
```
- [ ] `/ready` shows every stage `ok`; overhead and locust results saved with `meta.json`.

## H11. Docker on the GPU host (only if Docker is already available to you)
```bash
docker build -t guardedcascade:local .
GRAFANA_ADMIN_PASSWORD=... docker compose --profile gpu up -d     # router on :8010
```
- [ ] `/ready` on :8010 is OK; the Grafana dashboard shows traffic; Prometheus alerts load.
      Docker builds are also verified in CI (H13).

## H12. Results back home, plots, paper
```bash
rsync -av college-server:$GC_REMOTE_DIR/results/ results/       # from the home server
uv run python experiments/plots.py results/main/<UTC> results/shift/<UTC> results/overhead/<UTC>
uv run python paper/make_numbers.py
```
- [ ] Look at every figure. Update the README results section **only** with numbers from
      these files, linking the raw data. Update PROGRESS.md and PLAN.md, then commit.

## H13. GitHub
```bash
git remote add origin https://github.com/<owner>/<repo>.git
git push -u origin main
```
- [ ] CI is green: `check` (3.11/3.12), `docker` (image build, container smoke test,
      docker sandbox), `paper` (numbers up to date, PDF built).
- [ ] Enable private vulnerability reporting (Settings → Security) and Dependabot.
