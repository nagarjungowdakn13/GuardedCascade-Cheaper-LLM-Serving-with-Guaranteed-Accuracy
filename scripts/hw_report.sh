#!/usr/bin/env bash
# Read-only hardware/software inventory of the compute host.
#
# Usage:  bash scripts/hw_report.sh [DEV_DIR]
#
# Writes nothing anywhere: prints a plain-text report to stdout. It does not install,
# start or stop anything, and only reads world-readable system information. Pipe it into a
# file under results/ yourself if you want to keep it, e.g.
#   ssh college-server 'bash -s' < scripts/hw_report.sh "$DEV" > results/hw/college.txt
set -u
DEV_DIR="${1:-$HOME}"

section() { printf '\n===== %s =====\n' "$1"; }
have() { command -v "$1" >/dev/null 2>&1; }

section "host"
echo "date_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "hostname: $(hostname)"
echo "user: $(id -un)"
uname -a
[ -r /etc/os-release ] && grep -E '^(PRETTY_NAME|VERSION_ID)=' /etc/os-release

section "cpu"
if have lscpu; then
  lscpu | grep -E '^(Model name|Architecture|Socket\(s\)|Core\(s\) per socket|Thread\(s\) per core|CPU\(s\)|NUMA node\(s\)|L3 cache):'
else
  grep -m1 'model name' /proc/cpuinfo; nproc
fi
echo "loadavg: $(cat /proc/loadavg)"

section "memory"
free -h 2>/dev/null || head -3 /proc/meminfo

section "disk (dev dir: $DEV_DIR)"
df -h "$DEV_DIR" 2>&1
df -h /tmp 2>&1 | tail -1

section "gpu"
if have nvidia-smi; then
  nvidia-smi --query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu,power.draw,power.limit,driver_version,compute_cap --format=csv 2>&1
  echo
  echo "-- processes using GPUs (all users; read-only listing):"
  nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory,process_name --format=csv 2>&1
  echo
  nvidia-smi 2>&1 | head -4 | tail -2   # header line with driver + CUDA version
  echo
  echo "-- energy counter (nvidia-smi -q POWER section):"
  nvidia-smi -q -d POWER 2>&1 | grep -iE 'energy|power draw|power limit' | head -20
else
  echo "nvidia-smi: NOT FOUND (no NVIDIA driver visible)"
fi

section "nvml total-energy probe"
# Uses whatever python3 + pynvml is already importable; installs nothing.
if have python3; then
python3 - <<'PY' 2>&1
try:
    import pynvml
except Exception as e:  # noqa: BLE001
    print(f"pynvml not importable in system python ({e!r}); re-probe from project venv later")
else:
    pynvml.nvmlInit()
    for i in range(pynvml.nvmlDeviceGetCount()):
        h = pynvml.nvmlDeviceGetHandleByIndex(i)
        try:
            mj = pynvml.nvmlDeviceGetTotalEnergyConsumption(h)
            print(f"gpu{i}: total energy counter SUPPORTED ({mj} mJ since driver load)")
        except pynvml.NVMLError as e:
            print(f"gpu{i}: total energy counter NOT supported ({e})")
    pynvml.nvmlShutdown()
PY
fi

section "cuda toolkit"
if have nvcc; then nvcc --version | tail -2; else echo "nvcc: not on PATH (fine: vLLM wheels bundle CUDA runtime)"; fi
ls -d /usr/local/cuda* 2>/dev/null

section "rapl (cpu energy)"
if [ -d /sys/class/powercap ]; then
  for z in /sys/class/powercap/intel-rapl:*; do
    [ -e "$z" ] || continue
    name=$(cat "$z/name" 2>/dev/null)
    if [ -r "$z/energy_uj" ]; then echo "$z ($name): energy_uj READABLE"; else echo "$z ($name): energy_uj not readable"; fi
  done
else
  echo "/sys/class/powercap: absent"
fi

section "tooling"
for t in python3 python3.11 python3.12 uv tmux screen nohup git docker gcc; do
  if have "$t"; then printf '%-10s %s\n' "$t" "$($t --version 2>&1 | head -1)"; else printf '%-10s MISSING\n' "$t"; fi
done
echo "ulimit -v: $(ulimit -v)"
