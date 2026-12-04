#!/usr/bin/env bash
# One-time project setup on the shared compute host. Touches ONLY $GC_REMOTE_DIR.
#
#   GC_REMOTE_DIR=/path/to/dev/guardedcascade bash scripts/remote/setup.sh
#
# - installs uv into $GC_REMOTE_DIR/.tools (no global install, no sudo)
# - creates the project venv with the vllm + gpu + experiments extras
# - keeps every cache (uv, pip, HF models/datasets, vLLM, torch) inside $GC_REMOTE_DIR
set -euo pipefail
: "${GC_REMOTE_DIR:?set GC_REMOTE_DIR to the project folder on the compute host}"
cd "$GC_REMOTE_DIR"

# shellcheck source=env.sh
source scripts/remote/env.sh

if ! command -v uv >/dev/null 2>&1; then
  mkdir -p "$GC_REMOTE_DIR/.tools"
  # Official standalone installer, confined to the project folder; no shell profile edits.
  curl -LsSf https://astral.sh/uv/install.sh \
    | env UV_INSTALL_DIR="$GC_REMOTE_DIR/.tools/bin" INSTALLER_NO_MODIFY_PATH=1 sh
fi
uv --version
uv sync --extra vllm --extra gpu --extra experiments
uv run python -c "import vllm, pynvml; print('vllm', vllm.__version__)"
echo "setup complete in $GC_REMOTE_DIR"
