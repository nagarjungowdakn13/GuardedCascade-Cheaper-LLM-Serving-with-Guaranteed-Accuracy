#!/usr/bin/env bash
# Source me: confines every cache and tool to the project folder on the shared host.
: "${GC_REMOTE_DIR:?set GC_REMOTE_DIR}"
export PATH="$GC_REMOTE_DIR/.tools/bin:$PATH"
export UV_CACHE_DIR="$GC_REMOTE_DIR/.cache/uv"
export UV_PYTHON_INSTALL_DIR="$GC_REMOTE_DIR/.tools/python"
export PIP_CACHE_DIR="$GC_REMOTE_DIR/.cache/pip"
export HF_HOME="$GC_REMOTE_DIR/.cache/hf"
export VLLM_CACHE_ROOT="$GC_REMOTE_DIR/.cache/vllm"
export TORCH_HOME="$GC_REMOTE_DIR/.cache/torch"
export TRITON_CACHE_DIR="$GC_REMOTE_DIR/.cache/triton"
export XDG_CACHE_HOME="$GC_REMOTE_DIR/.cache"
export TMPDIR="$GC_REMOTE_DIR/.cache/tmp"
mkdir -p "$TMPDIR" "$GC_REMOTE_DIR/logs"
