"""Provenance metadata saved next to every results file: git commit, hardware, software."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

_PACKAGES = ("guardedcascade", "numpy", "scipy", "pydantic", "vllm", "torch", "nvidia-ml-py")


def _run(cmd: list[str], cwd: Path | None = None) -> str | None:
    exe = shutil.which(cmd[0])
    if exe is None:
        return None
    try:
        out = subprocess.run(
            [exe, *cmd[1:]], cwd=cwd, capture_output=True, text=True, timeout=10, check=True
        )
    except (subprocess.SubprocessError, OSError):
        return None
    return out.stdout.strip()


def git_info(repo: Path | None = None) -> dict[str, Any]:
    root = repo or Path(__file__).resolve().parents[2]
    commit = _run(["git", "rev-parse", "HEAD"], root)
    status = _run(["git", "status", "--porcelain"], root)
    return {"commit": commit, "dirty": bool(status) if status is not None else None}


def hardware_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "hostname": platform.node(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "python": sys.version.split()[0],
    }
    gpus = _run(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader",
        ]
    )
    info["gpus"] = gpus.splitlines() if gpus else []
    return info


def package_versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for p in _PACKAGES:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = None
    return out


def collect(config: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "argv": sys.argv,
        "git": git_info(),
        "hardware": hardware_info(),
        "packages": package_versions(),
        "config": config,
    }


def write(path: Path, config: dict[str, Any] | None = None) -> dict[str, Any]:
    meta = collect(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8", newline="\n")
    return meta
