"""Sandboxed execution of model-generated Python (MBPP / HumanEval grading).

Layers of defence. The threat model is buggy or overreaching model output, not a
determined attacker. For untrusted multi-tenant use, use container mode (below). See
docs/security.md for the full threat model.

1. **Separate process** with a wall-clock timeout; the whole process group is killed on
   expiry.
2. **Network isolation:** on Linux, if unprivileged user namespaces work, the child runs
   under ``unshare --net --map-root-user``, which gives it no network interfaces. In
   addition, the prelude disables ``socket``.
3. **Resource limits** (POSIX): address space, CPU seconds, file size, open files, no core
   dumps.
4. **Prelude guard:** disables process spawning, ``os.system``, destructive ``os``/``shutil``
   calls, ``socket`` and similar (in the spirit of OpenAI's HumanEval ``reliability_guard``).
5. **Clean environment:** a fresh temp dir as cwd and HOME, minimal env, ``python -I``
   (isolated mode).
6. **Bounded output:** stdout/stderr go to size-limited files, never unbounded pipes.

On Windows (local development only), layers 2-3 are unavailable. Layers 1, 4, 5 and 6
still apply.

**Container mode** (``backend="docker"`` or ``GC_SANDBOX=docker``) runs the same program in a
throwaway container: ``--network none``, a read-only root filesystem, a size-limited tmpfs,
memory/PID/CPU limits, all capabilities dropped, ``no-new-privileges`` and a non-root user.
Use it for any multi-tenant or untrusted deployment.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import uuid
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import BinaryIO

_IS_POSIX = os.name == "posix"
_OUTPUT_CAP = 16_384  # bytes of stdout/stderr kept

PRELUDE = r"""
import builtins as _b, os as _os, sys as _sys
def _blocked(*_a, **_k):
    raise PermissionError("blocked by GuardedCascade sandbox")
try:
    import socket as _socket
    _socket.socket = _blocked  # type: ignore
    _socket.create_connection = _blocked  # type: ignore
    _socket.getaddrinfo = _blocked  # type: ignore
except Exception:
    pass
for _name in ("system", "popen", "fork", "forkpty", "kill", "killpg", "execv", "execve",
              "execvp", "execvpe", "spawnv", "spawnve", "spawnl", "posix_spawn",
              "posix_spawnp", "remove", "unlink", "rmdir", "removedirs", "rename",
              "renames", "truncate", "chmod", "chown", "putenv", "setuid", "setgid"):
    if hasattr(_os, _name):
        setattr(_os, _name, _blocked)
import shutil as _shutil
_shutil.rmtree = _blocked; _shutil.move = _blocked; _shutil.chown = _blocked
import subprocess as _sp
_sp.Popen = _blocked; _sp.run = _blocked; _sp.call = _blocked
_sp.check_call = _blocked; _sp.check_output = _blocked
for _m in ("ctypes", "_ctypes", "multiprocessing", "resource", "psutil"):
    _sys.modules[_m] = None  # type: ignore
del _b, _os, _sys, _shutil, _sp, _m, _name
"""


@dataclass(frozen=True)
class SandboxResult:
    passed: bool
    returncode: int | None
    timed_out: bool
    stdout: str
    stderr: str
    network_isolated: bool


@cache
def _unshare_works() -> bool:
    """True if `unshare --net --map-root-user` is usable by this unprivileged user."""
    if not _IS_POSIX or shutil.which("unshare") is None:
        return False
    try:
        r = subprocess.run(
            ["unshare", "--net", "--map-root-user", "true"],
            capture_output=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return r.returncode == 0


def _limits(memory_mb: int, cpu_s: int) -> None:  # pragma: no cover - runs in child
    if sys.platform == "win32":
        return
    import resource  # noqa: PLC0415 - POSIX only

    mem = memory_mb * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s + 1))
    resource.setrlimit(resource.RLIMIT_FSIZE, (_OUTPUT_CAP * 4, _OUTPUT_CAP * 4))
    resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def _read_capped(p: Path) -> str:
    try:
        with p.open("rb") as f:
            return f.read(_OUTPUT_CAP).decode("utf-8", errors="replace")
    except OSError:
        return ""


DOCKER_IMAGE = os.environ.get("GC_SANDBOX_IMAGE", "python:3.12-slim")


def docker_command(
    host_dir: str,
    *,
    memory_mb: int,
    timeout_s: float = 10.0,
    name: str = "gc-sbx",
    image: str = DOCKER_IMAGE,
) -> list[str]:
    """argv for running ``host_dir/prog.py`` in a locked-down throwaway container.

    The time limit is enforced *inside* the container (coreutils ``timeout -s KILL``), so a
    runaway program dies even if the docker client is interrupted.
    """
    return [
        "docker", "run", "--rm", "--name", name,
        "--network", "none",
        "--read-only",
        "--tmpfs", "/tmp:rw,noexec,nosuid,size=16m",
        "--memory", f"{memory_mb}m", "--memory-swap", f"{memory_mb}m",
        "--pids-limit", "64",
        "--cpus", "1",
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        "--user", "65534:65534",
        "-v", f"{host_dir}:/sandbox:ro",
        "-w", "/tmp",
        image, "timeout", "-s", "KILL", f"{timeout_s:g}", "python", "-I", "/sandbox/prog.py",
    ]  # fmt: skip


def run_python(
    program: str,
    *,
    timeout_s: float = 10.0,
    memory_mb: int = 1024,
    isolate_network: bool = True,
    backend: str | None = None,
) -> SandboxResult:
    """Run ``program`` in a sandboxed subprocess. ``passed`` is True iff it exits with 0."""
    mode = backend or os.environ.get("GC_SANDBOX", "process")
    if mode == "docker":
        return _run_docker(program, timeout_s=timeout_s, memory_mb=memory_mb)
    if mode != "process":
        raise ValueError(f"unknown sandbox backend {mode!r}")
    with tempfile.TemporaryDirectory(prefix="gc-sbx-") as tmp:
        tdir = Path(tmp)
        script = tdir / "prog.py"
        script.write_text(PRELUDE + "\n" + program, encoding="utf-8")
        out_p, err_p = tdir / "stdout.txt", tdir / "stderr.txt"
        net = isolate_network and _unshare_works()
        cmd = [sys.executable, "-I", str(script)]
        if net:
            cmd = ["unshare", "--net", "--map-root-user", *cmd]
        env = {"PATH": "/usr/bin:/bin", "HOME": tmp, "PYTHONHASHSEED": "0", "LANG": "C.UTF-8"}
        if not _IS_POSIX:
            env = {**env, "SYSTEMROOT": os.environ.get("SYSTEMROOT", r"C:\Windows")}

        timed_out = False
        with out_p.open("wb") as fo, err_p.open("wb") as fe:
            proc = _spawn(
                cmd, cwd=tmp, env=env, fo=fo, fe=fe, memory_mb=memory_mb, cpu_s=int(timeout_s) + 1
            )
            try:
                rc: int | None = proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                timed_out = True
                _kill_tree(proc)
                rc = None
        return SandboxResult(
            passed=(rc == 0 and not timed_out),
            returncode=rc,
            timed_out=timed_out,
            stdout=_read_capped(out_p),
            stderr=_read_capped(err_p),
            network_isolated=net,
        )


def _run_docker(program: str, *, timeout_s: float, memory_mb: int) -> SandboxResult:
    name = f"gc-sbx-{uuid.uuid4().hex[:16]}"
    with tempfile.TemporaryDirectory(prefix="gc-sbx-") as tmp:
        Path(tmp, "prog.py").write_text(PRELUDE + "\n" + program, encoding="utf-8")
        os.chmod(tmp, 0o755)  # readable by the container's nobody user (mounted read-only)
        os.chmod(Path(tmp, "prog.py"), 0o644)
        cmd = docker_command(tmp, memory_mb=memory_mb, timeout_s=timeout_s, name=name)
        try:
            r = subprocess.run(
                cmd,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=timeout_s + 30,  # container start-up overhead; inner timeout kills first
                check=False,
            )
        except subprocess.TimeoutExpired:
            subprocess.run(
                ["docker", "rm", "-f", name], capture_output=True, timeout=30, check=False
            )
            return SandboxResult(False, None, True, "", "timeout", network_isolated=True)
        timed_out = r.returncode in (124, 137)  # timeout(1) / SIGKILL
        return SandboxResult(
            passed=r.returncode == 0,
            returncode=r.returncode,
            timed_out=timed_out,
            stdout=r.stdout[:_OUTPUT_CAP].decode("utf-8", "replace"),
            stderr=r.stderr[:_OUTPUT_CAP].decode("utf-8", "replace"),
            network_isolated=True,
        )


def _spawn(
    cmd: list[str],
    *,
    cwd: str,
    env: dict[str, str],
    fo: BinaryIO,
    fe: BinaryIO,
    memory_mb: int,
    cpu_s: int,
) -> subprocess.Popen[bytes]:
    if sys.platform == "win32":
        return subprocess.Popen(
            cmd,
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=fo,
            stderr=fe,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
        )
    return subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=fo,
        stderr=fe,
        preexec_fn=lambda: _limits(memory_mb, cpu_s),  # noqa: PLW1509 - rlimits need it
        start_new_session=True,
    )


def _kill_tree(proc: subprocess.Popen[bytes]) -> None:
    try:
        if sys.platform == "win32":
            proc.kill()
        else:
            os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        pass
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=5)
