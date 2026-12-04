"""GuardedCascade: LLM cascade serving with conformal risk control."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("guardedcascade")  # single source of truth: pyproject.toml
except PackageNotFoundError:  # pragma: no cover - running from an uninstalled source tree
    __version__ = "0.0.0+unknown"
