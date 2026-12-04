"""Configuration: cascade definition (YAML) and server settings (environment).

The cascade is an ordered list of stages, smallest/cheapest first. Each stage pins an exact
model revision so experiments are reproducible.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, HttpUrl, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BackendKind = Literal["vllm", "llamacpp", "mock"]

StageName = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9._-]{0,63}$")]


class StageConfig(BaseModel):
    """One model in the cascade."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: StageName
    backend: BackendKind
    model_id: str = Field(min_length=1, description="HF repo id or GGUF path.")
    revision: str | None = Field(
        default=None, description="Pinned commit SHA. Required for non-mock backends."
    )
    base_url: HttpUrl | None = None
    timeout_s: float = Field(default=60.0, gt=0.0, le=3600.0)
    max_retries: int = Field(default=1, ge=0, le=5)
    max_tokens: int = Field(default=512, ge=1, le=32_768)
    self_consistency_k: int = Field(default=0, ge=0, le=32, description="Extra samples.")
    sample_temperature: float = Field(default=0.7, gt=0.0, le=2.0)
    # Backend-specific options (e.g. mock: {"quality": 0.6}).
    options: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_backend_fields(self) -> StageConfig:
        if self.backend != "mock":
            if self.base_url is None:
                raise ValueError(f"stage {self.name!r}: base_url is required for {self.backend}")
            if not self.revision or not re.fullmatch(r"[0-9a-f]{40}", self.revision):
                raise ValueError(
                    f"stage {self.name!r}: pin an exact model revision (40-hex commit SHA) "
                    "for reproducibility"
                )
        return self


class CascadeConfig(BaseModel):
    """Ordered cascade, cheapest model first."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    stages: tuple[StageConfig, ...] = Field(min_length=1)
    energy: Literal["nvml", "simulated", "none"] = "none"

    @field_validator("stages")
    @classmethod
    def _unique_names(cls, v: tuple[StageConfig, ...]) -> tuple[StageConfig, ...]:
        names = [s.name for s in v]
        if len(set(names)) != len(names):
            raise ValueError(f"stage names must be unique, got {names}")
        return v

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(s.name for s in self.stages)

    @classmethod
    def from_yaml(cls, path: str | Path) -> CascadeConfig:
        with Path(path).open(encoding="utf-8") as f:
            data = yaml.safe_load(f)
        if not isinstance(data, dict):
            raise ValueError(f"{path}: expected a mapping at top level")
        return cls.model_validate(data.get("cascade", data))

    @model_validator(mode="after")
    def _simulated_only_for_mock(self) -> CascadeConfig:
        if self.energy == "simulated" and any(s.backend != "mock" for s in self.stages):
            raise ValueError("simulated energy is only allowed for all-mock cascades")
        return self


class ServerSettings(BaseSettings):
    """Process-level settings, read from ``GC_*`` environment variables or a .env file."""

    model_config = SettingsConfigDict(env_prefix="GC_", env_file=".env", extra="ignore")

    cascade_config: Path = Path("configs/cascade.mock.yaml")
    calibration_dir: Path = Path("calibration")
    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    request_timeout_s: float = Field(default=120.0, gt=0.0)
    max_request_bytes: int = Field(default=1_000_000, ge=1024)
    default_profile: str = "default"
    # Comma-separated API keys. If set, /v1/* requires "Authorization: Bearer <key>".
    # /health, /ready and /metrics stay open for orchestrators and scrapers.
    api_keys: str = ""

    @property
    def api_key_list(self) -> list[str]:
        return [k.strip() for k in self.api_keys.split(",") if k.strip()]
