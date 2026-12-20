"""Configuration: YAML file for structure, environment variables for secrets."""

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class ServerConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8080
    workers: int = 1
    admin_token_env: str = "INFERMESH_ADMIN_TOKEN"


class Timeouts(BaseModel):
    connect: float = Field(default=2.0, gt=0)
    first_token: float = Field(default=5.0, gt=0)  # streaming only: until real output arrives
    total: float = Field(default=60.0, gt=0)  # the whole call, streamed or not


class PriceInfo(BaseModel):
    input: float = 0.0
    output: float = 0.0


class ModelConfig(BaseModel):
    id: str
    tier: int = Field(default=1, ge=1, le=3)
    context: int = 8192
    private: bool = False
    price_per_1m: PriceInfo = PriceInfo()
    # Reasoning models spend max_tokens on hidden thinking. A client cap below this
    # floor is raised to it (the gateway says so in a response header).
    min_max_tokens: int | None = None
    # Extra request fields applied only when the client didn't set them.
    default_params: dict[str, Any] = {}
    # Tokens the provider adds around every prompt (chat template, hidden system text).
    prompt_overhead: int = Field(default=0, ge=0)
    # False = reachable only by naming it explicitly, never picked by `auto*`.
    auto_route: bool = True


class ProviderConfig(BaseModel):
    name: str
    base_url: str
    api_key_env: str | None = None
    max_concurrency: int = Field(default=8, ge=1)
    rpm_limit: int | None = Field(default=None, ge=1)
    timeouts: Timeouts = Timeouts()
    models: list[ModelConfig] = []

    def api_key(self) -> str | None:
        """Read the secret from the environment; never from the YAML file."""
        return os.environ.get(self.api_key_env) if self.api_key_env else None


class RoutingConfig(BaseModel):
    default_policy: Literal["fixed", "cheapest-healthy", "rules", "learned"] = "rules"
    fixed_model: str | None = None
    weights: Path | None = None  # for `learned`; None = the file that comes with InferMesh


class AuthConfig(BaseModel):
    # Needs Postgres (keys) and Redis (budgets, limits). Off = anyone can call /v1.
    enabled: bool = True


class AdmissionConfig(BaseModel):
    token_safety_margin: float = Field(default=0.10, ge=0)
    # Sent upstream when the client gives no cap: without one, a reply has no maximum
    # cost and a budget could not be guaranteed.
    # Refuse new requests while every timer of the event loop is at least this late (seconds).
    # A Python process without CPU to spare would otherwise slow down everybody until all of
    # them time out.
    max_loop_lag: float = Field(default=0.05, gt=0)
    default_max_tokens: int = Field(default=2048, ge=1)


class PerPriority(BaseModel):
    high: int = Field(ge=1)
    normal: int = Field(ge=1)
    low: int = Field(ge=1)


class QueueConfig(BaseModel):
    """Waiting room in front of each provider (per process)."""

    capacity: PerPriority = PerPriority(high=200, normal=500, low=500)
    weights: PerPriority = PerPriority(high=5, normal=3, low=1)
    max_wait: float = Field(default=30.0, gt=0)


class RetryConfig(BaseModel):
    max_attempts: int = Field(default=3, ge=1)  # per model, the first call included
    base_backoff: float = Field(default=0.2, ge=0)
    max_backoff: float = Field(default=2.0, ge=0)
    max_elapsed: float = Field(default=30.0, ge=0)  # no retry of the same model after this


class BreakerConfig(BaseModel):
    failure_threshold: int = Field(default=5, ge=1)
    failure_rate: float = Field(default=0.5, gt=0, le=1)
    window: float = Field(default=30.0, gt=0)
    cooldown: float = Field(default=15.0, gt=0)


class ResilienceConfig(BaseModel):
    retry: RetryConfig = RetryConfig()
    circuit_breaker: BreakerConfig = BreakerConfig()


class HealthConfig(BaseModel):
    interval: float = Field(default=30.0, gt=0)  # seconds between checks of a healthy provider
    recheck: float = Field(default=5.0, gt=0)  # the same for one that is down


class ClaudeRouting(BaseModel):
    """For requests that ask for it with `X-InferMesh-Route: auto`; see router/claude.py."""

    strong: str = "claude-sonnet-5-5"
    cheap: str = "claude-haiku-5-5"
    long_ask: int = Field(default=2000, ge=1)  # characters; a longer request is a hard one
    max_failures: int = Field(default=3, ge=1)  # failed tool calls for one question


class AnthropicConfig(BaseModel):
    """Pass-through for Claude Code. Uses the caller's own Anthropic login."""

    enabled: bool = True
    base_url: str = "https://api.anthropic.com"
    routing: ClaudeRouting = ClaudeRouting()


class AppConfig(BaseModel):
    server: ServerConfig = ServerConfig()
    routing: RoutingConfig = RoutingConfig()
    auth: AuthConfig = AuthConfig()
    admission: AdmissionConfig = AdmissionConfig()
    queue: QueueConfig = QueueConfig()
    resilience: ResilienceConfig = ResilienceConfig()
    health: HealthConfig = HealthConfig()
    anthropic: AnthropicConfig = AnthropicConfig()
    providers: list[ProviderConfig] = []


class EnvSettings(BaseSettings):
    """Process-level settings read from environment variables / .env."""

    model_config = SettingsConfigDict(env_prefix="INFERMESH_", env_file=".env", extra="ignore")

    config_path: Path = Path("config.yaml")
    log_level: str = "INFO"
    log_json: bool = True
    database_url: str | None = None
    redis_url: str | None = None
    otlp_endpoint: str | None = None  # e.g. http://otel-collector:4317; unset = no tracing
    trace_sample_ratio: float = Field(default=1.0, ge=0, le=1)


def load_config(path: Path) -> AppConfig:
    """Load the YAML config. A missing file yields defaults (handy for tests/dev)."""
    if not path.exists():
        return AppConfig()
    raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return AppConfig.model_validate(raw)
