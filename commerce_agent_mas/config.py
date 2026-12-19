"""Runtime settings and structured logging.

Settings load from environment variables prefixed with ``COMMERCE_`` (and an
optional local ``.env``). Logging renders one ``key=value`` line per record and
pulls ``tenant_id``, ``session_id`` and ``agent`` from context variables, so
call sites only set that context once per request.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import AwareDatetime, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

AgentName = Literal["coordinator", "order_agent", "catalog_agent", "policy_agent"]

SEED_DIR = Path(__file__).parent / "seed"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="COMMERCE_", env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    model: str = Field("gemini-2.5-flash", description="Gemini model id used by every LlmAgent.")
    bind_host: str = "127.0.0.1"
    public_base_url: str = Field(
        "http://127.0.0.1",
        description="Scheme and host other agents use to reach this machine. Ports are appended.",
    )
    coordinator_port: int = Field(8000, ge=1, le=65535)
    order_agent_port: int = Field(8001, ge=1, le=65535)
    catalog_agent_port: int = Field(8002, ge=1, le=65535)
    policy_agent_port: int = Field(8003, ge=1, le=65535)

    a2a_shared_secret: SecretStr | None = None
    request_timeout_s: float = Field(30.0, gt=0)
    startup_deadline_s: float = Field(20.0, gt=0)

    seed_path: Path = SEED_DIR / "demo_tenants.json"
    demo_now: AwareDatetime | None = Field(
        None, description="Fixed clock for demos and evals so seeded dates stay meaningful."
    )
    log_level: str = "INFO"

    def port_for(self, agent: AgentName) -> int:
        return {
            "coordinator": self.coordinator_port,
            "order_agent": self.order_agent_port,
            "catalog_agent": self.catalog_agent_port,
            "policy_agent": self.policy_agent_port,
        }[agent]

    def url_for(self, agent: AgentName) -> str:
        return f"{self.public_base_url.rstrip('/')}:{self.port_for(agent)}"

    def now(self) -> datetime:
        return self.demo_now or datetime.now(UTC)


def utcnow() -> datetime:
    return datetime.now(UTC)


# Structured logging

_tenant_id: ContextVar[str] = ContextVar("tenant_id", default="-")
_session_id: ContextVar[str] = ContextVar("session_id", default="-")
_agent: ContextVar[str] = ContextVar("agent", default="-")


@contextmanager
def log_context(
    *, tenant_id: str | None = None, session_id: str | None = None, agent: str | None = None
) -> Iterator[None]:
    """Attach tenant, session and agent to every log record emitted inside the block."""
    tokens = []
    for var, value in ((_tenant_id, tenant_id), (_session_id, session_id), (_agent, agent)):
        if value is not None:
            tokens.append((var, var.set(value)))
    try:
        yield
    finally:
        for var, token in reversed(tokens):
            var.reset(token)


class _ContextFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.tenant_id = _tenant_id.get()
        record.session_id = _session_id.get()
        record.agent = _agent.get()
        return True


class KeyValueFormatter(logging.Formatter):
    """Render ``ts level logger event tenant_id=.. session_id=.. agent=.. k=v``.

    Extra fields go in ``extra={"kv": {...}}`` on the logging call.
    """

    def format(self, record: logging.LogRecord) -> str:
        ts = datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds")
        fields: dict[str, Any] = {
            "tenant_id": getattr(record, "tenant_id", "-"),
            "session_id": getattr(record, "session_id", "-"),
            "agent": getattr(record, "agent", "-"),
        }
        fields.update(getattr(record, "kv", {}) or {})
        rendered = " ".join(f"{k}={_quote(v)}" for k, v in fields.items())
        line = f"{ts} {record.levelname} {record.name} {record.getMessage()} {rendered}"
        if record.exc_info:
            line = f"{line}\n{self.formatException(record.exc_info)}"
        return line


def _quote(value: Any) -> str:
    text = str(value)
    return f'"{text}"' if (" " in text or "=" in text or not text) else text


def configure_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(KeyValueFormatter())
    handler.addFilter(_ContextFilter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level.upper())
