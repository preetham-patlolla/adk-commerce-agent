"""Shared offline fixtures: a frozen clock, a fresh seeded directory per test, and helpers."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import TypeAdapter

from commerce_agent_mas.config import SEED_DIR
from commerce_agent_mas.contracts import TenantSeed, ToolCallRequest
from commerce_agent_mas.guard import ToolPolicyGuard
from commerce_agent_mas.tenancy import TenantDirectory, TenantSessionStore
from commerce_agent_mas.tools import CommerceTools

NOW = datetime(2026, 12, 15, 12, 0, tzinfo=UTC)
RIDGELINE = "ridgeline-outfitters"
LUMEN = "lumen-home"
AVA_SESSION = "sess-ava-0001"


def load_seed_dicts() -> list[dict[str, Any]]:
    return json.loads((SEED_DIR / "demo_tenants.json").read_text(encoding="utf-8"))


class Stack:
    """The guard, tools and stores wired together over one directory."""

    def __init__(self, directory: TenantDirectory) -> None:
        clock = lambda: NOW  # noqa: E731
        self.directory = directory
        self.sessions = TenantSessionStore(directory, clock=clock)
        self.tools = CommerceTools(directory, self.sessions, clock=clock)
        self.guard = ToolPolicyGuard(directory, self.sessions, self.tools, clock=clock)

    def request(
        self,
        tool_name: str,
        args: dict[str, Any] | None = None,
        *,
        tenant_id: str = RIDGELINE,
        session_id: str = AVA_SESSION,
        text: str = "",
    ) -> ToolCallRequest:
        return ToolCallRequest(
            tool_name=tool_name,
            args=args or {},
            tenant_id=tenant_id,
            session_id=session_id,
            latest_shopper_text=text,
        )


@pytest.fixture
def stack() -> Stack:
    """Seeded stack with Ava signed in and verified on Ridgeline."""
    s = Stack(TenantDirectory.from_json(SEED_DIR / "demo_tenants.json"))
    s.sessions.open(RIDGELINE, AVA_SESSION, shopper_id="rs-1001", verified=True)
    return s


@pytest.fixture
def make_stack() -> Callable[..., Stack]:
    """Build a stack after overriding Ridgeline policy fields, for policy-specific tests."""

    def build(**policy_overrides: Any) -> Stack:
        raw = load_seed_dicts()
        raw[0]["policy"].update(policy_overrides)
        seeds = TypeAdapter(list[TenantSeed]).validate_python(raw)
        s = Stack(TenantDirectory(seeds))
        s.sessions.open(RIDGELINE, AVA_SESSION, shopper_id="rs-1001", verified=True)
        return s

    return build
