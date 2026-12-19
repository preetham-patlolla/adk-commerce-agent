"""Tenant-scoped data access and per-session state.

Isolation is structural: every record lives under its tenant key, and no method
accepts an order, shopper or session id without a tenant id. A lookup with the
wrong tenant returns ``None`` exactly like a lookup for an id that does not
exist, so callers cannot probe other tenants for existence.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable, Iterable
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter

from .config import utcnow
from .contracts import (
    ConversationTurn,
    Order,
    Product,
    ShopperAccount,
    ShopperProfileSnapshot,
    TenantPolicyConfig,
    TenantSeed,
    TenantSessionState,
)

log = logging.getLogger(__name__)

Clock = Callable[[], datetime]

_PROTECTED_FIELDS = frozenset({"tenant_id", "session_id", "version", "created_at", "updated_at"})


class UnknownTenantError(LookupError):
    """Raised when a tenant id is not configured."""


class UnknownSessionError(LookupError):
    """Raised when no session exists for a (tenant_id, session_id) pair."""


class SessionBindingError(RuntimeError):
    """Raised when a session that is bound to one shopper is asked to switch to another."""


class ConcurrentUpdateError(RuntimeError):
    """Raised when a session update was computed from a stale version."""


class TenantDirectory:
    """Per-tenant policies, shoppers, catalog and orders.

    Orders are the only records that change (cancel, refund, promo), and they
    are replaced whole through ``replace_order``.
    """

    def __init__(self, seeds: Iterable[TenantSeed]) -> None:
        self._policies: dict[str, TenantPolicyConfig] = {}
        self._shoppers: dict[str, dict[str, ShopperAccount]] = {}
        self._orders: dict[str, dict[str, Order]] = {}
        self._products: dict[str, dict[str, Product]] = {}
        for seed in seeds:
            tenant = seed.policy.tenant_id
            if tenant in self._policies:
                raise ValueError(f"duplicate tenant {tenant!r}")
            self._policies[tenant] = seed.policy
            self._shoppers[tenant] = {s.shopper_id: s for s in seed.shoppers}
            self._orders[tenant] = {o.order_id: o for o in seed.orders}
            self._products[tenant] = {p.product_id: p for p in seed.products}

    @classmethod
    def from_json(cls, path: Path) -> TenantDirectory:
        raw: list[dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))
        seeds = TypeAdapter(list[TenantSeed]).validate_python(raw)
        return cls(seeds)

    @property
    def tenant_ids(self) -> frozenset[str]:
        return frozenset(self._policies)

    def has_tenant(self, tenant_id: str) -> bool:
        return tenant_id in self._policies

    def policy(self, tenant_id: str) -> TenantPolicyConfig:
        try:
            return self._policies[tenant_id]
        except KeyError:
            raise UnknownTenantError(tenant_id) from None

    def shopper(self, tenant_id: str, shopper_id: str) -> ShopperAccount | None:
        return self._shoppers.get(tenant_id, {}).get(shopper_id)

    def shopper_by_email(self, tenant_id: str, email: str) -> ShopperAccount | None:
        wanted = email.strip().lower()
        return next(
            (s for s in self._shoppers.get(tenant_id, {}).values() if s.email == wanted), None
        )

    def order(self, tenant_id: str, order_id: str) -> Order | None:
        return self._orders.get(tenant_id, {}).get(order_id)

    def orders_for(self, tenant_id: str, shopper_id: str) -> list[Order]:
        orders = [o for o in self._orders.get(tenant_id, {}).values() if o.shopper_id == shopper_id]
        return sorted(orders, key=lambda o: o.placed_at, reverse=True)

    def replace_order(self, order: Order) -> None:
        tenant_orders = self._orders.get(order.tenant_id)
        if tenant_orders is None or order.order_id not in tenant_orders:
            raise UnknownTenantError(f"{order.tenant_id}/{order.order_id}")
        if tenant_orders[order.order_id].shopper_id != order.shopper_id:
            raise SessionBindingError("an order cannot change owner")
        tenant_orders[order.order_id] = order

    def products(self, tenant_id: str) -> list[Product]:
        return list(self._products.get(tenant_id, {}).values())

    def product(self, tenant_id: str, product_id: str) -> Product | None:
        return self._products.get(tenant_id, {}).get(product_id)

    def profile_snapshot(
        self, tenant_id: str, shopper_id: str, now: datetime
    ) -> ShopperProfileSnapshot | None:
        account = self.shopper(tenant_id, shopper_id)
        if account is None:
            return None
        return ShopperProfileSnapshot(
            tenant_id=tenant_id,
            shopper_id=shopper_id,
            loyalty_tier=account.loyalty_tier,
            recent_orders=tuple(o.summary() for o in self.orders_for(tenant_id, shopper_id)[:50]),
            preferences=account.preferences,
            captured_at=now,
        )


class TenantSessionStore:
    """In-memory session state keyed by ``(tenant_id, session_id)``.

    Reads return deep copies, so nothing outside the store can mutate stored
    state. Writes go through ``update``, which revalidates the whole model and
    rejects stale versions. ``lock`` gives callers a per-session asyncio lock
    to hold across a guard check and the write that follows it.
    """

    def __init__(self, directory: TenantDirectory, clock: Clock = utcnow, max_turns: int = 20):
        self._directory = directory
        self._clock = clock
        self._max_turns = max_turns
        self._sessions: dict[tuple[str, str], TenantSessionState] = {}
        self._locks: dict[tuple[str, str], asyncio.Lock] = {}

    def lock(self, tenant_id: str, session_id: str) -> asyncio.Lock:
        return self._locks.setdefault((tenant_id, session_id), asyncio.Lock())

    def open(
        self,
        tenant_id: str,
        session_id: str,
        *,
        shopper_id: str | None = None,
        verified: bool = False,
    ) -> TenantSessionState:
        """Get or create a session.

        ``shopper_id`` and ``verified`` come from the trusted channel (for
        example an authenticated storefront login). An existing session bound
        to a different shopper is never rebound.
        """
        if not self._directory.has_tenant(tenant_id):
            raise UnknownTenantError(tenant_id)
        if shopper_id is not None and self._directory.shopper(tenant_id, shopper_id) is None:
            raise SessionBindingError("shopper does not belong to this tenant")
        key = (tenant_id, session_id)
        existing = self._sessions.get(key)
        if existing is not None:
            if shopper_id is not None and existing.shopper_id not in (None, shopper_id):
                raise SessionBindingError("session is bound to a different shopper")
            if shopper_id is not None and existing.shopper_id is None:
                return self.update(
                    tenant_id, session_id, existing.version,
                    shopper_id=shopper_id, identity_verified=verified,
                )
            return existing.model_copy(deep=True)
        now = self._clock()
        state = TenantSessionState(
            tenant_id=tenant_id,
            session_id=session_id,
            shopper_id=shopper_id,
            identity_verified=verified and shopper_id is not None,
            created_at=now,
            updated_at=now,
        )
        self._sessions[key] = state
        log.info("session.open", extra={"kv": {"tenant_id": tenant_id, "session_id": session_id}})
        return state.model_copy(deep=True)

    def get(self, tenant_id: str, session_id: str) -> TenantSessionState:
        state = self._sessions.get((tenant_id, session_id))
        if state is None:
            raise UnknownSessionError(f"{tenant_id}/{session_id}")
        return state.model_copy(deep=True)

    def find(self, tenant_id: str, session_id: str) -> TenantSessionState | None:
        state = self._sessions.get((tenant_id, session_id))
        return None if state is None else state.model_copy(deep=True)

    def update(
        self, tenant_id: str, session_id: str, expected_version: int, /, **changes: Any
    ) -> TenantSessionState:
        protected = _PROTECTED_FIELDS & changes.keys()
        if protected:
            raise ValueError(f"cannot change protected fields: {sorted(protected)}")
        current = self._sessions.get((tenant_id, session_id))
        if current is None:
            raise UnknownSessionError(f"{tenant_id}/{session_id}")
        if current.version != expected_version:
            raise ConcurrentUpdateError(
                f"expected version {expected_version}, found {current.version}"
            )
        if "shopper_id" in changes and current.shopper_id not in (None, changes["shopper_id"]):
            raise SessionBindingError("session is bound to a different shopper")
        data = current.model_dump()
        data.update(changes)
        data["version"] = current.version + 1
        data["updated_at"] = self._clock()
        new_state = TenantSessionState.model_validate(data)
        self._sessions[(tenant_id, session_id)] = new_state
        return new_state.model_copy(deep=True)

    def append_turn(self, tenant_id: str, session_id: str, turn: ConversationTurn) -> None:
        current = self.get(tenant_id, session_id)
        turns = [*current.turns, turn][-self._max_turns :]
        self.update(tenant_id, session_id, current.version, turns=turns)
