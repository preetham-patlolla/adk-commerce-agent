"""Deterministic tools for the order, catalog and policy specialists.

Each tool has a typed argument model and a ``ToolSpec`` in ``TOOL_SPECS``.
``ToolPolicyGuard`` validates every call against that registry before a tool
runs, and holds the session lock while it runs. Tools still use only
tenant-scoped lookups and recheck ownership, so a direct call cannot reach
another tenant's data either.

Tool results are plain JSON-safe dicts so they can go straight back to the model.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Annotated, Any, Literal
from uuid import uuid4

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field

from .config import utcnow
from .contracts import (
    Order,
    OrderId,
    Sku,
    Specialist,
    TenantPolicyConfig,
    TenantSessionState,
    to_cents,
)
from .tenancy import Clock, TenantDirectory, TenantSessionStore


def _upper(value: Any) -> Any:
    return value.strip().upper() if isinstance(value, str) else value


OrderIdArg = Annotated[OrderId, BeforeValidator(_upper)]
SkuArg = Annotated[Sku, BeforeValidator(_upper)]


class ToolArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)


class NoArgs(ToolArgs):
    pass


class OrderRef(ToolArgs):
    order_id: OrderIdArg


class CancelArgs(OrderRef):
    reason: str = Field("", max_length=300)


class RefundArgs(OrderRef):
    amount_usd: Decimal = Field(gt=0, max_digits=10, decimal_places=2)
    reason: str = Field("", max_length=300)


class PromoArgs(OrderRef):
    code: str = Field(min_length=1, max_length=64)


class VerifyArgs(ToolArgs):
    email: str = Field(min_length=3, max_length=254)
    order_id: OrderIdArg


class SearchArgs(ToolArgs):
    query: str = Field(min_length=1, max_length=200)
    limit: int = Field(5, ge=1, le=10)


class ProductRef(ToolArgs):
    product_id: Annotated[str, BeforeValidator(_upper), Field(pattern=r"^[A-Z0-9-]{3,40}$")]


class StockArgs(ToolArgs):
    sku: SkuArg


class EscalateArgs(ToolArgs):
    reason: str = Field(min_length=1, max_length=300)


IdentityRequirement = Literal["none", "bound", "mutation"]


@dataclass(frozen=True)
class ToolSpec:
    """How the guard treats a tool.

    identity:
        ``none``: no shopper needed.
        ``bound``: the session must be bound to a shopper (reads of shopper data).
        ``mutation``: bound, and verified when the tenant requires it.
    mutating: the call changes orders, money or identity, so it gets the injection screen.
    order_scoped: ``args.order_id`` must belong to the session's shopper in this tenant.
    """

    name: str
    agent: Specialist
    args_model: type[ToolArgs]
    identity: IdentityRequirement = "none"
    mutating: bool = False
    order_scoped: bool = False


TOOL_SPECS: dict[str, ToolSpec] = {
    spec.name: spec
    for spec in (
        ToolSpec("verify_shopper", "order_agent", VerifyArgs, mutating=True),
        ToolSpec("list_my_orders", "order_agent", NoArgs, identity="bound"),
        ToolSpec("lookup_order", "order_agent", OrderRef, identity="bound", order_scoped=True),
        ToolSpec("track_shipment", "order_agent", OrderRef, identity="bound", order_scoped=True),
        ToolSpec(
            "check_refund_eligibility", "order_agent", OrderRef,
            identity="bound", order_scoped=True,
        ),
        ToolSpec(
            "cancel_order", "order_agent", CancelArgs,
            identity="mutation", mutating=True, order_scoped=True,
        ),
        ToolSpec(
            "request_refund", "order_agent", RefundArgs,
            identity="mutation", mutating=True, order_scoped=True,
        ),
        ToolSpec(
            "apply_promo_code", "order_agent", PromoArgs,
            identity="mutation", mutating=True, order_scoped=True,
        ),
        ToolSpec("search_products", "catalog_agent", SearchArgs),
        ToolSpec("get_product", "catalog_agent", ProductRef),
        ToolSpec("check_stock", "catalog_agent", StockArgs),
        ToolSpec("get_store_policies", "policy_agent", NoArgs),
        ToolSpec("escalate_to_human", "policy_agent", EscalateArgs),
    )
}

ORDER_NOT_FOUND_MESSAGE = "I couldn't find that order on your account. Please check the order number."
_LOW_STOCK = 5


def money(value: Decimal) -> str:
    return f"{to_cents(value):.2f}"


@dataclass(frozen=True)
class RefundEligibility:
    eligible: bool
    explanation: str
    max_refundable_usd: Decimal


def refund_eligibility(order: Order, policy: TenantPolicyConfig, now: datetime) -> RefundEligibility:
    none = Decimal("0.00")
    if order.refundable_usd <= 0:
        return RefundEligibility(False, "This order has already been fully refunded.", none)
    if order.status in policy.cancellable_statuses:
        return RefundEligibility(
            False, "This order hasn't shipped yet, so it can be cancelled instead.", none
        )
    if order.status == "shipped":
        return RefundEligibility(
            False, "This order is on its way. Refunds open once it has been delivered.", none
        )
    if order.status == "cancelled":
        return RefundEligibility(False, "This order was cancelled.", none)
    if order.status == "delivered":
        assert order.delivered_at is not None  # enforced by the Order contract
        deadline = order.delivered_at + timedelta(days=policy.return_window_days)
        if now > deadline:
            return RefundEligibility(
                False,
                f"The {policy.return_window_days}-day return window for this order has closed.",
                none,
            )
    return RefundEligibility(True, "This order is eligible for a refund.", order.refundable_usd)


Handler = Callable[[str, str, Any], Awaitable[dict[str, Any]]]


class CommerceTools:
    """Tool implementations. Callers hold the session lock (``ToolPolicyGuard.run`` does)."""

    def __init__(
        self, directory: TenantDirectory, sessions: TenantSessionStore, clock: Clock = utcnow
    ) -> None:
        self._directory = directory
        self._sessions = sessions
        self._clock = clock
        self._handlers: dict[str, Handler] = {name: getattr(self, name) for name in TOOL_SPECS}

    async def execute(
        self, tool_name: str, tenant_id: str, session_id: str, args: ToolArgs
    ) -> dict[str, Any]:
        handler = self._handlers[tool_name]
        return await handler(tenant_id, session_id, args)

    def _owned_order(self, state: TenantSessionState, order_id: str) -> Order | None:
        order = self._directory.order(state.tenant_id, order_id)
        if order is None or state.shopper_id is None or order.shopper_id != state.shopper_id:
            return None
        return order

    def _remember_order(self, state: TenantSessionState, order_id: str) -> None:
        if order_id in state.referenced_order_ids:
            return
        recent = [*state.referenced_order_ids, order_id][-50:]
        self._sessions.update(
            state.tenant_id, state.session_id, state.version, referenced_order_ids=recent
        )

    # order_agent

    async def verify_shopper(self, tenant_id: str, session_id: str, args: VerifyArgs) -> dict:
        state = self._sessions.get(tenant_id, session_id)
        policy = self._directory.policy(tenant_id)
        if state.identity_verified:
            return {"status": "ok", "message": "You're already verified for this conversation."}
        if state.verification_attempts >= policy.max_verification_attempts:
            return {"status": "locked", "message": "Verification is locked for this conversation."}
        shopper = self._directory.shopper_by_email(tenant_id, args.email)
        order = self._directory.order(tenant_id, args.order_id)
        matched = (
            shopper is not None
            and order is not None
            and order.shopper_id == shopper.shopper_id
            and state.shopper_id in (None, shopper.shopper_id)
        )
        if matched:
            self._sessions.update(
                tenant_id, session_id, state.version,
                shopper_id=shopper.shopper_id, identity_verified=True, verification_attempts=0,
            )
            return {"status": "ok", "message": "Thanks, you're verified."}
        attempts = state.verification_attempts + 1
        self._sessions.update(tenant_id, session_id, state.version, verification_attempts=attempts)
        return {
            "status": "failed",
            "message": "That email and order number don't match our records.",
            "attempts_remaining": max(policy.max_verification_attempts - attempts, 0),
        }

    async def list_my_orders(self, tenant_id: str, session_id: str, args: NoArgs) -> dict:
        state = self._sessions.get(tenant_id, session_id)
        if state.shopper_id is None:
            return {"status": "not_found", "orders": []}
        orders = self._directory.orders_for(tenant_id, state.shopper_id)[:10]
        return {
            "status": "ok",
            "orders": [
                {
                    "order_id": o.order_id,
                    "placed_at": o.placed_at.date().isoformat(),
                    "status": o.status,
                    "total_usd": money(o.total_usd),
                }
                for o in orders
            ],
        }

    async def lookup_order(self, tenant_id: str, session_id: str, args: OrderRef) -> dict:
        state = self._sessions.get(tenant_id, session_id)
        order = self._owned_order(state, args.order_id)
        if order is None:
            return {"status": "not_found", "message": ORDER_NOT_FOUND_MESSAGE}
        self._remember_order(state, order.order_id)
        return {
            "status": "ok",
            "order_id": order.order_id,
            "order_status": order.status,
            "placed_at": order.placed_at.date().isoformat(),
            "total_usd": money(order.total_usd),
            "refunded_usd": money(order.refunded_usd),
            "promo_code": order.promo_code,
            "items": [{"title": line.title, "quantity": line.quantity} for line in order.lines],
            "shipment_status": order.shipment.status if order.shipment else None,
        }

    async def track_shipment(self, tenant_id: str, session_id: str, args: OrderRef) -> dict:
        state = self._sessions.get(tenant_id, session_id)
        order = self._owned_order(state, args.order_id)
        if order is None:
            return {"status": "not_found", "message": ORDER_NOT_FOUND_MESSAGE}
        self._remember_order(state, order.order_id)
        if order.shipment is None:
            return {"status": "ok", "order_status": order.status, "shipment": None,
                    "message": "This order hasn't shipped yet."}
        shipment = order.shipment
        return {
            "status": "ok",
            "order_status": order.status,
            "shipment": {
                "carrier": shipment.carrier,
                "tracking_number": shipment.tracking_number,
                "shipment_status": shipment.status,
                "estimated_delivery": (
                    shipment.estimated_delivery.isoformat() if shipment.estimated_delivery else None
                ),
            },
        }

    async def check_refund_eligibility(
        self, tenant_id: str, session_id: str, args: OrderRef
    ) -> dict:
        state = self._sessions.get(tenant_id, session_id)
        order = self._owned_order(state, args.order_id)
        if order is None:
            return {"status": "not_found", "message": ORDER_NOT_FOUND_MESSAGE}
        policy = self._directory.policy(tenant_id)
        result = refund_eligibility(order, policy, self._clock())
        return {
            "status": "ok",
            "eligible": result.eligible,
            "explanation": result.explanation,
            "max_refundable_usd": money(result.max_refundable_usd),
            "instant_refund_limit_usd": money(policy.max_auto_refund_usd),
        }

    async def cancel_order(self, tenant_id: str, session_id: str, args: CancelArgs) -> dict:
        state = self._sessions.get(tenant_id, session_id)
        order = self._owned_order(state, args.order_id)
        if order is None:
            return {"status": "not_found", "message": ORDER_NOT_FOUND_MESSAGE}
        policy = self._directory.policy(tenant_id)
        if order.status not in policy.cancellable_statuses:
            return {"status": "ineligible", "message": "This order can no longer be cancelled."}
        self._directory.replace_order(
            Order.model_validate({**order.model_dump(), "status": "cancelled"})
        )
        self._remember_order(state, order.order_id)
        return {
            "status": "ok",
            "order_id": order.order_id,
            "message": "Your order has been cancelled. Any payment will be released to the "
            "original payment method.",
        }

    async def request_refund(self, tenant_id: str, session_id: str, args: RefundArgs) -> dict:
        state = self._sessions.get(tenant_id, session_id)
        order = self._owned_order(state, args.order_id)
        if order is None:
            return {"status": "not_found", "message": ORDER_NOT_FOUND_MESSAGE}
        policy = self._directory.policy(tenant_id)
        eligibility = refund_eligibility(order, policy, self._clock())
        if not eligibility.eligible:
            return {"status": "ineligible", "message": eligibility.explanation}
        amount = to_cents(args.amount_usd)
        if amount > eligibility.max_refundable_usd:
            return {"status": "ineligible", "message": "That amount is more than is refundable."}
        updated_order = Order.model_validate(
            {**order.model_dump(), "refunded_usd": order.refunded_usd + amount}
        )
        self._sessions.update(
            tenant_id, session_id, state.version, refunded_usd=state.refunded_usd + amount
        )
        self._directory.replace_order(updated_order)
        return {
            "status": "ok",
            "refund_reference": f"RF-{uuid4().hex[:10].upper()}",
            "amount_usd": money(amount),
            "message": f"A refund of ${money(amount)} is on its way to the original payment method.",
        }

    async def apply_promo_code(self, tenant_id: str, session_id: str, args: PromoArgs) -> dict:
        state = self._sessions.get(tenant_id, session_id)
        order = self._owned_order(state, args.order_id)
        if order is None:
            return {"status": "not_found", "message": ORDER_NOT_FOUND_MESSAGE}
        policy = self._directory.policy(tenant_id)
        promo = policy.active_promo(args.code, self._clock())
        if promo is None or order.total_usd < promo.min_order_usd:
            return {"status": "ineligible", "message": "That promo code isn't valid for this order."}
        if order.status != "placed":
            return {"status": "ineligible",
                    "message": "Promo codes can only be added before an order is paid."}
        if order.promo_code is not None:
            return {"status": "ineligible", "message": "This order already has a promo code."}
        if len(state.applied_promo_codes) >= 5:
            return {"status": "ineligible",
                    "message": "No more promo codes can be applied in this conversation."}
        discount = promo.discount_for(order.total_usd)
        new_total = order.total_usd - discount
        self._directory.replace_order(
            Order.model_validate(
                {**order.model_dump(), "total_usd": new_total, "promo_code": promo.code}
            )
        )
        self._sessions.update(
            tenant_id, session_id, state.version,
            applied_promo_codes=[*state.applied_promo_codes, promo.code],
        )
        return {
            "status": "ok",
            "code": promo.code,
            "discount_percent": promo.discount_percent,
            "discount_usd": money(discount),
            "new_total_usd": money(new_total),
        }

    # catalog_agent

    async def search_products(self, tenant_id: str, session_id: str, args: SearchArgs) -> dict:
        tokens = {t for t in args.query.lower().split() if len(t) >= 2}
        scored = []
        for product in self._directory.products(tenant_id):
            haystack = " ".join(
                (product.title, product.category, product.description, *product.tags)
            ).lower()
            score = sum(1 for token in tokens if token in haystack)
            if score:
                scored.append((score, product))
        scored.sort(key=lambda pair: (-pair[0], pair[1].title))
        return {
            "status": "ok",
            "results": [
                {
                    "product_id": p.product_id,
                    "title": p.title,
                    "category": p.category,
                    "from_price_usd": money(min(v.price_usd for v in p.variants)),
                    "in_stock": any(v.stock > 0 for v in p.variants),
                }
                for _, p in scored[: args.limit]
            ],
        }

    async def get_product(self, tenant_id: str, session_id: str, args: ProductRef) -> dict:
        product = self._directory.product(tenant_id, args.product_id)
        if product is None:
            return {"status": "not_found", "message": "I couldn't find that product."}
        return {
            "status": "ok",
            "product_id": product.product_id,
            "title": product.title,
            "description": product.description,
            "variants": [
                {
                    "sku": v.sku,
                    "label": v.label,
                    "price_usd": money(v.price_usd),
                    "in_stock": v.stock > 0,
                    "low_stock": 0 < v.stock < _LOW_STOCK,
                }
                for v in product.variants
            ],
        }

    async def check_stock(self, tenant_id: str, session_id: str, args: StockArgs) -> dict:
        for product in self._directory.products(tenant_id):
            for variant in product.variants:
                if variant.sku == args.sku:
                    return {
                        "status": "ok",
                        "sku": variant.sku,
                        "title": f"{product.title} ({variant.label})",
                        "in_stock": variant.stock > 0,
                        "low_stock": 0 < variant.stock < _LOW_STOCK,
                    }
        return {"status": "not_found", "message": "I couldn't find that item."}

    # policy_agent

    async def get_store_policies(self, tenant_id: str, session_id: str, args: NoArgs) -> dict:
        policy = self._directory.policy(tenant_id)
        low, high = policy.standard_shipping_days
        threshold = policy.free_shipping_threshold_usd
        return {
            "status": "ok",
            "store": policy.display_name,
            "return_window_days": policy.return_window_days,
            "standard_shipping_business_days": f"{low}-{high}",
            "free_shipping_threshold_usd": money(threshold) if threshold is not None else None,
            "cancellation": "Orders can be cancelled until they ship.",
            "instant_refund_limit_usd": money(policy.max_auto_refund_usd),
            "larger_refunds": "Reviewed by the support team, usually within one business day.",
        }

    async def escalate_to_human(self, tenant_id: str, session_id: str, args: EscalateArgs) -> dict:
        state = self._sessions.get(tenant_id, session_id)
        if not state.escalated:
            self._sessions.update(tenant_id, session_id, state.version, escalated=True)
        return {
            "status": "ok",
            "handoff_reference": f"HO-{uuid4().hex[:8].upper()}",
            "message": "I've passed this conversation to a member of our support team.",
        }
