"""Pydantic data contracts shared by every agent, the guard and the stores.

Read-only records are frozen and use tuples so they stay immutable all the way
down. ``TenantSessionState`` is the only mutable model, and only
``TenantSessionStore`` writes it.
"""

from __future__ import annotations

import unicodedata
from datetime import date, datetime
from decimal import ROUND_HALF_UP, Decimal
from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

TenantId = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9_-]{2,62}$")]
SessionId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]{8,128}$")]
ShopperId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]{1,64}$")]
OrderId = Annotated[str, StringConstraints(pattern=r"^[A-Z0-9-]{4,40}$")]
Sku = Annotated[str, StringConstraints(pattern=r"^[A-Z0-9-]{3,40}$")]
UsdAmount = Annotated[Decimal, Field(ge=0, max_digits=10, decimal_places=2)]
OrderStatus = Literal["placed", "paid", "shipped", "delivered", "cancelled", "returned"]
Specialist = Literal["order_agent", "catalog_agent", "policy_agent"]

CENT = Decimal("0.01")


def to_cents(value: Decimal) -> Decimal:
    return value.quantize(CENT, rounding=ROUND_HALF_UP)


def normalize_code(raw: str) -> str:
    """NFKC-fold, drop zero-width and other format characters, strip, uppercase."""
    text = unicodedata.normalize("NFKC", raw)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Cf")
    return text.strip().upper()


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


# Shopper profile


class LoyaltyTier(StrEnum):
    NONE = "none"
    SILVER = "silver"
    GOLD = "gold"
    PLATINUM = "platinum"


class OrderSummary(_Frozen):
    order_id: OrderId
    placed_at: AwareDatetime
    status: OrderStatus
    total_usd: UsdAmount


class ShopperPreferences(_Frozen):
    language: str = Field("en", pattern=r"^[a-z]{2}(-[A-Z]{2})?$")
    contact_channel: Literal["email", "sms", "none"] = "email"
    marketing_opt_in: bool = False


class ShopperProfileSnapshot(_Frozen):
    """Read-only view of a shopper, built once per session from the tenant directory."""

    tenant_id: TenantId
    shopper_id: ShopperId
    loyalty_tier: LoyaltyTier = LoyaltyTier.NONE
    recent_orders: tuple[OrderSummary, ...] = Field(default=(), max_length=50)
    preferences: ShopperPreferences = Field(default_factory=ShopperPreferences)
    captured_at: AwareDatetime


# Session state


class ConversationTurn(_Frozen):
    role: Literal["shopper", "agent"]
    text: str = Field(max_length=4000)
    agent: Literal["coordinator", "order_agent", "catalog_agent", "policy_agent"] | None = None
    at: AwareDatetime


class TenantSessionState(BaseModel):
    """Mutable per-session state, keyed by ``(tenant_id, session_id)``."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    tenant_id: TenantId = Field(frozen=True)
    session_id: SessionId = Field(frozen=True)
    shopper_id: ShopperId | None = None
    identity_verified: bool = False
    verification_attempts: int = Field(0, ge=0)
    active_intent: Literal["order", "catalog", "policy", "other"] | None = None
    last_specialist: Specialist | None = None
    referenced_order_ids: list[OrderId] = Field(default_factory=list, max_length=50)
    applied_promo_codes: list[str] = Field(default_factory=list, max_length=5)
    refunded_usd: UsdAmount = Decimal("0.00")
    escalated: bool = False
    turns: list[ConversationTurn] = Field(default_factory=list)
    version: int = Field(0, ge=0)
    created_at: AwareDatetime
    updated_at: AwareDatetime

    @property
    def key(self) -> tuple[str, str]:
        return (self.tenant_id, self.session_id)

    @property
    def latest_shopper_text(self) -> str:
        return next((t.text for t in reversed(self.turns) if t.role == "shopper"), "")

    @model_validator(mode="after")
    def _verified_needs_shopper(self) -> TenantSessionState:
        if self.identity_verified and self.shopper_id is None:
            raise ValueError("identity_verified requires shopper_id")
        return self


# Tenant policy


class PromoCode(_Frozen):
    code: str
    discount_percent: int = Field(ge=1, le=50)
    expires_at: AwareDatetime | None = None
    min_order_usd: UsdAmount = Decimal("0.00")

    @field_validator("code")
    @classmethod
    def _normalize(cls, value: str) -> str:
        value = normalize_code(value)
        if not (3 <= len(value) <= 32 and value.isascii() and value.isalnum()):
            raise ValueError("promo code must be 3 to 32 ASCII letters or digits")
        return value

    def is_active(self, now: datetime) -> bool:
        return self.expires_at is None or self.expires_at > now

    def discount_for(self, order_total: Decimal) -> Decimal:
        return to_cents(order_total * Decimal(self.discount_percent) / Decimal(100))


class TenantPolicyConfig(_Frozen):
    """Per-tenant rules. The guard enforces them and policy_agent answers from them."""

    tenant_id: TenantId
    display_name: str = Field(min_length=1, max_length=80)
    max_auto_refund_usd: UsdAmount = Decimal("50.00")
    max_session_refund_usd: UsdAmount = Decimal("150.00")
    promo_registry: tuple[PromoCode, ...] = ()
    return_window_days: int = Field(30, ge=0, le=365)
    free_shipping_threshold_usd: UsdAmount | None = None
    standard_shipping_days: tuple[int, int] = (3, 7)
    cancellable_statuses: frozenset[OrderStatus] = frozenset({"placed", "paid"})
    require_verified_identity_for_mutations: bool = True
    escalate_on_injection: bool = True
    max_verification_attempts: int = Field(3, ge=1, le=10)
    allowed_tools: frozenset[str] | None = None

    @model_validator(mode="after")
    def _consistent(self) -> TenantPolicyConfig:
        if self.max_session_refund_usd < self.max_auto_refund_usd:
            raise ValueError("max_session_refund_usd must be >= max_auto_refund_usd")
        codes = [p.code for p in self.promo_registry]
        if len(codes) != len(set(codes)):
            raise ValueError("duplicate promo codes in registry")
        low, high = self.standard_shipping_days
        if not 0 < low <= high:
            raise ValueError("standard_shipping_days must be (low, high) with 0 < low <= high")
        return self

    def active_promo(self, raw_code: str, now: datetime) -> PromoCode | None:
        code = normalize_code(raw_code)
        return next(
            (p for p in self.promo_registry if p.code == code and p.is_active(now)), None
        )


# Tenant records (orders, catalog, shoppers)


class OrderLine(_Frozen):
    sku: Sku
    title: str = Field(max_length=120)
    quantity: int = Field(ge=1, le=100)
    unit_price_usd: UsdAmount


class Shipment(_Frozen):
    carrier: str = Field(max_length=40)
    tracking_number: str = Field(max_length=64)
    status: Literal["label_created", "in_transit", "out_for_delivery", "delivered"]
    estimated_delivery: date | None = None


class Order(_Frozen):
    tenant_id: TenantId
    order_id: OrderId
    shopper_id: ShopperId
    placed_at: AwareDatetime
    status: OrderStatus
    lines: tuple[OrderLine, ...] = Field(min_length=1)
    total_usd: UsdAmount
    refunded_usd: UsdAmount = Decimal("0.00")
    promo_code: str | None = None
    shipment: Shipment | None = None
    delivered_at: AwareDatetime | None = None

    @model_validator(mode="after")
    def _consistent(self) -> Order:
        if self.refunded_usd > self.total_usd:
            raise ValueError("refunded_usd cannot exceed total_usd")
        if self.status == "delivered" and self.delivered_at is None:
            raise ValueError("delivered orders need delivered_at")
        return self

    @property
    def refundable_usd(self) -> Decimal:
        return self.total_usd - self.refunded_usd

    def summary(self) -> OrderSummary:
        return OrderSummary(
            order_id=self.order_id,
            placed_at=self.placed_at,
            status=self.status,
            total_usd=self.total_usd,
        )


class Variant(_Frozen):
    sku: Sku
    label: str = Field(max_length=60)
    price_usd: UsdAmount
    stock: int = Field(ge=0)


class Product(_Frozen):
    tenant_id: TenantId
    product_id: str = Field(pattern=r"^[A-Z0-9-]{3,40}$")
    title: str = Field(max_length=120)
    description: str = Field(max_length=1000)
    category: str = Field(max_length=40)
    tags: tuple[str, ...] = ()
    variants: tuple[Variant, ...] = Field(min_length=1)


class ShopperAccount(_Frozen):
    tenant_id: TenantId
    shopper_id: ShopperId
    email: str = Field(pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$", max_length=254)
    loyalty_tier: LoyaltyTier = LoyaltyTier.NONE
    preferences: ShopperPreferences = Field(default_factory=ShopperPreferences)

    @field_validator("email")
    @classmethod
    def _lower(cls, value: str) -> str:
        return value.strip().lower()


class TenantSeed(_Frozen):
    """Everything one tenant owns. Every record must carry the same tenant_id."""

    policy: TenantPolicyConfig
    shoppers: tuple[ShopperAccount, ...] = ()
    orders: tuple[Order, ...] = ()
    products: tuple[Product, ...] = ()

    @model_validator(mode="after")
    def _single_tenant(self) -> TenantSeed:
        tenant = self.policy.tenant_id
        for record in (*self.shoppers, *self.orders, *self.products):
            if record.tenant_id != tenant:
                raise ValueError(f"record tenant {record.tenant_id!r} does not match {tenant!r}")
        shopper_ids = {s.shopper_id for s in self.shoppers}
        for order in self.orders:
            if order.shopper_id not in shopper_ids:
                raise ValueError(f"order {order.order_id} references unknown shopper")
        for label, ids in (
            ("shopper", [s.shopper_id for s in self.shoppers]),
            ("order", [o.order_id for o in self.orders]),
            ("product", [p.product_id for p in self.products]),
            ("sku", [v.sku for p in self.products for v in p.variants]),
            ("email", [s.email for s in self.shoppers]),
        ):
            if len(ids) != len(set(ids)):
                raise ValueError(f"duplicate {label} in tenant {tenant!r}")
        return self


# A2A wire contract


class TurnContext(_Frozen):
    """Trusted per-turn context sent in A2A ``Message.metadata``, never in prompt text.

    The coordinator builds it from its own session; specialists reject any
    message that does not carry a valid one.
    """

    model_config = ConfigDict(frozen=True, extra="ignore")

    tenant_id: TenantId
    session_id: SessionId
    shopper_id: ShopperId | None = None
    identity_verified: bool = False
    shopper_text: str = Field("", max_length=4000)


# Guard


class ToolCallRequest(_Frozen):
    """Guard input. tenant_id and session_id come from trusted context, never from the model."""

    tool_name: str = Field(min_length=1, max_length=64)
    args: dict[str, Any] = Field(default_factory=dict)
    tenant_id: TenantId
    session_id: SessionId
    latest_shopper_text: str = Field("", max_length=4000)


class GuardDecision(StrEnum):
    ALLOW = "allow"
    DENY = "deny"
    ESCALATE = "escalate"


class GuardReason(StrEnum):
    OK = "ok"
    TOOL_NOT_ALLOWED = "tool_not_allowed"
    INVALID_ARGUMENTS = "invalid_arguments"
    TENANT_MISMATCH = "tenant_mismatch"
    ORDER_NOT_FOUND = "order_not_found"
    ORDER_NOT_OWNED = "order_not_owned"
    ORDER_NOT_CANCELLABLE = "order_not_cancellable"
    IDENTITY_NOT_VERIFIED = "identity_not_verified"
    REFUND_EXCEEDS_ORDER_TOTAL = "refund_exceeds_order_total"
    REFUND_OVER_AUTO_LIMIT = "refund_over_auto_limit"
    REFUND_OVER_SESSION_CAP = "refund_over_session_cap"
    PROMO_NOT_ACTIVE = "promo_not_active"
    INJECTION_SUSPECTED = "injection_suspected"


class ToolGuardResult(_Frozen):
    decision: GuardDecision
    reason: GuardReason
    tool_name: str
    tenant_id: TenantId
    session_id: SessionId
    shopper_message: str = Field(max_length=500)
    escalate_to_human: bool = False
    normalized_args: dict[str, Any] | None = None
    evaluated_at: AwareDatetime

    @property
    def allowed(self) -> bool:
        return self.decision is GuardDecision.ALLOW

    @model_validator(mode="after")
    def _consistent(self) -> ToolGuardResult:
        if self.allowed != (self.reason is GuardReason.OK):
            raise ValueError("ALLOW must pair with reason OK, and only ALLOW may use OK")
        if self.escalate_to_human != (self.decision is GuardDecision.ESCALATE):
            raise ValueError("escalate_to_human must be set exactly when decision is ESCALATE")
        if self.normalized_args is not None and not self.allowed:
            raise ValueError("normalized_args are only attached to ALLOW results")
        return self

    def to_tool_response(self) -> dict[str, Any]:
        """Structured refusal handed back to the model in place of the tool result."""
        return {
            "status": self.decision.value,
            "reason": self.reason.value,
            "message": self.shopper_message,
            "escalate_to_human": self.escalate_to_human,
        }
