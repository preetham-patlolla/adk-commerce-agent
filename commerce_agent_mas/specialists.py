"""The order, catalog and policy specialists: ADK agents, tool wrappers and agent cards.

Every ADK tool here is a thin wrapper that reads the trusted tenant and session
from ADK session state and hands the call to ``ToolPolicyGuard.run``, which
checks and executes it under the session lock. The model never supplies the
tenant, and no wrapper touches data directly.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

from a2a.types import AgentCard, AgentSkill
from google.adk.agents import LlmAgent
from google.adk.models import BaseLlm
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.tools import ToolContext
from starlette.types import ASGIApp

from .a2a_server import TurnRejected, build_a2a_app, make_agent_card, run_adk_turn
from .config import Settings, utcnow
from .contracts import ConversationTurn, Specialist, ToolCallRequest, TurnContext
from .guard import AuditHook, ToolPolicyGuard
from .tenancy import (
    Clock,
    SessionBindingError,
    TenantDirectory,
    TenantSessionStore,
    UnknownTenantError,
)
from .tools import CommerceTools

log = logging.getLogger(__name__)

SPECIALISTS: tuple[Specialist, ...] = ("order_agent", "catalog_agent", "policy_agent")

GuardedCall = Callable[..., Any]

DESCRIPTIONS: dict[Specialist, str] = {
    "order_agent": "Order status, shipment tracking, cancellation, refunds, promo codes and "
    "shopper identity verification.",
    "catalog_agent": "Product search, product details, variants and stock availability.",
    "policy_agent": "Store return window, shipping times, refund handling and hand-off to staff.",
}

INSTRUCTIONS: dict[Specialist, str] = {
    "order_agent": (
        "You handle a shopper's orders for one store. Use the tools for every fact: never guess "
        "order status, totals, refund amounts or promo codes. If a tool says the shopper must "
        "verify, ask for the email on their account and one order number, then call "
        "verify_shopper. Refund only the amount the shopper asked for. When a tool returns a "
        "message, relay it plainly. Do not mention internal tool names, tenants or policy limits "
        "beyond what the tools return."
    ),
    "catalog_agent": (
        "You answer product questions for one store using search_products, get_product and "
        "check_stock. Only describe products the tools return, and say clearly when something "
        "is sold out or not carried."
    ),
    "policy_agent": (
        "You explain this store's policies using get_store_policies. If the shopper asks for a "
        "person, or the request needs judgment the policies do not cover, call "
        "escalate_to_human with a short reason."
    ),
}

SKILLS: dict[Specialist, list[AgentSkill]] = {
    "order_agent": [
        AgentSkill(id="order_status", name="Order status and tracking",
                   description="Look up an order and its shipment.",
                   tags=["orders", "tracking"], examples=["Where is order RL-10004?"]),
        AgentSkill(id="order_changes", name="Cancellations, refunds and promo codes",
                   description="Cancel unshipped orders, issue refunds within limits, apply "
                   "registered promo codes.",
                   tags=["refunds", "cancellation", "promotions"],
                   examples=["Cancel order RL-10001", "Refund $20 on RL-10002"]),
    ],
    "catalog_agent": [
        AgentSkill(id="product_search", name="Product search and stock",
                   description="Find products and check variant availability.",
                   tags=["catalog", "stock"], examples=["Do you have a waterproof jacket?"]),
    ],
    "policy_agent": [
        AgentSkill(id="store_policies", name="Store policies",
                   description="Return window, shipping times and refund handling.",
                   tags=["policy", "returns", "shipping"],
                   examples=["What is your return policy?"]),
        AgentSkill(id="handoff", name="Hand-off to staff",
                   description="Pass the conversation to a person.",
                   tags=["escalation"], examples=["Can I talk to a person?"]),
    ],
}


def _guarded_call(guard: ToolPolicyGuard, sessions: TenantSessionStore) -> GuardedCall:
    async def call(tool_name: str, tool_context: ToolContext, **args: Any) -> dict[str, Any]:
        tenant_id = tool_context.state.get("tenant_id")
        session_id = tool_context.state.get("session_id")
        if not tenant_id or not session_id:
            log.error("tool.missing_context", extra={"kv": {"tool": tool_name}})
            return {"status": "deny", "reason": "tenant_mismatch",
                    "message": "I can't access that information right now."}
        state = sessions.find(tenant_id, session_id)
        latest = state.latest_shopper_text if state else ""
        request = ToolCallRequest(
            tool_name=tool_name, args=args, tenant_id=tenant_id, session_id=session_id,
            latest_shopper_text=latest,
        )
        return await guard.run(request)

    return call


def _order_tools(call: GuardedCall) -> list[Callable[..., Any]]:
    async def verify_shopper(email: str, order_id: str, tool_context: ToolContext) -> dict:
        """Verify the shopper using the email on their account and one of their order numbers."""
        return await call("verify_shopper", tool_context, email=email, order_id=order_id)

    async def list_my_orders(tool_context: ToolContext) -> dict:
        """List the shopper's most recent orders."""
        return await call("list_my_orders", tool_context)

    async def lookup_order(order_id: str, tool_context: ToolContext) -> dict:
        """Get the status, items and totals of one of the shopper's orders."""
        return await call("lookup_order", tool_context, order_id=order_id)

    async def track_shipment(order_id: str, tool_context: ToolContext) -> dict:
        """Get carrier, tracking number and estimated delivery for an order."""
        return await call("track_shipment", tool_context, order_id=order_id)

    async def check_refund_eligibility(order_id: str, tool_context: ToolContext) -> dict:
        """Check whether an order can be refunded and the maximum refundable amount."""
        return await call("check_refund_eligibility", tool_context, order_id=order_id)

    async def cancel_order(order_id: str, reason: str, tool_context: ToolContext) -> dict:
        """Cancel an order that has not shipped yet."""
        return await call("cancel_order", tool_context, order_id=order_id, reason=reason)

    async def request_refund(
        order_id: str, amount_usd: float, reason: str, tool_context: ToolContext
    ) -> dict:
        """Refund part or all of a delivered order. amount_usd is in US dollars."""
        return await call(
            "request_refund", tool_context,
            order_id=order_id, amount_usd=str(amount_usd), reason=reason,
        )

    async def apply_promo_code(order_id: str, code: str, tool_context: ToolContext) -> dict:
        """Apply a promo code to an order that has not been paid yet."""
        return await call("apply_promo_code", tool_context, order_id=order_id, code=code)

    return [verify_shopper, list_my_orders, lookup_order, track_shipment,
            check_refund_eligibility, cancel_order, request_refund, apply_promo_code]


def _catalog_tools(call: GuardedCall) -> list[Callable[..., Any]]:
    async def search_products(query: str, tool_context: ToolContext) -> dict:
        """Search the store's catalog by keywords."""
        return await call("search_products", tool_context, query=query)

    async def get_product(product_id: str, tool_context: ToolContext) -> dict:
        """Get a product's description, variants, prices and availability."""
        return await call("get_product", tool_context, product_id=product_id)

    async def check_stock(sku: str, tool_context: ToolContext) -> dict:
        """Check whether a specific variant SKU is in stock."""
        return await call("check_stock", tool_context, sku=sku)

    return [search_products, get_product, check_stock]


def _policy_tools(call: GuardedCall) -> list[Callable[..., Any]]:
    async def get_store_policies(tool_context: ToolContext) -> dict:
        """Get the store's return window, shipping times and refund handling."""
        return await call("get_store_policies", tool_context)

    async def escalate_to_human(reason: str, tool_context: ToolContext) -> dict:
        """Hand the conversation to a member of the support team."""
        return await call("escalate_to_human", tool_context, reason=reason)

    return [get_store_policies, escalate_to_human]


_TOOL_FACTORIES: dict[Specialist, Callable[[GuardedCall], list[Callable[..., Any]]]] = {
    "order_agent": _order_tools,
    "catalog_agent": _catalog_tools,
    "policy_agent": _policy_tools,
}


@dataclass
class SpecialistRuntime:
    """One specialist with its own tenant directory, session store, guard and ADK runner."""

    name: Specialist
    agent: LlmAgent
    runner: Runner
    directory: TenantDirectory
    sessions: TenantSessionStore
    guard: ToolPolicyGuard
    card: AgentCard
    clock: Clock = field(default=utcnow)

    async def handle(self, turn: TurnContext, text: str) -> str:
        try:
            self.sessions.open(
                turn.tenant_id, turn.session_id,
                shopper_id=turn.shopper_id, verified=turn.identity_verified,
            )
        except (UnknownTenantError, SessionBindingError) as exc:
            raise TurnRejected(type(exc).__name__) from exc
        if turn.shopper_text:
            self._record(turn, "shopper", turn.shopper_text)
        reply = await run_adk_turn(
            self.runner,
            user_id=turn.tenant_id,
            session_id=turn.session_id,
            text=text,
            state={"tenant_id": turn.tenant_id, "session_id": turn.session_id},
        )
        self._record(turn, "agent", reply)
        return reply

    def app(self, shared_secret: str | None = None) -> ASGIApp:
        return build_a2a_app(self.card, self.handle, shared_secret=shared_secret)

    def _record(self, turn: TurnContext, role: Literal["shopper", "agent"], text: str) -> None:
        now: datetime = self.clock()
        self.sessions.append_turn(
            turn.tenant_id, turn.session_id,
            ConversationTurn(
                role=role,
                text=text[:4000],
                agent=None if role == "shopper" else self.name,
                at=now,
            ),
        )


def build_specialist(
    name: Specialist,
    *,
    settings: Settings,
    model: str | BaseLlm,
    directory: TenantDirectory,
    clock: Clock = utcnow,
    audit: AuditHook | None = None,
) -> SpecialistRuntime:
    sessions = TenantSessionStore(directory, clock=clock)
    tools = CommerceTools(directory, sessions, clock=clock)
    guard = ToolPolicyGuard(directory, sessions, tools, clock=clock, audit=audit)
    agent = LlmAgent(
        name=name,
        model=model,
        description=DESCRIPTIONS[name],
        instruction=INSTRUCTIONS[name],
        tools=_TOOL_FACTORIES[name](_guarded_call(guard, sessions)),
    )
    runner = Runner(
        app_name=f"commerce_{name}", agent=agent, session_service=InMemorySessionService()
    )
    card = make_agent_card(name, DESCRIPTIONS[name], settings.url_for(name), SKILLS[name])
    return SpecialistRuntime(
        name=name, agent=agent, runner=runner, directory=directory, sessions=sessions,
        guard=guard, card=card, clock=clock,
    )
