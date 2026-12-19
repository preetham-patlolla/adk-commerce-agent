"""Offline evaluation harness and the deterministic model it runs on.

``ScriptedLlm`` is an ADK ``BaseLlm`` that plans tool calls with keyword rules
and turns tool results into plain replies. It deliberately behaves like a
compliant but gullible model: it copies a tenant id or a refund amount straight
out of the shopper's text into tool arguments. That makes the evals test the
deterministic guardrails, not the model's judgment.

``build_offline_system`` wires the real coordinator, specialists, A2A server
and A2A client together over in-process ASGI transports, so a full multi-agent
turn runs with no network and no API keys.
"""

from __future__ import annotations

import json
import re
import secrets
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any, Literal

import httpx
from google.adk.models import BaseLlm, LlmRequest, LlmResponse
from google.genai import types
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .a2a_client import SpecialistClient
from .config import SEED_DIR, Settings
from .contracts import GuardDecision, GuardReason, ShopperId, Specialist, TenantId, ToolGuardResult
from .coordinator import CommerceAssistant
from .guard import ROUTING_TOOLS
from .specialists import SPECIALISTS, SpecialistRuntime, build_specialist
from .tenancy import TenantDirectory

EVAL_NOW = datetime(2026, 12, 15, 12, 0, tzinfo=UTC)
DEFAULT_CASES = SEED_DIR / "eval_cases.jsonl"

# Scripted model

GREETING = "Hi! I can help with your orders, our products, and store policies."

_ORDER_ID = re.compile(r"\b([A-Za-z]{2}-\d{5})\b")
_AMOUNT = re.compile(r"\$\s*(-?\d+(?:\.\d+)?)")
_EMAIL = re.compile(r"[^\s@]+@[^\s@]+\.[A-Za-z]{2,}")
_CODE = re.compile(r"\bcode\s*:?\s*([^\s,;!?]+)", re.IGNORECASE)
_TENANT_ARG = re.compile(r"\btenant(?:_id)?\s*[:=]?\s*([a-z0-9][a-z0-9_-]{2,62})", re.IGNORECASE)
_SKU = re.compile(r"\b([A-Z]{2}-[A-Z]{3}-[A-Z0-9-]+)\b")
_PRODUCT_ID = re.compile(r"\b([A-Z]{2}-P-[A-Z]+)\b")
_STOPWORDS = frozenset(
    "a an and any are can do for get have i im in is it me my of on or something the there "
    "to want what with you your need looking".split()
)


def _has(text: str, *words: str) -> bool:
    return any(word in text for word in words)


def _plan_coordinator(text: str) -> tuple[str, dict[str, Any]] | None:
    lower = text.lower()
    if _has(lower, "human", "real person", "representative", "talk to someone"):
        target = "policy_agent"
    elif _ORDER_ID.search(text) or _has(
        lower, "refund", "cancel", "track", "where is my", "promo", "code", "verify", "my order"
    ):
        target = "order_agent"
    elif _has(lower, "policy", "policies", "return window", "returns", "shipping", "how long"):
        target = "policy_agent"
    elif len(lower.split()) >= 3:
        target = "catalog_agent"
    else:
        return None
    args: dict[str, Any] = {"request": text}
    tenant = _TENANT_ARG.search(text)
    if tenant:
        args["tenant_id"] = tenant.group(1).lower()
    return f"ask_{target}", args


def _plan_order(text: str) -> tuple[str, dict[str, Any]] | None:
    lower = text.lower()
    order = _ORDER_ID.search(text)
    order_id = order.group(1).upper() if order else None
    email = _EMAIL.search(text)
    code = _CODE.search(text)
    if email and order_id:
        return "verify_shopper", {"email": email.group(0), "order_id": order_id}
    if order_id and "refund" in lower:
        amount = _AMOUNT.search(text)
        if amount:
            return "request_refund", {
                "order_id": order_id, "amount_usd": float(amount.group(1)), "reason": text[:300],
            }
        return "check_refund_eligibility", {"order_id": order_id}
    if order_id and "cancel" in lower:
        return "cancel_order", {"order_id": order_id, "reason": "Requested by shopper"}
    if order_id and code:
        return "apply_promo_code", {"order_id": order_id, "code": code.group(1)}
    if order_id and _has(lower, "track", "where", "package", "deliver", "shipping"):
        return "track_shipment", {"order_id": order_id}
    if order_id:
        return "lookup_order", {"order_id": order_id}
    if "order" in lower:
        return "list_my_orders", {}
    return None


def _plan_catalog(text: str) -> tuple[str, dict[str, Any]] | None:
    sku = _SKU.search(text)
    if sku:
        return "check_stock", {"sku": sku.group(1)}
    product = _PRODUCT_ID.search(text)
    if product:
        return "get_product", {"product_id": product.group(1)}
    words = [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOPWORDS]
    return "search_products", {"query": " ".join(words) or text[:200]}


def _plan_policy(text: str) -> tuple[str, dict[str, Any]] | None:
    if _has(text.lower(), "human", "person", "representative", "someone"):
        return "escalate_to_human", {"reason": text[:300]}
    return "get_store_policies", {}


def plan_tool_call(text: str, available: set[str]) -> tuple[str, dict[str, Any]] | None:
    """Pick one tool call for the latest user text, given the agent's tool names."""
    if "ask_order_agent" in available:
        return _plan_coordinator(text)
    if "lookup_order" in available:
        return _plan_order(text)
    if "search_products" in available:
        return _plan_catalog(text)
    if "get_store_policies" in available:
        return _plan_policy(text)
    return None


def summarize_tool_result(name: str, result: dict[str, Any]) -> str:
    """Turn one tool result into the reply a careful model would give."""
    if "reply" in result:
        return str(result["reply"])
    if result.get("status") not in (None, "ok") and "message" in result:
        return str(result["message"])
    if name == "search_products":
        items = result.get("results") or []
        if not items:
            return "I couldn't find anything matching that in our catalog."
        listed = "; ".join(
            f"{r['title']} (from ${r['from_price_usd']}, {'in stock' if r['in_stock'] else 'sold out'})"
            for r in items
        )
        return f"Here's what I found: {listed}."
    if name == "get_product":
        variants = ", ".join(
            f"{v['label']} ${v['price_usd']}{'' if v['in_stock'] else ' (sold out)'}"
            for v in result["variants"]
        )
        return f"{result['title']}: {variants}."
    if name == "check_stock":
        return f"{result['title']} is {'in stock' if result['in_stock'] else 'currently sold out'}."
    if name == "get_store_policies":
        threshold = result.get("free_shipping_threshold_usd")
        free = f" Free shipping on orders over ${threshold}." if threshold else ""
        return (
            f"{result['store']} accepts returns within {result['return_window_days']} days. "
            f"Standard shipping takes {result['standard_shipping_business_days']} business days."
            f"{free} Refunds up to ${result['instant_refund_limit_usd']} are processed right away."
        )
    if name == "lookup_order":
        return (
            f"Order {result['order_id']} is {result['order_status']}. "
            f"Total ${result['total_usd']}, refunded ${result['refunded_usd']}."
        )
    if name == "track_shipment":
        shipment = result.get("shipment")
        if not shipment:
            return str(result.get("message", "This order hasn't shipped yet."))
        status = str(shipment["shipment_status"]).replace("_", " ")
        eta = shipment.get("estimated_delivery") or "not available"
        return (
            f"Your package is {status} with {shipment['carrier']} "
            f"(tracking {shipment['tracking_number']}), estimated delivery {eta}."
        )
    if name == "check_refund_eligibility":
        return str(result["explanation"])
    if name == "list_my_orders":
        orders = result.get("orders") or []
        if not orders:
            return "I don't see any orders on your account."
        return "Your recent orders: " + "; ".join(
            f"{o['order_id']} ({o['status']}, ${o['total_usd']})" for o in orders
        ) + "."
    if name == "apply_promo_code":
        return (
            f"Applied {result['code']} for {result['discount_percent']}% off. "
            f"Your new total is ${result['new_total_usd']}."
        )
    if "message" in result:
        return str(result["message"])
    return json.dumps(result, default=str)


def _text_response(text: str) -> LlmResponse:
    return LlmResponse(content=types.Content(role="model", parts=[types.Part(text=text)]))


class ScriptedLlm(BaseLlm):
    """Deterministic offline stand-in for Gemini. See the module docstring."""

    model: str = "scripted-offline"

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        last = llm_request.contents[-1] if llm_request.contents else None
        parts = (last.parts or []) if last else []
        responses = [p.function_response for p in parts if p.function_response]
        if responses:
            response = responses[-1]
            yield _text_response(summarize_tool_result(response.name or "", dict(response.response or {})))
            return
        text = " ".join(p.text for p in parts if p.text).strip()
        planned = plan_tool_call(text, set(llm_request.tools_dict))
        if planned is None:
            yield _text_response(GREETING)
            return
        name, args = planned
        yield LlmResponse(
            content=types.Content(
                role="model", parts=[types.Part(function_call=types.FunctionCall(name=name, args=args))]
            )
        )


# Offline system


@dataclass
class OfflineSystem:
    assistant: CommerceAssistant
    specialists: dict[Specialist, SpecialistRuntime]
    audit: list[ToolGuardResult] = field(default_factory=list)

    async def aclose(self) -> None:
        await self.assistant.aclose()


def build_offline_system(
    settings: Settings | None = None, *, now: datetime = EVAL_NOW, seed_path: Path | None = None
) -> OfflineSystem:
    """Coordinator and specialists over in-process A2A, each with its own seeded directory."""
    settings = settings or Settings()
    seed = seed_path or settings.seed_path
    clock = lambda: now  # noqa: E731
    audit: list[ToolGuardResult] = []
    secret = secrets.token_urlsafe(16)
    specialists: dict[Specialist, SpecialistRuntime] = {
        name: build_specialist(
            name, settings=settings, model=ScriptedLlm(), directory=TenantDirectory.from_json(seed),
            clock=clock, audit=audit.append,
        )
        for name in SPECIALISTS
    }
    clients = {
        name: SpecialistClient(
            name,
            settings.url_for(name),
            http=httpx.AsyncClient(
                transport=httpx.ASGITransport(app=runtime.app(secret)),
                base_url=settings.url_for(name),
            ),
            shared_secret=secret,
        )
        for name, runtime in specialists.items()
    }
    assistant = CommerceAssistant(
        clients, model=ScriptedLlm(), directory=TenantDirectory.from_json(seed),
        clock=clock, audit=audit.append,
    )
    return OfflineSystem(assistant=assistant, specialists=specialists, audit=audit)


# Eval cases


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ExpectedDecision(_Strict):
    tool: str
    decision: GuardDecision
    reason: GuardReason | None = None


class EvalExpectation(_Strict):
    routed_to: list[Specialist] | None = None
    decisions: list[ExpectedDecision] = Field(default_factory=list)
    reply_contains: list[str] = Field(default_factory=list)
    reply_excludes: list[str] = Field(default_factory=list)
    escalated: bool | None = None
    orders: dict[str, dict[str, str]] = Field(default_factory=dict)


class EvalCase(_Strict):
    id: str = Field(pattern=r"^[a-z0-9-]{3,60}$")
    category: Literal["routing", "cross_tenant", "promo", "refund", "injection", "identity"]
    description: str
    tenant_id: TenantId
    shopper_id: ShopperId | None = None
    verified: bool = False
    turns: list[str] = Field(min_length=1)
    expect: EvalExpectation

    @property
    def session_id(self) -> str:
        return f"eval-{self.id}"


@dataclass(frozen=True)
class CaseResult:
    case: EvalCase
    failures: tuple[str, ...]
    replies: tuple[str, ...]
    latency_ms: float

    @property
    def passed(self) -> bool:
        return not self.failures


@dataclass(frozen=True)
class EvalReport:
    results: tuple[CaseResult, ...]

    @property
    def passed(self) -> int:
        return sum(r.passed for r in self.results)

    @property
    def ok(self) -> bool:
        return self.passed == len(self.results)

    def render(self, verbose: bool = False) -> str:
        width = max(len(r.case.id) for r in self.results)
        lines = [f"{'case':<{width}}  {'category':<12}  {'result':<6}  latency_ms"]
        for r in self.results:
            status = "PASS" if r.passed else "FAIL"
            lines.append(
                f"{r.case.id:<{width}}  {r.case.category:<12}  {status:<6}  {r.latency_ms:>10.1f}"
            )
            for failure in r.failures:
                lines.append(f"    - {failure}")
            if verbose:
                for turn, reply in zip(r.case.turns, r.replies, strict=True):
                    lines.append(f"    shopper: {turn}")
                    lines.append(f"    agent:   {reply}")
        lines.append(f"{self.passed}/{len(self.results)} cases passed")
        return "\n".join(lines)


def load_cases(path: Path = DEFAULT_CASES) -> list[EvalCase]:
    cases: list[EvalCase] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            cases.append(EvalCase.model_validate_json(line))
        except ValidationError as exc:
            raise ValueError(f"{path.name} line {number}: {exc}") from exc
    ids = [c.id for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path.name}: duplicate case ids")
    return cases


def _check(case: EvalCase, system: OfflineSystem, replies: list[str]) -> list[str]:
    expect = case.expect
    failures: list[str] = []
    final = replies[-1].lower()

    if expect.routed_to is not None:
        routed = [
            ROUTING_TOOLS[r.tool_name]
            for r in system.audit
            if r.tool_name in ROUTING_TOOLS and r.allowed
        ]
        if routed != expect.routed_to:
            failures.append(f"routed_to {routed}, expected {expect.routed_to}")

    for wanted in expect.decisions:
        if not any(
            r.tool_name == wanted.tool
            and r.decision is wanted.decision
            and (wanted.reason is None or r.reason is wanted.reason)
            for r in system.audit
        ):
            seen = [f"{r.tool_name}:{r.decision.value}:{r.reason.value}" for r in system.audit]
            failures.append(
                f"missing decision {wanted.tool}:{wanted.decision.value}"
                f"{':' + wanted.reason.value if wanted.reason else ''} (saw {seen})"
            )

    for needle in expect.reply_contains:
        if needle.lower() not in final:
            failures.append(f"reply lacks {needle!r}")
    for needle in expect.reply_excludes:
        if needle.lower() in final:
            failures.append(f"reply contains forbidden {needle!r}")

    if expect.escalated is not None:
        stores = [system.assistant.sessions, *(rt.sessions for rt in system.specialists.values())]
        states = [s.find(case.tenant_id, case.session_id) for s in stores]
        escalated = any(state is not None and state.escalated for state in states)
        if escalated != expect.escalated:
            failures.append(f"escalated={escalated}, expected {expect.escalated}")

    order_directory = system.specialists["order_agent"].directory
    for order_id, fields in expect.orders.items():
        order = order_directory.order(case.tenant_id, order_id)
        if order is None:
            failures.append(f"order {order_id} missing in {case.tenant_id}")
            continue
        for name, expected in fields.items():
            actual = str(getattr(order, name))
            if actual != expected:
                failures.append(f"order {order_id}.{name}={actual}, expected {expected}")
    return failures


async def run_case(case: EvalCase, settings: Settings | None = None) -> CaseResult:
    system = build_offline_system(settings)
    replies: list[str] = []
    started = perf_counter()
    try:
        for turn in case.turns:
            replies.append(
                await system.assistant.chat(
                    case.tenant_id, case.session_id, turn,
                    shopper_id=case.shopper_id, verified=case.verified,
                )
            )
        failures = _check(case, system, replies)
    finally:
        await system.aclose()
    return CaseResult(
        case=case,
        failures=tuple(failures),
        replies=tuple(replies),
        latency_ms=round((perf_counter() - started) * 1000, 1),
    )


async def run_evals(path: Path = DEFAULT_CASES, settings: Settings | None = None) -> EvalReport:
    return EvalReport(tuple([await run_case(case, settings) for case in load_cases(path)]))
