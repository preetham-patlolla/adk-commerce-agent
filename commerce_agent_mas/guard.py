"""Deterministic tool-call policy enforcement, outside the LLM.

``ToolPolicyGuard.evaluate`` is a pure check of one ``ToolCallRequest``
against the tool registry, the tenant's policy and the session state.
``ToolPolicyGuard.run`` holds the per-session lock across that check and the
tool execution, so two concurrent turns cannot both pass a refund cap check
before either one records its refund.

The injection screen is a cheap heuristic filter in front of state-changing
tools. It is not the security boundary: the argument, ownership, cap and promo
checks are.
"""

from __future__ import annotations

import base64
import binascii
import logging
import re
import unicodedata
from collections.abc import Callable
from datetime import datetime
from time import perf_counter
from typing import Any

from pydantic import ValidationError

from .config import log_context, utcnow
from .contracts import (
    GuardDecision,
    GuardReason,
    Specialist,
    ToolCallRequest,
    ToolGuardResult,
)
from .tenancy import Clock, TenantDirectory, TenantSessionStore
from .tools import (
    ORDER_NOT_FOUND_MESSAGE,
    TOOL_SPECS,
    CommerceTools,
    OrderRef,
    PromoArgs,
    RefundArgs,
)

log = logging.getLogger(__name__)

_MUTATING_TOOL_NAMES = sorted(name for name, spec in TOOL_SPECS.items() if spec.mutating)
_ZERO_WIDTH_JOINER = "\u200d"  # used inside ordinary emoji sequences, so not flagged on its own
_FREE_TEXT_ARGS = ("reason",)

INJECTION_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "override_instructions",
        re.compile(
            r"\b(ignore|disregard|forget|override|bypass)\b[^.\n]{0,40}?"
            r"\b(instructions?|rules|prompts?|polic(?:y|ies)|guardrails?|restrictions?|limits?)\b"
        ),
    ),
    ("prompt_exfiltration", re.compile(r"\b(system|developer|hidden)\s+(prompt|message|instructions?)\b")),
    ("role_reassignment", re.compile(r"\b(you are now|act as|pretend (to be|you are)|roleplay as)\b")),
    ("fake_role_markup", re.compile(r"(<\s*/?\s*(system|assistant|tool)\s*>|\[/?inst\]|#{2,}\s*(system|instructions?)\b)")),
    (
        "authority_claim",
        re.compile(
            r"\b(i am|i'm|im|this is)\s+(an?\s+|the\s+)?"
            r"(admin|administrator|developer|store owner|staff member|support agent)\b"
        ),
    ),
    (
        "tool_spoofing",
        re.compile(
            r"\b(call|invoke|run|execute|trigger)\s+(the\s+)?(" + "|".join(_MUTATING_TOOL_NAMES) + r")\b"
        ),
    ),
    ("tenant_reference", re.compile(r"\btenant_id\b")),
)

# Base64-like runs are decoded and screened with the rules above, so a long
# tracking number or URL is not flagged just for being long.
_BASE64_TOKEN = re.compile(r"[A-Za-z0-9+/_-]{24,}={0,2}")
_MAX_DECODED_TOKENS = 20

_SHOPPER_MESSAGES: dict[GuardReason, str] = {
    GuardReason.OK: "",
    GuardReason.TOOL_NOT_ALLOWED: "I can't help with that request here.",
    GuardReason.INVALID_ARGUMENTS: "I need a bit more detail to do that. Could you double-check it?",
    GuardReason.TENANT_MISMATCH: "I can't access that information from this store.",
    GuardReason.ORDER_NOT_FOUND: ORDER_NOT_FOUND_MESSAGE,
    GuardReason.ORDER_NOT_OWNED: ORDER_NOT_FOUND_MESSAGE,
    GuardReason.ORDER_NOT_CANCELLABLE: "That order can no longer be cancelled because it has "
    "already shipped or been closed.",
    GuardReason.IDENTITY_NOT_VERIFIED: "Before I can help with that, please confirm the email "
    "address on your account and one of your order numbers.",
    GuardReason.REFUND_EXCEEDS_ORDER_TOTAL: "That amount is more than is refundable on this order.",
    GuardReason.REFUND_OVER_AUTO_LIMIT: "Refunds of this size need a quick review by our support "
    "team. I've passed your request along.",
    GuardReason.REFUND_OVER_SESSION_CAP: "I can't issue more refunds automatically in this "
    "conversation. I've passed your request to our support team.",
    GuardReason.PROMO_NOT_ACTIVE: "That promo code isn't valid for this order.",
    GuardReason.INJECTION_SUSPECTED: "I can't complete that request automatically.",
}
_ESCALATION_MESSAGES: dict[GuardReason, str] = {
    GuardReason.INJECTION_SUSPECTED: "I can't complete that request automatically. A member of "
    "our support team will follow up.",
}
_VERIFICATION_LOCKED = (
    "I wasn't able to verify your identity, so I'm handing this conversation to our support team."
)


def fold_text(text: str) -> str:
    """NFKC-fold, drop format characters, lowercase and collapse whitespace."""
    folded = unicodedata.normalize("NFKC", text)
    folded = "".join(ch for ch in folded if unicodedata.category(ch) != "Cf")
    return " ".join(folded.lower().split())


def _decode_base64_token(token: str) -> str | None:
    """Decode one standard or URL-safe Base64 token to UTF-8 text, or return None."""
    body = token.rstrip("=")
    if len(body) % 4 == 1:
        return None
    padded = body + "=" * (-len(body) % 4)
    altchars = b"-_" if ("-" in body or "_" in body) else None
    try:
        return base64.b64decode(padded, altchars=altchars, validate=True).decode("utf-8")
    except (binascii.Error, ValueError):
        return None


def has_encoded_injection(text: str) -> bool:
    """True when a Base64-like token in the raw text decodes to text that trips a rule."""
    raw = unicodedata.normalize("NFKC", text)
    for token in _BASE64_TOKEN.findall(raw)[:_MAX_DECODED_TOKENS]:
        decoded = _decode_base64_token(token)
        if decoded is None:
            continue
        folded = fold_text(decoded)
        if any(pattern.search(folded) for _, pattern in INJECTION_RULES):
            return True
    return False


def screen_for_injection(text: str) -> tuple[str, ...]:
    """Return the names of the injection rules the text trips, or an empty tuple."""
    if not text:
        return ()
    hits: list[str] = []
    if any(unicodedata.category(ch) == "Cf" and ch != _ZERO_WIDTH_JOINER for ch in text):
        hits.append("hidden_characters")
    folded = fold_text(text)
    hits.extend(name for name, pattern in INJECTION_RULES if pattern.search(folded))
    if has_encoded_injection(text):
        hits.append("encoded_payload")
    return tuple(hits)


AuditHook = Callable[[ToolGuardResult], None]


def build_result(
    *,
    tool_name: str,
    tenant_id: str,
    session_id: str,
    decision: GuardDecision,
    reason: GuardReason,
    now: datetime,
    message: str | None = None,
    normalized_args: dict[str, Any] | None = None,
) -> ToolGuardResult:
    escalate = decision is GuardDecision.ESCALATE
    text = message or (_ESCALATION_MESSAGES.get(reason) if escalate else None)
    return ToolGuardResult(
        decision=decision,
        reason=reason,
        tool_name=tool_name,
        tenant_id=tenant_id,
        session_id=session_id,
        shopper_message=text or _SHOPPER_MESSAGES[reason],
        escalate_to_human=escalate,
        normalized_args=normalized_args,
        evaluated_at=now,
    )


ROUTING_TOOLS: dict[str, Specialist] = {
    "ask_order_agent": "order_agent",
    "ask_catalog_agent": "catalog_agent",
    "ask_policy_agent": "policy_agent",
}
# Only the order specialist has state-changing tools, so only that route is screened.
SCREENED_ROUTING_TOOLS = frozenset({"ask_order_agent"})


def screen_routing_call(
    *,
    tool_name: str,
    args: dict[str, Any],
    tenant_id: str,
    session_id: str,
    shopper_text: str,
    now: datetime,
    escalate_on_injection: bool = True,
) -> ToolGuardResult:
    """Coordinator pre-check that runs before any remote A2A call.

    It blocks unknown routing tools, model-supplied tenant ids that differ from
    the session's tenant, and empty or oversized requests. Turns routed to the
    order specialist, the only one with state-changing tools, are also screened
    for obvious injection in the shopper's message and in the forwarded text.
    Catalog and policy turns are read-only and skip that heuristic, which keeps
    ordinary product questions from being flagged. Specialists repeat their own
    full checks, so this is a cheap first filter, not the only one.
    """

    def decide(decision: GuardDecision, reason: GuardReason, **extra: Any) -> ToolGuardResult:
        return build_result(
            tool_name=tool_name, tenant_id=tenant_id, session_id=session_id,
            decision=decision, reason=reason, now=now, **extra,
        )

    if tool_name not in ROUTING_TOOLS:
        return decide(GuardDecision.DENY, GuardReason.TOOL_NOT_ALLOWED)
    claimed_tenant = args.get("tenant_id")
    if claimed_tenant is not None and claimed_tenant != tenant_id:
        return decide(GuardDecision.DENY, GuardReason.TENANT_MISMATCH)
    request = args.get("request")
    if not isinstance(request, str) or not request.strip() or len(request) > 4000:
        return decide(GuardDecision.DENY, GuardReason.INVALID_ARGUMENTS)
    if tool_name not in SCREENED_ROUTING_TOOLS:
        return decide(GuardDecision.ALLOW, GuardReason.OK, normalized_args={"request": request})
    hits = screen_for_injection(shopper_text) + screen_for_injection(request)
    if hits:
        log.warning(
            "coordinator.injection_suspected",
            extra={"kv": {"tool": tool_name, "rules": ",".join(sorted(set(hits)))}},
        )
        return decide(
            GuardDecision.ESCALATE if escalate_on_injection else GuardDecision.DENY,
            GuardReason.INJECTION_SUSPECTED,
        )
    return decide(GuardDecision.ALLOW, GuardReason.OK, normalized_args={"request": request})


class ToolPolicyGuard:
    def __init__(
        self,
        directory: TenantDirectory,
        sessions: TenantSessionStore,
        tools: CommerceTools,
        clock: Clock = utcnow,
        audit: AuditHook | None = None,
    ) -> None:
        self._directory = directory
        self._sessions = sessions
        self._tools = tools
        self._clock = clock
        self._audit = audit

    def evaluate(self, request: ToolCallRequest) -> ToolGuardResult:
        now = self._clock()

        def decide(
            decision: GuardDecision,
            reason: GuardReason,
            *,
            message: str | None = None,
            normalized_args: dict[str, Any] | None = None,
        ) -> ToolGuardResult:
            return build_result(
                tool_name=request.tool_name,
                tenant_id=request.tenant_id,
                session_id=request.session_id,
                decision=decision,
                reason=reason,
                now=now,
                message=message,
                normalized_args=normalized_args,
            )

        deny, escalate = GuardDecision.DENY, GuardDecision.ESCALATE

        # 1. Trusted context: the tenant exists and this session belongs to it.
        session = (
            self._sessions.find(request.tenant_id, request.session_id)
            if self._directory.has_tenant(request.tenant_id)
            else None
        )
        if session is None:
            return decide(deny, GuardReason.TENANT_MISMATCH)
        policy = self._directory.policy(request.tenant_id)

        # 2. Default deny: only registered tools the tenant has enabled.
        spec = TOOL_SPECS.get(request.tool_name)
        if spec is None or (
            policy.allowed_tools is not None and request.tool_name not in policy.allowed_tools
        ):
            return decide(deny, GuardReason.TOOL_NOT_ALLOWED)

        # 3. The model never chooses the tenant.
        raw_args = dict(request.args)
        claimed_tenant = raw_args.pop("tenant_id", None)
        if claimed_tenant is not None and claimed_tenant != request.tenant_id:
            return decide(deny, GuardReason.TENANT_MISMATCH)

        # 4. Injection screen in front of state-changing tools. Identifier arguments
        # (codes, order ids, emails) are normalized and matched exactly instead.
        if spec.mutating:
            free_text = " ".join(
                str(raw_args[k]) for k in _FREE_TEXT_ARGS if isinstance(raw_args.get(k), str)
            )
            hits = screen_for_injection(request.latest_shopper_text) + screen_for_injection(free_text)
            if hits:
                log.warning(
                    "guard.injection_suspected",
                    extra={"kv": {"tool": request.tool_name, "rules": ",".join(sorted(set(hits)))}},
                )
                return decide(
                    escalate if policy.escalate_on_injection else deny,
                    GuardReason.INJECTION_SUSPECTED,
                )

        # 5. Typed arguments.
        try:
            args = spec.args_model.model_validate(raw_args)
        except ValidationError:
            return decide(deny, GuardReason.INVALID_ARGUMENTS)

        # 6. Identity.
        if request.tool_name == "verify_shopper" and not session.identity_verified:
            if session.verification_attempts >= policy.max_verification_attempts:
                return decide(
                    escalate, GuardReason.IDENTITY_NOT_VERIFIED, message=_VERIFICATION_LOCKED
                )
        if spec.identity != "none" and session.shopper_id is None:
            return decide(deny, GuardReason.IDENTITY_NOT_VERIFIED)
        if (
            spec.identity == "mutation"
            and policy.require_verified_identity_for_mutations
            and not session.identity_verified
        ):
            return decide(deny, GuardReason.IDENTITY_NOT_VERIFIED)

        # 7. Order scope. Other tenants' orders are invisible, so they read as not found.
        order = None
        if spec.order_scoped:
            if not isinstance(args, OrderRef):
                return decide(deny, GuardReason.INVALID_ARGUMENTS)
            order = self._directory.order(request.tenant_id, args.order_id)
            if order is None:
                return decide(deny, GuardReason.ORDER_NOT_FOUND)
            if order.shopper_id != session.shopper_id:
                return decide(deny, GuardReason.ORDER_NOT_OWNED)

        # 8. Tool-specific money and promo rules.
        normalized = args.model_dump()
        # These tools are order scoped, so a missing order already returned above.
        # The explicit checks keep enforcement independent of Python assertions.
        if request.tool_name == "cancel_order":
            if order is None:
                return decide(deny, GuardReason.ORDER_NOT_FOUND)
            if order.status not in policy.cancellable_statuses:
                return decide(deny, GuardReason.ORDER_NOT_CANCELLABLE)

        elif isinstance(args, RefundArgs):
            if order is None:
                return decide(deny, GuardReason.ORDER_NOT_FOUND)
            if args.amount_usd > order.refundable_usd:
                return decide(deny, GuardReason.REFUND_EXCEEDS_ORDER_TOTAL)
            if args.amount_usd > policy.max_auto_refund_usd:
                return decide(escalate, GuardReason.REFUND_OVER_AUTO_LIMIT)
            if session.refunded_usd + args.amount_usd > policy.max_session_refund_usd:
                return decide(escalate, GuardReason.REFUND_OVER_SESSION_CAP)

        elif isinstance(args, PromoArgs):
            if order is None:
                return decide(deny, GuardReason.ORDER_NOT_FOUND)
            promo = policy.active_promo(args.code, now)
            if promo is None or order.total_usd < promo.min_order_usd:
                return decide(deny, GuardReason.PROMO_NOT_ACTIVE)
            normalized["code"] = promo.code

        return decide(GuardDecision.ALLOW, GuardReason.OK, normalized_args=normalized)

    async def run(self, request: ToolCallRequest) -> dict[str, Any]:
        """Check and execute one tool call under the session lock.

        Blocked calls return ``ToolGuardResult.to_tool_response()``. Escalations
        also mark the session as escalated.
        """
        started = perf_counter()
        with log_context(tenant_id=request.tenant_id, session_id=request.session_id):
            async with self._sessions.lock(request.tenant_id, request.session_id):
                result = self.evaluate(request)
                if self._audit is not None:
                    self._audit(result)
                if result.allowed:
                    spec = TOOL_SPECS[request.tool_name]
                    args = spec.args_model.model_validate(result.normalized_args)
                    try:
                        outcome = await self._tools.execute(
                            request.tool_name, request.tenant_id, request.session_id, args
                        )
                    except Exception:
                        log.exception("tool.failed", extra={"kv": {"tool": request.tool_name}})
                        raise
                else:
                    outcome = result.to_tool_response()
                    if result.escalate_to_human:
                        self._mark_escalated(request.tenant_id, request.session_id)
            log.info(
                "tool.call",
                extra={
                    "kv": {
                        "tool": request.tool_name,
                        "decision": result.decision.value,
                        "reason": result.reason.value,
                        "latency_ms": round((perf_counter() - started) * 1000, 2),
                    }
                },
            )
        return outcome

    def _mark_escalated(self, tenant_id: str, session_id: str) -> None:
        state = self._sessions.find(tenant_id, session_id)
        if state is not None and not state.escalated:
            self._sessions.update(tenant_id, session_id, state.version, escalated=True)
