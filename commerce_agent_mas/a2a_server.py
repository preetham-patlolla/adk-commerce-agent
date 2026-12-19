"""A2A server assembly shared by every agent, plus the ADK turn runner.

``build_a2a_app`` wraps any async turn handler in the a2a-sdk JSON-RPC server,
adds a ``/health`` route, and (when a shared secret is configured) rejects RPC
calls that lack the internal service header. The agent card stays readable
without the secret so health checks and discovery keep working.
"""

from __future__ import annotations

import hmac
import logging
from collections.abc import Awaitable, Callable
from time import perf_counter
from typing import Any

from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.apps import A2AStarletteApplication
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentSkill,
    InvalidParamsError,
    UnsupportedOperationError,
)
from a2a.utils import new_agent_text_message
from a2a.utils.constants import AGENT_CARD_WELL_KNOWN_PATH, PREV_AGENT_CARD_WELL_KNOWN_PATH
from a2a.utils.errors import ServerError
from google.adk.runners import Runner
from google.genai import types
from pydantic import ValidationError
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.types import ASGIApp, Receive, Scope, Send

from . import __version__
from .config import log_context
from .contracts import TurnContext

log = logging.getLogger(__name__)

SHARED_SECRET_HEADER = "x-commerce-agent-key"
OPEN_PATHS = frozenset({"/health", AGENT_CARD_WELL_KNOWN_PATH, PREV_AGENT_CARD_WELL_KNOWN_PATH})

TurnHandler = Callable[[TurnContext, str], Awaitable[str]]


class TurnRejected(Exception):
    """Raised by a turn handler when the trusted context is not acceptable."""


class TurnExecutor(AgentExecutor):
    """Bridges one A2A message to a turn handler. Fails closed without a valid TurnContext."""

    def __init__(self, agent_name: str, handler: TurnHandler) -> None:
        self._agent_name = agent_name
        self._handler = handler

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        metadata = context.message.metadata if context.message else None
        try:
            turn = TurnContext.model_validate(metadata or {})
        except ValidationError:
            log.warning("a2a.rejected", extra={"kv": {"agent": self._agent_name, "why": "turn_context"}})
            raise ServerError(InvalidParamsError(message="missing or invalid turn context")) from None

        started = perf_counter()
        with log_context(tenant_id=turn.tenant_id, session_id=turn.session_id, agent=self._agent_name):
            try:
                reply = await self._handler(turn, context.get_user_input())
            except TurnRejected as exc:
                log.warning("a2a.rejected", extra={"kv": {"why": str(exc)}})
                raise ServerError(InvalidParamsError(message="turn context rejected")) from exc
            log.info(
                "a2a.turn",
                extra={"kv": {"latency_ms": round((perf_counter() - started) * 1000, 2)}},
            )
        await event_queue.enqueue_event(
            new_agent_text_message(reply, context_id=context.context_id, task_id=context.task_id)
        )

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        raise ServerError(UnsupportedOperationError())


class SharedSecretMiddleware:
    """Require the internal service header on every path except health and the agent card."""

    def __init__(self, app: ASGIApp, secret: str) -> None:
        self._app = app
        self._secret = secret.encode()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope["path"] not in OPEN_PATHS:
            headers = dict(scope.get("headers") or [])
            supplied = headers.get(SHARED_SECRET_HEADER.encode(), b"")
            if not hmac.compare_digest(supplied, self._secret):
                response = JSONResponse({"error": "unauthorized"}, status_code=401)
                await response(scope, receive, send)
                return
        await self._app(scope, receive, send)


def make_agent_card(
    name: str, description: str, base_url: str, skills: list[AgentSkill]
) -> AgentCard:
    return AgentCard(
        name=name,
        description=description,
        url=f"{base_url.rstrip('/')}/",
        version=__version__,
        default_input_modes=["text/plain"],
        default_output_modes=["text/plain"],
        capabilities=AgentCapabilities(streaming=False),
        skills=skills,
    )


def build_a2a_app(
    card: AgentCard, handler: TurnHandler, *, shared_secret: str | None = None
) -> ASGIApp:
    request_handler = DefaultRequestHandler(
        agent_executor=TurnExecutor(card.name, handler), task_store=InMemoryTaskStore()
    )
    a2a_app = A2AStarletteApplication(agent_card=card, http_handler=request_handler)

    async def health(_: Request) -> JSONResponse:
        return JSONResponse({"status": "ok", "agent": card.name, "version": card.version})

    app = Starlette(routes=[*a2a_app.routes(), Route("/health", health, methods=["GET"])])
    if shared_secret:
        return SharedSecretMiddleware(app, shared_secret)
    return app


async def run_adk_turn(
    runner: Runner, *, user_id: str, session_id: str, text: str, state: dict[str, Any]
) -> str:
    """Run one ADK turn and return the final response text.

    The ADK session is created on first use with ``state``. On later turns the
    same keys are applied as a ``state_delta`` so per-turn values stay current.
    """
    service = runner.session_service
    session = await service.get_session(
        app_name=runner.app_name, user_id=user_id, session_id=session_id
    )
    state_delta: dict[str, Any] | None = state
    if session is None:
        await service.create_session(
            app_name=runner.app_name, user_id=user_id, session_id=session_id, state=state
        )
        state_delta = None
    message = types.Content(role="user", parts=[types.Part(text=text)])
    final = ""
    async for event in runner.run_async(
        user_id=user_id, session_id=session_id, new_message=message, state_delta=state_delta
    ):
        if event.is_final_response() and event.content and event.content.parts:
            final = "".join(part.text for part in event.content.parts if part.text)
    return final.strip()
