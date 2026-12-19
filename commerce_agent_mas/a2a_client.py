"""Client the coordinator uses to reach one specialist over A2A."""

from __future__ import annotations

import asyncio
import logging
from time import perf_counter
from uuid import uuid4

import httpx
from a2a.client import A2ACardResolver, Client, ClientConfig, ClientFactory
from a2a.client.errors import A2AClientError
from a2a.types import Message, Part, Role, TextPart
from a2a.utils import get_message_text

from .a2a_server import SHARED_SECRET_HEADER
from .contracts import TurnContext

log = logging.getLogger(__name__)


class SpecialistUnavailable(RuntimeError):
    """The specialist could not be reached or returned no usable reply."""


class SpecialistClient:
    """Resolves the specialist's agent card once, then sends non-streaming messages.

    The trusted ``TurnContext`` always travels in ``Message.metadata``. Pass an
    ``httpx.AsyncClient`` to control transport (tests and offline evals use an
    in-process ASGI transport); otherwise one is created with ``timeout_s``.
    """

    def __init__(
        self,
        name: str,
        base_url: str,
        *,
        http: httpx.AsyncClient | None = None,
        timeout_s: float = 30.0,
        shared_secret: str | None = None,
    ) -> None:
        self.name = name
        self._base_url = base_url.rstrip("/")
        self._owns_http = http is None
        self._http = http or httpx.AsyncClient(timeout=timeout_s)
        if shared_secret:
            self._http.headers[SHARED_SECRET_HEADER] = shared_secret
        self._client: Client | None = None
        self._client_lock = asyncio.Lock()

    async def _get_client(self) -> Client:
        async with self._client_lock:
            if self._client is None:
                resolver = A2ACardResolver(httpx_client=self._http, base_url=self._base_url)
                card = await resolver.get_agent_card()
                config = ClientConfig(httpx_client=self._http, streaming=False)
                self._client = ClientFactory(config).create(card)
            return self._client

    async def send(self, text: str, turn: TurnContext) -> str:
        message = Message(
            role=Role.user,
            parts=[Part(root=TextPart(text=text))],
            message_id=uuid4().hex,
            metadata=turn.model_dump(mode="json"),
        )
        started = perf_counter()
        reply: str | None = None
        try:
            client = await self._get_client()
            async for event in client.send_message(message):
                if isinstance(event, Message):
                    reply = get_message_text(event)
                else:
                    task, _ = event
                    if task.status.message is not None:
                        reply = get_message_text(task.status.message)
        except (A2AClientError, httpx.HTTPError) as exc:
            log.warning(
                "a2a.call_failed",
                extra={"kv": {"target": self.name, "error": type(exc).__name__}},
            )
            raise SpecialistUnavailable(self.name) from exc
        latency_ms = round((perf_counter() - started) * 1000, 2)
        log.info("a2a.call", extra={"kv": {"target": self.name, "latency_ms": latency_ms}})
        if not reply:
            raise SpecialistUnavailable(f"{self.name} returned an empty reply")
        return reply

    async def aclose(self) -> None:
        if self._owns_http:
            await self._http.aclose()
