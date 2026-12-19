"""A2A server and client wiring, shared-secret enforcement, health polling and process flags."""

from __future__ import annotations

import socket
import sys

import httpx
import pytest
from a2a.types import AgentSkill

from commerce_agent_mas.a2a_client import SpecialistClient, SpecialistUnavailable
from commerce_agent_mas.a2a_server import SHARED_SECRET_HEADER, build_a2a_app, make_agent_card
from commerce_agent_mas.cli import StartupError, port_in_use, spawn_kwargs, wait_until_healthy
from commerce_agent_mas.config import SEED_DIR, Settings
from commerce_agent_mas.contracts import TurnContext
from commerce_agent_mas.evals import ScriptedLlm
from commerce_agent_mas.specialists import build_specialist
from commerce_agent_mas.tenancy import TenantDirectory

from conftest import LUMEN, NOW, RIDGELINE

BASE = "http://127.0.0.1:8001"
SECRET = "test-secret"


def _asgi_client(app) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=BASE)


def _echo_app(received: list[tuple[TurnContext, str]]):
    async def handler(turn: TurnContext, text: str) -> str:
        received.append((turn, text))
        return f"echo:{text}"

    skill = AgentSkill(id="echo", name="Echo", description="Echo", tags=["test"])
    card = make_agent_card("order_agent", "Echo agent", BASE, [skill])
    return build_a2a_app(card, handler, shared_secret=SECRET)


def _order_runtime():
    return build_specialist(
        "order_agent", settings=Settings(), model=ScriptedLlm(),
        directory=TenantDirectory.from_json(SEED_DIR / "demo_tenants.json"), clock=lambda: NOW,
    )


async def test_agent_card_is_served_on_current_and_legacy_paths() -> None:
    async with _asgi_client(_order_runtime().app(SECRET)) as http:
        current = await http.get("/.well-known/agent-card.json")
        legacy = await http.get("/.well-known/agent.json")
        health = await http.get("/health")
    assert current.status_code == legacy.status_code == health.status_code == 200
    card = current.json()
    assert card["name"] == "order_agent"
    assert card["url"] == f"{BASE}/"
    assert {s["id"] for s in card["skills"]} == {"order_status", "order_changes"}


async def test_rpc_requires_the_shared_secret() -> None:
    async with _asgi_client(_echo_app([])) as http:
        assert (await http.post("/", json={"jsonrpc": "2.0"})).status_code == 401
        wrong = await http.post("/", json={}, headers={SHARED_SECRET_HEADER: "nope"})
        assert wrong.status_code == 401


async def test_turn_context_travels_in_metadata() -> None:
    received: list[tuple[TurnContext, str]] = []
    http = _asgi_client(_echo_app(received))
    client = SpecialistClient("order_agent", BASE, http=http, shared_secret=SECRET)
    turn = TurnContext(
        tenant_id=RIDGELINE, session_id="sess-wire-0001", shopper_id="rs-1001",
        identity_verified=True, shopper_text="Where is RL-10004?",
    )
    reply = await client.send("track RL-10004", turn)
    await http.aclose()
    assert reply == "echo:track RL-10004"
    assert received == [(turn, "track RL-10004")]


async def test_message_without_turn_context_fails_closed() -> None:
    received: list[tuple[TurnContext, str]] = []
    http = _asgi_client(_echo_app(received))
    client = SpecialistClient("order_agent", BASE, http=http, shared_secret=SECRET)
    await client._get_client()
    from a2a.types import Message, Part, Role, TextPart

    message = Message(role=Role.user, parts=[Part(root=TextPart(text="hi"))], message_id="m-1")
    with pytest.raises(Exception, match="turn context"):
        async for _ in (await client._get_client()).send_message(message):
            pass
    await http.aclose()
    assert received == []


@pytest.mark.parametrize(
    "turn",
    [
        TurnContext(tenant_id="unknown-store", session_id="sess-wire-0002"),
        TurnContext(tenant_id=LUMEN, session_id="sess-wire-0003", shopper_id="rs-1001"),
    ],
    ids=["unknown-tenant", "shopper-from-other-tenant"],
)
async def test_specialist_rejects_untrusted_turn_context(turn) -> None:
    runtime = _order_runtime()
    http = _asgi_client(runtime.app(SECRET))
    client = SpecialistClient("order_agent", BASE, http=http, shared_secret=SECRET)
    with pytest.raises(SpecialistUnavailable):
        await client.send("look up RL-10001", turn)
    await http.aclose()
    assert runtime.sessions.find(turn.tenant_id, turn.session_id) is None


# Health polling


def _transport(responses: dict[str, list[int]]) -> httpx.MockTransport:
    calls: dict[str, int] = {}

    def handle(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        index = calls.get(path, 0)
        calls[path] = index + 1
        statuses = responses.get(path, [404])
        status = statuses[min(index, len(statuses) - 1)]
        if status == 0:
            raise httpx.ConnectError("refused", request=request)
        body = {"name": "order_agent"} if "well-known" in path else {"status": "ok"}
        return httpx.Response(status, json=body)

    return httpx.MockTransport(handle)


async def test_health_poll_retries_until_ready() -> None:
    transport = _transport({"/health": [0, 0, 503, 200], "/.well-known/agent-card.json": [200]})
    await wait_until_healthy(BASE, deadline_s=5, transport=transport, initial_interval_s=0.001)


async def test_health_poll_falls_back_to_legacy_card_path() -> None:
    transport = _transport({"/health": [200], "/.well-known/agent.json": [200]})
    await wait_until_healthy(BASE, deadline_s=5, transport=transport, initial_interval_s=0.001)


async def test_health_poll_gives_up_at_the_deadline() -> None:
    transport = _transport({"/health": [0]})
    with pytest.raises(StartupError, match="ConnectError"):
        await wait_until_healthy(
            BASE, deadline_s=0.05, transport=transport,
            initial_interval_s=0.01, max_interval_s=0.01,
        )


async def test_health_poll_fails_fast_when_the_child_exits() -> None:
    class ExitedProcess:
        returncode = 3

        def poll(self) -> int:
            return 3

    with pytest.raises(StartupError, match="exited early with code 3"):
        await wait_until_healthy(
            BASE, deadline_s=30, process=ExitedProcess(), transport=_transport({}),  # type: ignore[arg-type]
        )


# Process flags


@pytest.mark.parametrize("platform", ["linux", "darwin"])
def test_posix_children_get_their_own_session(platform) -> None:
    assert spawn_kwargs(platform) == {"start_new_session": True}


@pytest.mark.skipif(sys.platform != "win32", reason="Windows-only process flag")
def test_windows_children_get_a_new_process_group() -> None:
    import subprocess

    assert spawn_kwargs("win32") == {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}


def test_port_in_use_detects_a_listener() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.bind(("127.0.0.1", 0))
        server.listen()
        port = server.getsockname()[1]
        assert port_in_use(f"http://127.0.0.1:{port}")
