"""Single entry point: serve one agent, bring the whole system up, chat, or run offline evals.

    python -m commerce_agent_mas.cli serve order_agent [--offline]
    python -m commerce_agent_mas.cli up [--offline]
    python -m commerce_agent_mas.cli chat --tenant ridgeline-outfitters [--shopper rs-1001] [--offline]
    python -m commerce_agent_mas.cli eval [--cases PATH] [--verbose]

``--offline`` swaps Gemini for the deterministic ``ScriptedLlm`` so nothing
needs an API key.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import socket
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
import uvicorn
from a2a.utils.constants import AGENT_CARD_WELL_KNOWN_PATH, PREV_AGENT_CARD_WELL_KNOWN_PATH

from .a2a_client import SpecialistClient
from .config import AgentName, Settings, configure_logging
from .coordinator import CommerceAssistant
from .evals import DEFAULT_CASES, EVAL_NOW, ScriptedLlm, build_offline_system, run_evals
from .specialists import SPECIALISTS, build_specialist
from .tenancy import SessionBindingError, TenantDirectory, UnknownTenantError

log = logging.getLogger(__name__)

AGENTS: tuple[AgentName, ...] = ("coordinator", *SPECIALISTS)
LOG_DIR = Path("logs")


class StartupError(RuntimeError):
    """An agent did not become healthy before its deadline."""


# Health polling


async def wait_until_healthy(
    base_url: str,
    *,
    deadline_s: float,
    process: subprocess.Popen[bytes] | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    request_timeout_s: float = 1.0,
    initial_interval_s: float = 0.1,
    max_interval_s: float = 1.0,
) -> None:
    """Poll ``/health`` and the agent card until both answer 200, or raise StartupError.

    The agent card is read from the current well-known path, then the legacy
    ``/.well-known/agent.json`` path. A child process that exits early fails
    fast instead of waiting out the deadline.
    """
    started = monotonic()
    interval = initial_interval_s
    last_error = "no response yet"
    async with httpx.AsyncClient(
        base_url=base_url, timeout=request_timeout_s, transport=transport
    ) as http:
        while True:
            if process is not None and process.poll() is not None:
                raise StartupError(f"{base_url} exited early with code {process.returncode}")
            try:
                health = await http.get("/health")
                if health.status_code == 200:
                    for path in (AGENT_CARD_WELL_KNOWN_PATH, PREV_AGENT_CARD_WELL_KNOWN_PATH):
                        card = await http.get(path)
                        if card.status_code == 200 and card.json().get("name"):
                            return
                    last_error = "agent card not served"
                else:
                    last_error = f"/health returned {health.status_code}"
            except httpx.HTTPError as exc:
                last_error = type(exc).__name__
            if monotonic() - started >= deadline_s:
                raise StartupError(f"{base_url} not healthy after {deadline_s:.0f}s: {last_error}")
            await asyncio.sleep(interval)
            interval = min(interval * 2, max_interval_s)


# Process management


def spawn_kwargs(platform: str = sys.platform) -> dict[str, Any]:
    """Keep children out of the terminal's Ctrl+C group so shutdown order stays ours."""
    if platform == "win32":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


def port_in_use(url: str) -> bool:
    parts = urlsplit(url)
    host, port = parts.hostname or "127.0.0.1", parts.port or 80
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.2)
        return sock.connect_ex((host, port)) == 0


@dataclass
class Child:
    name: str
    process: subprocess.Popen[bytes]
    log_path: Path
    log_file: Any

    def stop(self, timeout_s: float = 10.0) -> None:
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                log.warning("cli.kill", extra={"kv": {"target": self.name}})
                self.process.kill()
                self.process.wait()
        self.log_file.close()


def start_child(name: str, offline: bool) -> Child:
    LOG_DIR.mkdir(exist_ok=True)
    log_path = LOG_DIR / f"{name}.log"
    log_file = log_path.open("ab")
    command = [sys.executable, "-m", "commerce_agent_mas.cli", "serve", name]
    if offline:
        command.append("--offline")
    process = subprocess.Popen(
        command, stdout=log_file, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
        **spawn_kwargs(),
    )
    return Child(name=name, process=process, log_path=log_path, log_file=log_file)


# Builders


def _model(settings: Settings, offline: bool) -> Any:
    return ScriptedLlm() if offline else settings.model


def _secret(settings: Settings) -> str | None:
    return settings.a2a_shared_secret.get_secret_value() if settings.a2a_shared_secret else None


def build_remote_assistant(settings: Settings, offline: bool) -> CommerceAssistant:
    """Coordinator in this process, specialists reached over HTTP at their configured URLs."""
    clients = {
        name: SpecialistClient(
            name, settings.url_for(name),
            timeout_s=settings.request_timeout_s, shared_secret=_secret(settings),
        )
        for name in SPECIALISTS
    }
    return CommerceAssistant(
        clients, model=_model(settings, offline),
        directory=TenantDirectory.from_json(settings.seed_path), clock=settings.now,
    )


# Commands


def cmd_serve(settings: Settings, agent: AgentName, offline: bool) -> int:
    if agent == "coordinator":
        app = build_remote_assistant(settings, offline).app(settings)
    else:
        runtime = build_specialist(
            agent, settings=settings, model=_model(settings, offline),
            directory=TenantDirectory.from_json(settings.seed_path), clock=settings.now,
        )
        app = runtime.app(_secret(settings))
    log.info("cli.serve", extra={"kv": {"target": agent, "port": settings.port_for(agent)}})
    uvicorn.run(app, host=settings.bind_host, port=settings.port_for(agent), log_level="warning")
    return 0


def cmd_up(settings: Settings, offline: bool) -> int:
    busy = [a for a in AGENTS if port_in_use(settings.url_for(a))]
    if busy:
        print(f"Ports already in use for: {', '.join(busy)}. Stop those processes first.")
        return 1
    children: list[Child] = []
    try:
        for name in SPECIALISTS:
            child = start_child(name, offline)
            children.append(child)
            asyncio.run(
                wait_until_healthy(
                    settings.url_for(name), deadline_s=settings.startup_deadline_s,
                    process=child.process,
                )
            )
            print(f"{name} healthy at {settings.url_for(name)} (log: {child.log_path})")
        print(f"coordinator serving at {settings.url_for('coordinator')}. Press Ctrl+C to stop.")
        return cmd_serve(settings, "coordinator", offline)
    except StartupError as exc:
        print(f"Startup failed: {exc}. Check {LOG_DIR}/ for details.")
        return 1
    except KeyboardInterrupt:
        return 0
    finally:
        for child in reversed(children):
            child.stop()


async def _chat_loop(
    assistant: CommerceAssistant, tenant: str, session: str, shopper: str | None, verified: bool
) -> None:
    print(f"Chatting with {tenant} (session {session}). Type 'exit' to quit.")
    while True:
        try:
            text = (await asyncio.to_thread(input, "you> ")).strip()
        except EOFError:
            return
        if text.lower() in {"exit", "quit"}:
            return
        if text:
            reply = await assistant.chat(tenant, session, text, shopper_id=shopper, verified=verified)
            print(f"agent> {reply}")


async def _chat(settings: Settings, args: argparse.Namespace) -> int:
    if args.offline:
        # Seeded dates are fixed, so offline chat uses the eval clock unless COMMERCE_DEMO_NOW is set.
        system = build_offline_system(settings, now=settings.demo_now or EVAL_NOW)
        assistant = system.assistant
    else:
        assistant = build_remote_assistant(settings, offline=False)
    session = args.session or f"chat-{uuid4().hex[:12]}"
    try:
        await _chat_loop(assistant, args.tenant, session, args.shopper, args.shopper is not None)
    except (UnknownTenantError, SessionBindingError) as exc:
        print(f"Cannot start chat: {type(exc).__name__}: {exc}")
        return 1
    finally:
        await assistant.aclose()
    return 0


async def _eval(settings: Settings, cases: Path, verbose: bool) -> int:
    report = await run_evals(cases, settings)
    print(report.render(verbose=verbose))
    return 0 if report.ok else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="commerce-agent", description=__doc__.splitlines()[0])
    parser.add_argument("--log-level", default=None, help="Override COMMERCE_LOG_LEVEL.")
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="Serve one agent over A2A.")
    serve.add_argument("agent", choices=AGENTS)
    serve.add_argument("--offline", action="store_true", help="Use the scripted offline model.")

    up = sub.add_parser("up", help="Start all specialists, wait for health, then serve the coordinator.")
    up.add_argument("--offline", action="store_true")

    chat = sub.add_parser("chat", help="Interactive chat as a shopper.")
    chat.add_argument("--tenant", required=True)
    chat.add_argument("--session", default=None)
    chat.add_argument("--shopper", default=None, help="Signed-in shopper id (treated as verified).")
    chat.add_argument("--offline", action="store_true", help="Run every agent in-process with the scripted model.")

    evals = sub.add_parser("eval", help="Run the offline eval cases.")
    evals.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    evals.add_argument("--verbose", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = Settings()
    configure_logging(args.log_level or settings.log_level)
    if args.command == "serve":
        return cmd_serve(settings, args.agent, args.offline)
    if args.command == "up":
        return cmd_up(settings, args.offline)
    if args.command == "chat":
        return asyncio.run(_chat(settings, args))
    if args.command == "eval":
        return asyncio.run(_eval(settings, args.cases, args.verbose))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
