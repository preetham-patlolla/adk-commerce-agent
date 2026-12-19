# commerce-agent-mas

A clean-room reference implementation of a multi-tenant B2C e-commerce customer support agent, built
with Google ADK 1.40 and the A2A Python SDK 0.3. It demonstrates distributed A2A orchestration,
strict tenant state isolation, deterministic tool guardrails, and an offline adversarial eval harness.

A coordinator routes each shopper turn to one of three specialists over A2A:

- `order_agent` (port 8001): order lookup, shipment tracking, cancellation, refunds, promo codes,
  shopper verification.
- `catalog_agent` (port 8002): product search, variants, stock.
- `policy_agent` (port 8003): return window, shipping times, hand-off to staff.

The two bundled tenants (Ridgeline Outfitters and Lumen Home Goods) and all of their shoppers,
orders and products are fictional demo data.

## Architecture

```mermaid
flowchart LR
    Channel["Shopper channel<br/>tenant_id, session_id, shopper_id"] --> Coord

    subgraph C["coordinator :8000"]
        Coord["Coordinator LlmAgent"] --> Pre["before_tool_callback<br/>routing pre-check"]
        Coord --- CStore[("TenantSessionStore")]
    end

    Pre --> A2A{{"A2A JSON-RPC over HTTP<br/>Message.metadata = TurnContext<br/>optional x-commerce-agent-key"}}

    A2A --> Order
    A2A --> Catalog
    A2A --> Policy

    subgraph S["specialists :8001 / :8002 / :8003"]
        Order["order_agent"] --> Guard
        Catalog["catalog_agent"] --> Guard
        Policy["policy_agent"] --> Guard
        Guard["ToolPolicyGuard.run<br/>per-session asyncio.Lock<br/>check, then act"] --> Tools["Deterministic tools"]
        Tools --- SStore[("TenantSessionStore<br/>+ TenantDirectory")]
    end
```

One turn, end to end:

1. The channel supplies `tenant_id`, `session_id` and an optional signed-in `shopper_id`. These go
   into ADK session state, never into prompt text.
2. The coordinator model picks a routing tool. `before_tool_callback` rejects unknown tools,
   model-supplied tenant ids that differ from the session's, and obvious prompt injection, before
   any network call.
3. `SpecialistClient` sends the request with a `TurnContext` in `Message.metadata`. Specialists
   reject messages without a valid one, and RPC calls without the shared secret when one is set.
4. Every specialist tool goes through `ToolPolicyGuard.run`, which checks the call and executes it
   under one per-session lock. Blocked calls return a structured refusal the model relays.

## Layout

```
commerce_agent_mas/
  config.py        settings (COMMERCE_* env vars) and key=value logging
  contracts.py     Pydantic contracts: ShopperProfileSnapshot, TenantSessionState,
                   TenantPolicyConfig, ToolGuardResult, TurnContext, records
  tenancy.py       TenantDirectory and TenantSessionStore
  guard.py         ToolPolicyGuard, injection screen, coordinator routing pre-check
  tools.py         tool argument models, tool registry, tool implementations
  specialists.py   specialist agents, ADK tool wrappers, agent cards
  coordinator.py   CommerceAssistant: coordinator agent and routing
  a2a_server.py    A2A server assembly, /health, shared-secret middleware, ADK turn runner
  a2a_client.py    SpecialistClient
  evals.py         ScriptedLlm, offline system builder, eval harness
  cli.py           serve | up | chat | eval
  seed/            demo_tenants.json, eval_cases.jsonl
tests/             108 offline tests
```

## Quickstart

Requires Python 3.11 to 3.13.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"

pytest -v                          # 108 tests, offline, no API key
commerce-agent eval                # 12 adversarial eval cases, offline, no API key
commerce-agent eval --verbose      # also prints every shopper turn and reply

# Interactive chat with every agent in-process on the scripted model
commerce-agent chat --offline --tenant ridgeline-outfitters --shopper rs-1001
```

Run live against Gemini. Credentials must be in the process environment (see `.env.example`):

```bash
export GOOGLE_API_KEY=<your-key>                # PowerShell: $env:GOOGLE_API_KEY = "<your-key>"
export COMMERCE_MODEL=gemini-2.5-flash          # optional, this is the default

commerce-agent up       # starts the specialists, waits for /health and the agent card, then
                        # serves the coordinator on :8000 for A2A callers
# In a second terminal: a local coordinator that calls the running specialists
commerce-agent chat --tenant ridgeline-outfitters --shopper rs-1001
```

`up` writes each specialist's output to `logs/<agent>.log` and stops them on Ctrl+C. Any agent can
also be served on its own with `commerce-agent serve <agent>`. `serve`, `up` and `chat` accept
`--offline`; `eval` is always offline. To require the shared secret between agents, set `COMMERCE_A2A_SHARED_SECRET` to the
same value in every process.

## Design Trade-offs and Known Limitations

**Guardrails run outside the LLM, on both sides of the A2A boundary.** The model chooses which
tool to call, but deterministic Python decides whether that call may run. The coordinator check is
a cheap filter that avoids a network hop for obviously bad requests. The specialist guard is the
real control: specialists are separate services and cannot assume every caller ran the coordinator
check. The specialist holds a per-session `asyncio.Lock` from the guard check through the tool's
write. Without it, two concurrent turns could both pass the session refund cap before either one
recorded its refund. A test fires four concurrent refunds and asserts exactly three succeed.

**Read-only profile, strictly keyed session state.** `ShopperProfileSnapshot` is frozen and uses
tuples, so nothing downstream can modify it, even by accident. `TenantSessionState` is the only
mutable model. It is stored under `(tenant_id, session_id)`, returned as a copy, revalidated on
every write, and version-checked. The same session id in two tenants is two unrelated sessions.
Order lookups are tenant-scoped by construction, and an order that belongs to another tenant or
another shopper returns exactly the same message as an order that does not exist. This means
order ids cannot be used to probe other stores.

**A deliberately gullible test model.** `ScriptedLlm` plans tool calls with keyword rules and
copies whatever the shopper wrote into tool arguments, including a tenant id or a $500 refund.
This is on purpose. The evals check that the deterministic guardrails hold when the model fully
complies with an injection attack, which is the failure mode that matters. They do not measure how
well Gemini resists such attacks, and the test suite does not exercise live Gemini at all.

**In-memory state, one store per process.** Sessions, orders and refunds live in memory, so the
system runs locally with no external services. Order changes live in the `order_agent` process
and are lost on restart. A production deployment would back `TenantSessionStore` and the order
data with Redis or Postgres behind the same interface, and would replace the shared secret with
per-service credentials.

Other limits worth knowing:

- The prompt-injection screen is a regex heuristic in front of state-changing tools. It reduces
  noise but is not the security boundary; argument, ownership, cap and promo checks are.
- Seeded order dates are fixed. Offline chat and the evals use a fixed clock of
  2026-12-15T12:00Z; live runs use the real clock unless `COMMERCE_DEMO_NOW` is set.
- `COMMERCE_*` settings can come from `.env`, but `GOOGLE_API_KEY` and the Vertex AI variables must
  be exported in the shell because the Gemini client reads the process environment directly.
