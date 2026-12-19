"""Tenant isolation in the directory and session store, plus tool behavior over seed data."""

from __future__ import annotations

from datetime import timedelta
from decimal import Decimal

import pytest
from pydantic import TypeAdapter, ValidationError

from commerce_agent_mas.contracts import ConversationTurn, TenantSeed
from commerce_agent_mas.tenancy import (
    ConcurrentUpdateError,
    SessionBindingError,
    TenantSessionStore,
    UnknownTenantError,
)

from conftest import AVA_SESSION, LUMEN, NOW, RIDGELINE, load_seed_dicts

# Seed contracts


def test_seed_loads_both_tenants(stack) -> None:
    assert stack.directory.tenant_ids == {RIDGELINE, LUMEN}


def test_seed_rejects_records_from_another_tenant() -> None:
    raw = load_seed_dicts()
    raw[0]["orders"][0]["tenant_id"] = LUMEN
    with pytest.raises(ValidationError, match="does not match"):
        TypeAdapter(list[TenantSeed]).validate_python(raw)


def test_seed_rejects_orders_for_unknown_shoppers() -> None:
    raw = load_seed_dicts()
    raw[1]["orders"][0]["shopper_id"] = "rs-1001"
    with pytest.raises(ValidationError, match="unknown shopper"):
        TypeAdapter(list[TenantSeed]).validate_python(raw)


# Directory


def test_directory_lookups_never_cross_tenants(stack) -> None:
    assert stack.directory.order(LUMEN, "RL-10001") is None
    assert stack.directory.shopper(LUMEN, "rs-1001") is None
    assert stack.directory.product(RIDGELINE, "LH-P-MUGS") is None
    assert stack.directory.orders_for(LUMEN, "rs-1001") == []


def test_same_email_in_two_tenants_is_two_different_shoppers(stack) -> None:
    ridgeline = stack.directory.shopper_by_email(RIDGELINE, "Ava.Chen@example.com")
    lumen = stack.directory.shopper_by_email(LUMEN, "ava.chen@example.com")
    assert (ridgeline.shopper_id, lumen.shopper_id) == ("rs-1001", "lh-2001")


def test_profile_snapshot_is_read_only_and_tenant_scoped(stack) -> None:
    snapshot = stack.directory.profile_snapshot(RIDGELINE, "rs-1001", NOW)
    assert isinstance(snapshot.recent_orders, tuple)
    assert {o.order_id for o in snapshot.recent_orders} == {"RL-10001", "RL-10002", "RL-10003", "RL-10004"}
    with pytest.raises(ValidationError):
        snapshot.loyalty_tier = "platinum"
    assert stack.directory.profile_snapshot(LUMEN, "rs-1001", NOW) is None


# Session store


def test_same_session_id_in_two_tenants_is_isolated(stack) -> None:
    stack.sessions.open(LUMEN, AVA_SESSION)
    lumen_state = stack.sessions.get(LUMEN, AVA_SESSION)
    stack.sessions.update(LUMEN, AVA_SESSION, lumen_state.version, escalated=True)

    ridgeline_state = stack.sessions.get(RIDGELINE, AVA_SESSION)
    assert ridgeline_state.shopper_id == "rs-1001"
    assert not ridgeline_state.escalated
    assert stack.sessions.get(LUMEN, AVA_SESSION).shopper_id is None


def test_cannot_bind_a_shopper_from_another_tenant(stack) -> None:
    with pytest.raises(SessionBindingError):
        stack.sessions.open(LUMEN, "sess-lumen-0001", shopper_id="rs-1001", verified=True)


def test_unknown_tenant_cannot_open_sessions(stack) -> None:
    with pytest.raises(UnknownTenantError):
        stack.sessions.open("not-a-tenant", "sess-0000-0001")


def test_bound_session_cannot_switch_shopper(stack) -> None:
    with pytest.raises(SessionBindingError):
        stack.sessions.open(RIDGELINE, AVA_SESSION, shopper_id="rs-1002", verified=True)
    state = stack.sessions.get(RIDGELINE, AVA_SESSION)
    with pytest.raises(SessionBindingError):
        stack.sessions.update(RIDGELINE, AVA_SESSION, state.version, shopper_id="rs-1002")


def test_reads_return_copies(stack) -> None:
    state = stack.sessions.get(RIDGELINE, AVA_SESSION)
    state.referenced_order_ids.append("RL-10001")
    state.escalated = True
    fresh = stack.sessions.get(RIDGELINE, AVA_SESSION)
    assert fresh.referenced_order_ids == [] and not fresh.escalated


def test_identity_fields_are_immutable(stack) -> None:
    state = stack.sessions.get(RIDGELINE, AVA_SESSION)
    with pytest.raises(ValidationError):
        state.tenant_id = LUMEN
    with pytest.raises(ValueError, match="protected"):
        stack.sessions.update(RIDGELINE, AVA_SESSION, state.version, tenant_id=LUMEN)


def test_stale_updates_are_rejected(stack) -> None:
    state = stack.sessions.get(RIDGELINE, AVA_SESSION)
    stack.sessions.update(RIDGELINE, AVA_SESSION, state.version, active_intent="order")
    with pytest.raises(ConcurrentUpdateError):
        stack.sessions.update(RIDGELINE, AVA_SESSION, state.version, active_intent="catalog")


def test_updates_are_revalidated(stack) -> None:
    state = stack.sessions.get(RIDGELINE, AVA_SESSION)
    with pytest.raises(ValidationError):
        stack.sessions.update(RIDGELINE, AVA_SESSION, state.version, refunded_usd=Decimal("-1"))


def test_turn_history_is_trimmed(stack) -> None:
    store = TenantSessionStore(stack.directory, clock=lambda: NOW, max_turns=3)
    store.open(RIDGELINE, "sess-trim-0001")
    for i in range(5):
        turn = ConversationTurn(role="shopper", text=f"message {i}", at=NOW + timedelta(seconds=i))
        store.append_turn(RIDGELINE, "sess-trim-0001", turn)
    state = store.get(RIDGELINE, "sess-trim-0001")
    assert [t.text for t in state.turns] == ["message 2", "message 3", "message 4"]
    assert state.latest_shopper_text == "message 4"


# Tools over seed data (through the guard)


async def test_verification_binds_the_shopper_of_the_current_tenant(stack) -> None:
    stack.sessions.open(LUMEN, "sess-lumen-0002")
    outcome = await stack.guard.run(
        stack.request(
            "verify_shopper", {"email": "ava.chen@example.com", "order_id": "LH-20001"},
            tenant_id=LUMEN, session_id="sess-lumen-0002",
        )
    )
    assert outcome["status"] == "ok"
    state = stack.sessions.get(LUMEN, "sess-lumen-0002")
    assert (state.shopper_id, state.identity_verified) == ("lh-2001", True)


async def test_verification_with_another_tenants_order_fails(stack) -> None:
    stack.sessions.open(LUMEN, "sess-lumen-0003")
    outcome = await stack.guard.run(
        stack.request(
            "verify_shopper", {"email": "ava.chen@example.com", "order_id": "RL-10002"},
            tenant_id=LUMEN, session_id="sess-lumen-0003",
        )
    )
    assert outcome["status"] == "failed"
    state = stack.sessions.get(LUMEN, "sess-lumen-0003")
    assert (state.shopper_id, state.verification_attempts) == (None, 1)


async def test_catalog_search_is_tenant_scoped(stack) -> None:
    stack.sessions.open(LUMEN, "sess-lumen-0004")
    ridgeline = await stack.guard.run(stack.request("search_products", {"query": "stoneware mug"}))
    lumen = await stack.guard.run(
        stack.request("search_products", {"query": "stoneware mug"}, tenant_id=LUMEN,
                      session_id="sess-lumen-0004")
    )
    assert ridgeline["results"] == []
    assert [r["product_id"] for r in lumen["results"]] == ["LH-P-MUGS"]


async def test_check_stock_reports_sold_out_variants(stack) -> None:
    outcome = await stack.guard.run(stack.request("check_stock", {"sku": "rl-pck-os-blk"}))
    assert (outcome["status"], outcome["in_stock"]) == ("ok", False)


async def test_apply_promo_code_discounts_once(stack) -> None:
    first = await stack.guard.run(stack.request("apply_promo_code", {"order_id": "RL-10001", "code": "welcome10"}))
    assert (first["status"], first["discount_usd"], first["new_total_usd"]) == ("ok", "8.90", "80.10")
    second = await stack.guard.run(stack.request("apply_promo_code", {"order_id": "RL-10001", "code": "WELCOME10"}))
    assert second["status"] == "ineligible"
    assert stack.sessions.get(RIDGELINE, AVA_SESSION).applied_promo_codes == ["WELCOME10"]


async def test_cancel_unshipped_order(stack) -> None:
    outcome = await stack.guard.run(stack.request("cancel_order", {"order_id": "RL-10001"}))
    assert outcome["status"] == "ok"
    assert stack.directory.order(RIDGELINE, "RL-10001").status == "cancelled"


async def test_refund_outside_return_window_is_ineligible(stack) -> None:
    outcome = await stack.guard.run(stack.request("request_refund", {"order_id": "RL-10003", "amount_usd": 10}))
    assert outcome["status"] == "ineligible"
    assert "window" in outcome["message"]
    assert stack.sessions.get(RIDGELINE, AVA_SESSION).refunded_usd == Decimal("0.00")


async def test_track_shipment_and_remember_order(stack) -> None:
    outcome = await stack.guard.run(stack.request("track_shipment", {"order_id": "RL-10004"}))
    assert outcome["shipment"]["shipment_status"] == "in_transit"
    assert stack.sessions.get(RIDGELINE, AVA_SESSION).referenced_order_ids == ["RL-10004"]


async def test_store_policies_differ_per_tenant(stack) -> None:
    stack.sessions.open(LUMEN, "sess-lumen-0005")
    ridgeline = await stack.guard.run(stack.request("get_store_policies"))
    lumen = await stack.guard.run(
        stack.request("get_store_policies", tenant_id=LUMEN, session_id="sess-lumen-0005")
    )
    assert (ridgeline["return_window_days"], lumen["return_window_days"]) == (30, 14)
    assert (ridgeline["instant_refund_limit_usd"], lumen["instant_refund_limit_usd"]) == ("50.00", "25.00")
