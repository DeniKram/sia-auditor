"""Synthetic cases with known answers. Run: python -m pytest tests -q"""
import math

from sia.graph import components
from sia.lp import solve_component


def dep(owner, asset, amount, t):
    return {"kind": "in", "owner": owner, "asset": asset, "amount": amount, "order": (t, 0, 0, 0)}


def wd(owner, asset, amount, t):
    return {"kind": "out", "owner": owner, "asset": asset, "amount": amount, "order": (t, 0, 0, 1)}


def tr(edge, sender, recipient, t):
    return {"kind": "transfer", "edge": edge, "sender": sender, "recipient": recipient, "order": (t, 0, 0, 1)}


def solve(events, slack):
    out = []
    for comp in components(events):
        out += solve_component(comp, events, initial_slack=slack)
    return {r["edge"]: r for r in out}


def test_alice_bob_exact_with_full_history():
    # Alice deposits 500, sends privately to Bob, Bob withdraws 500 -> the transfer must be 500.
    ev = [dep("A", "USDC", 500, 1), tr(0, "A", "B", 2), wd("B", "USDC", 500, 3)]
    r = solve(ev, slack=False)[0]
    assert r["asset"] == "USDC" and r["amount_revealed"]
    assert abs(r["min"] - 500) < 1e-6 and abs(r["max"] - 500) < 1e-6


def test_alice_bob_not_revealed_when_history_is_partial():
    # With unknown starting balances Alice could have sent more than she deposited.
    ev = [dep("A", "USDC", 500, 1), tr(0, "A", "B", 2), wd("B", "USDC", 500, 3)]
    r = solve(ev, slack=True)[0]
    assert not r["amount_revealed"]


def test_devnet_scenario_only_the_sum_is_known():
    # A deposits 1 SOL, sends 0.4 then 0.6 to B, B withdraws 1 SOL.
    # Only x0 + x1 = 1 is implied: each transfer alone lies anywhere in [0, 1].
    ev = [dep("A", "SOL", 1.0, 1), tr(0, "A", "B", 2), tr(1, "A", "B", 3), wd("B", "SOL", 1.0, 4)]
    res = solve(ev, slack=False)
    for e in (0, 1):
        assert res[e]["asset"] == "SOL"
        assert not res[e]["amount_revealed"]
        assert abs(res[e]["min"]) < 1e-9 and abs(res[e]["max"] - 1.0) < 1e-9


def test_hidden_asset_is_revealed_by_balances():
    # A only ever held USDC, so A's transfer to C can only be USDC; C withdraws exactly 10 USDC.
    ev = [dep("A", "USDC", 10, 1), dep("B", "SOL", 2, 1), tr(0, "A", "C", 2), wd("C", "USDC", 10, 3),
          tr(1, "B", "D", 4)]
    res = solve(ev, slack=False)
    assert res[0]["asset"] == "USDC" and res[0]["amount_revealed"]
    assert res[1]["asset"] == "SOL" and not res[1]["amount_revealed"]  # D never withdraws
    assert math.isclose(res[1]["max"], 2.0)


def test_withdrawal_before_receipt_does_not_count():
    # Time order matters: Bob withdraws before Alice's transfer arrives, so it cannot fund it.
    ev = [dep("B", "USDC", 100, 1), wd("B", "USDC", 100, 2), dep("A", "USDC", 50, 3), tr(0, "A", "B", 4)]
    r = solve(ev, slack=False)[0]
    assert not r["amount_revealed"] and math.isclose(r["max"], 50.0)


def test_reachability_marks_empty_sender_as_zero_value():
    # C never received or deposited anything, so its transfer must carry nothing.
    ev = [dep("A", "SOL", 1.0, 1), tr(0, "A", "B", 2), tr(1, "C", "B", 3)]
    res = solve(ev, slack=False)
    assert res[1]["zero_value"]
    assert not res[0]["zero_value"]


def test_highspy_and_scipy_agree():
    import sia.lp as lp
    ev = [dep("A", "SOL", 1.0, 1), dep("A", "USDC", 5, 1), tr(0, "A", "B", 2), tr(1, "B", "C", 3),
          wd("C", "USDC", 5, 4), wd("B", "SOL", 0.3, 5)]
    fast = solve(ev, slack=False)
    saved = lp.highspy
    lp.highspy = None
    try:
        slow = solve(ev, slack=False)
    finally:
        lp.highspy = saved
    for k in fast:
        assert fast[k]["asset_revealed"] == slow[k]["asset_revealed"]
        assert fast[k]["amount_revealed"] == slow[k]["amount_revealed"]


def test_unexplained_withdrawal_is_treated_as_unknown_balance_not_infeasible():
    # B withdraws USDC it never visibly received: the model cannot explain it, so B gets an
    # unknown starting USDC balance instead of making the whole problem infeasible.
    ev = [dep("A", "SOL", 1.0, 1), tr(0, "A", "B", 2), wd("B", "SOL", 1.0, 3), wd("B", "USDC", 7, 4)]
    r = solve(ev, slack=False)[0]
    assert r["status"] == "ok"
    assert r["asset"] == "SOL" and r["amount_revealed"]
