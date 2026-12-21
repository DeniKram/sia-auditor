"""Turn raw transactions into one event row each.

v0 heuristic (to be replaced by instruction decoding from the zolana source):
- a balance change on an interface PDA = public deposit (PDA gains) or withdrawal (PDA loses);
- no such change = an internal ring operation (private transfer or bookkeeping).
"""
import json

import polars as pl

from .config import EVENTS_FILE, INTERFACE_PDAS, TRANSACTIONS_FILE


def account_keys(tx: dict) -> list[str]:
    msg = tx["transaction"]["message"]
    loaded = tx["meta"].get("loadedAddresses") or {}
    return list(msg["accountKeys"]) + loaded.get("writable", []) + loaded.get("readonly", [])


def _sol_boundary(keys, deltas):
    for j, k in enumerate(keys):
        if k in INTERFACE_PDAS and j < len(deltas) and deltas[j] != 0:
            d = deltas[j]
            opp = [(abs(deltas[i]), keys[i]) for i in range(len(deltas)) if i != j and deltas[i] * d < 0]
            counterparty = max(opp)[1] if opp else None
            return ("deposit" if d > 0 else "withdraw", INTERFACE_PDAS[k], abs(d), counterparty)
    return None


def _token_boundary(keys, meta):
    pre = {b["accountIndex"]: b for b in meta.get("preTokenBalances") or []}
    post = {b["accountIndex"]: b for b in meta.get("postTokenBalances") or []}
    changes = []
    for i in set(pre) | set(post):
        a = int(((pre.get(i) or {}).get("uiTokenAmount") or {}).get("amount") or 0)
        b = int(((post.get(i) or {}).get("uiTokenAmount") or {}).get("amount") or 0)
        ref = post.get(i) or pre.get(i)
        if a != b:
            changes.append((i, b - a, ref.get("owner")))
    for i, d, owner in changes:
        asset = INTERFACE_PDAS.get(owner) or (INTERFACE_PDAS.get(keys[i]) if i < len(keys) else None)
        if asset:
            opp = [(abs(d2), o2) for i2, d2, o2 in changes if i2 != i and d2 * d < 0]
            counterparty = max(opp)[1] if opp else None
            return ("deposit" if d > 0 else "withdraw", asset, abs(d), counterparty)
    return None


def classify(sig: str, tx: dict) -> dict:
    meta = tx["meta"]
    keys = account_keys(tx)
    deltas = [b - a for a, b in zip(meta["preBalances"], meta["postBalances"])]
    n_signers = tx["transaction"]["message"]["header"]["numRequiredSignatures"]
    hit = _sol_boundary(keys, deltas) or _token_boundary(keys, meta)
    kind, asset, amount, counterparty = hit if hit else ("internal", None, None, None)
    return {
        "signature": sig,
        "slot": tx["slot"],
        "block_time": tx.get("blockTime"),
        "fee_payer": keys[0],
        "signers": ",".join(keys[:n_signers]),
        "kind": kind,
        "asset": asset,
        "amount_base_units": amount,
        "counterparty": counterparty,
        "n_accounts": len(keys),
        "compute_units": meta.get("computeUnitsConsumed"),
    }


def run() -> None:
    if not TRANSACTIONS_FILE.exists():
        raise SystemExit("No transactions yet. Run: python -m sia transactions")
    rows, seen = [], set()
    with TRANSACTIONS_FILE.open() as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue  # empty or half-written line from an interrupted run
            if rec["signature"] in seen:
                continue
            seen.add(rec["signature"])
            rows.append(classify(rec["signature"], rec["tx"]))
    df = pl.DataFrame(rows).sort("slot")
    df.write_parquet(EVENTS_FILE)
    print(f"{df.height} events -> {EVENTS_FILE}")
    print(df.group_by("kind").len().sort("len", descending=True))
