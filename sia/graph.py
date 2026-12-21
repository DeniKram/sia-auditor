"""Turn decoded instructions into a time-ordered list of flow events.

Event kinds (one dict each):
  {"kind": "in",  "owner", "asset", "amount", "order"}   public deposit credited to owner
  {"kind": "out", "owner", "asset", "amount", "order"}   public withdrawal debited from owner
  {"kind": "transfer", "edge", "sender", "recipient", "order"}   private transfer, amount AND asset hidden

Model assumptions (to be checked on devnet ground truth):
  A1  In a Transact the LAST output belongs to the sender: the client appends payments first,
      then the sender's change, then dummy outputs tagged with an owner signer (the sender).
      Source: sdk-libs/transaction/src/instructions/transact/outputs.rs (pad / dummy_owner_tag).
      Checked on mainnet: public withdrawals in such transactions go to the last output's owner
      far more often than to the first.
  A2  Outputs owned by the sender (change, padding) carry no transfer.
  A3  Public legs of a Transact are credited to / debited from the sender.
  A4  A public flow we cannot attribute to an owner is dropped. Dropping an outflow only loosens
      the constraints (conservative). Unattributed inflows do not occur: every Deposit names an owner.
"""
import json

import polars as pl

INFLOW, OUTFLOW = 0, 1  # within one instruction, credits are applied before debits


def events_from_decoded(df: pl.DataFrame) -> tuple[list[dict], dict]:
    events: list[dict] = []
    stats = {"self_transacts": 0, "unattributed_outflows": 0, "transfers": 0, "skipped_parse_errors": 0}
    edge_id = 0
    rows = df.filter(pl.col("tag").is_in(["Transact", "Deposit", "PublicWithdraw"])).sort(
        "slot", "tx_index", "ix_index"
    )
    for r in rows.iter_rows(named=True):
        if not r["parse_ok"]:
            stats["skipped_parse_errors"] += 1
            continue
        base = (r["slot"], r["tx_index"] or 0, r["ix_index"])
        legs = json.loads(r["legs"])
        owners = r["owners"] or []

        if r["tag"] == "Deposit":
            for owner, leg in zip(owners, legs):
                events.append({"kind": "in", "owner": owner, "asset": leg["asset"],
                               "amount": float(leg["amount"]), "order": base + (INFLOW,)})
            continue

        if r["tag"] == "PublicWithdraw":
            stats["unattributed_outflows"] += 1  # owner not parsed: dropped (A4)
            continue

        # Transact
        sender = owners[-1] if owners else None
        for leg in legs:
            if sender is None:
                if leg["direction"] == "withdraw":
                    stats["unattributed_outflows"] += 1
                continue
            kind, phase = ("in", INFLOW) if leg["direction"] == "deposit" else ("out", OUTFLOW)
            events.append({"kind": kind, "owner": sender, "asset": leg["asset"],
                           "amount": float(leg["amount"]), "order": base + (phase,)})
        recipients = list(dict.fromkeys(o for o in owners[:-1] if o != sender))
        if sender is not None and not recipients:
            stats["self_transacts"] += 1
        for rcp in recipients:
            events.append({"kind": "transfer", "edge": edge_id, "sender": sender, "recipient": rcp,
                           "order": base + (OUTFLOW,), "signature": r["signature"]})
            edge_id += 1
            stats["transfers"] += 1
    events.sort(key=lambda e: e["order"])
    return events, stats


def components(events: list[dict]) -> list[set[str]]:
    """Owners connected by at least one private transfer (union-find)."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for e in events:
        if e["kind"] == "transfer":
            a, b = find(e["sender"]), find(e["recipient"])
            if a != b:
                parent[a] = b
    groups: dict[str, set[str]] = {}
    for x in list(parent):
        groups.setdefault(find(x), set()).add(x)
    return list(groups.values())
