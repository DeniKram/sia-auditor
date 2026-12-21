"""Download every transaction signature of the Privacy Rings program.

Resumable: phase A fetches signatures newer than what we have,
phase B continues backwards from the oldest signature we have
until the start of the program's history.
"""
import json

from .config import PROGRAM_ID, SIGNATURES_FILE, rpc_url
from .rpc import RPC


def _load_existing() -> list[dict]:
    if not SIGNATURES_FILE.exists():
        return []
    with SIGNATURES_FILE.open() as f:
        rows = []
        for line in f:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # empty or half-written line from an interrupted run
        return rows


def _append(rows: list[dict]) -> None:
    SIGNATURES_FILE.parent.mkdir(parents=True, exist_ok=True)
    with SIGNATURES_FILE.open("a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _row(r: dict) -> dict:
    return {
        "signature": r["signature"],
        "slot": r["slot"],
        "block_time": r.get("blockTime"),
        "failed": r.get("err") is not None,
    }


async def _page(rpc: RPC, before: str | None) -> list[dict]:
    opts = {"limit": 1000}
    if before:
        opts["before"] = before
    return await rpc.call("getSignaturesForAddress", [PROGRAM_ID, opts]) or []


async def run() -> None:
    existing = _load_existing()
    known = {r["signature"] for r in existing}
    rpc = RPC(rpc_url())
    total_new = 0
    try:
        # Phase A: newest -> until we hit something we already have.
        before = None
        while True:
            res = await _page(rpc, before)
            if not res:
                break
            new = [_row(r) for r in res if r["signature"] not in known]
            _append(new)
            known.update(r["signature"] for r in new)
            total_new += len(new)
            print(f"[A] +{len(new):5d}  total new {total_new}  oldest slot {res[-1]['slot']}")
            if existing and len(new) < len(res):
                break
            before = res[-1]["signature"]
            if len(res) < 1000:
                break

        # Phase B: continue from the oldest known signature back to genesis of the program.
        rows = _load_existing()
        if rows:
            oldest = min(rows, key=lambda r: r["slot"])
            before = oldest["signature"]
            while True:
                res = await _page(rpc, before)
                if not res:
                    break
                new = [_row(r) for r in res if r["signature"] not in known]
                _append(new)
                known.update(r["signature"] for r in new)
                total_new += len(new)
                print(f"[B] +{len(new):5d}  total new {total_new}  oldest slot {res[-1]['slot']}")
                before = res[-1]["signature"]
                if len(res) < 1000:
                    break
    finally:
        await rpc.close()
    print(f"Done. {len(known)} signatures in {SIGNATURES_FILE}")
