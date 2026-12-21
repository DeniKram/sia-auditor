"""Download full transactions for every successful signature. Resumable."""
import asyncio
import json

from .config import SIGNATURES_FILE, TRANSACTIONS_FILE, rpc_url
from .rpc import RPC

CHUNK = 200


def _done() -> set[str]:
    if not TRANSACTIONS_FILE.exists():
        return set()
    done = set()
    with TRANSACTIONS_FILE.open() as f:
        for line in f:
            try:
                done.add(json.loads(line)["signature"])
            except (json.JSONDecodeError, KeyError):
                pass  # empty or half-written line from an interrupted run
    return done


async def _fetch(rpc: RPC, sig: str) -> dict | None:
    # Privacy Rings uses version-1 transactions, so version 1 must be allowed.
    params = [sig, {"maxSupportedTransactionVersion": 1, "encoding": "json"}]
    try:
        tx = await rpc.call("getTransaction", params)
    except Exception as e:
        print(f"  skip {sig[:12]}…: {e}")
        return None
    return {"signature": sig, "tx": tx} if tx else None


async def run() -> None:
    if not SIGNATURES_FILE.exists():
        raise SystemExit("No signatures yet. Run: python -m sia signatures")
    with SIGNATURES_FILE.open() as f:
        sigs = []
        for line in f:
            try:
                sigs.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    todo = [s["signature"] for s in sigs if not s["failed"]]
    done = _done()
    todo = [s for s in dict.fromkeys(todo) if s not in done]
    print(f"{len(done)} already fetched, {len(todo)} to go")

    rpc = RPC(rpc_url())
    try:
        with TRANSACTIONS_FILE.open("a") as out:
            for i in range(0, len(todo), CHUNK):
                batch = todo[i : i + CHUNK]
                results = await asyncio.gather(*(_fetch(rpc, s) for s in batch))
                for r in results:
                    if r:
                        out.write(json.dumps(r) + "\n")
                out.flush()
                print(f"  {min(i + CHUNK, len(todo))}/{len(todo)}")
    finally:
        await rpc.close()
    print(f"Done. Transactions in {TRANSACTIONS_FILE}")
