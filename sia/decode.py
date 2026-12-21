"""v1 decoder: parse Privacy Rings instruction data from raw transactions.

Wire format (wincode, little-endian, as in helius-labs/zolana):
  byte 0          instruction tag (see TAGS)
  Option<T>       u8 flag (0 = None, 1 = Some) then T
  Vec<T> (u8 len) u8 count then items
  Vec<u8> (u16)   u16 length then bytes

Only the parts needed for the flow graph are parsed:
  Transact (16):       interface_transfers (public amounts) and outputs[].owner_tag
  Deposit (15):        per-entry asset kind, view_tag (owner id) and amount
  MergeTransact (17):  number of merged inputs
  PublicWithdraw (24): asset kind and amount
Anything that fails validation is kept with parse_ok = False, never guessed.
"""
import json
import struct

import polars as pl

from .config import DATA_DIR, PROGRAM_ID, TRANSACTIONS_FILE

DECODED_FILE = DATA_DIR / "decoded.parquet"

TAGS = {
    0: "CreateProtocolConfig", 1: "UpdateProtocolConfig", 2: "CreateTree", 3: "PauseTree",
    4: "SetTreeFees", 5: "ClaimTreeLamports", 6: "CreateAssetCounter", 7: "CreateSplInterface",
    8: "CreateRingConfig", 9: "UpdateRingConfig", 10: "UpdateRingConfigOwner",
    11: "SetRingActivation", 12: "BatchUpdateNullifierTree", 13: "CloseNullifierPdas",
    14: "EmitEvent", 15: "Deposit", 16: "Transact", 17: "MergeTransact", 18: "RingDeposit",
    19: "RingTransact", 20: "RingMergeTransact", 21: "RingAuthorityTransact",
    22: "CreateCache", 23: "CloseCache", 24: "PublicWithdraw",
}
MAX_OUTPUTS = 16
MAX_INTERFACE_TRANSFERS = 32
MAX_DEPOSIT_ASSETS = 5

_B58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
_B58_IDX = {c: i for i, c in enumerate(_B58)}


def b58decode(s: str) -> bytes:
    n = 0
    for c in s:
        n = n * 58 + _B58_IDX[c]
    raw = n.to_bytes((n.bit_length() + 7) // 8, "big") if n else b""
    pad = len(s) - len(s.lstrip("1"))
    return b"\x00" * pad + raw


def b58encode(b: bytes) -> str:
    n = int.from_bytes(b, "big")
    out = ""
    while n:
        n, r = divmod(n, 58)
        out = _B58[r] + out
    pad = len(b) - len(b.lstrip(b"\x00"))
    return "1" * pad + out


class ParseError(Exception):
    pass


class Reader:
    def __init__(self, data: bytes):
        self.d, self.i = data, 0

    def take(self, n: int) -> bytes:
        if self.i + n > len(self.d):
            raise ParseError("unexpected end of data")
        out = self.d[self.i : self.i + n]
        self.i += n
        return out

    def u8(self) -> int:
        return self.take(1)[0]

    def u16(self) -> int:
        return struct.unpack("<H", self.take(2))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.take(8))[0]

    def option(self) -> bool:
        flag = self.u8()
        if flag not in (0, 1):
            raise ParseError(f"bad option flag {flag}")
        return flag == 1

    def bytes_u16(self) -> bytes:
        return self.take(self.u16())


# --- per-instruction parsers -------------------------------------------------

_TRANSFER_KINDS = {0: ("deposit", "SOL"), 1: ("withdraw", "SOL"), 2: ("deposit", "SPL"), 3: ("withdraw", "SPL")}


def parse_transact(data: bytes, ix_accounts: list[str]) -> dict:
    r = Reader(data)
    r.u64()  # expiry_unix_ts
    r.take(33)  # tx_viewing_pk
    r.take(16)  # salt
    n_legs = r.u8()
    if n_legs > MAX_INTERFACE_TRANSFERS:
        raise ParseError(f"too many interface transfers: {n_legs}")
    legs = []
    for _ in range(n_legs):
        tag = r.u8()
        if tag not in _TRANSFER_KINDS:
            raise ParseError(f"bad interface transfer tag {tag}")
        direction, kind = _TRANSFER_KINDS[tag]
        amount = r.u64()
        if kind == "SPL":
            r.u8()  # spl_interface_bump
        if amount == 0:
            raise ParseError("zero interface amount")
        legs.append({"direction": direction, "kind": kind, "amount": amount})
    if r.option():
        r.take(32)  # data_hash
    if r.option():
        r.take(32)  # ring_data_hash
    n_out = r.u8()
    if n_out > MAX_OUTPUTS:
        raise ParseError(f"bad output count {n_out}")
    owners = []
    for _ in range(n_out):
        r.take(32)  # utxo_hash
        tag = r.u8()
        if tag == 0:
            owners.append(b58encode(r.take(32)))
        elif tag == 1:
            idx = r.u8()
            if idx >= len(ix_accounts):
                raise ParseError(f"owner account index {idx} out of range")
            owners.append(ix_accounts[idx])
        else:
            raise ParseError(f"bad owner tag {tag}")
        if r.option():
            r.bytes_u16()  # ciphertext
    n_msg = r.u8()
    for _ in range(n_msg):
        r.take(32)
        r.bytes_u16()
    r.take(32)  # private_tx_hash
    return {"legs": legs, "owners": owners, "n_outputs": n_out}


def parse_deposit(data: bytes) -> dict:
    r = Reader(data)
    n_assets = r.u8()
    if not 0 < n_assets <= MAX_DEPOSIT_ASSETS:
        raise ParseError(f"bad asset count {n_assets}")
    kinds = []
    for _ in range(n_assets):
        tag = r.u8()
        if tag == 0:
            kinds.append("SOL")
        elif tag == 1:
            r.u8()
            kinds.append("SPL")
        else:
            raise ParseError(f"bad asset kind {tag}")
    n_dep = r.u8()
    if n_dep == 0:
        raise ParseError("no deposit entries")
    legs, owners = [], []
    for _ in range(n_dep):
        ai = r.u8()
        if ai >= n_assets:
            raise ParseError(f"asset index {ai} out of range")
        view_tag = r.take(32)
        r.take(32)  # owner hash
        amount = r.u64()
        if r.option():
            r.bytes_u16()  # memo
        legs.append({"direction": "deposit", "kind": kinds[ai], "amount": amount})
        owners.append(b58encode(view_tag))
    if r.i != len(r.d):
        raise ParseError(f"{len(r.d) - r.i} trailing bytes")
    return {"legs": legs, "owners": owners, "n_outputs": n_dep}


def parse_public_withdraw(data: bytes) -> dict:
    r = Reader(data)
    tag = r.u8()
    if tag == 0:
        kind = "SOL"
    elif tag == 1:
        r.u8()
        kind = "SPL"
    else:
        raise ParseError(f"bad asset kind {tag}")
    amount = r.u64()
    return {"legs": [{"direction": "withdraw", "kind": kind, "amount": amount}], "owners": [], "n_outputs": 0}


def parse_merge(data: bytes) -> dict:
    r = Reader(data)
    r.u64()  # expiry
    r.take(192)  # proof
    r.take(32)  # output_utxo_hash
    # output_encryption is an enum whose layout we do not need; stop here.
    return {"legs": [], "owners": [], "n_outputs": 1}


# --- transaction walking -----------------------------------------------------

def _keys(tx: dict) -> list[str]:
    msg = tx["transaction"]["message"]
    loaded = tx["meta"].get("loadedAddresses") or {}
    return list(msg["accountKeys"]) + loaded.get("writable", []) + loaded.get("readonly", [])


def _ring_instructions(tx: dict, keys: list[str]):
    """Yield (data_bytes, account_keys, is_inner) for every Rings instruction except EmitEvent."""
    msg = tx["transaction"]["message"]
    candidates = [(ix, False) for ix in msg["instructions"]]
    for group in tx["meta"].get("innerInstructions") or []:
        candidates += [(ix, True) for ix in group["instructions"]]
    for ix, inner in candidates:
        if keys[ix["programIdIndex"]] != PROGRAM_ID:
            continue
        data = b58decode(ix["data"])
        if not data or data[0] == 14:  # EmitEvent: forgeable, skip
            continue
        yield data, [keys[a] for a in ix["accounts"]], inner


KNOWN_MINTS = {
    "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v": "USDC",
    "Es9vMFrzaCERmJfrF4H2FYD4KCoNkY11McCe8BenwNYB": "USDT",
    "J1toso1uCk3RLmjorhTtrVwY9HJ7X8V9yYac6Y7kGCPn": "JitoSOL",
    "JUPyiwrYJFskUPiHa7hkeR8VUtAeFoSYbKedZNsDvCN": "JUP",
}


def _token_changes(tx: dict) -> list[tuple[str, int]]:
    """(mint, signed delta) for every token account whose balance changed."""
    meta = tx["meta"]
    pre = {b["accountIndex"]: b for b in meta.get("preTokenBalances") or []}
    post = {b["accountIndex"]: b for b in meta.get("postTokenBalances") or []}
    out = []
    for i in set(pre) | set(post):
        a = int(((pre.get(i) or {}).get("uiTokenAmount") or {}).get("amount") or 0)
        b = int(((post.get(i) or {}).get("uiTokenAmount") or {}).get("amount") or 0)
        if a != b:
            out.append(((post.get(i) or pre.get(i)).get("mint"), b - a))
    return out


def _spl_mint_for_leg(changes: list[tuple[str, int]], direction: str, amount: int) -> str | None:
    """The ring's interface vault gains exactly `amount` on a deposit and loses it on a withdrawal,
    so the leg's mint is the mint of the token account whose balance moved by exactly that amount."""
    want = amount if direction == "deposit" else -amount
    mints = {m for m, d in changes if d == want}
    if len(mints) == 1:
        return next(iter(mints))
    return None


def asset_name(mint: str | None) -> str:
    if mint is None:
        return "SPL?"
    return KNOWN_MINTS.get(mint, mint)


PARSERS = {16: "transact", 15: "deposit", 24: "public_withdraw", 17: "merge"}


def decode_tx(sig: str, tx: dict) -> list[dict]:
    keys = _keys(tx)
    rows = []
    for n, (data, accounts, inner) in enumerate(_ring_instructions(tx, keys)):
        tag = data[0]
        row = {
            "signature": sig, "ix_index": n, "inner": inner, "slot": tx["slot"],
            "tx_index": tx.get("transactionIndex", 0),
            "block_time": tx.get("blockTime"), "fee_payer": keys[0],
            "tag": TAGS.get(tag, f"unknown_{tag}"), "parse_ok": True, "error": None,
            "owners": [], "n_outputs": None, "legs": "[]",
        }
        try:
            if tag == 16:
                out = parse_transact(data[1:], accounts)
            elif tag == 15:
                out = parse_deposit(data[1:])
            elif tag == 24:
                out = parse_public_withdraw(data[1:])
            elif tag == 17:
                out = parse_merge(data[1:])
            else:
                out = None
            if out:
                changes = _token_changes(tx) if any(l["kind"] == "SPL" for l in out["legs"]) else []
                for leg in out["legs"]:
                    if leg["kind"] == "SOL":
                        leg["asset"] = "SOL"
                    else:
                        leg["asset"] = asset_name(_spl_mint_for_leg(changes, leg["direction"], leg["amount"]))
                row.update(owners=out["owners"], n_outputs=out["n_outputs"], legs=json.dumps(out["legs"]))
        except (ParseError, KeyError, IndexError, struct.error) as e:
            row.update(parse_ok=False, error=str(e))
        rows.append(row)
    return rows


def run() -> None:
    if not TRANSACTIONS_FILE.exists():
        raise SystemExit("No transactions yet. Run: python -m sia transactions")
    rows, seen = [], set()
    with TRANSACTIONS_FILE.open() as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec["signature"] in seen:
                continue
            seen.add(rec["signature"])
            rows += decode_tx(rec["signature"], rec["tx"])
    df = pl.DataFrame(
        rows,
        schema_overrides={"owners": pl.List(pl.String), "error": pl.String, "n_outputs": pl.Int64, "tx_index": pl.Int64},
        infer_schema_length=None,
    ).sort("slot")
    df.write_parquet(DECODED_FILE)
    print(f"{df.height} instructions from {len(seen)} transactions -> {DECODED_FILE}")
    print(df.group_by("tag", "parse_ok").len().sort("len", descending=True))
    bad = df.filter(~pl.col("parse_ok"))
    if bad.height:
        print("Parse errors (first 10):")
        print(bad.group_by("tag", "error").len().sort("len", descending=True).head(10))
