"""Static configuration: program addresses, paths, RPC endpoint."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Solana Privacy Rings (Helius), same on mainnet and devnet.
# Source: https://www.helius.dev/docs/privacy/addresses.md
PROGRAM_ID = "ring1GaLCuJnkUMVkX2JeZLTTX17wKsV4fZmPVzXANW"

# Interface PDAs on mainnet: the public side of deposits and withdrawals.
INTERFACE_PDAS = {
    "CiNmas621VuyofiDSrEPfTXHKrdZuB6jMKECyNiMpLXE": "SOL",
    "H4RD4XSWp8TLmrNYCLmV74a5ixude5s9gGqpCFjXkBLQ": "USDC",
    "CXDDALfBKkNurE7sDrqxMWZnbgQphJ96j6tVptKotFb": "USDT",
    "J7YAQLGhdxGxEyuMJDVSimK5kyus1M6HabUHbPEsxVKM": "JitoSOL",
    "4VxubgvasVNWnhQ4nMfm2pxAVZKamXYB9dZwfNrS6rRW": "JUP",
}

DECIMALS = {"SOL": 9, "USDC": 6, "USDT": 6, "JitoSOL": 9, "JUP": 6}

DATA_DIR = Path(os.environ.get("SIA_DATA_DIR", "data"))
SIGNATURES_FILE = DATA_DIR / "signatures.jsonl"
TRANSACTIONS_FILE = DATA_DIR / "transactions.jsonl"
EVENTS_FILE = DATA_DIR / "events.parquet"
REPORT_FILE = DATA_DIR / "report.md"


def rpc_url() -> str:
    key = os.environ.get("HELIUS_API_KEY")
    if not key:
        raise SystemExit("HELIUS_API_KEY is not set. Put it in a .env file (see .env.example).")
    return f"https://mainnet.helius-rpc.com/?api-key={key}"
