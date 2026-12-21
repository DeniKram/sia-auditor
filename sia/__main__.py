"""CLI: python -m sia {signatures|transactions|classify|decode|infer|report|all}

Modules are imported lazily, so downloading does not need the analysis libraries.
"""
import argparse
import asyncio


def main() -> None:
    p = argparse.ArgumentParser(prog="sia", description="Solana Amount Inference Auditor")
    p.add_argument("step", choices=["signatures", "transactions", "classify", "decode", "infer", "report", "all"])
    p.add_argument("--zero-initial", action="store_true",
                   help="assume every balance starts at zero (only valid with full history since launch)")
    args = p.parse_args()
    step = args.step
    if step in ("signatures", "all"):
        from . import fetch_signatures
        asyncio.run(fetch_signatures.run())
    if step in ("transactions", "all"):
        from . import fetch_transactions
        asyncio.run(fetch_transactions.run())
    if step in ("classify", "all"):
        from . import classify
        classify.run()
    if step in ("decode", "all"):
        from . import decode
        decode.run()
    if step in ("infer", "all"):
        from . import infer
        infer.run(initial_slack=not args.zero_initial)
    if step in ("report", "all"):
        from . import report
        report.run()


if __name__ == "__main__":
    main()
