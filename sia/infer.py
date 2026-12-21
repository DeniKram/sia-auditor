"""CLI step: decoded instructions -> LP bounds per hidden transfer -> aggregate summary.

Per-transfer results (with addresses) go to data/inference.parquet: keep that file private.
Only the aggregate summary is printed and saved to data/inference_summary.md.
"""
import time
from collections import Counter

import polars as pl

from .config import DATA_DIR
from .decode import DECODED_FILE
from .graph import components, events_from_decoded
from .lp import solve_component

INFERENCE_FILE = DATA_DIR / "inference.parquet"
SUMMARY_FILE = DATA_DIR / "inference_summary.md"


def _metrics(df: pl.DataFrame) -> dict:
    ok = df.filter(pl.col("status") == "ok")
    n = ok.height
    if n == 0:
        return {"transfers": 0}
    nonzero = ok.filter(~pl.col("zero_value"))
    widths = nonzero.filter(pl.col("rel_width").is_not_null())["rel_width"]
    return {
        "transfers": n,
        "zero_value_pct": round(ok["zero_value"].sum() / n * 100, 1),
        "asset_revealed_pct": round(nonzero["asset_revealed"].sum() / max(nonzero.height, 1) * 100, 1),
        "amount_revealed_pct": round(nonzero["amount_revealed"].sum() / max(nonzero.height, 1) * 100, 1),
        "lower_bound_known_pct": round(nonzero["min_positive"].sum() / max(nonzero.height, 1) * 100, 1),
        "bounded_pct": round(widths.len() / max(nonzero.height, 1) * 100, 1),
        "median_rel_width": round(float(widths.median()), 3) if widths.len() else None,
        "in_relaxed_asset_block_pct": round(ok["relaxed"].sum() / n * 100, 1) if "relaxed" in ok.columns else None,
        "sender_has_model_gap_pct": round(ok["sender_gap"].sum() / n * 100, 1) if "sender_gap" in ok.columns else None,
        "not_solved": df.height - n,
    }


def run(initial_slack: bool = True) -> None:
    if not DECODED_FILE.exists():
        raise SystemExit("No decoded data yet. Run: python -m sia decode")
    decoded = pl.read_parquet(DECODED_FILE)
    events, stats = events_from_decoded(decoded)
    comps = components(events)
    print(f"{stats['transfers']} private transfers between distinct owners, {len(comps)} components")
    print(f"self-transacts ignored: {stats['self_transacts']}, unattributed outflows dropped: {stats['unattributed_outflows']}")

    # Each component is saved as soon as it is solved, so an interrupted run resumes where it stopped.
    mode_tag = "slack" if initial_slack else "zero"
    parts_dir = DATA_DIR / f"infer_parts_{mode_tag}_v3"
    parts_dir.mkdir(parents=True, exist_ok=True)
    ordered = sorted(comps, key=lambda c: (-len(c), min(c)))
    for i, comp in enumerate(ordered):
        part = parts_dir / f"comp_{i:05d}.parquet"
        if part.exists():
            continue
        t0 = time.time()
        res = solve_component(comp, events, initial_slack=initial_slack)
        for r in res:
            r["component"] = i
            r["component_size"] = len(comp)
        if res:
            pl.DataFrame(res, infer_schema_length=None).write_parquet(part)
        else:
            part.touch()
        print(f"  component {i}: {len(comp)} owners, {len(res)} transfers, {time.time() - t0:.1f}s", flush=True)
    results = []
    for part in sorted(parts_dir.glob("comp_*.parquet")):
        if part.stat().st_size:
            results += pl.read_parquet(part).to_dicts()
    df = pl.DataFrame(results, infer_schema_length=None)
    df.write_parquet(INFERENCE_FILE)

    # Dominant owner by appearances in transfers: report metrics with and without it.
    appear = Counter(list(df["sender"]) + list(df["recipient"]))
    top, _ = appear.most_common(1)[0]
    without = df.filter((pl.col("sender") != top) & (pl.col("recipient") != top))
    m_all, m_wo = _metrics(df), _metrics(without)
    mode = "unknown starting balances allowed" if initial_slack else "zero starting balances (full history)"
    lines = [
        "# Amount inference: aggregate results", "",
        f"Mode: {mode}.", "",
        "| metric | all transfers | excluding most active owner |",
        "| --- | --- | --- |",
    ]
    for k in m_all:
        lines.append(f"| {k} | {m_all.get(k)} | {m_wo.get(k)} |")
    text = "\n".join(lines) + "\n"
    SUMMARY_FILE.write_text(text)
    print(text)
    print(f"Per-transfer results (private): {INFERENCE_FILE}")
