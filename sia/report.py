"""Aggregate-only summary of the indexed events. No per-address output."""
import polars as pl

from .config import DECIMALS, EVENTS_FILE, REPORT_FILE


def _md(df: pl.DataFrame) -> str:
    cols = df.columns
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for row in df.iter_rows():
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def run() -> None:
    if not EVENTS_FILE.exists():
        raise SystemExit("No events yet. Run: python -m sia classify")
    df = pl.read_parquet(EVENTS_FILE).with_columns(
        pl.from_epoch("block_time", time_unit="s").dt.date().alias("day")
    )
    n = df.height
    first, last = df["day"].min(), df["day"].max()

    by_kind = df.group_by("kind").len().with_columns((pl.col("len") / n * 100).round(1).alias("pct")).sort("len", descending=True)

    boundary = df.filter(pl.col("kind") != "internal")
    by_asset = (
        boundary.with_columns((pl.col("amount_base_units") / (10 ** pl.col("asset").replace_strict(DECIMALS, default=0)).cast(pl.Float64)).alias("amount"))
        .group_by("kind", "asset")
        .agg(pl.len().alias("count"), pl.col("amount").sum().round(2).alias("total"), pl.col("amount").median().round(4).alias("median"))
        .sort("kind", "asset")
    )

    daily = df.group_by("day").agg(
        pl.len().alias("total"),
        (pl.col("kind") == "internal").sum().alias("internal"),
        (pl.col("kind") == "deposit").sum().alias("deposit"),
        (pl.col("kind") == "withdraw").sum().alias("withdraw"),
    ).sort("day")

    # Concentration: what share of transactions do the busiest fee payers account for?
    payers = df.group_by("fee_payer").len().sort("len", descending=True)
    top_shares = [round(payers["len"].head(k).sum() / n * 100, 1) for k in (1, 5, 10)]

    # Distinct public participants at the boundary (count only).
    distinct_cp = boundary["counterparty"].drop_nulls().n_unique()

    text = f"""# Privacy Rings: aggregate snapshot

Period: {first} to {last}, {n} successful transactions.

## Operation mix

{_md(by_kind)}

Internal operations per public boundary event: {round(by_kind.filter(pl.col('kind') == 'internal')['len'].sum() / max(boundary.height, 1), 2)}

## Public deposits and withdrawals by asset

{_md(by_asset)}

Distinct public addresses at the boundary: {distinct_cp}

## Fee-payer concentration

Share of all transactions paid by the top 1 / 5 / 10 fee payers: {top_shares[0]}% / {top_shares[1]}% / {top_shares[2]}%.
Distinct fee payers: {payers.height}.

## Daily activity

{_md(daily)}
"""
    REPORT_FILE.write_text(text)
    print(text)
    print(f"Saved to {REPORT_FILE}")
