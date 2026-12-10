"""Single-pass ship-contiguous deduplication and sorting of raw AIS pings.

Reads each raw `*_pings.parquet` once (streaming by row group so memory stays
bounded), deduplicates `(ship_id, ts)` keeping the first observation, sorts
each ship chronologically, and writes `data/processed/{split}_clean_pings.parquet`.
Downstream feature families reuse this cache rather than re-deduplicating raw data.
"""
import os

for _var in ("POLARS_MAX_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "2")

import argparse
from pathlib import Path

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]


def build_clean_pings(
    split: str,
    raw_dir: Path | None = None,
    out_dir: Path | None = None,
    pings_path: Path | None = None,
    output_path: Path | None = None,
) -> Path:
    """Stream raw pings, deduplicate (ship_id, ts), sort per ship, and write cache."""
    raw = Path(raw_dir or ROOT / "data/raw")
    out = Path(out_dir or ROOT / "data/processed")
    src = Path(pings_path or raw / f"{split}_pings.parquet")
    dest = Path(output_path or out / f"{split}_clean_pings.parquet")
    dest.parent.mkdir(parents=True, exist_ok=True)

    pf = pq.ParquetFile(src)
    carry = None
    writer = None
    total_rows = 0
    seen_ships: set[str] = set()
    try:
        for i in range(pf.num_row_groups):
            df = pl.from_arrow(pf.read_row_group(i))
            if carry is not None:
                df = pl.concat([carry, df])
            last_ship = df["ship_id"][-1]
            if i < pf.num_row_groups - 1:
                carry = df.filter(pl.col("ship_id") == last_ship)
                complete = df.filter(pl.col("ship_id") != last_ship)
            else:
                carry = None
                complete = df
            if not len(complete):
                continue
            cleaned = (
                complete.unique(subset=["ship_id", "ts"], keep="first", maintain_order=True)
                .sort(["ship_id", "ts"])
            )
            batch_ships = set(cleaned["ship_id"].unique().to_list())
            if seen_ships & batch_ships:
                raise ValueError(f"Non-contiguous ship_id detected in {src}")
            seen_ships.update(batch_ships)
            arrow_tbl = cleaned.to_arrow()
            if writer is None:
                writer = pq.ParquetWriter(dest, arrow_tbl.schema, compression="zstd")
            writer.write_table(arrow_tbl)
            total_rows += len(cleaned)
            print(f"clean_pings {split}: group {i + 1}/{pf.num_row_groups}, rows={total_rows:,}", flush=True)
    finally:
        if writer is not None:
            writer.close()

    print(f"Wrote {dest.name}: {total_rows:,} deduplicated rows, {len(seen_ships):,} ships", flush=True)
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", nargs="+", default=["train", "test", "unlabelled"])
    parser.add_argument("--raw", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed")
    args = parser.parse_args()
    for split in args.splits:
        build_clean_pings(split, raw_dir=args.raw, out_dir=args.output)


if __name__ == "__main__":
    main()
