#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def tsv_to_parquet(tsv_path: Path, out_path: Path, chunksize: int = 250_000) -> int:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise SystemExit("pyarrow is required for Parquet export: pip install pyarrow") from exc

    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    total = 0
    for chunk in pd.read_csv(tsv_path, sep="\t", dtype=str, chunksize=chunksize, keep_default_na=False):
        table = pa.Table.from_pandas(chunk, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(out_path, table.schema, compression="zstd")
        writer.write_table(table)
        total += len(chunk)
    if writer is not None:
        writer.close()
    return total


def main() -> None:
    ap = argparse.ArgumentParser(description="Export MuscleKG TSV tables to Apache Parquet.")
    ap.add_argument("--nodes", type=Path, default=Path("data/base/nodes_rmMutations_strict_connected.tsv"))
    ap.add_argument("--edges", type=Path, default=Path("data/base/assertions_rmMutations.tsv"))
    ap.add_argument("--out-dir", type=Path, default=Path("output/parquet"))
    args = ap.parse_args()

    n_nodes = tsv_to_parquet(args.nodes, args.out_dir / "nodes.parquet")
    print(f"Wrote {n_nodes:,} nodes -> {args.out_dir / 'nodes.parquet'}")
    n_edges = tsv_to_parquet(args.edges, args.out_dir / "edges.parquet")
    print(f"Wrote {n_edges:,} edges -> {args.out_dir / 'edges.parquet'}")


if __name__ == "__main__":
    main()
