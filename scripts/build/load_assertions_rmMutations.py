import csv
import os
import sys
import time
from pathlib import Path
from neo4j import GraphDatabase
from tqdm import tqdm

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "musclekg" / "paths.py").exists())))   # repo root
from musclekg import paths

# ---- CONFIG (connection: env NEO4J_URI / NEO4J_USER / NEO4J_PASSWORD) ----
NEO4J_URI = os.environ.get("NEO4J_URI", "bolt://localhost:7690")
NEO4J_USER = os.environ.get("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "musclekg_password_2026")
TSV_PATH = sys.argv[1] if len(sys.argv) > 1 else str(paths.ASSERTIONS_RMMUT)
BATCH_SIZE = 500

csv.field_size_limit(sys.maxsize)

# Columns that should be cast to numbers rather than left as strings.
NUMERIC_COLUMNS = {
    "evidence_count", "source_db_count", "context_source_db_count",
    "effective_source_db_count", "confidence_mean", "confidence_max",
    "score_num_max", "score_num_mean", "tier_a_evidence_count",
    "tier_b_evidence_count", "tier_c_evidence_count",
    "database_backed_source_count", "variant_projection_source_count",
    "text_or_weak_source_count", "metadata_only_source_count",
    "support_score", "assertion_confidence", "pmid_count",
    "confidence", "source_db_count_resolved",
}

BOOLEAN_COLUMNS = {"direct_single_source", "effective_single_source", "has_evidence_text"}


def coerce_row(row: dict) -> dict:
    out = {}
    for k, v in row.items():
        if v == "" or v is None:
            out[k] = None
        elif k in NUMERIC_COLUMNS:
            try:
                out[k] = float(v)
            except ValueError:
                out[k] = v  # leave as-is if it doesn't actually parse as a number
        elif k in BOOLEAN_COLUMNS:
            out[k] = v.strip().lower() == "true"
        else:
            out[k] = v
    return out


def discover_node_label(session):
    result = session.run(
        "MATCH (n) WHERE n.canonical_node_id IS NOT NULL "
        "RETURN labels(n) AS labels LIMIT 1"
    )
    record = result.single()
    if record is None:
        raise RuntimeError("No node with canonical_node_id found — check your DB connection/data.")
    labels = record["labels"]
    if not labels:
        raise RuntimeError("Matched node has no labels — cannot build an index on it.")
    return labels[0]


def ensure_index(session, label):
    session.run(
        f"CREATE INDEX canonical_node_id_idx IF NOT EXISTS "
        f"FOR (n:`{label}`) ON (n.canonical_node_id)"
    )


def build_merge_query(label):
    # The label is included in both MATCH clauses so the planner can use
    # the canonical_node_id index (NodeIndexSeek) instead of a full scan.
    return f"""
UNWIND $rows AS row
CALL (row) {{
  MATCH (a:`{label}` {{canonical_node_id: row.source_node_id}})
  MATCH (b:`{label}` {{canonical_node_id: row.target_node_id}})
  CALL apoc.merge.relationship(a, row.predicate, {{assertion_id: row.assertion_id}}, row, b, row)
  YIELD rel
  RETURN rel
}}
RETURN count(rel) AS merged
"""


def count_data_rows(path):
    with open(path, "r", encoding="utf-8") as f:
        return sum(1 for _ in f) - 1


def load(driver, tsv_path, batch_size, label):
    merge_query = build_merge_query(label)
    total_rows = 0
    total_merged = 0
    start = time.time()

    tsv_path = os.path.expanduser(tsv_path)
    row_count = count_data_rows(tsv_path)

    with open(tsv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        batch = []

        def flush(batch):
            nonlocal total_merged
            if not batch:
                return
            with driver.session() as session:
                result = session.run(merge_query, rows=batch)
                total_merged += result.single()["merged"]

        with tqdm(total=row_count, unit="row", desc="Loading assertions") as pbar:
            for row in reader:
                batch.append(coerce_row(row))
                total_rows += 1
                pbar.update(1)
                if len(batch) >= batch_size:
                    flush(batch)
                    batch = []
                    pbar.set_postfix(merged=total_merged)
            flush(batch)
            pbar.set_postfix(merged=total_merged)

    elapsed = time.time() - start
    print(f"\nTotal rows in file:        {total_rows:,}")
    print(f"Relationships merged:      {total_merged:,}")
    print(f"Elapsed:                   {elapsed:.1f}s")
    if total_merged < total_rows:
        gap = total_rows - total_merged
        print(f"\nWARNING: {gap:,} row(s) did not find both endpoint nodes in the "
              f"graph and were skipped.")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in ("-h", "--help"):
        print("Usage: python load_assertions_rmMutations.py [assertions.tsv]"); sys.exit(0)
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

    with driver.session() as session:
        label = discover_node_label(session)
        print(f"Discovered node label: {label} -> ensuring index on canonical_node_id")
        ensure_index(session, label)
        print("Waiting for index to finish building (can take a while on a large graph)...")
        session.run("CALL db.awaitIndexes(600)")
        print("Index is online.")

    load(driver, TSV_PATH, BATCH_SIZE, label)
    driver.close()