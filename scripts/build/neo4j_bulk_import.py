#!/usr/bin/env python3
import os
import sys
import time
import argparse
import pandas as pd
from neo4j import GraphDatabase
from pathlib import Path
from typing import Optional, Set
import logging

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "musclekg" / "paths.py").exists())))   # repo root
from musclekg import paths
from load_assertions_rmMutations import coerce_row, build_merge_query   # same edge load as the overlay loader

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

NODE_LABEL = "Node"   # shared label: one canonical_node_id index covers every node type


class Neo4jBulkImporter:

    def __init__(self, uri: str, username: str, password: str,
                 nodes_file: Optional[str] = None, edges_file: Optional[str] = None):
        self.uri = uri
        self.username = username
        self.password = password
        self.driver = None
        self.nodes_file = str(nodes_file or paths.NODES_RMMUT)
        self.edges_file = str(edges_file or paths.ASSERTIONS_RMMUT)

        self.stats = {
            'nodes_imported': 0,
            'relationships_imported': 0,
            'node_errors': 0,
            'edge_errors': 0,
        }

    def connect(self):
        try:
            self.driver = GraphDatabase.driver(self.uri, auth=(self.username, self.password))
            self.driver.verify_connectivity()
            logger.info(f"✅ Connected to Neo4j at {self.uri}")
        except Exception as e:
            logger.error(f"❌ Failed to connect to Neo4j: {e}")
            raise

    def disconnect(self):
        if self.driver:
            self.driver.close()
            logger.info("✅ Disconnected from Neo4j")

    def create_indexes(self):
        logger.info("📊 Creating indexes...")
        indexes = [
            # same name/definition as load_assertions_rmMutations.py, so its ensure_index() is a no-op
            f"CREATE INDEX canonical_node_id_idx IF NOT EXISTS FOR (n:{NODE_LABEL}) ON (n.canonical_node_id)",
            f"CREATE INDEX IF NOT EXISTS FOR (n:{NODE_LABEL}) ON (n.entity_type)",
            f"CREATE INDEX IF NOT EXISTS FOR (n:{NODE_LABEL}) ON (n.name)",
        ]
        with self.driver.session() as session:
            for q in indexes:
                session.run(q)
                logger.info(f"  ✓ {q}")
            session.run("CALL db.awaitIndexes(600)")
        logger.info("✅ Indexes online\n")

    def edge_endpoints(self, max_rows: Optional[int] = None) -> Set[str]:
        logger.info(f"🔎 Collecting edge endpoints from {self.edges_file} ...")
        ends: Set[str] = set()
        rows = 0
        for chunk in pd.read_csv(self.edges_file, sep='\t', usecols=['source_node_id', 'target_node_id'],
                                 dtype=str, chunksize=1_000_000, nrows=max_rows):
            ends.update(chunk['source_node_id'].dropna())
            ends.update(chunk['target_node_id'].dropna())
            rows += len(chunk)
        logger.info(f"  {rows:,} edges use {len(ends):,} distinct nodes\n")
        return ends

    def import_nodes_batch(self, batch_size: int = 10000, keep: Optional[Set[str]] = None):
        logger.info(f"🔄 Importing nodes from {self.nodes_file} (batch size: {batch_size:,})...")
        query = f"""
        UNWIND $rows AS row
        MERGE (n:{NODE_LABEL} {{canonical_node_id: row.id}})
        SET n += row.props
        SET n:$(row.type)
        """
        start = time.time()
        rows_read = 0
        next_report = 100_000
        for chunk in pd.read_csv(self.nodes_file, sep='\t', chunksize=batch_size, dtype=str):
            rows_read += len(chunk)
            if keep is not None:
                chunk = chunk[chunk['canonical_node_id'].isin(keep)]
            if chunk.empty:
                continue
            rows = [{'id': r['canonical_node_id'], 'type': r['entity_type'],
                     'props': {k: v for k, v in r.items() if pd.notna(v) and v != ''}}
                    for r in chunk.to_dict('records')]
            try:
                with self.driver.session() as session:
                    session.run(query, rows=rows).consume()
                self.stats['nodes_imported'] += len(rows)
            except Exception as e:
                self.stats['node_errors'] += len(rows)
                logger.warning(f"  ⚠ node batch failed ({len(rows)} rows, first id {rows[0]['id']}): {e}")
            if self.stats['nodes_imported'] >= next_report:
                rate = self.stats['nodes_imported'] / (time.time() - start)
                logger.info(f"  Progress: {self.stats['nodes_imported']:,} nodes ({rate:.0f} nodes/sec, "
                            f"{rows_read:,} table rows read)")
                next_report += 100_000
        elapsed = time.time() - start
        logger.info(f"✅ Imported {self.stats['nodes_imported']:,} nodes in {elapsed:.1f}s "
                    f"({self.stats['node_errors']:,} failed)\n")

    def import_edges_batch(self, batch_size: int = 2000, max_rows: Optional[int] = None):
        logger.info(f"🔄 Importing relationships from {self.edges_file} (batch size: {batch_size:,})...")
        query = build_merge_query(NODE_LABEL)
        start = time.time()
        rows_read = 0
        next_report = 250_000
        for chunk in pd.read_csv(self.edges_file, sep='\t', chunksize=batch_size, dtype=str,
                                 keep_default_na=False, nrows=max_rows):
            rows = [coerce_row(r) for r in chunk.to_dict('records')]
            rows_read += len(rows)
            try:
                with self.driver.session() as session:
                    merged = session.run(query, rows=rows).single()['merged']
                self.stats['relationships_imported'] += merged
                self.stats['edge_errors'] += len(rows) - merged    # rows whose endpoints were not found
            except Exception as e:
                self.stats['edge_errors'] += len(rows)
                logger.warning(f"  ⚠ edge batch failed ({len(rows)} rows, first {rows[0]['assertion_id']}): {e}")
            if rows_read >= next_report:
                rate = rows_read / (time.time() - start)
                logger.info(f"  Progress: {rows_read:,} rows, {self.stats['relationships_imported']:,} merged "
                            f"({rate:.0f} rows/sec, {self.stats['edge_errors']:,} not loaded)")
                next_report += 250_000
        elapsed = time.time() - start
        logger.info(f"✅ Imported {self.stats['relationships_imported']:,} relationships from {rows_read:,} rows "
                    f"in {elapsed:.1f}s ({self.stats['edge_errors']:,} not loaded)\n")

    def validate_import(self):
        logger.info("🔍 Validating import...")
        with self.driver.session() as session:
            node_count = session.run("MATCH (n) RETURN count(n) AS c").single()['c']
            rel_count = session.run("MATCH ()-[r]->() RETURN count(r) AS c").single()['c']
            logger.info(f"  - Total nodes: {node_count:,}")
            logger.info(f"  - Total relationships: {rel_count:,}")
            labels = session.run(f"MATCH (n:{NODE_LABEL}) UNWIND labels(n) AS l WITH l WHERE l <> '{NODE_LABEL}' "
                                 "RETURN l, count(*) AS c ORDER BY c DESC").values()
            logger.info(f"  - Node labels ({len(labels)}): " + ", ".join(f"{l} {c:,}" for l, c in labels))
            rels = session.run("CALL db.relationshipTypes() YIELD relationshipType AS t "
                               "CALL (t) { MATCH ()-[r]->() WHERE type(r) = t RETURN count(r) AS c } "
                               "RETURN t, c ORDER BY c DESC").values()
            logger.info(f"  - Relationship types ({len(rels)}): " + ", ".join(f"{t} {c:,}" for t, c in rels))
        logger.info("")

    def run_import(self, import_nodes: bool = True, import_edges: bool = True,
                   max_rows: Optional[int] = None, batch_size: int = 10000, all_nodes: bool = False):
        t0 = time.time()
        try:
            self.connect()
            self.create_indexes()
            if import_nodes:
                keep = None if all_nodes else self.edge_endpoints(max_rows)
                self.import_nodes_batch(batch_size=batch_size, keep=keep)
            if import_edges:
                self.import_edges_batch(batch_size=max(batch_size // 5, 500), max_rows=max_rows)
            self.validate_import()

            logger.info("=" * 70)
            logger.info("✅ IMPORT COMPLETE")
            logger.info("=" * 70)
            logger.info(f"  Nodes imported: {self.stats['nodes_imported']:,} ({self.stats['node_errors']:,} failed)")
            logger.info(f"  Relationships imported: {self.stats['relationships_imported']:,} "
                        f"({self.stats['edge_errors']:,} not loaded)")
            logger.info(f"  Total time: {(time.time() - t0) / 60:.1f} min")
            logger.info("=" * 70 + "\n")
        except Exception as e:
            logger.error(f"❌ Import failed: {e}")
            raise
        finally:
            self.disconnect()


def main():
    parser = argparse.ArgumentParser(description='Import MuscleKG data to Neo4j')
    parser.add_argument('--uri', default=os.environ.get('NEO4J_URI', 'bolt://localhost:7690'), help='Neo4j URI')
    parser.add_argument('--username', default=os.environ.get('NEO4J_USER', 'neo4j'), help='Neo4j username')
    parser.add_argument('--password', default=os.environ.get('NEO4J_PASSWORD', 'musclekg_password_2026'),
                        help='Neo4j password')
    parser.add_argument('--nodes-file', help=f'nodes TSV (default {paths.NODES_RMMUT})')
    parser.add_argument('--edges-file', help=f'edges TSV (default {paths.ASSERTIONS_RMMUT})')
    parser.add_argument('--import-nodes', action='store_true', help='Import nodes only')
    parser.add_argument('--import-edges', action='store_true', help='Import edges only')
    parser.add_argument('--full', action='store_true', help='Import nodes and edges (the default)')
    parser.add_argument('--all-nodes', action='store_true',
                        help='Load every row of the nodes table, not only nodes used by the edges')
    parser.add_argument('--max-rows', type=int, help='Use only the first N edges (and their nodes), for testing')
    parser.add_argument('--batch-size', type=int, default=10000, help='Node batch size (edges use 1/5 of it)')
    args = parser.parse_args()

    only_one = args.import_nodes != args.import_edges and not args.full
    import_nodes = args.import_nodes if only_one else True
    import_edges = args.import_edges if only_one else True

    try:
        importer = Neo4jBulkImporter(uri=args.uri, username=args.username, password=args.password,
                                     nodes_file=args.nodes_file, edges_file=args.edges_file)
        importer.run_import(import_nodes=import_nodes, import_edges=import_edges,
                            max_rows=args.max_rows, batch_size=args.batch_size, all_nodes=args.all_nodes)
    except Exception as e:
        logger.error(f"❌ Error: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()
