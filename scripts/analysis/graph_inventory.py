#!/usr/bin/env python3
import os
import sys
import json
import re
import argparse
import logging
from pathlib import Path
from datetime import datetime

import pandas as pd
from neo4j import GraphDatabase

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "musclekg" / "paths.py").exists())))   # repo root
from musclekg import paths
import ontology

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

TABLE_NAMES = [
    "schema", "node_counts", "edge_counts", "oregano", "confidence_stats",
    "degree_stats", "source_contribution", "same_as_collapse", "tissue_duplicates", "ontology_coverage",
]


# Table 9: node type -> (reference namespace as returned by _namespace(), kind). Types without a standard identifier
# system (HPA location vocabularies) are left out and reported as "source vocabulary".
REFERENCE_NAMESPACE = {
    "Gene": ("ENSEMBL", "database identifier"), "Protein": ("UNIPROT", "database identifier"),
    "PTM": ("SITE", "database identifier"), "Complex": ("CORUM", "database identifier"),
    "Compound": ("CHEMBL", "database identifier"), "Drug": ("DCID", "database identifier"),
    "Entity": ("CHEBI", "OBO ontology"), "Pathway": ("REACTOME", "database identifier"),
    "GOTerm": ("GO", "OBO ontology"), "CellType": ("CL", "OBO ontology"), "Tissue": ("UBERON", "OBO ontology"),
    "Dataset": ("HUBMAP", "database identifier"), "Disease": ("MONDO", "OBO ontology"),
    "Phenotype": ("HP", "OBO ontology"), "SideEffect": ("UMLS", "terminology"), "Trait": ("OBA", "OBO ontology"),
}
REFERENCE_LABEL = {"ENSEMBL": "Ensembl", "UNIPROT": "UniProt", "SITE": "UniProt site (PTM)", "CHEMBL": "ChEMBL",
                   "DCID": "DrugCentral", "CHEBI": "ChEBI", "REACTOME": "Reactome", "HUBMAP": "HuBMAP"}
_UNIPROT_RX = re.compile(r"^([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9]([A-Z][A-Z0-9]{2}[0-9]){1,2})(-\d+)?$")


def _namespace(entity_type: str, rest: str) -> str:
    if ":" in rest:
        return rest.split(":", 1)[0].upper()
    if entity_type == "Gene":
        return "ENSEMBL" if rest.startswith("ENSG") else "gene symbol"
    if entity_type == "Protein":
        if _UNIPROT_RX.match(rest):
            return "UNIPROT"
        if rest.startswith("HPA"):
            return "HPA hashed id (no UniProt match)"
    if entity_type == "Pathway" and rest.startswith("R-"):
        return "REACTOME"
    if entity_type == "Compound" and re.match(r"^[CD]\d+$", rest):
        return "MeSH"
    if entity_type == "Drug" and rest.startswith("CID"):
        return "PubChem CID (SIDER)"
    if entity_type == "Tissue":
        return "source tissue name"
    m = re.match(r"[A-Za-z]+", rest)
    return m.group(0).upper() if m else "other"


def connect(uri, user, password):
    driver = GraphDatabase.driver(uri, auth=(user, password))
    driver.verify_connectivity()
    logger.info(f"Connected to Neo4j at {uri}")
    with driver.session() as session:
        for record in session.run("CALL dbms.components() YIELD name, versions RETURN name, versions"):
            logger.info(f"  {record['name']} v{record['versions'][0]}")
    return driver


def run_df(driver, query, params=None):
    with driver.session() as session:
        result = session.run(query, params or {})
        keys = result.keys()   # keep the columns even when no rows match (e.g. on the sample graph)
        return pd.DataFrame([r.values() for r in result], columns=keys)


class Inventory:

    def __init__(self, driver, out_dir: Path, apply_fixes: bool):
        self.driver = driver
        self.out_dir = out_dir
        self.apply_fixes = apply_fixes
        self.exported_files = []
        self.node_labels = []
        self.rel_types = []
        self.total_nodes = 0
        self.total_nodes_excl_ptm = 0
        self.total_edges = 0
        self.rel_prop_presence = None

    def run_df(self, query, params=None):
        return run_df(self.driver, query, params)

    def save_table(self, df, name, fmt="csv"):
        path = self.out_dir / f"{name}.{fmt}"
        if fmt == "csv":
            df.to_csv(path, index=False)
        elif fmt == "json":
            df.to_json(path, orient="records", indent=2)
        self.exported_files.append(path)
        logger.info(f"  saved {name} ({len(df):,} rows) -> {path.name}")
        return df

    # ── Table steps ────────────────────────────────────────────────────────────

    def step_schema(self):
        try:
            apoc_stats = self.run_df(
                "CALL apoc.meta.stats() YIELD labels, relTypesCount, nodeCount, relCount "
                "RETURN labels, relTypesCount, nodeCount, relCount"
            )
            logger.info("APOC available:\n" + apoc_stats.to_string())
        except Exception as e:
            logger.info(f"APOC not available, falling back to plain Cypher: {e}")

        self.node_labels = self.run_df(
            "MATCH (n) UNWIND labels(n) AS lbl WITH DISTINCT lbl WHERE lbl <> 'Node' RETURN lbl ORDER BY lbl"
        )["lbl"].tolist()
        logger.info(f"{len(self.node_labels)} node labels (excl. 'Node'): {self.node_labels}")

        self.rel_types = self.run_df(
            "MATCH ()-[r]->() RETURN DISTINCT type(r) AS rel_type ORDER BY rel_type"
        )["rel_type"].tolist()
        logger.info(f"{len(self.rel_types)} relationship types: {self.rel_types}")

        node_props = ["canonical_node_id", "entity_type", "name", "source", "node_type"]
        node_presence = self.run_df(
            "MATCH (n) RETURN count(n) AS total_nodes, " +
            ", ".join(f"sum(CASE WHEN n.{p} IS NOT NULL THEN 1 ELSE 0 END) AS has_{p}" for p in node_props)
        )
        self.save_table(node_presence, "node_property_presence")

        rel_props = ["assertion_id", "confidence_mean", "evidence_count", "pmid_count",
                     "source_dbs", "source", "evidence_tier", "corroboration_level"]
        self.rel_prop_presence = self.run_df(
            "MATCH ()-[r]->() RETURN count(r) AS total_edges, " +
            ", ".join(f"sum(CASE WHEN r.{p} IS NOT NULL THEN 1 ELSE 0 END) AS has_{p}" for p in rel_props)
        )
        self.save_table(self.rel_prop_presence, "relationship_property_presence")
        for col in self.rel_prop_presence.columns:
            if col.startswith("has_") and self.rel_prop_presence.loc[0, col] == 0:
                logger.warning(f"  {col} = 0: that property is not populated on this live graph")

    def step_node_counts(self):
        nodes_by_type = self.run_df(
            "MATCH (n) RETURN n.entity_type AS entity_type, count(n) AS n_nodes"
        )
        self.total_nodes = int(nodes_by_type["n_nodes"].sum())
        ptm_nodes = int(nodes_by_type.loc[nodes_by_type["entity_type"] == "PTM", "n_nodes"].sum())
        self.total_nodes_excl_ptm = self.total_nodes - ptm_nodes
        logger.info(f"Total nodes: {self.total_nodes:,} | distinct entity_type values: {len(nodes_by_type)}")
        logger.info(f"  PTM sites are degree-1 leaves (one has_ptm_site edge each) and add no multi-hop "
                    f"connectivity: {ptm_nodes:,} / {self.total_nodes:,} ({100 * ptm_nodes / self.total_nodes:.1f}%) "
                    f"of nodes; excluding them leaves {self.total_nodes_excl_ptm:,} nodes")
        nodes_by_type = ontology.order_by_ontology(nodes_by_type, "entity_type")   # ontology level, not count
        self.save_table(nodes_by_type, "node_type_breakdown")

        label_vs_type = self.run_df("""
            MATCH (n) UNWIND labels(n) AS lbl WITH n, lbl WHERE lbl <> 'Node'
            RETURN n.entity_type AS entity_type, lbl AS dynamic_label, count(*) AS n
        """)
        label_vs_type = ontology.order_by_ontology(label_vs_type, "entity_type")   # ontology level, not count
        self.save_table(label_vs_type, "node_label_vs_entity_type")
        mismatches = label_vs_type[label_vs_type["entity_type"] != label_vs_type["dynamic_label"]]
        if len(mismatches):
            logger.warning(f"{len(mismatches)} rows where entity_type != dynamic label — see node_label_vs_entity_type.csv")

    def step_edge_counts(self):
        edges_by_triple = self.run_df("""
            MATCH (a)-[r]->(b)
            RETURN type(r) AS edge_type, a.entity_type AS source_type, b.entity_type AS target_type, count(r) AS n_edges
        """)
        self.total_edges = int(edges_by_triple["n_edges"].sum())
        logger.info(f"Total edges: {self.total_edges:,} | distinct relationship types: {edges_by_triple['edge_type'].nunique()}")
        # ontology level by source-type endpoint, not count (resolves same_as/is_a per triple)
        edges_by_triple = ontology.order_by_ontology(edges_by_triple, "edge_type", kind="edge", type_col="source_type")
        self.save_table(edges_by_triple, "edge_triple_breakdown")

        edge_type_totals = edges_by_triple.groupby("edge_type", as_index=False)["n_edges"].sum()
        edge_type_totals = ontology.order_by_ontology(edge_type_totals, "edge_type", kind="edge")
        self.save_table(edge_type_totals, "edge_type_totals")

    def step_oregano(self):
        oreg = self.run_df("""
            MATCH ()-[r]->() WHERE r.ingest_tag STARTS WITH 'oregano'
            RETURN type(r) AS rel, r.ingest_tag AS tag, r.source AS source, count(r) AS n
        """)
        oreg = ontology.order_by_ontology(oreg, "rel", kind="edge")   # ontology level, not count
        self.save_table(oreg, "oregano_edge_stats")

        oreg2 = self.run_df("""
            MATCH ()-[r]->() WHERE r.ingested_by IS NOT NULL AND 'SIDER' IN coalesce(r.source_dbs, [])
            RETURN type(r) AS relation, r.source AS source, r.ingest_tag AS tag, count(r) AS n
        """)
        oreg2 = ontology.order_by_ontology(oreg2, "relation", kind="edge")   # ontology level, not count
        self.save_table(oreg2, "oregano_additions")

    def step_confidence_stats(self):
        conf_stats = self.run_df("""
            MATCH ()-[r]->() WHERE r.confidence_mean IS NOT NULL
            RETURN type(r) AS relationship_type, count(*) AS n_edges,
                   round(avg(r.confidence_mean), 4) AS mean_confidence,
                   round(stdev(r.confidence_mean), 4) AS stdev_confidence,
                   round(min(r.confidence_mean), 4) AS min_confidence,
                   round(max(r.confidence_mean), 4) AS max_confidence
        """)
        conf_stats = ontology.order_by_ontology(conf_stats, "relationship_type", kind="edge")   # ontology level, not mean
        self.save_table(conf_stats, "confidence_stats_by_relationship")

    def step_degree_stats(self):
        # n_degree_gt_5000 (HUB_DEGREE): hub nodes per type — the same degree cutoff the benchmark's evidence retrieval
        # uses to skip hubs (musclekg_mcq.Config.facts_max_other_degree / same_as_max_degree)
        degree_stats = self.run_df("""
            MATCH (n)
            WITH n, COUNT { (n)-[]->() } AS out_deg, COUNT { ()-[]->(n) } AS in_deg
            RETURN n.entity_type AS node_type, count(n) AS n_nodes,
                   round(avg(out_deg + in_deg), 3) AS mean_degree, round(stDev(out_deg + in_deg), 3) AS stdev_degree,
                   min(out_deg + in_deg) AS min_degree, max(out_deg + in_deg) AS max_degree,
                   round(avg(out_deg), 3) AS mean_out_degree, round(avg(in_deg), 3) AS mean_in_degree,
                   sum(CASE WHEN out_deg + in_deg > $hub THEN 1 ELSE 0 END) AS n_hub
        """, {"hub": HUB_DEGREE}).rename(columns={"n_hub": f"n_degree_gt_{HUB_DEGREE}"})
        degree_stats = ontology.order_by_ontology(degree_stats, "node_type")   # ontology level, not mean degree
        self.save_table(degree_stats, "degree_stats_by_node_type")

    def step_source_contribution(self):
        # Grouped by `source` (a database name), not by node/relationship type — no ontology level
        # applies, so these tables keep their original count-based order.
        node_source_totals = self.run_df("""
            MATCH (n) WHERE n.source IS NOT NULL
            WITH n.source AS source, n.entity_type AS node_type, count(*) AS k
            ORDER BY source, k DESC
            RETURN source, sum(k) AS n_nodes,
                   reduce(s = '', t IN collect(node_type) | s + CASE WHEN s = '' THEN '' ELSE '; ' END + t) AS node_types
        """)
        if self.rel_prop_presence is not None and self.rel_prop_presence.loc[0, "has_source"] > 0:
            edge_source_totals = self.run_df("""
                MATCH ()-[r]->() WHERE r.source IS NOT NULL
                WITH r.source AS source, type(r) AS rel_type, count(*) AS k
                ORDER BY source, k DESC
                RETURN source, sum(k) AS n_edges,
                       reduce(s = '', t IN collect(rel_type) | s + CASE WHEN s = '' THEN '' ELSE '; ' END + t) AS relationship_types
            """)
        else:
            logger.warning("No 'source' property on relationships — edge counts in source_contribution will be 0")
            edge_source_totals = pd.DataFrame(columns=["source", "n_edges", "relationship_types"])

        source_contrib = (node_source_totals.merge(edge_source_totals, on="source", how="outer")
                           .fillna({"n_nodes": 0, "n_edges": 0, "node_types": "", "relationship_types": ""})
                           .astype({"n_nodes": int, "n_edges": int})
                           .sort_values("n_edges", ascending=False).reset_index(drop=True)
                           [["source", "n_nodes", "node_types", "n_edges", "relationship_types"]])
        self.save_table(source_contrib, "source_contribution")

        edge_credit = self.run_df("""
            MATCH ()-[r]->() WHERE r.source IS NOT NULL
            WITH r, CASE
                  WHEN r.source_dbs IS NOT NULL THEN r.source_dbs
                  WHEN r.source_db_list_resolved IS NOT NULL THEN split(toString(r.source_db_list_resolved), '|')
                  ELSE [r.source] END AS dbs
            UNWIND dbs AS db
            WITH db, r.source = 'MULTI_SOURCE' AS shared, type(r) AS rel
            RETURN db AS source,
                   sum(CASE WHEN NOT shared THEN 1 ELSE 0 END) AS edges_sole_source,
                   sum(CASE WHEN shared THEN 1 ELSE 0 END) AS edges_shared,
                   count(*) AS edges_total_credited,
                   reduce(s = '', t IN collect(DISTINCT rel) | s + CASE WHEN s = '' THEN '' ELSE '; ' END + t) AS relationship_types
            ORDER BY edges_total_credited DESC
        """)
        derived = {"IdentifierBridge", "DerivedContext", "DerivedRepair"}
        edge_credit["kind"] = edge_credit["source"].map(lambda s: "derived" if s in derived else "database")
        edge_credit = edge_credit.sort_values(["kind", "edges_total_credited"], ascending=[True, False])
        self.save_table(edge_credit, "source_contribution_credited")

    def step_multi_source_pmid(self):
        if self.rel_prop_presence is not None and self.rel_prop_presence.loc[0, "has_source_dbs"] > 0:
            corroboration = self.run_df("""
                MATCH ()-[r]->()
                WITH type(r) AS edge_type, count(r) AS n_edges,
                     sum(CASE WHEN size(r.source_dbs) >= 2 THEN 1 ELSE 0 END) AS n_multi_source
                WHERE n_multi_source > 0
                RETURN edge_type, n_edges, n_multi_source
            """)
            corroboration["pct_multi_source"] = (corroboration["n_multi_source"] / corroboration["n_edges"] * 100).round(2)
            corroboration = ontology.order_by_ontology(corroboration, "edge_type", kind="edge")   # ontology level, not count
            self.save_table(corroboration, "multi_source_corroboration")
        else:
            logger.warning("No 'source_dbs' property — multi_source_corroboration skipped")

        if self.rel_prop_presence is not None and self.rel_prop_presence.loc[0, "has_pmid_count"] > 0:
            pmid_trace = self.run_df("""
                MATCH ()-[r]->()
                RETURN type(r) AS edge_type, count(r) AS n_edges,
                       sum(CASE WHEN r.pmid_count > 0 THEN 1 ELSE 0 END) AS n_with_pmid
            """)
            pmid_trace["pct_with_pmid"] = (pmid_trace["n_with_pmid"] / pmid_trace["n_edges"] * 100).round(2)
            pmid_trace = pmid_trace[pmid_trace["pct_with_pmid"] > 0].reset_index(drop=True)
            pmid_trace = ontology.order_by_ontology(pmid_trace, "edge_type", kind="edge")   # ontology level, not count
            self.save_table(pmid_trace, "pmid_traceability")
        else:
            logger.warning("No 'pmid_count' property — pmid_traceability skipped")

    def step_apply_derived_repair_fix(self):
        if not self.apply_fixes:
            logger.info("--apply-fixes not set: DerivedRepair source restamp skipped")
            return
        result = self.run_df("""
            MATCH ()-[r:compound_binds_protein]->() WHERE r.source = 'DerivedRepair'
            SET r.source_repair_tag = 'DerivedRepair', r.source_resolution = 'pair_match_evidence_merged',
                r.source = 'ChEMBL', r.source_version = '36'
            RETURN count(r) AS restamped
        """)
        logger.info(f"DerivedRepair -> ChEMBL restamp: {result.to_string(index=False)}")

    def step_drop_redundant_confidence_keys(self):
        if not self.apply_fixes:
            logger.info("--apply-fixes not set: confidence/confidence_max cleanup skipped")
            return
        result = self.run_df("""
            CALL apoc.periodic.iterate(
              "MATCH ()-[r]->() WHERE r.confidence IS NOT NULL OR r.confidence_max IS NOT NULL RETURN r",
              "REMOVE r.confidence, r.confidence_max",
              {batchSize: 50000, parallel: false}
            )
            YIELD batches, total, timeTaken, committedOperations, failedOperations
            RETURN batches, total, timeTaken, committedOperations, failedOperations
        """)
        logger.info(f"Dropped confidence/confidence_max: {result.to_string(index=False)}")
        if len(result) and int(result.loc[0, "failedOperations"]) > 0:
            logger.warning("Some apoc.periodic.iterate batches failed — check errorMessages before trusting this run")

    def step_same_as_collapse(self):
        if "same_as" not in self.rel_types:
            logger.warning("No 'same_as' relationship type in this graph — same_as_collapse skipped")
            return
        import networkx as nx
        same_as_edges = self.run_df("MATCH (a)-[:same_as]->(b) RETURN elementId(a) AS a, elementId(b) AS b")
        g = nx.Graph()
        g.add_edges_from(same_as_edges[["a", "b"]].values)
        n_components = nx.number_connected_components(g)
        n_touched = g.number_of_nodes()
        effective_entities = self.total_nodes - n_touched + n_components
        summary = pd.DataFrame([{
            "same_as_edges": len(same_as_edges), "nodes_touched": n_touched,
            "distinct_components": n_components, "total_nodes": self.total_nodes,
            "effective_distinct_entities": effective_entities,
        }])
        logger.info(summary.to_string(index=False))
        self.save_table(summary, "same_as_collapse_summary")

    def step_tissue_duplicates(self):
        if "Tissue" not in self.node_labels:
            logger.warning("No 'Tissue' label in this graph — tissue_duplicates skipped")
            return
        if self.apply_fixes:
            result = self.run_df("""
                MATCH (t:Tissue) WHERE t.name IS NOT NULL
                WITH toLower(trim(t.name)) AS key, collect(t) AS ts
                WHERE size(ts) > 1
                WITH key, ts, [t IN ts WHERE NOT t.canonical_node_id STARTS WITH 'Tissue:UBERON'] AS named
                WITH key, ts, CASE WHEN size(named) > 0 THEN named ELSE ts END AS cands
                UNWIND cands AS c
                WITH key, ts, c, COUNT { (c)--() } AS deg
                ORDER BY key, deg DESC
                WITH key, ts, collect(c)[0] AS hub
                UNWIND ts AS other
                WITH hub, other WHERE other <> hub AND NOT (other)-[:same_as]-(hub)
                MERGE (other)-[s:same_as]->(hub)
                ON CREATE SET s.source = 'IdentifierBridge', s.assertion_layer = 'IdentifierBridge',
                              s.ingested_by = 'ingest_indications', s.ingest_tag = 'tissue_equiv',
                              s.note = 'tissue name match; star-joined to busiest named node'
                RETURN count(s) AS added
            """)
            logger.info(f"Tissue same_as merge: {result.to_string(index=False)}")
        else:
            logger.info("--apply-fixes not set: Tissue same_as merge skipped")

        tissue_dups = self.run_df("""
            MATCH (t:Tissue) WHERE t.name IS NOT NULL
            WITH toLower(trim(t.name)) AS key, collect(t) AS ts
            WHERE size(ts) > 1
            UNWIND ts AS a UNWIND ts AS b
            WITH key, ts, a, b WHERE elementId(a) < elementId(b)
            OPTIONAL MATCH p = (a)-[:same_as*1..2]-(b)
            WITH key, size(ts) AS n_nodes, [t IN ts | t.canonical_node_id] AS node_ids,
                 count(DISTINCT CASE WHEN p IS NOT NULL THEN [elementId(a), elementId(b)] END) AS pairs_joined,
                 count(DISTINCT [elementId(a), elementId(b)]) AS pairs_total
            RETURN key AS name, n_nodes, node_ids, pairs_joined, pairs_total, pairs_joined = pairs_total AS fully_joined
            ORDER BY fully_joined, n_nodes DESC
        """)
        not_joined = int((~tissue_dups["fully_joined"]).sum()) if len(tissue_dups) else 0
        logger.info(f"{len(tissue_dups)} duplicate-name groups; {not_joined} not fully joined by same_as")
        # Rows are per duplicate-name group within the single Tissue type, not per node/edge type —
        # no ontology level applies, so this table keeps its original count-based order.
        self.save_table(tissue_dups, "tissue_name_duplicates")

    def step_ontology_coverage(self):
        ids = self.run_df("MATCH (n:Node) RETURN n.entity_type AS entity_type, n.canonical_node_id AS cid")
        rest = ids["cid"].str.split(":", n=1).str[1].fillna("")
        ids["namespace"] = [_namespace(t, r) for t, r in zip(ids["entity_type"], rest)]
        ids["resolved"] = [REFERENCE_NAMESPACE.get(t, (None,))[0] == ns for t, ns in zip(ids["entity_type"], ids["namespace"])]

        # same_as groups (connected components): an unresolved node counts as reachable if its group holds a
        # resolved node of the same type
        pairs = self.run_df("MATCH (a:Node)-[:same_as]-(b:Node) WHERE elementId(a) < elementId(b) "
                            "RETURN a.canonical_node_id AS a, b.canonical_node_id AS b")
        parent = {}
        def find(x):
            parent.setdefault(x, x)
            while parent[x] != x:
                parent[x] = parent[parent[x]]; x = parent[x]
            return x
        for x, y in zip(pairs.get("a", []), pairs.get("b", [])):
            parent[find(x)] = find(y)
        ids["group"] = [find(c) if c in parent else c for c in ids["cid"]]
        good = set(zip(ids.loc[ids.resolved, "group"], ids.loc[ids.resolved, "entity_type"]))
        ids["reachable"] = ids["resolved"] | pd.Series([(g, t) in good for g, t in zip(ids["group"], ids["entity_type"])],
                                                    index=ids.index)

        rows = []
        for t, g in ids.groupby("entity_type"):
            ref, kind = REFERENCE_NAMESPACE.get(t, (None, "source vocabulary"))[:2]
            unres = g.loc[~g.resolved, "namespace"].value_counts()
            n, n_res, n_reach = len(g), int(g.resolved.sum()), int(g.reachable.sum())
            rows.append({"entity_type": t, "reference": REFERENCE_LABEL.get(ref, ref) or "—", "kind": kind,
                         "n_nodes": n, "n_resolved": n_res, "pct_resolved": round(100 * n_res / n, 1) if ref else None,
                         "n_resolved_or_same_as": n_reach,
                         "pct_resolved_or_same_as": round(100 * n_reach / n, 1) if ref else None,
                         "unresolved_namespaces": "; ".join(f"{k} {v:,}" for k, v in unres.head(6).items())
                                                  + (" …" if len(unres) > 6 else "")})
        cov = ontology.order_by_ontology(pd.DataFrame(rows), "entity_type")
        self.save_table(cov, "ontology_coverage")
        ns = (ids.groupby(["entity_type", "namespace"]).agg(n_nodes=("cid", "size"), is_reference=("resolved", "first"))
                 .reset_index().sort_values(["entity_type", "n_nodes"], ascending=[True, False]))
        ns = ontology.order_by_ontology(ns, "entity_type")
        self.save_table(ns, "ontology_coverage_namespaces")
        tot = cov.dropna(subset=["pct_resolved"])
        logger.info(f"  resolved to the reference namespace: {tot.n_resolved.sum():,} / {tot.n_nodes.sum():,} nodes; "
                    f"with same_as: {tot.n_resolved_or_same_as.sum():,}")

HUB_DEGREE = 5000   # degree_stats: count nodes per type above this degree (column n_degree_gt_5000)

STEP_ORDER = [
    ("schema", Inventory.step_schema),
    ("node_counts", Inventory.step_node_counts),
    ("edge_counts", Inventory.step_edge_counts),
    ("oregano", Inventory.step_oregano),
    ("confidence_stats", Inventory.step_confidence_stats),
    ("degree_stats", Inventory.step_degree_stats),
    ("source_contribution", Inventory.step_source_contribution),
    ("multi_source_pmid", Inventory.step_multi_source_pmid),
    ("apply_derived_repair_fix", Inventory.step_apply_derived_repair_fix),
    ("drop_redundant_confidence_keys", Inventory.step_drop_redundant_confidence_keys),
    ("same_as_collapse", Inventory.step_same_as_collapse),
    ("tissue_duplicates", Inventory.step_tissue_duplicates),
    ("ontology_coverage", Inventory.step_ontology_coverage),
]


def main():
    parser = argparse.ArgumentParser(description="Live Neo4j graph inventory -> output/reports/counts/")
    parser.add_argument("--uri", default=os.environ.get("NEO4J_URI", "bolt://localhost:7690"))
    parser.add_argument("--username", default=os.environ.get("NEO4J_USER", "neo4j"))
    parser.add_argument("--password", default=os.environ.get("NEO4J_PASSWORD", "musclekg_password_2026"))
    parser.add_argument("--apply-fixes", action="store_true",
                         help="Also write the DerivedRepair source restamp, the Tissue same_as merge, "
                              "and the confidence/confidence_max cleanup (read-only otherwise). Safe to "
                              "run against an already-fixed graph.")
    parser.add_argument("--skip", nargs="*", default=[],
                         help=f"Step names to skip, e.g. --skip degree_stats. One of: "
                              f"{[s for s, _ in STEP_ORDER]}")
    parser.add_argument("--out-dir", help="Override output dir (default output/reports/counts)")
    args = parser.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else paths.outdir("reports", "counts")
    logger.info(f"Outputs -> {out_dir}")

    driver = connect(args.uri, args.username, args.password)
    inv = Inventory(driver, out_dir, apply_fixes=args.apply_fixes)
    run_ts = datetime.now().isoformat(timespec="seconds")
    try:
        for name, step in STEP_ORDER:
            if name in args.skip:
                logger.info(f"--- {name} (skipped) ---")
                continue
            logger.info(f"--- {name} ---")
            step(inv)
    finally:
        manifest = {
            "run_timestamp": run_ts,
            "neo4j_uri": args.uri,
            "apply_fixes": args.apply_fixes,
            "total_nodes": inv.total_nodes,
            "total_nodes_excluding_ptm": inv.total_nodes_excl_ptm,
            "total_edges": inv.total_edges,
            "node_labels": inv.node_labels,
            "relationship_types": inv.rel_types,
            "exported_files": [p.name for p in inv.exported_files],
        }
        (out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
        logger.info(f"Wrote {len(inv.exported_files)} tables + run_manifest.json to {out_dir}")
        driver.close()


if __name__ == "__main__":
    main()
