#!/usr/bin/env python3
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "musclekg" / "paths.py").exists())))   # repo root
from musclekg import paths, ontology
from neo4j import GraphDatabase

CHECKS = {   # name -> Cypher returning one number
    "restamped_compound_binds_protein": "MATCH ()-[r:compound_binds_protein]->() "
                                        "WHERE r.source_repair_tag = 'DerivedRepair' RETURN count(r)",
    "tissue_same_as": "MATCH (:Tissue)-[r:same_as]->(:Tissue) WHERE r.ingest_tag = 'tissue_equiv' RETURN count(r)",
    "edges_with_confidence_or_confidence_max": "MATCH ()-[r]->() WHERE r.confidence IS NOT NULL "
                                               "OR r.confidence_max IS NOT NULL RETURN count(r)",
    "nodes_without_entity_type_label": "MATCH (n:Node) WHERE NOT n.entity_type IN labels(n) RETURN count(n)",
}


_EDGE_RANK = {t: i for i, t in enumerate(ontology._EDGE_ORDER)}


def snapshot(session) -> dict:
    nodes = {r["t"]: r["n"] for r in session.run("MATCH (n:Node) RETURN n.entity_type AS t, count(*) AS n")}
    edges = {r["t"]: r["n"] for r in session.run("MATCH ()-[r]->() RETURN type(r) AS t, count(*) AS n")}
    return {
        "total_nodes": sum(nodes.values()),
        "total_edges": sum(edges.values()),
        "nodes_by_type": {k: nodes[k] for k in ontology.ontology_sorted(nodes)},          # Genomic -> Clinical
        "edges_by_type": {k: edges[k] for k in sorted(edges, key=lambda t: (_EDGE_RANK.get(t, 99), t))},
        "checks": {name: session.run(q).single()[0] for name, q in CHECKS.items()},
    }


def compare(expected: dict, actual: dict) -> list[str]:
    diffs = []
    for key in ("total_nodes", "total_edges"):
        if expected[key] != actual[key]:
            diffs.append(f"{key}: expected {expected[key]:,}, found {actual[key]:,}")
    for group in ("nodes_by_type", "edges_by_type", "checks"):
        for k in sorted(set(expected[group]) | set(actual[group])):
            e, a = expected[group].get(k), actual[group].get(k)
            if e != a:
                diffs.append(f"{group}.{k}: expected {e if e is None else f'{e:,}'}, found {a if a is None else f'{a:,}'}")
    return diffs


def main():
    ap = argparse.ArgumentParser(description="Verify Neo4j node, edge, and post-load check counts.")
    ap.add_argument("--expected", default="full", help="full | sample | path to a JSON file (default full)")
    ap.add_argument("--write", metavar="NAME", help="write the current graph's counts to results/expected_counts/NAME.json")
    a = ap.parse_args()

    uri = os.environ.get("NEO4J_URI", "bolt://localhost:7690")
    auth = (os.environ.get("NEO4J_USER", "neo4j"), os.environ.get("NEO4J_PASSWORD", "musclekg_password_2026"))
    with GraphDatabase.driver(uri, auth=auth) as driver, driver.session() as session:
        actual = snapshot(session)

    if a.write:
        out = paths.EXPECTED_DIR / f"{a.write}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(actual, indent=1) + "\n", encoding="utf-8")
        print(f"wrote {out} ({actual['total_nodes']:,} nodes, {actual['total_edges']:,} edges)")
        return

    exp_path = Path(a.expected) if a.expected.endswith(".json") else paths.EXPECTED_DIR / f"{a.expected}.json"
    expected = json.loads(exp_path.read_text(encoding="utf-8"))
    diffs = compare(expected, actual)
    if diffs:
        print(f"FAIL: graph at {uri} differs from {exp_path.name} in {len(diffs)} place(s):")
        for d in diffs:
            print(f"  {d}")
        sys.exit(1)
    print(f"OK: graph matches {exp_path.name} — {actual['total_nodes']:,} nodes, {actual['total_edges']:,} edges, "
          f"{len(actual['nodes_by_type'])} node types, {len(actual['edges_by_type'])} relationship types, "
          f"{len(CHECKS)} post-load checks")


if __name__ == "__main__":
    main()
