import csv
import hashlib
import json
import re

import pandas as pd

from conftest import ROOT
from musclekg import paths, ontology


def _table5():
    with open(ROOT / "results" / "data_manifest.csv", newline="", encoding="utf-8") as fh:
        return {r["record"]: r for r in csv.DictReader(fh)}


def _sha256(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_small_data_files_match_table5_checksums():
    bad = []
    for rec, r in _table5().items():
        p = ROOT / rec
        if r["distribution"] == "GitHub repository" and r["sha256"]:
            if not p.exists():
                bad.append(f"missing {rec}")
            elif _sha256(p) != r["sha256"]:
                bad.append(f"checksum differs: {rec}")
    assert not bad, bad


def test_sample_graph_is_closed():
    edges = pd.read_csv(paths.EDGES_SAMPLE, sep="\t", dtype=str, keep_default_na=False)
    nodes = pd.read_csv(paths.NODES_SAMPLE, sep="\t", dtype=str, keep_default_na=False)
    endpoints = set(edges["source_node_id"]) | set(edges["target_node_id"])
    assert endpoints == set(nodes["canonical_node_id"])
    assert edges["assertion_id"].is_unique and nodes["canonical_node_id"].is_unique


def test_sample_expected_counts_match_sample_files():
    exp = json.loads((paths.EXPECTED_DIR / "sample.json").read_text(encoding="utf-8"))
    nodes = pd.read_csv(paths.NODES_SAMPLE, sep="\t", dtype=str, keep_default_na=False)
    assert exp["total_nodes"] == len(nodes)
    assert exp["nodes_by_type"] == nodes["entity_type"].value_counts().to_dict()


def test_readme_totals_match_expected_counts():
    exp = json.loads((paths.EXPECTED_DIR / "full.json").read_text(encoding="utf-8"))
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert f"{exp['total_nodes']:,}" in readme
    assert f"{exp['total_edges']:,}" in readme
    for rel, n in exp["edges_by_type"].items():
        assert re.search(rf"`{rel}` {n:,}\b", readme), f"README edge count for {rel} should be {n:,}"


def test_expected_counts_are_ordered_by_biological_scale():
    exp = json.loads((paths.EXPECTED_DIR / "full.json").read_text(encoding="utf-8"))
    assert list(exp["nodes_by_type"]) == ontology.ontology_sorted(exp["nodes_by_type"])


def test_order_by_ontology_handles_empty_tables():
    empty = pd.DataFrame(columns=["rel", "n"])
    assert ontology.order_by_ontology(empty, "rel", kind="edge").empty
