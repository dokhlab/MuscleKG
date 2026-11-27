#!/usr/bin/env python
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "musclekg" / "paths.py").exists())))   # repo root
from musclekg import paths
from musclekg_mcq import Config, KG
from ingest_indications import load_graph_nodes, load_mondo_xrefs, _dis_key, NS_PRIORITY

ROWS = [
    {
        "drug_cid": "Compound:CHEMBL160",
        "drug_name": "cyclosporine",
        "umls_cui": "C0026896",
        "concept_name": "Myasthenia Gravis",
        "relation": "is_substance_that_treats",
        "compound_id": "COMPOUND:89878",
    },
    {
        "drug_cid": "Compound:D003401",
        "drug_name": "creatine",
        "umls_cui": "C0002736",
        "concept_name": "Amyotrophic Lateral Sclerosis",
        "relation": "is_substance_that_treats",
        "compound_id": "COMPOUND:89871",
    },
]

WRITE = """
UNWIND $rows AS row
MATCH (d:Drug|Compound {canonical_node_id: row.drug_cid})
MATCH (s:Disease       {canonical_node_id: row.dis_cid})
MERGE (d)-[rel:`is_substance_that_treats`]->(s)
ON CREATE SET rel.source = 'SIDER', rel.source_dbs = ['SIDER'], rel.assertion_id = row.assertion_id,
              rel.confidence_mean = 0.85, rel.evidence_count = 1, rel.pmid_count = 0,
              rel.evidence_tier = 'database_backed', rel.corroboration_level = 'single_source',
              rel.off_label = false, rel.concept_name = row.concept_name,
              rel.ingested_by = 'ingest_indications', rel.ingest_tag = 'oregano_manual_fix'
RETURN count(rel) AS written
"""


def rank(cid: str) -> tuple:
    ns = cid.split(":")[1].lower()
    return (NS_PRIORITY.index(ns) if ns in NS_PRIORITY else 99, cid)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()

    cfg = Config()
    kg = KG(cfg, load_pykeen=False)
    _, dis = load_graph_nodes(kg)
    xref = load_mondo_xrefs(None)  # data/overlay/mondo.sssom.tsv

    by_key = {}
    for cid in dis["cid"].astype(str):
        parts = cid.split(":")
        if len(parts) >= 3:
            k = _dis_key(parts[1], parts[-1])
            if k:
                by_key.setdefault(k, []).append(cid)

    rows = []
    for r in ROWS:
        cui = r["umls_cui"]
        keys = {("cui", cui)} | xref.get(cui, set())
        targets = sorted({cid for k in keys for cid in by_key.get(k, [])}, key=rank)
        if not targets:
            print(f"NO disease match found for {cui} ({r['concept_name']}) -- skipping this row.")
            continue
        dis_cid = targets[0]
        assertion_id = f"SIDER:{r['relation']}:{r['compound_id']}:{cui}:{dis_cid}"
        print(f"{r['drug_name']:12s} --{r['relation']}--> {r['concept_name']} "
              f"({cui})  =>  drug_cid={r['drug_cid']}  dis_cid={dis_cid}"
              + (f"  [{len(targets)} equivalent nodes, picked highest-priority]" if len(targets) > 1 else ""))
        rows.append({**r, "dis_cid": dis_cid, "assertion_id": assertion_id})

    if not a.apply:
        print("\nDry run -- re-run with --apply to write these edges.")
        return

    result = kg.cypher(WRITE, rows=rows)
    print(f"\nWritten: {result[0]['written']} edges")


if __name__ == "__main__":
    main()