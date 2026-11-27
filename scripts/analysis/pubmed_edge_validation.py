#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import requests
from neo4j import GraphDatabase
from scipy.stats import fisher_exact

NEO4J_URI = os.environ.get("NEO4J_URI", "bolt://localhost:7690")
NEO4J_USER = os.environ.get("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "musclekg_password_2026")
ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
ECO_RE = re.compile(r"\s*\{ECO:[^}]*\}")


def clean(s: str) -> str:
    return ECO_RE.sub("", s or "").strip()


def pubmed_count(term_a: str, term_b: str) -> int:
    q = f'"{term_a}"[Title/Abstract] AND "{term_b}"[Title/Abstract]'
    params = {"db": "pubmed", "term": q, "retmode": "json", "retmax": 0}
    for attempt in range(3):
        try:
            r = requests.get(ESEARCH_URL, params=params, timeout=15)
            if r.status_code == 429:
                time.sleep(1.5 * (attempt + 1))
                continue
            r.raise_for_status()
            return int(r.json()["esearchresult"]["count"])
        except Exception:
            time.sleep(1.0)
    return 0


def score_1_to_5(cnt: int) -> int:
    if cnt == 0:
        return 1
    if cnt <= 2:
        return 2
    if cnt <= 4:
        return 3
    if cnt <= 6:
        return 4
    return 5


def run_pubmed_validation(session, out_dir: Path, seed: int = 9) -> None:
    rng = random.Random(seed)
    # 4 relation types with clean human-readable names (Gene symbols, Disease names, Drug names, Protein->Gene symbols)
    specs = [
        (
            "associated_with_disease",
            """
            MATCH (g)-[r:associated_with_disease]->(d)
            WHERE g.entity_type = 'Gene' AND d.entity_type = 'Disease'
              AND g.name =~ '^[A-Z][A-Z0-9-]{2,8}$'
              AND size(d.name) >= 6 AND size(d.name) <= 40
              AND NOT d.name CONTAINS ':' AND NOT d.name CONTAINS '_'
              AND coalesce(r.confidence_mean, 0) >= 0.7
            RETURN g.name AS a, d.name AS b, coalesce(r.source, '?') AS src LIMIT 800
            """,
        ),
        (
            "drug_target",
            """
            MATCH (p)-[r:drug_target]->(dr)
            WHERE p.entity_type = 'Protein' AND dr.entity_type = 'Drug'
              AND size(dr.name) >= 4 AND size(dr.name) <= 25
              AND NOT dr.name STARTS WITH 'CID'
            MATCH (p)-[:encoded_by]->(g)
            WHERE g.entity_type = 'Gene'
            RETURN replace(g.name, 'Gene ', '') AS a, dr.name AS b, coalesce(r.source, 'DrugCentral') AS src LIMIT 800
            """,
        ),
        (
            "has_phenotype",
            """
            MATCH (d)-[r:has_phenotype]->(ph)
            WHERE d.entity_type = 'Disease' AND ph.entity_type = 'Phenotype'
              AND size(d.name) >= 6 AND size(d.name) <= 35
              AND size(ph.name) >= 6 AND size(ph.name) <= 35
              AND NOT d.name CONTAINS ':' AND NOT ph.name CONTAINS ':'
              AND coalesce(r.confidence_mean, 0) >= 0.7
            RETURN d.name AS a, ph.name AS b, coalesce(r.source, 'HPO') AS src LIMIT 800
            """,
        ),
        (
            "interacts_with",
            """
            MATCH (p1)-[r:interacts_with]->(p2)
            WHERE p1.entity_type = 'Protein' AND p2.entity_type = 'Protein'
              AND coalesce(r.confidence_mean, 0) >= 0.8
            MATCH (p1)-[:encoded_by]->(g1)
            MATCH (p2)-[:encoded_by]->(g2)
            WITH replace(g1.name, 'Gene ', '') AS a, replace(g2.name, 'Gene ', '') AS b, coalesce(r.source, '?') AS src
            WHERE a =~ '^[A-Z][A-Z0-9]{2,7}$' AND b =~ '^[A-Z][A-Z0-9]{2,7}$' AND a <> b
            RETURN a, b, src LIMIT 800
            """,
        ),
    ]

    records = []
    for rel, q in specs:
        rows = session.run(q).data()
        # Deduplicate pairs
        pairs = list({(clean(r["a"]), clean(r["b"])): r["src"] for r in rows if clean(r["a"]) and clean(r["b"])}.items())
        rng.shuffle(pairs)
        true_sample = pairs[:40]
        true_set = set(k for k, _ in pairs)
        all_a = list({a for (a, _), _ in pairs})
        all_b = list({b for (_, b), _ in pairs})

        # Sample 20 false negative-control pairs (not in true_set)
        false_sample = []
        tries = 0
        while len(false_sample) < 20 and tries < 5000:
            tries += 1
            a, b = rng.choice(all_a), rng.choice(all_b)
            if a != b and (a, b) not in true_set and (b, a) not in true_set:
                false_sample.append((a, b))
                true_set.add((a, b))

        print(f"[{rel}] querying PubMed: {len(true_sample)} true + {len(false_sample)} false...")
        for (a, b), src in true_sample:
            cnt = pubmed_count(a, b)
            records.append({"rel": rel, "label": "true", "a": a, "b": b, "source": src, "pubmed_hits": cnt, "score": score_1_to_5(cnt)})
            time.sleep(0.36)
        for a, b in false_sample:
            cnt = pubmed_count(a, b)
            records.append({"rel": rel, "label": "false", "a": a, "b": b, "source": "negative_control", "pubmed_hits": cnt, "score": score_1_to_5(cnt)})
            time.sleep(0.36)

    out_csv = out_dir / "pubmed_edge_validation.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["rel", "label", "a", "b", "source", "pubmed_hits", "score"])
        w.writeheader()
        w.writerows(records)

    # Summarize
    true_recs = [r for r in records if r["label"] == "true"]
    false_recs = [r for r in records if r["label"] == "false"]
    t_sup = sum(1 for r in true_recs if r["pubmed_hits"] > 0)
    f_sup = sum(1 for r in false_recs if r["pubmed_hits"] > 0)
    t_vstrong = sum(1 for r in true_recs if r["score"] == 5)
    f_vstrong = sum(1 for r in false_recs if r["score"] == 5)
    _, p_val = fisher_exact([[t_sup, len(true_recs) - t_sup], [f_sup, len(false_recs) - f_sup]])
    print("\n=== PUBMED EDGE VALIDATION SUMMARY ===")
    print(f"True edges supported (>=1 paper):  {t_sup}/{len(true_recs)} ({100*t_sup/len(true_recs):.1f}%) | Very strong (>6 papers): {t_vstrong}/{len(true_recs)} ({100*t_vstrong/len(true_recs):.1f}%)")
    print(f"False edges unsupported (0 papers): {len(false_recs)-f_sup}/{len(false_recs)} ({100*(len(false_recs)-f_sup)/len(false_recs):.1f}%) | Very strong (>6 papers): {f_vstrong}/{len(false_recs)} ({100*f_vstrong/len(false_recs):.1f}%)")
    print(f"Fisher exact p-value: {p_val:.3e}")
    for rel, _ in specs:
        tr = [r for r in true_recs if r["rel"] == rel]
        fr = [r for r in false_recs if r["rel"] == rel]
        ts = sum(1 for r in tr if r["pubmed_hits"] > 0)
        fu = sum(1 for r in fr if r["pubmed_hits"] == 0)
        print(f"  {rel:25s}: True supported={ts}/{len(tr)} ({100*ts/len(tr):.1f}%) | False unsupported={fu}/{len(fr)} ({100*fu/len(fr):.1f}%)")


def extract_multiscale_case_studies(session, out_dir: Path) -> None:
    targets = [
        ("DMD", "Protein:P11532", "Duchenne / Becker muscular dystrophy"),
        ("LMNA", "Protein:P02545", "Emery-Dreifuss muscular dystrophy / laminopathy"),
        ("RYR1", "Protein:P21817", "Malignant hyperthermia / central core myopathy"),
        ("TTN", "Protein:Q8WZ42", "Titinopathy / tibial muscular dystrophy"),
    ]
    cases = []
    print("\n=== 4 MULTISCALE MUSCLE CASE STUDIES ===")
    for sym, pid, disease_ctx in targets:
        pinfo = session.run("MATCH (p {canonical_node_id: $pid}) RETURN p.name AS name", pid=pid).single()
        pname = clean(pinfo["name"]) if pinfo else sym
        ptm_cnt = session.run("MATCH (p {canonical_node_id: $pid})-[:has_ptm_site]->(x) RETURN count(x)", pid=pid).single()[0]
        ptm_sample = session.run("MATCH (p {canonical_node_id: $pid})-[:has_ptm_site]->(x) RETURN x.name ORDER BY x.name LIMIT 5", pid=pid).value()
        cpxs = session.run("MATCH (c)-[:has_subunit]->(p {canonical_node_id: $pid}) WHERE c.entity_type='Complex' RETURN DISTINCT c.name LIMIT 6", pid=pid).value()
        cpx_cnt = session.run("MATCH (c)-[:has_subunit]->(p {canonical_node_id: $pid}) WHERE c.entity_type='Complex' RETURN count(DISTINCT c)", pid=pid).single()[0]
        ppi_cnt = session.run("MATCH (p {canonical_node_id: $pid})-[:interacts_with]-(p2) WHERE p2.entity_type='Protein' RETURN count(DISTINCT p2)", pid=pid).single()[0]
        pwys = session.run("MATCH (p {canonical_node_id: $pid})-[:participates_in_pathway]->(w) RETURN count(DISTINCT w)", pid=pid).single()[0]
        locs = session.run("MATCH (p {canonical_node_id: $pid})-[:localizes_to]->(l) RETURN DISTINCT l.name", pid=pid).value()
        cts = session.run("MATCH (p {canonical_node_id: $pid})-[:enriched_in_cell_type]->(ct) RETURN DISTINCT ct.name LIMIT 6", pid=pid).value()
        drugs = session.run("MATCH (p {canonical_node_id: $pid})-[r:drug_target]->(dr) RETURN DISTINCT dr.name LIMIT 8", pid=pid).value()
        # Gene-level disease associations (match Gene by symbol or encoded_by)
        dis_cnt = session.run(
            """
            MATCH (g)-[:associated_with_disease]->(d)
            WHERE g.entity_type = 'Gene' AND (g.name = $sym OR g.name = 'Gene ' + $sym)
            RETURN count(DISTINCT d)
            """,
            sym=sym,
        ).single()[0]
        dis_sample = session.run(
            """
            MATCH (g)-[:associated_with_disease]->(d)
            WHERE g.entity_type = 'Gene' AND (g.name = $sym OR g.name = 'Gene ' + $sym)
              AND (toLower(d.name) CONTAINS 'musc' OR toLower(d.name) CONTAINS 'myop' OR toLower(d.name) CONTAINS 'dystroph' OR toLower(d.name) CONTAINS 'hypertherm')
            RETURN DISTINCT d.name LIMIT 5
            """,
            sym=sym,
        ).value()
        rec = {
            "gene": sym,
            "uniprot": pid.split(":")[1],
            "protein_name": pname,
            "clinical_context": disease_ctx,
            "ptm_sites": ptm_cnt,
            "ptm_examples": ptm_sample,
            "corum_complexes": cpx_cnt,
            "complex_examples": [clean(c) for c in cpxs],
            "ppi_partners": ppi_cnt,
            "pathways": pwys,
            "subcellular_locations": locs,
            "cell_types": cts,
            "drugs": drugs,
            "associated_diseases": dis_cnt,
            "muscle_disease_examples": dis_sample,
        }
        cases.append(rec)
        print(
            f"  {sym:4s} ({rec['uniprot']}): PTMs={ptm_cnt}, Complexes={cpx_cnt}, PPIs={ppi_cnt}, "
            f"Pathways={pwys}, Locs={locs}, CellTypes={len(cts)}, Drugs={drugs[:5]}, Diseases={dis_cnt}"
        )

    (out_dir / "multiscale_case_studies.json").write_text(json.dumps(cases, indent=2), encoding="utf-8")


def main():
    argparse.ArgumentParser(description="Run NCBI PubMed edge validation and muscle protein case studies.").parse_args()
    out_dir = Path("output/reports/validation")
    out_dir.mkdir(parents=True, exist_ok=True)
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    with driver.session() as s:
        extract_multiscale_case_studies(s, out_dir)
        run_pubmed_validation(s, out_dir, seed=9)
    driver.close()


if __name__ == "__main__":
    main()
