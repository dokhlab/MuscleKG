#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import os
import re
import time
from pathlib import Path

import requests
import torch
from neo4j import GraphDatabase
from pykeen.triples import TriplesFactory

import argparse
import sys
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "musclekg" / "paths.py").exists())))
from musclekg import paths
MODEL_DIR = Path(os.environ.get("MUSCLEKG_ROTATE_DIR", str(paths.OUT_PYKEEN / "pykeen_round" / "pykeen_RotatE")))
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


def main():
    argparse.ArgumentParser(description="Score novel RotatE gene-disease candidates with PubMed checks.").parse_args()
    print("Loading published linearRotatE checkpoint on CPU...")
    model = torch.load(MODEL_DIR / "trained_model.pkl", map_location="cpu", weights_only=False)
    model.eval()
    tf = TriplesFactory.from_path_binary(MODEL_DIR / "training_triples")
    e2i = tf.entity_to_id
    r2i = tf.relation_to_id
    i2e = {v: k for k, v in e2i.items()}
    print(f"Loaded RotatE: {len(e2i):,} entities, {len(r2i):,} relations")
    print("Relations sample:", [r for r in sorted(r2i) if "disease" in r or "indication" in r or "treat" in r or "drug" in r][:15])

    # Load node names & types from Neo4j for entities present in RotatE (keyed by n.name!)
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    with driver.session() as s:
        name_to_type = {}
        for r in s.run("MATCH (n) WHERE n.name IS NOT NULL RETURN n.name AS name, n.entity_type AS et"):
            nm = r["name"]
            if nm in e2i:
                name_to_type[nm] = r["et"]

        # Find flagship muscle diseases present in RotatE
        target_queries = [
            "Duchenne muscular dystrophy",
            "Becker muscular dystrophy",
            "Emery-Dreifuss muscular dystrophy",
            "myasthenia gravis",
            "sarcopenia",
            "dermatomyositis",
            "polymyositis",
        ]
        target_diseases = []
        for tq in target_queries:
            # Exact or case-insensitive match in e2i
            hit = next((k for k in e2i if k.lower() == tq.lower()), None)
            if hit:
                target_diseases.append((hit, hit, 0))
        print("Target muscle diseases in RotatE:", [d[0] for d in target_diseases])

        # Candidate Gene IDs (clean HGNC-like symbols)
        gene_eids = [
            e2i[nm] for nm, et in name_to_type.items()
            if et == "Gene" and re.match(r"^[A-Z][A-Z0-9-]{2,8}$", nm)
        ]
        print(f"Candidate pool in RotatE: {len(gene_eids):,} named Genes")

        gene_tensor = torch.tensor(gene_eids, dtype=torch.long)
        results = []

        # 1. Score novel (Gene, associated_with_disease, MuscleDisease)
        if "associated_with_disease" in r2i:
            rel_id = r2i["associated_with_disease"]
            for dname, _, _ in target_diseases:
                existing = set(
                    s.run(
                        "MATCH (g)-[:associated_with_disease]-(d) WHERE toLower(d.name) = toLower($dn) RETURN g.name",
                        dn=dname,
                    ).value()
                )
                existing |= set(
                    s.run(
                        "MATCH (g)-[:associated_with_disease]-(d2)-[:same_as]-(d) WHERE toLower(d.name) = toLower($dn) RETURN g.name",
                        dn=dname,
                    ).value()
                )
                t_id = e2i[dname]
                batch = torch.stack([
                    gene_tensor,
                    torch.full_like(gene_tensor, rel_id),
                    torch.full_like(gene_tensor, t_id),
                ], dim=1)
                with torch.no_grad():
                    scores = model.score_hrt(batch).squeeze(-1)
                order = torch.argsort(scores, descending=True).tolist()
                novel = []
                for pos in order:
                    gname = i2e[gene_eids[pos]]
                    if gname in existing:
                        continue
                    novel.append((gname, float(scores[pos])))
                    if len(novel) >= 8:
                        break
                print(f"\n[Novel Gene -> associated_with_disease -> {dname}] (existing={len(existing)})")
                for rank, (gname, sc) in enumerate(novel, 1):
                    pm = pubmed_count(gname, dname)
                    time.sleep(0.36)
                    print(f"  #{rank}: {gname:10s} (score={sc:7.3f}) | PubMed hits={pm}")
                    results.append({
                        "task": "gene_disease", "disease": dname, "disease_id": dname,
                        "rank": rank, "candidate": gname, "candidate_id": gname,
                        "rotate_score": round(sc, 4), "pubmed_hits": pm,
                    })

    out_dir = Path("output/reports/validation")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "rotate_novel_predictions.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["task", "disease", "disease_id", "rank", "candidate", "candidate_id", "rotate_score", "pubmed_hits"])
        w.writeheader()
        w.writerows(results)
    print(f"\nSaved {len(results)} novel RotatE predictions -> {out_csv}")
    driver.close()


if __name__ == "__main__":
    main()
