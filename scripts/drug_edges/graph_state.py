#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "musclekg" / "paths.py").exists())))   # repo root
from musclekg import paths
from musclekg_mcq import Config, KG

LABELS = ["Drug", "Compound", "Disease", "Protein", "Gene", "Phenotype"]


def degree_stats(kg: KG, label: str | None) -> dict:
    pat = f"(n:`{label}`)" if label else "(n)"
    r = kg.cypher(f"""
        MATCH {pat}
        WITH COUNT {{ (n)--() }} AS deg
        RETURN count(deg) AS n, avg(deg) AS mean, percentileCont(deg, 0.5) AS median, percentileCont(deg, 0.9) AS p90,
               max(deg) AS max, sum(CASE WHEN deg = 0 THEN 1 ELSE 0 END) AS isolated,
               sum(CASE WHEN deg <= 2 THEN 1 ELSE 0 END) AS deg_le2""")[0]
    n = max(r["n"], 1)
    return dict(nodes=r["n"], mean_degree=round(r["mean"] or 0, 2), median_degree=r["median"], p90_degree=r["p90"],
                max_degree=r["max"], isolated_pct=round(100 * r["isolated"] / n, 2), deg_le2_pct=round(100 * r["deg_le2"] / n, 2))


def snapshot(kg: KG) -> dict:
    s = {"taken": time.strftime("%Y-%m-%d %H:%M")}
    s["nodes_by_label"] = {r["label"]: r["n"] for r in kg.cypher(
        "CALL db.labels() YIELD label CALL (label) { MATCH (n) WHERE label IN labels(n) RETURN count(n) AS n } RETURN label, n ORDER BY n DESC")}
    s["edges_by_type"] = {r["t"]: r["n"] for r in kg.cypher(
        "CALL db.relationshipTypes() YIELD relationshipType AS t CALL (t) { MATCH ()-[r]->() WHERE type(r) = t RETURN count(r) AS n } "
        "RETURN t, n ORDER BY n DESC")}
    s["total_nodes"] = kg.cypher("MATCH (n) RETURN count(n) AS n")[0]["n"]
    s["total_edges"] = kg.cypher("MATCH ()-[r]->() RETURN count(r) AS n")[0]["n"]
    s["degree"] = {lab: degree_stats(kg, lab) for lab in LABELS if lab in s["nodes_by_label"]}
    s["degree"]["ALL"] = degree_stats(kg, None)

    dd = kg.cypher("""
        MATCH (d:Drug|Compound)-[r]-(s:Disease)
        RETURN count(DISTINCT r) AS edges, count(DISTINCT d) AS drugs, count(DISTINCT s) AS diseases,
               collect(DISTINCT type(r)) AS types""")[0]
    n_drug = kg.cypher("MATCH (d:Drug|Compound) RETURN count(d) AS n")[0]["n"]
    n_dis = s["nodes_by_label"].get("Disease", 0)
    per = kg.cypher("MATCH (d:Drug|Compound)-[]-(s:Disease) WITH d, count(DISTINCT s) AS k RETURN avg(k) AS mean, percentileCont(k, 0.5) AS median")[0]
    s["drug_disease"] = dict(edges=dd["edges"], edge_types=sorted(dd["types"]),
                             drugs_with_disease_edge=dd["drugs"], drugs_with_disease_edge_pct=round(100 * dd["drugs"] / max(n_drug, 1), 2),
                             diseases_with_drug_edge=dd["diseases"], diseases_with_drug_edge_pct=round(100 * dd["diseases"] / max(n_dis, 1), 2),
                             diseases_per_connected_drug_mean=round(per["mean"] or 0, 2), diseases_per_connected_drug_median=per["median"])
    s["ingested_indications"] = {f"{r['t']} [{r['tag']}/{r['src']}]": r["n"] for r in kg.cypher(
        "MATCH ()-[r {ingested_by: 'ingest_indications'}]->() RETURN type(r) AS t, r.ingest_tag AS tag, r.source AS src, count(r) AS n ORDER BY tag, t")}
    s["top_hubs"] = {lab: [(r["name"], r["deg"]) for r in kg.cypher(
        f"MATCH (n:`{lab}`) WITH n, COUNT {{ (n)--() }} AS deg ORDER BY deg DESC LIMIT 10 RETURN n.name AS name, deg")]
        for lab in ("Drug", "Compound", "Disease") if lab in s["nodes_by_label"]}
    return s


def show(s: dict) -> None:
    print(f"snapshot {s['taken']}: {s['total_nodes']:,} nodes, {s['total_edges']:,} edges")
    print("\nnodes by label:", {k: f"{v:,}" for k, v in s["nodes_by_label"].items()})
    print("\ndegree:")
    print(pd.DataFrame(s["degree"]).T.to_string())
    print("\ndrug ↔ disease:", s["drug_disease"])
    if s["ingested_indications"]:
        print("\ningested indication edges:", s["ingested_indications"])
    print("\ntop hubs:")
    for lab, hubs in s["top_hubs"].items():
        print(f"  {lab}: " + ", ".join(f"{n} ({d:,})" for n, d in hubs))
    top = list(s["edges_by_type"].items())[:12]
    print("\nlargest edge types:", {k: f"{v:,}" for k, v in top})


def diff(a: dict, b: dict) -> None:
    rows = []
    rows.append(("total nodes", a["total_nodes"], b["total_nodes"]))
    rows.append(("total edges", a["total_edges"], b["total_edges"]))
    for lab in sorted(set(a["degree"]) | set(b["degree"])):
        for k in ("nodes", "mean_degree", "median_degree", "p90_degree", "max_degree", "isolated_pct", "deg_le2_pct"):
            rows.append((f"{lab}.{k}", a["degree"].get(lab, {}).get(k), b["degree"].get(lab, {}).get(k)))
    for k in a["drug_disease"]:
        if k != "edge_types":
            rows.append((f"drug_disease.{k}", a["drug_disease"][k], b["drug_disease"][k]))
    for t in sorted(set(a["edges_by_type"]) | set(b["edges_by_type"])):
        va, vb = a["edges_by_type"].get(t, 0), b["edges_by_type"].get(t, 0)
        if va != vb:
            rows.append((f"edges.{t}", va, vb))
    df = pd.DataFrame(rows, columns=["metric", "before", "after"])
    df["change"] = pd.to_numeric(df["after"], errors="coerce") - pd.to_numeric(df["before"], errors="coerce")
    df = df[(df.change != 0) | df.metric.str.contains("mean_degree|total|drug_disease")]
    print(df.to_string(index=False))
    new_types = sorted(set(b["drug_disease"]["edge_types"]) - set(a["drug_disease"]["edge_types"]))
    if new_types:
        print("\nnew drug↔disease edge types:", new_types)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=time.strftime("%Y%m%d_%H%M"))
    ap.add_argument("--diff", nargs=2, metavar=("BEFORE_JSON", "AFTER_JSON"))
    a = ap.parse_args()
    if a.diff:
        def _state(x):   # a tag ("before") or a path to the JSON
            p = Path(x)
            return p if p.exists() else paths.OUT_DRUG / f"graph_state_{x}.json"
        diff(json.loads(_state(a.diff[0]).read_text(encoding="utf-8")), json.loads(_state(a.diff[1]).read_text(encoding="utf-8"))); return
    kg = KG(Config(), load_pykeen=False)
    s = snapshot(kg)
    show(s)
    out = paths.out("drug_edges", f"graph_state_{a.tag}.json")
    out.write_text(json.dumps(s, indent=1), encoding="utf-8")
    print(f"\n→ {out}")


if __name__ == "__main__":
    main()