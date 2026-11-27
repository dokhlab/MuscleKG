#!/usr/bin/env python
from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "musclekg" / "paths.py").exists())))   # repo root
from musclekg import paths


def local(uri) -> str:
    return re.split(r"[#/]", str(uri))[-1]


def kind(node) -> str:
    s = str(node)
    if not s.startswith("http"):
        return "literal"
    parts = [q for q in re.split(r"[#/]", s) if q]
    return parts[-2] if len(parts) >= 2 else s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ttl")
    ap.add_argument("--edges", help="OREGANO flat edge TSV (head, relation, tail) — preferred over --ttl")
    ap.add_argument("--diseases", default=str(paths.OREGANO_DIR / "DISEASES.tsv"), help="DISEASES.tsv node file (id, CUI/code, name) for is_substance_that_treats targets (pass '' to skip)")
    ap.add_argument("--keep", default="has_indication,is_substance_that_treats", help="relations to keep (--edges mode)")
    ap.add_argument("--indications", default=str(paths.OREGANO_DIR / "INDICATION.tsv"), help="INDICATION.tsv (id, CUI, name)")
    ap.add_argument("--compounds", default=str(paths.oregano_compound_ids()), help="oregano_compound_ids.tsv from add_oregano.py")
    ap.add_argument("--out", default=str(paths.out("drug_edges", "oregano_indications.tsv")))
    a = ap.parse_args()
    if not a.edges and not a.ttl:                              # default: the shipped flat edge table (data/oregano_v3/)
        a.edges = str(paths.OREGANO_DIR / "OREGANO_V2.1.tsv")

    if a.edges:
        e = pd.read_csv(a.edges, sep="\t", header=None, names=["subj", "predicate", "obj"], dtype=str)
        print(f"{len(e):,} edges; relations: {e.predicate.value_counts().head(20).to_dict()}")
        keep = [k.strip() for k in a.keep.split(",") if k.strip()]
        e = e[e.subj.str.upper().str.startswith("COMPOUND") & e.predicate.isin(keep)]
        print(f"kept {len(e)} compound edges: {e.predicate.value_counts().to_dict()}")
        edges = pd.DataFrame(dict(compound_id=e.subj, predicate=e.predicate, indication_id=e.obj)).drop_duplicates()
    else:
        if not a.ttl:
            raise SystemExit("give --edges (flat TSV) or --ttl (Turtle)")
        from rdflib import Graph
        g = Graph()
        print("parsing TTL …")
        g.parse(a.ttl, format="turtle")
        print(f"{len(g):,} triples")
        combos = Counter()
        for s_, p, o in g:
            combos[(kind(s_), local(p), kind(o))] += 1
        print("\n(subject namespace, predicate, object namespace) counts:")
        for (sn, p, on), n in combos.most_common(60):
            print(f"  {n:8d}  {sn:12} --{p}--> {on}")
        rows = []
        for s_, p, o in g:
            ol, pl = local(o), local(p)
            if "compound" not in str(s_):
                continue
            if re.fullmatch(r"INDICATION:\d+", ol) or "indication" in pl.lower():
                rows.append(dict(compound_id=local(s_), predicate=pl, indication_id=ol))
        edges = pd.DataFrame(rows).drop_duplicates()
        print(f"\ncompound→indication triples: {len(edges)}  predicates: {edges.predicate.value_counts().to_dict() if len(edges) else {}}")
        if edges.empty:
            print("nothing matched — read the pass-1 table above and tell me which predicate carries indications"); return

    num = lambda x: re.sub(r"\D", "", str(x))
    ind = pd.read_csv(a.indications, sep="\t", header=0, names=["indication_id", "umls_cui", "indication_name"], dtype=str)
    ind["indication_name"] = ind["indication_name"].str.strip(); ind["key"] = "INDICATION:" + ind.indication_id.map(num)
    targets = ind[["key", "umls_cui", "indication_name"]]
    if a.diseases:                                             # DISEASES.tsv: find the CUI-like and name columns
        dz = pd.read_csv(a.diseases, sep="\t", dtype=str).fillna("")
        idcol = dz.columns[0]
        cuicol = next((c for c in dz.columns if dz[c].str.match(r"C\d{7}").mean() > 0.5), None)
        namecol = next((c for c in dz.columns[::-1] if c not in (idcol, cuicol) and dz[c].str.contains(r"[a-z]{3}").mean() > 0.5), dz.columns[-1])
        print(f"DISEASES.tsv: id={idcol!r} cui={cuicol!r} name={namecol!r}")
        dzt = pd.DataFrame(dict(key="DISEASE:" + dz[idcol].map(num), umls_cui=dz[cuicol] if cuicol else "", indication_name=dz[namecol].str.strip()))
        targets = pd.concat([targets, dzt], ignore_index=True)
    edges["key"] = edges.indication_id.str.upper().str.replace(r"[^A-Z0-9:]", "", regex=True)
    edges["key"] = edges.key.str.extract(r"^([A-Z]+)")[0] + ":" + edges.indication_id.map(num)
    comp = pd.read_csv(a.compounds, sep="\t", dtype=str).fillna("")
    comp["cnum"] = comp.compound_id.map(num); edges["cnum"] = edges.compound_id.map(num)
    out = (edges.merge(targets, on="key", how="left")
                .merge(comp[["cnum", "label", "chembl", "sider", "drugbank"]], on="cnum", how="left")
                .drop(columns=["key", "cnum"]))
    unresolved = out.loc[out.umls_cui.isna(), "indication_id"].astype(str).str.extract(r"^([A-Za-z]+)")[0].value_counts().to_dict()
    if unresolved:
        print(f"targets without a CUI (node type → rows): {unresolved}  — pass --diseases DISEASES.tsv to resolve DISEASE targets")
    out = out[out.umls_cui.notna() & (out.umls_cui.astype(str) != "")]
    print(f"rows with a CUI: {len(out)} / {len(edges)}; with any compound id (chembl/sider/drugbank): "
          f"{(out[['chembl', 'sider', 'drugbank']].fillna('').ne('').any(axis=1)).sum()}; by relation: {out.predicate.value_counts().to_dict()}")
    out.to_csv(a.out, sep="\t", index=False)
    print(f"→ {a.out}")
    print(out.sample(min(8, len(out)), random_state=0)[["label", "predicate", "indication_name", "umls_cui"]].to_string(index=False))


if __name__ == "__main__":
    main()