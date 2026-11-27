#!/usr/bin/env python
from __future__ import annotations

import argparse
import os
import time
import re
import sys
import warnings
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "musclekg" / "paths.py").exists())))   # repo root
from musclekg import paths
from musclekg_mcq import Config, KG

SQL = """
SELECT s.id            AS struct_id,
       s.name          AS drug_name,
       o.relationship_name,
       o.umls_cui,
       o.concept_name,
       o.cui_semantic_type
FROM   omop_relationship o
JOIN   structures s ON s.id = o.struct_id
WHERE  o.relationship_name IN ('indication', 'off-label use', 'contraindication')
  AND  o.umls_cui IS NOT NULL
"""
SQL_SYN = "SELECT id AS struct_id, lower(name) AS syn FROM synonyms"

REL = {"indication": ("indication", 0.95, False),
       "off-label use": ("off_label_use", 0.75, True),
       "contraindication": ("contraindication", 0.90, False)}


def _reltype(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", str(name)).strip("_") or "indication"


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


SQL_IDS = "SELECT struct_id, id_type, identifier FROM identifier WHERE id_type IN ('ChEMBL_ID', 'PUBCHEM_CID', 'DRUGBANK_ID', 'UNII')"


SQL_NAMES = ("SELECT i.identifier AS cid, s.name FROM identifier i JOIN structures s ON s.id = i.struct_id "
             "WHERE i.id_type = 'PUBCHEM_CID'")          # name_drug_nodes.py
# DrugCentral snapshot files (data/drugcentral_v56/), one per query above
DC_FILES = {"rel": ("indications.tsv", SQL), "syn": ("synonyms.tsv", SQL_SYN),
            "ids": ("identifiers.tsv", SQL_IDS), "names": ("pubchem_names.tsv", SQL_NAMES)}


def _drugcentral_connect():
    import psycopg2
    warnings.filterwarnings("ignore", message="pandas only supports SQLAlchemy")
    return psycopg2.connect(host="unmtid-dbs.net", port=5433, dbname="drugcentral", user="drugman", password="dosage")


def pull_drugcentral() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    con = _drugcentral_connect()
    rel = pd.read_sql(SQL, con)
    syn = pd.read_sql(SQL_SYN, con)
    ids = pd.read_sql(SQL_IDS, con)
    con.close()
    return rel, syn, ids


def snapshot_drugcentral(out_dir=None) -> Path:
    import hashlib, json
    out_dir = Path(out_dir or paths.DRUGCENTRAL_DIR); out_dir.mkdir(parents=True, exist_ok=True)
    con = _drugcentral_connect()
    meta = {"source": "DrugCentral public PostgreSQL unmtid-dbs.net:5433/drugcentral",
            "pulled_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "files": {}}
    try:
        v = pd.read_sql("SELECT * FROM dbversion", con)
        meta["dbversion"] = v.astype(str).to_dict("records")
    except Exception as e:
        meta["dbversion"] = f"unavailable: {e!r}"
    for key, (fname, sql) in DC_FILES.items():
        df = pd.read_sql(sql, con)
        p = out_dir / fname
        df.to_csv(p, sep="\t", index=False)
        meta["files"][fname] = {"rows": len(df), "sql": " ".join(sql.split()),
                                "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
        print(f"  {fname}: {len(df):,} rows")
    con.close()
    (out_dir / "snapshot.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"DrugCentral snapshot → {out_dir}")
    return out_dir


def load_drugcentral(snapshot_dir=None, live: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if live:
        print("DrugCentral: LIVE pull (not reproducible; use --snapshot-drugcentral to freeze it)")
        return pull_drugcentral()
    d = Path(snapshot_dir or paths.DRUGCENTRAL_DIR)
    missing = [f for f, _ in (DC_FILES[k] for k in ("rel", "syn", "ids")) if not (d / f).exists()]
    if missing:
        raise FileNotFoundError(f"DrugCentral snapshot missing {missing} in {d} — run "
                                f"`python ingest_indications.py --snapshot-drugcentral` (or pass --live)")
    print(f"DrugCentral: snapshot {d.name}")
    read = lambda f: pd.read_csv(d / f, sep="\t", dtype={"umls_cui": str, "identifier": str, "id_type": str})
    return read("indications.tsv"), read("synonyms.tsv"), read("identifiers.tsv")


def load_graph_nodes(kg: KG) -> tuple[pd.DataFrame, pd.DataFrame]:
    drugs = pd.DataFrame(kg.cypher("""
        MATCH (d:Drug|Compound)
        RETURN d.canonical_node_id AS cid, d.name AS name, CASE WHEN d:Drug THEN 'Drug' ELSE 'Compound' END AS label"""))
    drugs["local_id"] = drugs["cid"].astype(str).str.rsplit(":", n=1).str[-1].str.upper()
    dis = pd.DataFrame(kg.cypher("""
        MATCH (d:Disease) RETURN d.canonical_node_id AS cid, d.name AS name"""))
    ns = dis["cid"].astype(str).str.split(":").str[1].str.lower().value_counts()
    print("Disease id namespaces:", ns.head(10).to_dict())
    return drugs, dis


def match_drugs(rel: pd.DataFrame, syn: pd.DataFrame, ids: pd.DataFrame, drugs: pd.DataFrame) -> pd.DataFrame:
    drugs = drugs.copy()
    drugs["norm"] = drugs["name"].map(_norm)
    by_local = dict(zip(drugs["local_id"], drugs["cid"]))
    by_name = dict(zip(drugs["norm"], drugs["cid"]))
    m = drugs["cid"].str.extract(r"drugcentral:(\d+)", flags=re.I)[0]
    by_dcid = {int(k): v for k, v in zip(m, drugs["cid"]) if pd.notna(k)}

    out, how = {}, Counter()
    for sid, idt, ident in zip(ids["struct_id"], ids["id_type"], ids["identifier"].astype(str).str.upper()):
        if sid in out:
            continue
        cands = [ident, "CID" + ident, "CID" + ident.zfill(9), "CID1" + ident.zfill(8)] if idt == "PUBCHEM_CID" else [ident]
        for c in cands:
            if c in by_local:
                out[sid] = by_local[c]; how[idt] += 1; break
    names = rel[["struct_id", "drug_name"]].drop_duplicates()
    names["norm"] = names["drug_name"].map(_norm)
    for sid, nm in zip(names["struct_id"], names["norm"]):
        if sid in out:
            continue
        if sid in by_dcid:
            out[sid] = by_dcid[sid]; how["drugcentral id"] += 1
        elif nm in by_name:
            out[sid] = by_name[nm]; how["name"] += 1
    syn = syn.copy(); syn["norm"] = syn["syn"].map(_norm)
    for sid, nm in zip(syn["struct_id"], syn["norm"]):
        if sid not in out and nm in by_name:
            out[sid] = by_name[nm]; how["synonym"] += 1
    out = {k: v for k, v in out.items() if pd.notna(k)}
    rel = rel.copy()
    rel["drug_cid"] = [out.get(k) for k in rel["struct_id"]]        # plain lookup: no index, no dtype surprises
    matched = rel.loc[rel.drug_cid.notna(), "struct_id"].nunique()
    print(f"drug matching: {matched} / {names.struct_id.nunique()} DrugCentral drugs with indication rows found in the "
          f"graph  (match route over all {len(out)} matched drugs: {dict(how)})")
    return rel


MONDO_SSSOM_URL = "https://raw.githubusercontent.com/monarch-initiative/mondo/master/src/ontology/mappings/mondo.sssom.tsv"
_NS_ALIAS = {"orphanet": "orpha", "medgen": "medgen", "mesh": "mesh"}


def _dis_key(ns: str, ident: str) -> tuple[str, str] | None:
    ns = _NS_ALIAS.get(ns.lower(), ns.lower()); ident = str(ident)
    if ns in ("umls", "medgen"):
        m = re.search(r"(CN?\d{4,8})$", ident.upper()); return ("cui", m.group(1)) if m else None
    m = re.search(r"(\d+)$", ident)
    return (ns, m.group(1).lstrip("0") or "0") if m else None


def load_mondo_xrefs(path: str | None) -> dict[str, set[tuple[str, str]]]:
    import urllib.request
    path = str(path or paths.MONDO_SSSOM)
    if not os.path.exists(path):
        print(f"downloading MONDO mappings → {path}"); urllib.request.urlretrieve(MONDO_SSSOM_URL, path)
    m = pd.read_csv(path, sep="\t", comment="#", usecols=["subject_id", "predicate_id", "object_id"])
    m = m[m.predicate_id == "skos:exactMatch"]
    m["ns"] = m.object_id.str.split(":").str[0].str.lower(); m["id"] = m.object_id.str.split(":").str[1]
    by_mondo = {}
    for mid, ns, ident in zip(m.subject_id, m.ns, m.id):
        k = _dis_key(ns, ident)
        if k:
            by_mondo.setdefault(mid, set()).add(k)
    out = {}
    for mid, keys in by_mondo.items():
        mk = _dis_key("mondo", mid)
        for ns, ident in keys:
            if ns == "cui":
                out.setdefault(ident, set()).update({mk, *keys})
    print(f"MONDO mappings: {len(out)} CUIs → {sum(len(v) for v in out.values())} equivalent ids")
    return out


NS_PRIORITY = ["mondo", "umls", "medgen", "doid", "efo", "omim", "orpha", "decipher", "mesh"]
EQUIVALENTS: dict[str, list[str]] = {}          # CUI → [canonical node, other equivalent nodes …], filled by match_diseases


def match_diseases(rel: pd.DataFrame, dis: pd.DataFrame, sssom: str | None = None,
                   one_node_per_cui: bool = True) -> pd.DataFrame:
    xref = load_mondo_xrefs(sssom)
    by_key: dict[tuple[str, str], list[str]] = {}
    for cid in dis["cid"].astype(str):
        parts = cid.split(":")
        if len(parts) >= 3:
            k = _dis_key(parts[1], parts[-1])
            if k:
                by_key.setdefault(k, []).append(cid)
    by_name = dict(zip(dis["name"].map(_norm), dis["cid"]))
    print("graph Disease keys by namespace:", pd.Series([k[0] for k in by_key]).value_counts().to_dict())

    rank = lambda cid: (NS_PRIORITY.index(cid.split(":")[1].lower()) if cid.split(":")[1].lower() in NS_PRIORITY else 99, cid)
    rows, how = [], Counter()
    for r in rel.itertuples(index=False):
        cui = str(r.umls_cui); keys = {("cui", cui)} | xref.get(cui, set())
        targets = {}
        for k in keys:
            for cid in by_key.get(k, []):
                targets.setdefault(cid, cid.split(":")[1].lower())
        if not targets:
            c = by_name.get(_norm(r.concept_name))
            if c:
                targets[c] = "name"
        if not targets:
            how["unmatched"] += 1; continue
        ordered = sorted(targets, key=rank)
        if one_node_per_cui:
            EQUIVALENTS[cui] = ordered
            ordered = ordered[:1]
        for cid in ordered:
            how[targets[cid]] += 1
            rows.append({**r._asdict(), "dis_cid": cid, "dis_match": targets[cid], "n_equivalents": len(targets)})
    out = pd.DataFrame(rows)
    print(f"disease matching: {len(rel)} rows → {len(out)} (row, node) pairs; {rel.umls_cui.nunique()} CUIs, "
          f"{out.umls_cui.nunique() if len(out) else 0} matched to ≥1 node  {dict(how)}"
          + (f"; {sum(len(v) > 1 for v in EQUIVALENTS.values())} CUIs have duplicate nodes → same_as" if one_node_per_cui else ""))
    return out


SAME_AS = """
UNWIND $rows AS row
MATCH (a:Disease {canonical_node_id: row.a})
MATCH (b:Disease {canonical_node_id: row.b})
MERGE (a)-[r:same_as]-(b)
ON CREATE SET r.source = 'MONDO', r.source_dbs = ['MONDO'], r.confidence_mean = 1.0, r.evidence_count = 1,
              r.pmid_count = 0, r.evidence_tier = 'database_backed', r.corroboration_level = 'single_source',
              r.assertion_id = row.assertion_id, r.ingested_by = 'ingest_indications', r.ingest_tag = row.tag,
              r.umls_cui = row.cui
RETURN count(r) AS written
"""


def write_same_as(kg: KG, tag: str = "mondo_equiv", batch: int = 2000) -> int:
    rows = [dict(a=eq[0], b=o, cui=cui, tag=tag, assertion_id=f"MONDO:same_as:{cui}:{eq[0]}:{o}")
            for cui, eq in EQUIVALENTS.items() for o in eq[1:]]
    if not rows:
        return 0
    kg.cypher("CREATE INDEX same_as_assertion_id IF NOT EXISTS FOR ()-[r:same_as]-() ON (r.assertion_id)")
    total = 0
    for i in range(0, len(rows), batch):
        total += kg.cypher(SAME_AS, rows=rows[i:i + batch])[0]["written"]
    print(f"same_as: {total} equivalence edges merged (tag {tag!r})")
    return total


def load_oregano(path: str, drugs: pd.DataFrame) -> pd.DataFrame:
    o = pd.read_csv(path, sep="\t", dtype=str).fillna("")
    o = o[o.umls_cui.str.match(r"C\d{7}")]
    by_local = dict(zip(drugs["local_id"], drugs["cid"]))
    by_name = dict(zip(drugs["name"].map(_norm), drugs["cid"]))
    how = Counter(); cids = []
    for chembl, sider, label in zip(o.chembl.str.upper(), o.sider.str.upper(), o.label):
        c = by_local.get(chembl) if chembl else None
        if c: how["chembl"] += 1
        if not c and sider:
            c = by_local.get(sider) or by_local.get(sider.replace("CID1", "CID0")) or by_local.get(sider.replace("CID0", "CID1"))
            if c: how["sider"] += 1
        if not c and label:
            c = by_name.get(_norm(label))
            if c: how["name"] += 1
        cids.append(c)
    o["drug_cid"] = cids
    print(f"OREGANO: {len(o)} indication rows, {o.compound_id.nunique()} compounds; matched "
          f"{o.drug_cid.notna().sum()} rows / {o[o.drug_cid.notna()].compound_id.nunique()} compounds  {dict(how)}")
    print(f"OREGANO predicates: {o.predicate.value_counts().to_dict()}")
    return pd.DataFrame({"struct_id": o.compound_id, "drug_name": o.label, "relationship_name": o.predicate,
                         "umls_cui": o.umls_cui, "concept_name": o.indication_name, "cui_semantic_type": "",
                         "drug_cid": o.drug_cid})


def build_edges(rel: pd.DataFrame, source: str = "DrugCentral", relation: str | None = None) -> pd.DataFrame:
    e = rel.dropna(subset=["drug_cid", "dis_cid"]).copy()
    e = e[e.drug_cid != e.dis_cid]
    own = e.relationship_name.map(lambda r: _reltype(REL[r][0] if r in REL else r))
    e["relation"] = own.where(e.relationship_name == "contraindication", relation) if relation else own
    e["confidence_mean"] = e.relationship_name.map(lambda r: REL[r][1] if r in REL else 0.85)
    if source == "SIDER":                      # label-derived indications: a notch below DrugCentral's curated ones
        e["confidence_mean"] = e["confidence_mean"].clip(upper=0.85)
    e["off_label"] = e.relationship_name.map(lambda r: REL[r][2] if r in REL else False)
    e["source"] = source
    e["assertion_id"] = f"{source}:" + e.relationship_name.str.replace(" ", "_") + ":" + \
                        e.struct_id.astype(str) + ":" + e.umls_cui.astype(str) + ":" + e.dis_cid.astype(str)
    # a drug can be both 'indication' and 'off-label use' for the same CUI → keep the stronger
    e = e.sort_values("confidence_mean", ascending=False).drop_duplicates(["drug_cid", "dis_cid", "relation"])
    print("\nedges to write:", e.relation.value_counts().to_dict(),
          f"| {e.drug_cid.nunique()} drugs, {e.dis_cid.nunique()} disease nodes; matched via {e.dis_match.value_counts().to_dict()}")
    return e[["drug_cid", "dis_cid", "relation", "confidence_mean", "off_label", "assertion_id", "concept_name",
              "drug_name", "dis_match", "source"]]


WRITE = """
UNWIND $rows AS row
MATCH (d:Drug|Compound {canonical_node_id: row.drug_cid})
MATCH (s:Disease       {canonical_node_id: row.dis_cid})
MERGE (d)-[rel:%s]->(s)
ON CREATE SET rel.source = row.source, rel.source_dbs = [row.source], rel.assertion_id = row.assertion_id,
              rel.confidence_mean = row.confidence_mean, rel.evidence_count = 1, rel.pmid_count = 0,
              rel.evidence_tier = 'database_backed', rel.corroboration_level = 'single_source',
              rel.off_label = row.off_label, rel.concept_name = row.concept_name, rel.ingested_by = 'ingest_indications',
              rel.ingest_tag = row.ingest_tag
ON MATCH SET  rel.source_dbs = CASE WHEN row.source IN coalesce(rel.source_dbs, []) THEN rel.source_dbs
                                    ELSE coalesce(rel.source_dbs, []) + row.source END,
              rel.confidence_mean = CASE WHEN row.confidence_mean > coalesce(rel.confidence_mean, 0)
                                         THEN row.confidence_mean ELSE rel.confidence_mean END,
              rel.off_label = coalesce(rel.off_label, false) AND row.off_label
SET rel.evidence_count = size(rel.source_dbs),
    rel.source = CASE WHEN size(rel.source_dbs) > 1 THEN 'MULTI_SOURCE' ELSE rel.source_dbs[0] END,
    rel.corroboration_level = CASE WHEN size(rel.source_dbs) > 1 THEN 'multi_source' ELSE 'single_source' END
RETURN count(rel) AS written
"""


def write_edges(kg: KG, edges: pd.DataFrame, batch: int = 2000) -> int:
    for rel in edges.relation.unique():
        kg.cypher(f"CREATE INDEX {rel}_assertion_id IF NOT EXISTS FOR ()-[r:`{rel}`]-() ON (r.assertion_id)")
    total = 0
    for rel in edges.relation.unique():
        sub = edges[edges.relation == rel]
        rows = sub.to_dict("records")
        for i in range(0, len(rows), batch):
            chunk = rows[i:i + batch]
            n = kg.cypher(WRITE % f"`{rel}`", rows=chunk)[0]["written"]
            total += n
            print(f"  {rel}: {min(i + batch, len(rows))}/{len(rows)} rows → {total} edges", end="\r")
        print()
    return total


def delete_edges(kg: KG, tag: str | None = None) -> None:
    types = [r["relationshipType"] for r in kg.cypher("CALL db.relationshipTypes()")]
    where = "r.ingested_by = 'ingest_indications'" + (f" AND r.ingest_tag = '{tag}'" if tag else "")
    for rel in types:
        n = kg.cypher(f"MATCH ()-[r:`{rel}`]->() WHERE {where} CALL (r) {{ DELETE r }} "
                      f"IN TRANSACTIONS OF 5000 ROWS RETURN count(*) AS n")
        if n and n[0]["n"]:
            print(f"deleted {rel}" + (f" [{tag}]" if tag else "") + f": {n[0]['n']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="write the edges (default is a dry run)")
    ap.add_argument("--from-tsv", help="TSV with columns struct_id, drug_name, relationship_name, umls_cui, concept_name "
                                       "(and optionally a second TSV of synonyms via --syn-tsv)")
    ap.add_argument("--syn-tsv", help="TSV with columns struct_id, syn")
    ap.add_argument("--ids-tsv", help="TSV with columns struct_id, id_type, identifier")
    ap.add_argument("--mondo-sssom", help="path to mondo.sssom.tsv (default data/overlay/mondo.sssom.tsv; downloaded there if absent)")
    ap.add_argument("--vocab-from", help="oregano_indications.tsv to take the relation name from for a DrugCentral run "
                                         "(default ./oregano_indications.tsv)")
    ap.add_argument("--relation", help="write every edge of this run under this relationship type instead of the source's own name")
    ap.add_argument("--tag", help="batch label stored as ingest_tag on every edge (default: source name); --delete --tag removes one batch")
    ap.add_argument("--all-equivalents", action="store_true",
                    help="write each fact to every equivalent Disease node (old behaviour) instead of once + same_as edges")
    ap.add_argument("--no-same-as", action="store_true", help="do not write same_as edges between duplicate Disease nodes")
    ap.add_argument("--oregano", help="oregano_indications.tsv from extract_oregano_indications.py — use INSTEAD of DrugCentral "
                                      "for this run; run once per source, the graph merges the pairs")
    ap.add_argument("--print-sql", action="store_true")
    ap.add_argument("--delete", action="store_true", help="remove ingested edges (all, or one --tag); needs --apply, otherwise only counts them")
    ap.add_argument("--live", action="store_true", help="pull DrugCentral from the public server instead of the snapshot")
    ap.add_argument("--snapshot-drugcentral", action="store_true", help=f"save the DrugCentral tables to {paths.DRUGCENTRAL_DIR} and exit")
    ap.add_argument("--report", default=str(paths.out("drug_edges", "indications_ingest_report.tsv")), help="edge table written on every run")
    a = ap.parse_args()

    if a.print_sql:
        print(SQL); print(SQL_SYN); print(SQL_IDS); print(SQL_NAMES); return
    if a.snapshot_drugcentral:
        snapshot_drugcentral(); return
    cfg = Config(); kg = KG(cfg, load_pykeen=False)
    if a.delete:
        if not a.apply:
            where = "r.ingested_by = 'ingest_indications'" + (f" AND r.ingest_tag = '{a.tag}'" if a.tag else "")
            n = kg.cypher(f"MATCH ()-[r]->() WHERE {where} RETURN type(r) AS rel, r.ingest_tag AS tag, count(r) AS n")
            print("would delete:", {f"{r['rel']} [{r['tag']}]": r["n"] for r in n} or "nothing",
                  "\ndry run — re-run with --delete --apply to remove them")
            return
        delete_edges(kg, a.tag); return

    drugs, dis = load_graph_nodes(kg)
    print(f"graph: {(drugs.label == 'Drug').sum()} Drug + {(drugs.label == 'Compound').sum()} Compound nodes, "
          f"{len(dis)} Disease nodes; example ids: {drugs.cid.head(3).tolist()}")
    if a.oregano:
        source = "SIDER"                       # OREGANO's indications come from SIDER labels
        rel = load_oregano(a.oregano, drugs)
    else:
        source = "DrugCentral"
        if a.from_tsv:
            rel = pd.read_csv(a.from_tsv, sep="\t")
            syn = pd.read_csv(a.syn_tsv, sep="\t") if a.syn_tsv else pd.DataFrame(columns=["struct_id", "syn"])
            ids = pd.read_csv(a.ids_tsv, sep="\t") if a.ids_tsv else pd.DataFrame(columns=["struct_id", "id_type", "identifier"])
        else:
            rel, syn, ids = load_drugcentral(live=a.live)
        print(f"DrugCentral rows: {len(rel)}  {rel.relationship_name.value_counts().to_dict()}")
        rel = match_drugs(rel, syn, ids, drugs)
    rel = match_diseases(rel, dis, a.mondo_sssom, one_node_per_cui=not a.all_equivalents)
    relation = _reltype(a.relation) if a.relation else None
    if relation is None and not a.oregano:
        vocab = str(a.vocab_from or paths.oregano_indications())
        if not os.path.exists(vocab):
            sys.exit(f"{vocab} not found: run scripts/drug_edges/extract_oregano_indications.py first (it sets the "
                     "relation name DrugCentral indications use), or pass --relation")
        relation = _reltype(pd.read_csv(vocab, sep="\t", usecols=["predicate"]).predicate.mode()[0])
        print(f"DrugCentral indications will use OREGANO's relation name {relation!r} (from {vocab})")
    edges = build_edges(rel, source=source, relation=relation)
    edges.to_csv(a.report, sep="\t", index=False)
    print(f"edge table → {a.report}")
    print(edges.sample(min(8, len(edges)), random_state=0)[["drug_name", "relation", "concept_name", "dis_match"]].to_string(index=False))

    if not a.apply:
        print("\ndry run — re-run with --apply to write"); return
    n = write_edges(kg, edges)
    print(f"\nwrote {n} edges")
    if not a.all_equivalents and not a.no_same_as:
        write_same_as(kg)
    chk = kg.cypher("MATCH ()-[r {ingested_by: 'ingest_indications'}]->() "
                    "RETURN type(r) AS rel, r.ingest_tag AS tag, r.source AS source, count(r) AS n ORDER BY tag, rel")
    print("ingested edges now in graph:", {f"{r['rel']} [{r['tag']}/{r['source']}]": r["n"] for r in chk})


if __name__ == "__main__":
    sys.exit(main())