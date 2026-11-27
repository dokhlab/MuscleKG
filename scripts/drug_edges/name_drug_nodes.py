#!/usr/bin/env python
from __future__ import annotations

import argparse
import os
import re
import urllib.request
import sys
import warnings
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "musclekg" / "paths.py").exists())))   # repo root
from musclekg import paths
from musclekg_mcq import Config, KG

SIDER_NAMES_URL = "http://sideeffects.embl.de/media/download/drug_names.tsv"


def stitch_to_cid(s: str) -> int | None:
    m = re.fullmatch(r"CID(\d+)", str(s).strip().upper())
    if not m:
        return None
    d = m.group(1)
    return int(d[1:]) if len(d) == 9 else int(d)


def load_sider_names(path: str = str(paths.SIDER_NAMES)) -> dict[int, str]:
    if not os.path.exists(path):
        print(f"downloading {SIDER_NAMES_URL} → {path}")
        try:
            urllib.request.urlretrieve(SIDER_NAMES_URL, path)
        except Exception as e:
            print(f"  could not download SIDER names ({e!r}); continuing without"); return {}
    df = pd.read_csv(path, sep="\t", header=None, names=["stitch", "name"], dtype=str)
    out = {}
    for s, n in zip(df.stitch, df.name):
        c = stitch_to_cid(s)
        if c and isinstance(n, str) and n.strip():
            out.setdefault(c, n.strip())
    print(f"SIDER names: {len(out)} CIDs")
    return out


def load_drugcentral_names(live: bool = False) -> dict[int, str]:
    snap = paths.DRUGCENTRAL_DIR / "pubchem_names.tsv"
    try:
        if snap.exists() and not live:
            df = pd.read_csv(snap, sep="\t", dtype=str)
            print(f"DrugCentral names: snapshot {snap.parent.name}")
        else:
            import psycopg2
            warnings.filterwarnings("ignore", message="pandas only supports SQLAlchemy")
            con = psycopg2.connect(host="unmtid-dbs.net", port=5433, dbname="drugcentral", user="drugman", password="dosage")
            df = pd.read_sql("SELECT i.identifier AS cid, s.name FROM identifier i JOIN structures s ON s.id = i.struct_id "
                             "WHERE i.id_type = 'PUBCHEM_CID'", con)
            con.close()
            print("DrugCentral names: LIVE pull (not reproducible)")
    except Exception as e:
        print(f"DrugCentral names unavailable ({e!r}); continuing without"); return {}
    out = {}
    for c, n in zip(df.cid, df.name):
        try:
            out.setdefault(int(str(c).strip()), str(n).strip())
        except ValueError:
            pass
    print(f"DrugCentral names: {len(out)} CIDs")
    return out


def load_oregano_names(path: str) -> dict[int, str]:
    df = pd.read_csv(path, sep="\t", dtype=str).fillna("")
    out = {}
    for s, n in zip(df.sider, df.label):
        c = stitch_to_cid(s)
        if c and n and not re.match(r"^(COMPOUND[_:]|compound_)", n, re.I):
            out.setdefault(c, re.sub(r"^(db|pgkb|np|dc):", "", n).strip())
    print(f"OREGANO names: {len(out)} CIDs")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--revert", action="store_true")
    ap.add_argument("--live", action="store_true", help="DrugCentral names from the public server instead of the snapshot")
    ap.add_argument("--oregano-ids", default=str(paths.oregano_compound_ids()), help="oregano_compound_ids.tsv (extra names)")
    ap.add_argument("--sider-names", default=str(paths.SIDER_NAMES))
    a = ap.parse_args()
    kg = KG(Config(), load_pykeen=False)

    if a.revert:
        # the original id-name ("CID100125889") is the tail of canonical_node_id ("Drug:CID100125889"); "Drug:" is 5 chars
        n = kg.cypher("MATCH (d:Drug) WHERE d.name_source IS NOT NULL "
                      "SET d.name = substring(d.canonical_node_id, 5) REMOVE d.name_source RETURN count(d) AS n")[0]["n"]
        m = kg.cypher("MATCH ()-[r:same_as {ingested_by: 'name_drug_nodes'}]-() DELETE r RETURN count(r) AS n")[0]["n"]
        print(f"reverted {n} Drug names and removed {m // 2 if m else 0} same_as edges"); return

    nodes = pd.DataFrame(kg.cypher("MATCH (d:Drug) RETURN d.canonical_node_id AS cid, d.name AS name"))
    idnamed = nodes[nodes.name.astype(str).str.match(r"^CID\d+$")].copy()
    print(f"Drug nodes: {len(nodes)}; named by a CID id: {len(idnamed)}")
    idnamed["pubchem"] = idnamed.name.map(stitch_to_cid)

    names = {}
    for src, table in (("SIDER", load_sider_names(a.sider_names)), ("DrugCentral", load_drugcentral_names(a.live)),
                       ("OREGANO", load_oregano_names(a.oregano_ids) if a.oregano_ids else {})):
        for c, n in table.items():
            names.setdefault(c, (n, src))
    idnamed["new_name"] = idnamed.pubchem.map(lambda c: names.get(c, (None, None))[0])
    idnamed["name_source"] = idnamed.pubchem.map(lambda c: names.get(c, (None, None))[1])
    hit = idnamed[idnamed.new_name.notna() & (idnamed.new_name.str.len() >= 4)].copy()
    # a SIDER id-node whose name already belongs to another Drug node is a DUPLICATE of that node (targets on one,
    # side effects on the other): join the twins with same_as instead of creating a second node with the same name
    lower_to_cid = {}
    for c, n in zip(nodes.cid, nodes.name.astype(str)):
        if not re.match(r"^CID\d+$", n):
            lower_to_cid.setdefault(n.lower(), c)
    hit["twin"] = hit.new_name.str.lower().map(lower_to_cid)
    rename, twins = hit[hit.twin.isna()], hit[hit.twin.notna()]
    print(f"renamable (no existing node with that name): {len(rename)} / {len(idnamed)}  by source {rename.name_source.value_counts().to_dict()}")
    print(rename.sample(min(8, len(rename)), random_state=0)[["name", "new_name", "name_source"]].to_string(index=False))
    print(f"\nduplicates of an already-named Drug node → same_as: {len(twins)}")
    print(twins.sample(min(8, len(twins)), random_state=0)[["name", "new_name", "twin"]].to_string(index=False))
    if not a.apply:
        print("\ndry run — re-run with --apply"); return
    rows = rename[["cid", "name", "new_name", "name_source"]].rename(columns={"name": "old"}).to_dict("records")
    n = kg.cypher("""
        UNWIND $rows AS row
        MATCH (d:Drug {canonical_node_id: row.cid})
        SET d.name = row.new_name, d.name_source = row.name_source
        RETURN count(d) AS n""", rows=rows)[0]["n"]
    print(f"renamed {n} Drug nodes (old id is still the tail of canonical_node_id)")
    kg.cypher("CREATE INDEX same_as_assertion_id IF NOT EXISTS FOR ()-[r:same_as]-() ON (r.assertion_id)")
    rows = [dict(a=r.cid, b=r.twin, assertion_id=f"SIDER:same_as:{r.name}:{r.twin}") for r in twins.itertuples()]
    m = kg.cypher("""
        UNWIND $rows AS row
        MATCH (a:Drug {canonical_node_id: row.a})
        MATCH (b:Drug {canonical_node_id: row.b})
        MERGE (a)-[r:same_as]-(b)
        ON CREATE SET r.source = 'SIDER', r.source_dbs = ['SIDER'], r.confidence_mean = 1.0, r.evidence_count = 1,
                      r.pmid_count = 0, r.evidence_tier = 'database_backed', r.corroboration_level = 'single_source',
                      r.assertion_id = row.assertion_id, r.ingested_by = 'name_drug_nodes', r.ingest_tag = 'drug_equiv'
        RETURN count(r) AS n""", rows=rows)[0]["n"] if rows else 0
    print(f"same_as: {m} id-named Drug nodes joined to their named twin (tag 'drug_equiv'). "
          "Restart the notebook kernel: the name index is rebuilt on load.")


if __name__ == "__main__":
    main()