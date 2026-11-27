from __future__ import annotations

import os
import sys
from pathlib import Path

PKG_ROOT      = Path(__file__).resolve().parents[1]            # repository root
PACKAGE       = PKG_ROOT / "musclekg"
SCRIPTS       = PKG_ROOT / "scripts"
SCRIPTS_BUILD = SCRIPTS / "build"
SCRIPTS_DRUG  = SCRIPTS / "drug_edges"
SCRIPTS_ANALYSIS = SCRIPTS / "analysis"
NOTEBOOKS     = PKG_ROOT / "notebooks"
CONFIGS       = PKG_ROOT / "configs"

# --- data shipped with the repository (data/) ----------------------------------------------------
DATA          = PKG_ROOT / "data"
DATA_BASE     = DATA / "base"
DATA_OVERLAY  = DATA / "overlay"
OREGANO_DIR   = DATA / "oregano_v3"                            # OREGANO_V2.1.tsv, INDICATION.tsv, DISEASES.tsv, TTL, compound ids
DRUGCENTRAL_DIR = DATA / "drugcentral_v56"                     # DrugCentral snapshot (ingest_indications.py --snapshot-drugcentral)
MONDO_SSSOM   = DATA_OVERLAY / "mondo.sssom.tsv"
ASSERTIONS_RMMUT = DATA_BASE / "assertions_rmMutations.tsv"   # the graph's edge table
NODES_RMMUT   = DATA_BASE / "nodes_rmMutations_strict_connected.tsv"   # the graph's 541,306 nodes (no Mutation nodes)
BENCH_DIR     = DATA / "benchmark"                             # benchmark question CSVs
DRUG_EDGES    = DATA / "drug_edges"                            # small drug-edge tables
SIDER_NAMES   = DRUG_EDGES / "sider_drug_names.tsv"
ENTITIES_DRUG = DRUG_EDGES / "entities_drug.tsv"               # SIDER drug entities (from Pipeline_2nd_part_Ref_data)
DATA_SAMPLE   = DATA / "sample"                                # small graph for testing (scripts/qc/make_sample.py)
NODES_SAMPLE  = DATA_SAMPLE / "nodes_sample.tsv"
EDGES_SAMPLE  = DATA_SAMPLE / "assertions_sample.tsv"
EXPECTED_DIR  = PKG_ROOT / "results" / "expected_counts"       # graph counts run_all.py verifies against (full / sample)

# --- outputs (output/, git-ignored) ----------------------------------------------------------------
OUTPUT        = Path(os.environ.get("MUSCLEKG_OUTPUT", PKG_ROOT / "output")).expanduser()
OUT_REPORTS   = OUTPUT / "reports"                             # metrics/, counts/, figures/
OUT_BENCH     = OUTPUT / "benchmark"                           # results/, cache/
OUT_PYKEEN    = OUTPUT / "pykeen"                              # pykeen_round/ (pykeen_round.py), pykeen_outputs/ (search notebook)
OUT_UPDATES   = OUTPUT / "updates"
OUT_DRUG      = OUTPUT / "drug_edges"

# --- optional analysis inputs, not shipped (external/ is git-ignored; see README "Data") ----------------
EXTERNAL       = Path(os.environ.get("MUSCLEKG_EXTERNAL", PKG_ROOT / "external" / "rmMutations")).expanduser()
PYKEEN_RUNS    = EXTERNAL / "reports" / "pykeen" / "pykeen_outputs"  # earlier PyKEEN runs (optional; none shipped)
NODES_PIPE     = NODES_RMMUT                                       # the pipeline's nodes.tsv (byte-identical)
EXT_REPORTS    = EXTERNAL / "reports"
PYKEEN_NSX_SRC = Path(os.environ.get("PYKEEN_NSX_SRC", PKG_ROOT / "external" / "pykeen-nsx" / "src")).expanduser()

# inputs run_all.py needs (checked by --check and run_all.py --doctor); only the first two are large downloads
_SMALL_INPUTS = [MONDO_SSSOM, OREGANO_DIR / "OREGANO_V2.1.tsv", OREGANO_DIR / "INDICATION.tsv",
                 OREGANO_DIR / "DISEASES.tsv", OREGANO_DIR / "oregano_compound_ids.tsv",
                 DRUGCENTRAL_DIR / "indications.tsv", DRUGCENTRAL_DIR / "synonyms.tsv",
                 DRUGCENTRAL_DIR / "identifiers.tsv", DRUGCENTRAL_DIR / "pubchem_names.tsv", SIDER_NAMES,
                 CONFIGS / "docker-compose.yml"]
REQUIRED = [NODES_RMMUT, ASSERTIONS_RMMUT, *_SMALL_INPUTS]
REQUIRED_SAMPLE = [NODES_SAMPLE, EDGES_SAMPLE, *_SMALL_INPUTS]


def out(*parts: str) -> Path:
    p = OUTPUT.joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def outdir(*parts: str) -> Path:
    p = OUTPUT.joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


def oregano_compound_ids() -> Path:
    p = OUT_DRUG / "oregano_compound_ids.tsv"
    return p if p.exists() else OREGANO_DIR / "oregano_compound_ids.tsv"


def oregano_indications() -> Path:
    return OUT_DRUG / "oregano_indications.tsv"


def report(*parts: str) -> Path:
    p = OUT_REPORTS.joinpath(*parts)
    return p if p.exists() else EXT_REPORTS.joinpath(*parts)


for _p in (PKG_ROOT, PACKAGE, SCRIPTS_BUILD, SCRIPTS_DRUG, SCRIPTS_ANALYSIS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
del _p


if __name__ == "__main__":
    if "--check" in sys.argv:
        missing = [p for p in (REQUIRED_SAMPLE if "--sample" in sys.argv else REQUIRED) if not p.exists()]
        for p in missing:
            print(f"MISSING  {p}")
        print("all required inputs present" if not missing else f"{len(missing)} required input(s) missing")
        sys.exit(1 if missing else 0)
    for k, v in list(globals().items()):
        if isinstance(v, Path):
            print(f"{k:16s} {'ok ' if v.exists() else 'MISSING'}  {v}")
