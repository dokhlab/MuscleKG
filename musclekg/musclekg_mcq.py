from __future__ import annotations

import ast
import json
import math
import os
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "musclekg" / "paths.py").exists())))   # repo root
from musclekg import paths

# ─────────────────────────────────────────────────────────────────────────────
# 0. Configuration
# ─────────────────────────────────────────────────────────────────────────────
def _default_root() -> Path:
    if os.environ.get("MUSCLEKG_ROOT"):
        return Path(os.environ["MUSCLEKG_ROOT"])
    return paths.PKG_ROOT


@dataclass
class Config:
    # --- locations -----------------------------------------------------------
    # Root of the MuscleKG_implementation package (see musclekg/paths.py);
    # override with env MUSCLEKG_ROOT.
    root: Path = field(default_factory=lambda: _default_root())
    run_name: str = "pykeen_RotatE"     # RotatE run from scripts/analysis/pykeen_round.py (tag "pykeen")
    embedding_dim: int = 256
    pykeen_device: str = "auto"        # "auto" (cuda if available) | "cuda" | "cpu"
                                       # use "cpu" when the GPU is shared with Ollama + a training job

    # --- Neo4j ---------------------------------------------------------------
    neo4j_uri: str = os.environ.get("NEO4J_URI", "bolt://localhost:7690")
    neo4j_user: str = os.environ.get("NEO4J_USER", "neo4j")
    neo4j_password: str = os.environ.get("NEO4J_PASSWORD", "musclekg_password_2026")

    # --- LLM -----------------------------------------------------------------
    ollama_model: str = "llama3.1"
    temperature: float = 0.0
    seed: int = 9
    num_ctx: int = 8192
    llm_timeout_s: float = 120.0       # per request; a hung request is recorded as an error, not waited on
    llm_retries: int = 1               # retries after a timeout / connection error
    # Letter-bias control: ask each question this many times with the options cyclically rotated
    # (A→B→C→D), map answers back and take the majority. 1 = off. 4 = every option appears in every slot.
    permute_options: int = 1

    # --- retrieval -----------------------------------------------------------
    confidence_threshold: float = 0.7
    max_edges_per_seed: int = 25       # 1-hop ego edges kept per seed
    max_path_len: int = 3              # question-entity ↔ option-entity paths
    max_paths_per_option: int = 8
    max_context_triples: int = 60      # legacy `rag` mode budget
    # strict retrieval (rag_strict*): bridging paths only, nothing else
    strict_max_triples: int = 15
    max_triples_per_option: int = 5           # no single option may fill the evidence budget
    evidence_order: str = "score"             # "score" (best-scored option first) | "letter" (A→D) | "reverse" (D→A, position-bias control)
    path_blocked_relations: tuple = ("is_a", "same_as", "co_expressed_with", "expressed_in",
                                     "annotated_with_go_term")   # ontology-climbing artifacts
    # relations that may not be traversed as an INTERMEDIATE hop (shared-symptom / side-effect
    # bridges make every disease reachable from every other disease). Allowed as the final edge.
    path_no_intermediate_relations: tuple = ("has_phenotype", "associated_with_phenotype",
                                             "has_side_effect", "associated_with_trait")
    path_intermediate_types_blocked: tuple = ("Phenotype", "SideEffect", "Trait", "GOTerm", "Tissue",
                                              "Pathway")   # a shared Reactome pathway links everything
    path_hub_degree: int = 1_000       # intermediates above this degree are penalised (was 10k)
    # ENDPOINT hubs: a stem phenotype/disease such as "Weight loss", "Hypertension", "myoglobinuria" is
    # attached to hundreds of diseases; a 1-hop edge from it is not discriminative. Penalise endpoints of
    # these types above this degree the same way as intermediates.
    path_endpoint_hub_degree: int = 300
    path_endpoint_hub_types: tuple = ("Phenotype", "Disease", "SideEffect", "Trait")
    single_hop_phenotype_weight: float = 0.5   # 1-hop has_phenotype/side-effect paths scored ×0.5
    # "V" paths whose two consecutive edges share one of these relations prove only co-membership
    # (two drugs hitting the same receptor, two proteins in the same pathway) → dropped
    path_v_blocked_relations: tuple = ("drug_target", "compound_binds_protein", "participates_in_pathway",
                                       "interacts_with")
    tie_epsilon: float = 0.02          # options whose best scores are within this of each other are indistinguishable
    # metabolism / transport proteins connect to hundreds of drugs via drug_target: never a bridge, never a "fact"
    path_blocked_node_rx: str = r"^(Cytochrome P450|CYP\d|ATP-dependent translocase|P-glycoprotein|ABCB1|ABCC|ABCG|"\
                                r"UDP-glucuronosyltransferase|Serum albumin|Albumin)"
    # --- option-fact mode (rag_facts*): no bridging; show each option's own strongest facts -------
    # The model infers the diagnosis, the graph supplies the lookup ("pyridostigmine inhibits
    # acetylcholinesterase") — no stem→option path needed, and no comorbidity→drug chains possible.
    facts_per_option: int = 4
    facts_relations: tuple = ("associated_with_disease", "drug_target", "compound_binds_protein", "inhibits",
                              "activates", "encoded_by", "has_subunit", "form_complex", "has_side_effect",
                              "has_phenotype", "regulates_positively", "regulates_negatively", "has_mutation",
                              "indication", "has_indication", "is_substance_that_treats",       # ingest_indications.py
                              "off_label_use", "contraindication")
    facts_min_source_weight: float = 0.6
    facts_max_other_degree: int = 5_000       # skip facts whose other node is a hub ("Gene", "Disease")
    facts_min_options: int = 2                # show facts only when ≥ this many options have some (a lone
                                              # option with facts reads as a pointer, and it is wrong 60 % of the time)
    # --- hypothesis seed: one short LLM call names the diagnosis / key entity the stem implies ----
    hypothesis_seed: bool = False
    # --- second call scope: "all" evidence, or only the model's chosen option + its top competitor
    twocall_scope: str = "all"                # "all" | "chosen+top"
    option_alias_expansion: bool = True       # "Merosin (laminin alpha-2)" → also try "laminin alpha-2", "laminin alpha 2"
    same_as_expand: bool = True               # a seed also stands for its `same_as` equivalents (duplicate disease / drug nodes)
    same_as_max_degree: int = 5_000           # …never into a hub
    same_as_sources: tuple = ("MONDO", "SIDER", "IdentifierBridge")   # which same_as edges count as equivalences: ours
                                              # (MONDO disease twins, SIDER drug twins) and the pipeline's 19k
                                              # IdentifierBridge edges, which are Ensembl-id ↔ symbol gene twins
    # Negated / exclusivity questions ("which drug does NOT cause myopathy", "binds ONLY with") — a true fact about
    # an option is exactly what misleads the model. "suppress": send no evidence; "flag": keep evidence, prepend a
    # warning line; "off": ignore. About half of rag_facts_2call's wrong switches on the covered set were of this form.
    negation_gate: str = "suppress"           # "suppress" | "flag" | "off"
    # r.evidence_tier is categorical in MuscleKG (95 % "database_backed"), so quality comes from the
    # SOURCE database. Weights multiply into the path score; sources below min_bridge_source_weight
    # may not carry an intermediate hop (CTD/Bgee/PPI edges connect everything to everything).
    tier_weights: dict = field(default_factory=lambda: {
        "database_backed": 1.0, "variant_projection": 0.6, "deterministic_id_mapping": 0.3, "unknown": 0.7})
    source_weights: dict = field(default_factory=lambda: {
        "ClinVar": 1.0, "DrugCentral": 1.0, "UniProt": 1.0, "Reactome": 1.0, "CORUM": 1.0, "SIGNOR": 1.0,
        "HPO": 1.0, "MONDO": 0.9, "DOID": 0.9, "HPA": 0.9, "SIDER": 0.9, "ChEMBL": 0.9, "HuBMAP": 0.8,
        "DisGeNET": 0.8, "GO": 0.7, "MULTI_SOURCE": 0.9,
        "GWASCatalog": 0.5, "BioGRID": 0.5, "IntAct": 0.5, "STRING": 0.4, "HPRD": 0.4,
        "PhosphoSitePlus": 0.5, "Phospho.ELM": 0.5,
        "CTD": 0.35, "Bgee": 0.3, "DerivedRepair": 0.2, "IdentifierBridge": 0.2, "unknown": 0.5})
    min_bridge_source_weight: float = 0.6     # intermediate edges must come from a source ≥ this
    # per-edge evidence term (ablatable): corroboration_level × saturating PMID bonus.
    # pmid_count is ~binary in MuscleKG (0/1, max 6) so the bonus is small; corroboration carries the signal.
    evidence_weight_on: bool = True
    corroboration_weights: dict = field(default_factory=lambda: {
        "multi_source": 1.0, "multi_evidence": 0.9, "single_source": 0.8, None: 0.8})
    pmid_bonus_max: float = 0.15              # +15 % at ≥ 6 PMIDs, +0 at 0
    # relations allowed to carry an INTERMEDIATE hop (final edge may be any non-blocked relation)
    path_bridge_relations: tuple = ("drug_target", "compound_binds_protein", "associated_with_disease",
                                    "encoded_by", "has_subunit", "form_complex",
                                    "activates", "inhibits", "interacts_with")   # participates_in_pathway removed
    drop_nondiscriminative: bool = True       # options sharing the same best path → no evidence shown
    neo4j_query_timeout_s: float = 20.0  # hard cap per Cypher query; a timed-out path search returns []
    use_pykeen: bool = True
    pykeen_top_k: int = 5
    pykeen_percentile: float = 0.95
    # Which relations to query PyKEEN for, per seed entity.
    #   None  -> every relation in the trained vocabulary except pykeen_exclude
    #   tuple -> exactly these (e.g. a cheap 9-relation subset for quick runs)
    pykeen_relations: tuple | None = None
    pykeen_exclude: tuple = (          # tautological / non-discriminative for MCQ
        "co_expressed_with", "same_as", "has_ptm_site", "affects_ptm_site",
    )
    # --- entity linking --------------------------------------------------------
    # linker: "dict"     exact n-gram dictionary match only (fast, precise, low recall)
    #         "fulltext" + Neo4j Lucene index: stemming, word order, fuzzy (default)
    #         "llm"      + one extra LLM call per question extracting entities/synonyms
    linker: str = "fulltext"
    min_name_len: int = 4              # ignore very short node names ("ALS" ok if all-caps)
    max_ngram: int = 5
    max_seeds: int = 8
    fulltext_limit: int = 40           # Lucene hits considered per text
    fulltext_min_coverage: float = 0.75  # share of a node-name's tokens that must be in the text
    max_seed_degree: int = 20_000      # seeds above this degree are dropped (Smoke, Albumin, Insulin …)
    phenotype_seed_max_degree: int = 300   # Phenotype/Trait/SideEffect seeds above this are generic findings
    # seed-side filters added after the misses audit (each toggleable for ablation)
    generic_phrase_filter: bool = False    # drop category names ("genetic disease", "family history"). OFF: the test-set
                                           # ablation showed it deleted more gold-bridging seeds than distractor ones
    phenotype_modifier_filter: bool = True # drop Phenotype/Trait seeds matching history|examination|abnormal|…
    fulltext_alpha_only: bool = True       # fulltext coverage over alphabetic tokens only ("3-month" ≠ "3'-5' …")
    # hand-mapped synonyms the linker cannot resolve on its own: text span (lower-cased) → graph node name
    linker_overrides: dict = field(default_factory=lambda: {
        "calpain-3":         "Calpain-3",
        "calpain 3":         "Calpain-3",
        "collagen vi":       "Collagen alpha-1(VI) chain",
        "collagen type vi":  "Collagen alpha-1(VI) chain",
        "col6":              "Collagen alpha-1(VI) chain",
        "collagen iv":       "Collagen alpha-1(IV) chain",
        "collagen type iv":  "Collagen alpha-1(IV) chain",
        "col4":              "Collagen alpha-1(IV) chain",
        "myasthenia gravis": "myasthenia gravis",
    })
    # seed quality (added after the rep3 audit: seeds like "Right", "Mild", "INA" drove 73 % wrong paths)
    seed_types_for_paths: tuple = ("Gene", "Protein", "Disease", "Drug", "Compound", "Pathway",
                                   "Complex", "Phenotype", "SideEffect")   # types allowed as path endpoints
    single_word_types: tuple = ("Gene", "Protein", "Drug", "Compound", "Disease")  # single-word seeds only of these types
    gene_symbol_exact_case: bool = True   # a Gene/Protein symbol must appear in the text in its exact case
    min_specific_seeds: int = 1           # bridging paths need ≥ this many Gene/Protein/Disease/Drug question seeds
    type_priors: dict = field(default_factory=lambda: {
        "Gene": 1.2, "Protein": 1.2, "Drug": 1.15, "Compound": 1.1, "Disease": 1.1,
        "Phenotype": 1.1, "Pathway": 1.05, "Complex": 1.0, "Tissue": 1.0, "CellType": 1.0,
        "SideEffect": 1.0, "Trait": 0.9, "GOTerm": 0.8, "SubcellularLocation": 0.8,
        "SecretomeLocation": 0.7, "PTM": 0.5, "Dataset": 0.3, "Entity": 0.4, "_default": 0.8,
    })

    # --- derived -------------------------------------------------------------
    # Locations come from musclekg/paths.py: inputs in the package, model weights from
    # scripts/analysis/pykeen_round.py (output/pykeen/pykeen_round/), everything written under output/.
    @property
    def model_dir(self) -> Path:
        for cand in (paths.OUT_PYKEEN / "pykeen_round" / self.run_name,      # pykeen_round.py (default)
                     paths.OUT_PYKEEN / "pykeen_outputs" / self.run_name,    # pykeen_musclekg.ipynb
                     paths.PYKEEN_RUNS / self.run_name):                     # env MUSCLEKG_EXTERNAL, if set
            if cand.exists():
                return cand
        raise FileNotFoundError(f"No trained PyKEEN model '{self.run_name}' in {paths.OUT_PYKEEN / 'pykeen_round'} — train it "
                                "with: python scripts/analysis/pykeen_round.py --setups RotatE")

    @property
    def benchmark_dir(self) -> Path:
        return paths.BENCH_DIR

    @property
    def notebook_dir(self) -> Path:
        return paths.BENCH_DIR

    @property
    def mmlu_csv(self) -> Path:
        for cand in (self.benchmark_dir / "musclekg_benchmark_712.csv",
                     paths.EXTERNAL / "notebooks" / "pykeen" / "benchmark" / "musclekg_benchmark_712.csv"):
            if cand.exists():
                return cand
        return self.benchmark_dir / "musclekg_benchmark_712.csv"

    @property
    def results_dir(self) -> Path:
        return paths.outdir("benchmark", "results")

    @property
    def cache_dir(self) -> Path:
        return paths.outdir("benchmark", "cache")


LETTERS = "ABCD"

RELATION_VERBALISATIONS = {
    "associated_with_disease": "is associated with the disease",
    "has_mutation": "harbours a mutation linked to",
    "has_phenotype": "manifests the phenotype",
    "associated_with_phenotype": "is associated with the phenotype",
    "associated_with_trait": "is associated with the trait",
    "participates_in_pathway": "participates in the pathway",
    "regulates_positively": "positively regulates",
    "regulates_negatively": "negatively regulates",
    "activates": "activates",
    "inhibits": "inhibits",
    "annotated_with_go_term": "is functionally annotated with",
    "drug_target": "is a drug target of",
    "compound_binds_protein": "is bound by the compound",
    "chemical_interaction": "chemically interacts with",
    "has_side_effect": "has the side effect",
    "expressed_in": "is expressed in",
    "expressed_in_tissue": "is expressed in the tissue",
    "enriched_in_cell_type": "is enriched in the cell type",
    "localizes_to": "localizes to",
    "sampled_from_tissue": "was sampled from the tissue",
    "secreted_to": "is secreted to",
    "interacts_with": "physically interacts with",
    "has_subunit": "has the subunit",
    "form_complex": "forms a complex with",
    "affects_ptm_site": "affects the post-translational modification site on",
    "has_ptm_site": "has a post-translational modification site",
    "encoded_by": "is encoded by the gene",
    "same_as": "is equivalent to",
    "is_a": "is a subtype of",
    "co_expressed_with": "is co-expressed with",
}

# ─────────────────────────────────────────────────────────────────────────────
# 1. Data loading
# ─────────────────────────────────────────────────────────────────────────────
_CHOICE_RE = re.compile(r"'((?:[^'\\]|\\.)*)'|\"((?:[^\"\\]|\\.)*)\"")


def parse_choices(s: str) -> list[str]:
    if isinstance(s, (list, tuple)):
        return list(s)
    s = str(s).strip()
    # NB: do NOT try ast.literal_eval first — Python concatenates adjacent
    # string literals, so "['a' 'b' 'c' 'd']" evaluates to ['abcd'] (1 item).
    out = [a if a else b for a, b in _CHOICE_RE.findall(s)]
    out = [x.replace("\\'", "'") for x in out]
    if len(out) != 4:                      # real JSON/Python list fallback
        try:
            v = ast.literal_eval(s)
            if isinstance(v, (list, tuple)) and len(v) == 4:
                return [str(x) for x in v]
        except Exception:
            pass
    return out


def load_mmlu(path: Path, split: str | None = None, subjects: Iterable[str] | None = None,
              n: int | None = None) -> pd.DataFrame:
    df = pd.read_csv(path)
    # Ensure a stable integer question id, whatever the CSV already has:
    #   'qid' column -> keep; 'Unnamed: 0' index column -> rename; neither -> row number
    if "qid" not in df.columns:
        if "Unnamed: 0" in df.columns:
            df = df.rename(columns={"Unnamed: 0": "qid"})
        else:
            df = df.reset_index(names="qid")
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]   # drop any leftover index cols
    df["qid"] = df["qid"].astype(int)
    df["choices"] = df["choices"].apply(parse_choices)
    bad = df["choices"].apply(len) != 4
    if bad.any():
        print(f"⚠  {bad.sum()} rows without exactly 4 choices — dropped")
        df = df[~bad]
    df["answer"] = df["answer"].astype(int)
    df["answer_letter"] = df["answer"].map(lambda i: LETTERS[i])
    if split:
        df = df[df["split"] == split]
    if subjects:
        df = df[df["subject"].isin(list(subjects))]
    if n:
        df = df.head(n)
    return df.reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# 2. KG access: Neo4j + PyKEEN + entity linker
# ─────────────────────────────────────────────────────────────────────────────
def _is_timeout(e: Exception) -> bool:
    text = " ".join(str(x) for x in (repr(e), str(e), getattr(e, "code", ""), getattr(e, "message", ""))).lower()
    return any(k in text for k in ("timeout", "timedout", "timed out", "terminated"))


class KG:

    def __init__(self, cfg: Config, load_pykeen: bool | None = None):
        self.cfg = cfg
        self._driver = None
        self._tf = None
        self._model = None
        self._names: dict[str, str] | None = None      # lower-cased name -> canonical
        self._types: dict[str, str] | None = None      # canonical -> entity_type
        self._variants: dict[str, list] | None = None  # lower-cased name -> all spellings
        self._degree_cache = {}
        self._load_pykeen = cfg.use_pykeen if load_pykeen is None else load_pykeen

    # -- Neo4j -----------------------------------------------------------------
    @property
    def driver(self):
        if self._driver is None:
            from neo4j import GraphDatabase
            self._driver = GraphDatabase.driver(self.cfg.neo4j_uri,
                                                auth=(self.cfg.neo4j_user, self.cfg.neo4j_password))
            self._driver.verify_connectivity()
        return self._driver

    def cypher(self, q: str, timeout: float | None = None, **params) -> list[dict]:
        from neo4j import Query
        with self.driver.session() as s:
            if timeout:
                return [dict(r) for r in s.run(Query(q, timeout=timeout), **params)]
            return [dict(r) for r in s.run(q, **params)]

    # -- fast exact node lookup ---------------------------------------------------
    # `MATCH (n {name:$x})` without a label cannot use label-scoped indexes in Neo4j 5
    # (full 541k-node scan). The Lucene full-text index spans every label, so seed nodes
    # are located through it and then filtered to exact names.
    def _lookup_clause(self, alias: str, param: str) -> str:
        if self._ft_ok:
            base = (f"CALL db.index.fulltext.queryNodes('{self.FT_INDEX}', ${param}_ft) "
                    f"YIELD node AS {alias}0 WHERE {alias}0.name IN ${param}")
        else:
            base = f"MATCH ({alias}0) WHERE {alias}0.name IN ${param}"
        if not self.cfg.same_as_expand:
            return base + f" WITH DISTINCT {alias}0 AS {alias}"
        # Equivalent nodes (the same disease under MONDO / UMLS / DOID / EFO ids, joined by `same_as`) act as one
        # seed: a fact stored on any of them is found from all of them. No aggregation here, so variables bound
        # earlier in the query (bridging's `a`) stay in scope; bridging rewrites "WITH DISTINCT b" → "WITH a, b".
        srcs = ", ".join(f"'{x}'" for x in self.cfg.same_as_sources)
        return (base + f" OPTIONAL MATCH ({alias}0)-[{alias}s:same_as]-({alias}1) "
                f"WHERE ({alias}s.ingested_by IS NOT NULL OR {alias}s.source IN [{srcs}]) "
                f"AND COUNT {{ ({alias}1)--() }} <= {int(self.cfg.same_as_max_degree)} "
                f"WITH DISTINCT {alias}0, {alias}1 "
                f"UNWIND [{alias}0, {alias}1] AS {alias}x WITH DISTINCT {alias}x WHERE {alias}x IS NOT NULL "
                f"WITH DISTINCT {alias}x AS {alias}")

    @staticmethod
    def _ft_phrases(names: list[str]) -> str:
        def ph(n: str) -> str:
            return '"' + n.replace("\\", "\\\\").replace('"', '\\"') + '"'
        return " OR ".join(ph(n) for n in names) or '""'


    def ensure_indexes(self):
        labels = [r["label"] for r in self.cypher("CALL db.labels() YIELD label RETURN label")]
        for lb in labels:
            self.cypher(f"CREATE INDEX idx_{re.sub(r'[^A-Za-z0-9_]', '_', lb)}_name "
                        f"IF NOT EXISTS FOR (n:`{lb}`) ON (n.name)")
        print(f"✅ name indexes ensured for {len(labels)} labels")
        if self.cfg.linker in ("fulltext", "llm"):
            self.ensure_fulltext_index()

    # -- PyKEEN ----------------------------------------------------------------
    @property
    def tf(self):
        if self._tf is None:
            from pykeen.triples import TriplesFactory
            self._tf = TriplesFactory.from_path_binary(self.cfg.model_dir / "triples_factory")
        return self._tf

    @property
    def model(self):
        if self._model is None:
            import torch
            from pykeen.models import RotatE
            m = RotatE(triples_factory=self.tf, embedding_dim=self.cfg.embedding_dim)
            m.load_state_dict(torch.load(self.cfg.model_dir / "model_state.pt",
                                         weights_only=True, map_location="cpu"))
            m.eval()
            dev = self.cfg.pykeen_device
            if dev == "auto":
                dev = "cuda" if torch.cuda.is_available() else "cpu"
            m = m.to(dev)
            print(f"✅ RotatE loaded on {dev}")
            self._model = m
        return self._model

    # -- name index ------------------------------------------------------------
    def _build_name_index(self):
        cache = self.cfg.cache_dir / "node_names.csv.gz"
        if cache.exists():
            names = pd.read_csv(cache)
        else:
            print("Building node-name index from Neo4j (one-off, cached)…")
            # node keys in MuscleKG: name, entity_type, node_type, canonical_node_id
            rows = self.cypher("MATCH (n) WHERE n.name IS NOT NULL "
                               "RETURN n.name AS name, "
                               "coalesce(n.entity_type, n.node_type) AS entity_type, "
                               "n.canonical_node_id AS canonical_node_id")
            names = pd.DataFrame(rows).drop_duplicates("name")
            names.to_csv(cache, index=False)
        names["entity_type"] = names["entity_type"].fillna("Entity")
        names["key"] = names["name"].str.lower().str.strip()
        # ALL canonical spellings per lower-cased key (case / "Gene X" variants
        # are real duplicate nodes in MuscleKG and each carries its own edges)
        self._variants = names.groupby("key")["name"].apply(list).to_dict()
        # UniProt names carry "{ECO:…}" annotations: index the cleaned form too, so that
        # "Dystrophin" in an option matches the node "Dystrophin {ECO:0000305}"
        clean = names["name"].map(_clean_name).str.lower().str.strip()
        for k, v in zip(clean, names["name"]):
            if k and k not in self._variants:
                self._variants[k] = [v]
            elif k and v not in self._variants[k]:
                self._variants[k].append(v)
        self._names = {k: v[0] for k, v in self._variants.items()}
        self._types = dict(zip(names["name"], names["entity_type"]))
        print(f"✅ name index: {len(self._names):,} distinct lower-cased names, "
              f"{len(names):,} nodes")

    @property
    def names(self) -> dict[str, str]:
        if self._names is None:
            self._build_name_index()
        return self._names

    def entity_type(self, name: str) -> str:
        if self._types is None:
            self._build_name_index()
        return self._types.get(name, "Entity")

    def variants(self, name: str) -> list[str]:
        if self._variants is None:
            self._build_name_index()
        key = name.lower().strip()
        out = list(self._variants.get(key, [name]))
        stripped = re.sub(r"^gene\s+", "", key)
        for k in {stripped, "gene " + stripped}:
            for v in self._variants.get(k, []):
                if v not in out:
                    out.append(v)
        return out

    # -- degree (specificity) ----------------------------------------------------
    _degree_cache: dict = {}

    def degrees(self, names: list[str]) -> dict[str, int]:
        todo = [n for n in names if n not in self._degree_cache]
        if todo:
            if self._ft_ok is None:
                self._fulltext("x", 1)          # resolves _ft_ok
            q = (self._lookup_clause("n", "names") +
                 " RETURN n.name AS name, COUNT { (n)--() } AS deg")
            rows = self.cypher(q, timeout=self.cfg.neo4j_query_timeout_s,
                               names=todo, names_ft=self._ft_phrases(todo))
            got = {r["name"]: int(r["deg"]) for r in rows}
            for n in todo:
                self._degree_cache[n] = got.get(n, 0)
        return {n: self._degree_cache[n] for n in names}

    # -- full-text index ---------------------------------------------------------
    FT_INDEX = "node_names_ft"

    def ensure_fulltext_index(self, timeout_s: int = 600):
        have = {r["name"] for r in self.cypher("SHOW INDEXES YIELD name RETURN name")}
        if self.FT_INDEX in have:
            self._ft_ok = True
            return
        labels = [r["label"] for r in self.cypher("CALL db.labels() YIELD label RETURN label")]
        lab = "|".join(f"`{l}`" for l in labels)
        self.cypher(f"CREATE FULLTEXT INDEX {self.FT_INDEX} IF NOT EXISTS "
                    f"FOR (n:{lab}) ON EACH [n.name] "
                    "OPTIONS {indexConfig: {`fulltext.analyzer`: 'english'}}")
        self.cypher("CALL db.awaitIndex($n, $t)", n=self.FT_INDEX, t=timeout_s)
        self._ft_ok = True
        print(f"✅ full-text index {self.FT_INDEX} ready over {len(labels)} labels")

    _ft_ok: bool | None = None

    def _fulltext(self, text: str, limit: int) -> list[tuple[str, float]]:
        if self._ft_ok is None:
            try:
                self.ensure_fulltext_index()
            except Exception as e:                       # e.g. no CREATE privilege
                print(f"⚠  full-text index unavailable ({e}); dict linker only")
                self._ft_ok = False
        if not self._ft_ok:
            return []
        toks = [t for t in _content_tokens(text) if t not in _STOP]
        if not toks:
            return []
        parts = []
        for t in toks:
            t_esc = _lucene_escape(t)
            parts.append(t_esc)
            if len(t) >= 6 and not t.isupper():
                parts.append(f"{t_esc}~1")               # fuzzy for long words
        lucene = " OR ".join(parts)
        rows = self.cypher(
            f"CALL db.index.fulltext.queryNodes('{self.FT_INDEX}', $lucene, {{limit: $lim}}) "
            "YIELD node, score RETURN node.name AS name, score",
            lucene=lucene, lim=limit)
        return [(r["name"], float(r["score"])) for r in rows if r["name"]]

    # -- LLM entity extraction -----------------------------------------------------
    def llm_extract_terms(self, question: str, choices: list[str] | None = None) -> list[str]:
        schema = {"type": "object",
                  "properties": {"entities": {"type": "array", "maxItems": 15,
                                              "items": {"type": "string"}}},
                  "required": ["entities"]}
        opts = ("\nOPTIONS:\n" + "\n".join(f"{L}. {c}" for L, c in zip(LETTERS, choices))) if choices else ""
        user = (f"TEXT:\n{question}{opts}\n\nList the biomedical entities (genes, proteins, "
                "diseases, phenotypes, drugs, compounds, pathways, tissues, cell types) that "
                "the text mentions or clearly implies. Give canonical names as used in "
                "ontologies (e.g. 'Myocardial infarction' not 'heart attack'; gene symbols "
                "like 'DMD'), one per item, plus common synonyms as separate items. "
                "No generic words. JSON only.")
        raw = ask_llm("You extract biomedical entity names for knowledge-graph lookup.",
                      user, self.cfg, schema=schema)
        try:
            ents = json.loads(raw).get("entities", [])
        except Exception:
            ents = []
        return [e.strip() for e in ents if isinstance(e, str) and len(e.strip()) >= 2]

    # -- linking -----------------------------------------------------------------
    def _dict_candidates(self, text: str) -> dict[str, float]:
        cfg = self.cfg
        toks = _RAW_TOK.findall(text)
        found: dict[str, float] = {}
        if cfg.linker_overrides:                       # hand-mapped spans win over anything the linker finds
            text_lc = text.lower()
            for span, node_name in cfg.linker_overrides.items():
                if re.search(r"(?<![a-z0-9])" + re.escape(span) + r"(?![a-z0-9])", text_lc):
                    canon = (self.names.get(node_name.lower())
                             or self.names.get(node_name.lower().replace("-", " "))
                             or self.names.get(node_name.lower().replace("-", ""))
                             or node_name)
                    found[canon] = max(found.get(canon, 0), 1.1)
        used = [False] * len(toks)
        for n in range(cfg.max_ngram, 0, -1):
            for i in range(len(toks) - n + 1):
                if any(used[i:i + n]):
                    continue
                span = " ".join(toks[i:i + n])
                key = span.lower()
                if n == 1 and (key in _STOP or (len(key) < cfg.min_name_len and not span.isupper())):
                    continue
                canon = self.names.get(key)
                if canon is None:
                    for alt in (_singular(key), key.replace("-", " "), key.replace("-", "")):
                        canon = self.names.get(alt)
                        if canon:
                            break
                if canon:
                    found[canon] = max(found.get(canon, 0), 1.0)
                    for j in range(i, i + n):
                        used[j] = True
        return found

    def _fulltext_candidates(self, text: str) -> dict[str, float]:
        text_toks = _content_tokens(text)
        text_stems = {_stem(t) for t in text_toks}
        text_digits = {t for t in text_toks if t.isdigit()}
        out: dict[str, float] = {}
        for name, _score in self._fulltext(text, self.cfg.fulltext_limit):
            toks = [t for t in _content_tokens(_clean_name(name)) if t not in _STOP]   # drop {ECO:…}
            alpha = [t for t in toks if not t.isdigit()]
            digits = [t for t in toks if t.isdigit()]
            if not alpha:
                continue                                  # a name that is only numbers cannot anchor
            cov = sum(_stem(t) in text_stems for t in alpha) / len(alpha)
            if self.cfg.fulltext_alpha_only and digits and not all(d in text_digits for d in digits):
                continue                                  # "Calpain 1" must not match "Calpain-3"
            if cov >= self.cfg.fulltext_min_coverage:
                out[name] = max(out.get(name, 0), 0.6 + 0.3 * cov)   # 0.9 at full coverage
        return out

    _GENE_SYM = re.compile(r"^(?:Gene )?[A-Z][A-Z0-9\-]{1,7}$")

    def _seed_is_specific(self, name: str, et: str, text: str) -> bool:
        cfg = self.cfg
        bare = re.sub(r"^Gene\s+", "", _clean_name(name)).strip()
        if not bare or bare.isdigit() or len(bare) < 3:
            return False
        toks = _content_tokens(bare)
        if len(toks) == 1 and et not in cfg.single_word_types:
            return False
        if len(toks) == 1 and bare.lower() in _GENERIC_SEEDS:
            return False
        if cfg.generic_phrase_filter and " ".join(toks) in _GENERIC_PHRASES:
            return False
        if (cfg.phenotype_modifier_filter and et in ("Phenotype", "Trait", "SideEffect", "Entity")
                and _GENERIC_PHENO_RX.search(bare)):
            return False                          # "Past medical history", "History of radiation therapy"
        if cfg.gene_symbol_exact_case and et in ("Gene", "Protein") and self._GENE_SYM.match(name):
            if re.search(r"(?<![A-Za-z0-9])" + re.escape(bare) + r"(?![A-Za-z0-9])", text) is None:
                return False                          # symbol appears only in a different case
        return True

    def link_entities_detailed(self, text: str, extra_terms: list[str] | None = None,
                               max_seeds: int | None = None) -> pd.DataFrame:
        cfg = self.cfg
        cands: dict[str, float] = {}
        cands.update(self._dict_candidates(text))
        if cfg.linker in ("fulltext", "llm"):
            for k, v in self._fulltext_candidates(text).items():
                cands[k] = max(cands.get(k, 0), v)
        for term in (extra_terms or []):                 # LLM-extracted terms
            for k, v in self._dict_candidates(term).items():
                cands[k] = max(cands.get(k, 0), 0.95 * v)
            if cfg.linker in ("fulltext", "llm"):
                for k, v in self._fulltext_candidates(term).items():
                    cands[k] = max(cands.get(k, 0), 0.9 * v)
        if not cands:
            return pd.DataFrame(columns=["name", "entity_type", "degree", "quality",
                                         "type_prior", "specificity", "score"])

        deg = self.degrees(list(cands))
        rows = []
        for name, q in cands.items():
            et = self.entity_type(name)
            d = deg.get(name, 0)
            if d == 0:
                continue                                 # isolated node: no evidence to fetch
            if not self._seed_is_specific(name, et, text):
                continue                                 # generic modifier / mis-cased symbol / number
            if d > cfg.max_seed_degree:
                continue                                 # hub node (Smoke, Albumin, Insulin, Death …)
            if et in ("Phenotype", "Trait", "SideEffect") and d > cfg.phenotype_seed_max_degree:
                continue                                 # generic finding (Weight loss, Cardiomegaly …)
            rows_hub = d > cfg.max_seed_degree
            prior = cfg.type_priors.get(et, cfg.type_priors.get("_default", 0.8))
            spec = 1.0 / (1.0 + math.log10(1 + d))       # 10→0.50, 1k→0.25, 100k→0.17
            rows.append({"name": name, "entity_type": et, "degree": d, "quality": q,
                         "type_prior": prior, "specificity": round(spec, 3),
                         "score": round(q * prior * spec, 4), "hub": rows_hub})
        if not rows:
            return pd.DataFrame(columns=["name", "entity_type", "degree", "quality",
                                         "type_prior", "specificity", "score"])
        df = pd.DataFrame(rows)
        # Generic hubs ("syndrome", "Atrophy") only survive when nothing better exists
        if (~df["hub"]).any():
            df = df[~df["hub"]]
        df = df.drop(columns="hub").sort_values("score", ascending=False)
        return df.head(max_seeds or cfg.max_seeds).reset_index(drop=True)

    def link_entities(self, text: str, max_seeds: int | None = None,
                      extra_terms: list[str] | None = None) -> list[str]:
        df = self.link_entities_detailed(text, extra_terms=extra_terms, max_seeds=max_seeds)
        out: list[str] = []
        for n in df["name"]:
            for v in self.variants(n):
                if v not in out:
                    out.append(v)
        return out

    # -- retrieval -------------------------------------------------------------
    # Every edge is returned as a dict with provenance:
    #   head, relation, tail, confidence, db_source, assertion_id, evidence_count
    _EDGE_RETURN = """
        coalesce(r.confidence_mean, 1.0) AS confidence,
        coalesce(r.source, 'unknown')    AS db_source,
        r.assertion_id                   AS assertion_id,
        coalesce(r.evidence_count, 1)    AS evidence_count,
        r.evidence_tier                  AS evidence_tier,
        r.corroboration_level            AS corroboration_level,
        r.pmid_count                     AS pmid_count,
        coalesce(r.source_dbs, r.source_db_list_resolved) AS db_sources"""

    @lru_cache(maxsize=4096)
    def ego_edges(self, entity: str) -> tuple:
        if self._ft_ok is None:
            self._fulltext("x", 1)
        q = self._lookup_clause("a", "names") + f"""
        MATCH (a)-[r]-(b)
        WHERE coalesce(r.confidence_mean, 1.0) >= $thr AND b.name IS NOT NULL
        WITH a, r, b, startNode(r) = a AS forward
        RETURN CASE WHEN forward THEN a.name ELSE b.name END AS head,
               type(r) AS relation,
               CASE WHEN forward THEN b.name ELSE a.name END AS tail,
               {self._EDGE_RETURN}
        ORDER BY confidence DESC LIMIT $lim
        """
        rows = self.cypher(q, timeout=self.cfg.neo4j_query_timeout_s,
                           names=[entity], names_ft=self._ft_phrases([entity]),
                           thr=self.cfg.confidence_threshold, lim=self.cfg.max_edges_per_seed)
        return tuple(_freeze(r) for r in rows)

    def clear_cache(self):
        self.__dict__.pop("_bp_cache", None)
        self.ego_edges.cache_clear()
        self.pykeen_edges.cache_clear()
        self._degree_cache.clear()                 # degrees change when edges are ingested / removed

    def llm_hypothesis(self, question: str, choices: list[str]) -> str | None:
        schema = {"type": "object",
                  "properties": {"hypothesis": {"type": "string"}},
                  "required": ["hypothesis"]}
        opts = "\n".join(f"{L}. {c}" for L, c in zip(LETTERS, choices))
        user = (f"QUESTION:\n{question}\n\nOPTIONS:\n{opts}\n\n"
                "In at most five words, name the single most likely diagnosis, causative gene/protein, or "
                "drug that this question is really about — the concept a specialist would look up first. "
                "Use the canonical name (e.g. 'Myasthenia gravis', 'Duchenne muscular dystrophy', 'DMD'). "
                "Do NOT answer the question and do NOT repeat an option verbatim. JSON only.")
        raw = ask_llm("You name the key biomedical concept implied by a clinical vignette.",
                      user, self.cfg, schema=schema)
        try:
            h = json.loads(raw).get("hypothesis", "").strip()
        except Exception:
            return None
        return h if 2 <= len(h) <= 60 else None

    def option_facts(self, entity: str) -> list[dict]:
        cfg = self.cfg
        weak = {k for k, v in cfg.source_weights.items() if v < cfg.facts_min_source_weight}
        rows = [dict(e) for e in self.ego_edges(entity)]
        rows = [e for e in rows if e["relation"] in cfg.facts_relations
                and e.get("db_source", "unknown") not in weak]
        blocked_rx = re.compile(cfg.path_blocked_node_rx, re.I) if cfg.path_blocked_node_rx else None
        if blocked_rx:
            rows = [e for e in rows if not blocked_rx.match(_clean_name(e["tail"] if e["head"] == entity else e["head"]))]
        others = sorted({e["tail"] if e["head"] == entity else e["head"] for e in rows})
        deg = self.degrees(others) if others else {}
        out, seen = [], set()
        for e in sorted(rows, key=lambda e: -(float(e.get("confidence") or 1.0) * _edge_source_weight(e, cfg)
                                              * _evidence_weight(e, cfg))):
            other = e["tail"] if e["head"] == entity else e["head"]
            if deg.get(other, 0) > cfg.facts_max_other_degree:
                continue
            k = (e["relation"], _clean_name(other).lower())
            if k in seen:
                continue
            seen.add(k)
            out.append(e)
            if len(out) >= cfg.facts_per_option:
                break
        return out

    def specific_seeds(self, seeds: list[str]) -> list[str]:
        return [s_ for s_ in seeds if self.entity_type(s_) in self.cfg.seed_types_for_paths]

    _EDGE_MAP = """{{
        head: CASE WHEN startNode({r}) = {x} THEN {x}.name ELSE {y}.name END,
        tail: CASE WHEN startNode({r}) = {x} THEN {y}.name ELSE {x}.name END,
        relation: type({r}), confidence: coalesce({r}.confidence_mean, 1.0),
        db_source: coalesce({r}.source, 'unknown'), assertion_id: {r}.assertion_id,
        evidence_count: coalesce({r}.evidence_count, 1), evidence_tier: {r}.evidence_tier,
        corroboration_level: {r}.corroboration_level, pmid_count: {r}.pmid_count,
        db_sources: coalesce({r}.source_dbs, {r}.source_db_list_resolved) }}"""

    def _edge(self, r, x, y):
        return self._EDGE_MAP.format(r=r, x=x, y=y)

    def bridging_paths(self, q_ents: list[str], o_ents: list[str]) -> list[dict]:
        key = (tuple(q_ents), tuple(o_ents))
        cache = self.__dict__.setdefault("_bp_cache", {})
        if key not in cache:
            if len(cache) > 20_000:
                cache.clear()
            cache[key] = self._bridging_paths(list(q_ents), list(o_ents))
        return [{**p, "edges": [dict(e) for e in p["edges"]], "via": list(p["via"])} for p in cache[key]]

    def _bridging_paths(self, q_ents: list[str], o_ents: list[str]) -> list[dict]:
        cfg = self.cfg
        q_ents = self.specific_seeds(q_ents)
        o_ents = self.specific_seeds(o_ents)
        strong = [s_ for s_ in q_ents if self.entity_type(s_) in ("Gene", "Protein", "Disease", "Drug", "Compound")]
        if not q_ents or not o_ents or len(strong) < cfg.min_specific_seeds:
            return []
        if self._ft_ok is None:
            self._fulltext("x", 1)

        look = (self._lookup_clause("a", "qs") + " " + self._lookup_clause("b", "os").replace("WITH DISTINCT b", "WITH a, b")
                + " WHERE a <> b ")
        ok = lambda r: f"coalesce({r}.confidence_mean,1.0) >= $thr AND NOT type({r}) IN $blocked"
        # an INTERMEDIATE edge must be a bridge-capable relation from a trusted source
        bridge = lambda r: (f"type({r}) IN $bridge_rels AND NOT type({r}) IN $no_intermediate "
                            f"AND NOT coalesce({r}.source,'unknown') IN $weak_sources")
        mid_ok = lambda n: f"{n} <> a AND {n} <> b AND NOT coalesce({n}.entity_type, {n}.node_type) IN $blocked_types"
        parts = [
            f"""{look}
            MATCH (a)-[r1]-(b) WHERE {ok('r1')}
            RETURN [{self._edge('r1','a','b')}] AS edges, [] AS via, 1 AS hops
            LIMIT $lim""",
        ]
        if cfg.max_path_len >= 2:
            parts.append(f"""{look}
            MATCH (a)-[r1]-(m)-[r2]-(b)
            WHERE {mid_ok('m')} AND {ok('r1')} AND {ok('r2')} AND {bridge('r1')}
            RETURN [{self._edge('r1','a','m')}, {self._edge('r2','m','b')}] AS edges, [m.name] AS via, 2 AS hops
            LIMIT $lim""")
        if cfg.max_path_len >= 3:
            parts.append(f"""{look}
            MATCH (a)-[r1]-(m1)-[r2]-(m2)-[r3]-(b)
            WHERE {mid_ok('m1')} AND {mid_ok('m2')} AND m1 <> m2
              AND {ok('r1')} AND {ok('r2')} AND {ok('r3')}
              AND {bridge('r1')} AND {bridge('r2')}
            RETURN [{self._edge('r1','a','m1')}, {self._edge('r2','m1','m2')}, {self._edge('r3','m2','b')}] AS edges,
                   [m1.name, m2.name] AS via, 3 AS hops
            LIMIT $lim""")
        q = "\nUNION ALL\n".join(parts)
        try:
            rows = self.cypher(q, timeout=cfg.neo4j_query_timeout_s,
                               qs=q_ents, qs_ft=self._ft_phrases(q_ents),
                               os=o_ents, os_ft=self._ft_phrases(o_ents),
                               thr=cfg.confidence_threshold,
                               blocked=list(cfg.path_blocked_relations),
                               no_intermediate=list(cfg.path_no_intermediate_relations),
                               blocked_types=list(cfg.path_intermediate_types_blocked),
                               bridge_rels=list(cfg.path_bridge_relations),
                               weak_sources=[k for k, v in cfg.source_weights.items()
                                             if v < cfg.min_bridge_source_weight],
                               lim=cfg.max_paths_per_option * 3)
        except Exception as e:                                   # timeout → no evidence, not a hang
            if _is_timeout(e):
                self._n_timeouts = getattr(self, "_n_timeouts", 0) + 1
                return []
            raise
        if not rows:
            return []
        inter = sorted({n for r in rows for n in (r["via"] or []) if n})
        ends = sorted({n for r in rows for e in r["edges"] for n in (e["head"], e["tail"])} - set(inter))
        deg = self.degrees(inter + ends) if (inter or ends) else {}
        vset = set(cfg.path_v_blocked_relations)
        blocked_rx = re.compile(cfg.path_blocked_node_rx, re.I) if cfg.path_blocked_node_rx else None
        out = []
        for r in rows:
            edges = [dict(e) for e in r["edges"]]
            # "V" through a shared target / pathway / interactor: consecutive edges with the same
            # co-membership relation prove nothing about the two endpoints
            if any(edges[i]["relation"] == edges[i + 1]["relation"] and edges[i]["relation"] in vset
                   for i in range(len(edges) - 1)):
                continue
            if blocked_rx and any(blocked_rx.match(_clean_name(n)) for n in (r["via"] or [])):
                continue                                   # CYP2D6 → naloxone is metabolism, not mechanism
            score = 1.0
            for e in edges:
                score *= (float(e.get("confidence") or 1.0) * _tier_weight(e.get("evidence_tier"), cfg)
                          * _edge_source_weight(e, cfg) * _evidence_weight(e, cfg))
            score /= int(r["hops"])
            for n in (r["via"] or []):
                score *= min(1.0, cfg.path_hub_degree / max(deg.get(n, 0), 1))
            # endpoint hubs (stem phenotype "Weight loss" → any disease that lists it)
            for n in {edges[0]["head"], edges[0]["tail"], edges[-1]["head"], edges[-1]["tail"]} - set(r["via"] or []):
                if self.entity_type(n) in cfg.path_endpoint_hub_types:
                    score *= min(1.0, cfg.path_endpoint_hub_degree / max(deg.get(n, 0), 1))
            if len(edges) == 1 and edges[0]["relation"] in cfg.path_no_intermediate_relations:
                score *= cfg.single_hop_phenotype_weight
            out.append({"edges": edges, "score": score, "hops": int(r["hops"]), "via": list(r["via"] or [])})
        out.sort(key=lambda x: -x["score"])
        return out[: cfg.max_paths_per_option]

    def bridging_edges(self, q_ents: list[str], o_ents: list[str]) -> list[dict]:
        seen, out = set(), []
        for p in self.bridging_paths(q_ents, o_ents):
            for e in p["edges"]:
                k = (e["head"], e["relation"], e["tail"])
                if k not in seen:
                    seen.add(k); out.append(e)
        return out

    def pykeen_link(self, head: str, tail: str) -> dict | None:
        if not self._load_pykeen or head not in self.tf.entity_to_id or tail not in self.tf.entity_to_id:
            return None
        best = None
        for e in self.pykeen_edges(head):
            if e["tail"] == tail and (best is None or e["confidence"] > best["confidence"]):
                best = e
        return best

    def query_relations(self) -> list[str]:
        vocab = list(self.tf.relation_to_id)
        if self.cfg.pykeen_relations is not None:
            rels = [r for r in self.cfg.pykeen_relations if r in vocab]
        else:
            rels = [r for r in vocab if r not in self.cfg.pykeen_exclude]
        missing = [r for r in (self.cfg.pykeen_relations or ()) if r not in vocab]
        if missing:
            print(f"⚠  not in embedding vocabulary, skipped: {missing}")
        return rels

    @lru_cache(maxsize=4096)
    def pykeen_edges(self, entity: str) -> tuple:
        if not self._load_pykeen or entity not in self.tf.entity_to_id:
            return tuple()
        from pykeen.predict import predict_target
        out = []
        for rel in self.query_relations():
            preds = predict_target(model=self.model, head=entity, relation=rel,
                                   triples_factory=self.tf).filter_triples(self.tf).df
            if preds.empty:
                continue
            preds = preds.assign(pct=preds["score"].rank(pct=True))
            top = preds.nlargest(self.cfg.pykeen_top_k, "score")
            top = top[top["pct"] >= self.cfg.pykeen_percentile]
            out += [_freeze({"head": entity, "relation": rel, "tail": t, "confidence": float(p),
                             "db_source": "RotatE", "assertion_id": None, "evidence_count": None})
                    for t, p in zip(top["tail_label"], top["pct"])]
        return tuple(out)


def _evidence_weight(e: dict, cfg: Config) -> float:
    if not cfg.evidence_weight_on:
        return 1.0
    corr = cfg.corroboration_weights.get(e.get("corroboration_level"), cfg.corroboration_weights.get(None, 0.8))
    try:
        pm = int(float(e.get("pmid_count") or 0))
    except (TypeError, ValueError):
        pm = 0
    return corr * (1.0 + cfg.pmid_bonus_max * min(1.0, math.log1p(pm) / math.log1p(6)))


def _tier_weight(tier, cfg) -> float:
    if tier is None or (isinstance(tier, float) and math.isnan(tier)):
        return cfg.tier_weights.get("unknown", 0.7)
    return cfg.tier_weights.get(str(tier).strip(), cfg.tier_weights.get("unknown", 0.7))


def _source_weight(src, cfg, dbs=None) -> float:
    if src is None or (isinstance(src, float) and math.isnan(src)):
        return cfg.source_weights.get("unknown", 0.5)
    src = str(src).strip()
    if src == "MULTI_SOURCE" and dbs:
        if isinstance(dbs, str):
            dbs = [x.strip() for x in re.split(r"[|;,]", dbs) if x.strip()]
        known = [cfg.source_weights[d] for d in dbs if d in cfg.source_weights and d != "MULTI_SOURCE"]
        if known:
            return max(known)
    return cfg.source_weights.get(src, cfg.source_weights.get("unknown", 0.5))


def _edge_source_weight(e: dict, cfg) -> float:
    return _source_weight(e.get("db_source"), cfg, e.get("db_sources"))


def _tier_label(tier) -> str | None:
    if tier is None or (isinstance(tier, float) and math.isnan(tier)):
        return None
    return str(tier).strip()


class _freeze(dict):
    def __hash__(self):
        return hash((self.get("head"), self.get("relation"), self.get("tail")))


_STOP = set("""the and for with that this from which what when where were was are has have had
into onto than then they their there these those been being does did doing also more most
following best describes describe cause causes caused likely most least during after before of a an
patient patients disease diseases cell cells body blood muscle protein gene level levels
type types structure structures function functions process system systems primary main common
increase increased increases decrease decreased decreases high low normal abnormal human
result results due can may would should which one two three four year years old age
condition conditions treatment therapy drug drugs effect effects factor factors""".split())

_RAW_TOK = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-']*")

# single-word node names that are anatomical/clinical modifiers, not entities
_GENERIC_SEEDS = set("""right left lateral medial proximal distal central peripheral bilateral unilateral
mild moderate severe profound diffuse focal acute chronic frequent healthy normal abnormal weak strong
increased decreased elevated reduced positive negative absent present generalized localized
calcium sodium potassium glucose oxygen water protein weight height fever pain weakness fatigue
atrophy hypertrophy paralysis mass body blood muscle heart bone skin eye neutral
smoke albumin insulin creatine creatinine urea nitrogen death cholesterol hemoglobin ethanol
acetylcholine dopamine serotonin histamine adrenaline epinephrine cortisol estrogen testosterone
syndrome disease disorder infection cancer neoplasm inflammation complete partial unknown""".split())
# multi-word names that name a CATEGORY rather than an entity
_GENERIC_PHRASES = {"genetic disease", "genetic disorder", "rare disease", "rare genetic disease",
                    "hereditary disease", "inherited disease", "autoimmune disease", "metabolic disease",
                    "neuromuscular disease", "muscle disease", "past medical history", "family history",
                    "medication history", "medical history", "clinical finding", "abnormal finding"}
# HPO "modifier"/"clinical descriptor" terms: a Phenotype/Trait seed matching this is not a finding
_GENERIC_PHENO_RX = re.compile(r"\b(history|examination|complete|incomplete|abnormal(?:ity|ities)?|"
                               r"decreased|increased|reduced|elevated|status|onset|course|frequency)\b", re.I)


_ANNOT_RX = re.compile(r"\s*\{[^}]*\}")          # "Dystrophin {ECO:0000305}" → "Dystrophin"


def _clean_name(name: str) -> str:
    return _ANNOT_RX.sub("", str(name)).strip()


def _expand_option(text: str) -> str:
    parts = [text]
    for inner in re.findall(r"\(([^)]+)\)", text):
        parts.append(inner)
    outer = re.sub(r"\s*\([^)]*\)", "", text).strip()
    if outer and outer != text:
        parts.append(outer)
    for p_ in list(parts):
        if "-" in p_:
            parts += [p_.replace("-", " "), p_.replace("-", "")]
    seen, out = set(), []
    for p_ in parts:
        k = p_.lower().strip()
        if k and k not in seen:
            seen.add(k); out.append(p_.strip())
    return " ; ".join(out)


_NEG_RX = re.compile(r"\b(NOT|EXCEPT|LEAST|NEVER|FALSE|INCORRECT|UNLIKELY|WRONG)\b|"
                     r"\b(does not|do not|is not|are not|cannot|can't|doesn't|don't|isn't|aren't|not (?:a|an|the|seen|used|"
                     r"associated|caused|found|part)|only (?:with|by|in|on|at|to)|all of the following except|which is false|"
                     r"least likely|not true)\b", re.I)


def is_negated_question(question: str) -> bool:
    q = question.strip()
    sents = [x.strip() for x in re.split(r"(?<=[.?!])\s+", q) if x.strip()]
    last = sents[-1] if sents else q
    if _NEG_RX.search(last):
        return True
    return re.search(r"\b(NOT|EXCEPT)\b", " ".join(sents[:-1])) is not None


def _content_tokens(text: str) -> list[str]:
    return [t.lower() for t in re.findall(r"[A-Za-z0-9]+", text)]


def _singular(w: str) -> str:
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith(("ses", "xes", "zes", "ches", "shes")) and len(w) > 4:
        return w[:-2]
    if w.endswith("s") and not w.endswith("ss") and len(w) > 3:
        return w[:-1]
    return w


try:                                   # proper stemming if available (pip install snowballstemmer)
    import snowballstemmer
    _snow = snowballstemmer.stemmer("english")

    def _stem(w: str) -> str:
        return _snow.stemWord(w.lower())
except Exception:                      # conservative fallback
    _SUFFIXES = ("ically", "ations", "ation", "ities", "ness", "ular", "ical", "ally",
                 "ing", "ies", "ous", "ive", "ity", "al", "ic", "ed", "es", "le", "s")

    def _stem(w: str) -> str:
        w = w.lower()
        for suf in _SUFFIXES:
            if w.endswith(suf) and len(w) - len(suf) >= 4:
                w = w[: -len(suf)]
                break
        if w.endswith("y") and len(w) > 4:          # dystrophy -> dystrophi (Porter-like)
            w = w[:-1] + "i"
        elif w.endswith("ph") and len(w) > 5:       # dystroph (from -ies) -> dystrophi
            w = w + "i"
        return w

_LUCENE_SPECIAL = re.compile(r'([+\-!(){}\[\]^"~*?:\\/]|&&|\|\|)')


def _lucene_escape(s: str) -> str:
    return _LUCENE_SPECIAL.sub(r"\\\1", s)


# ─────────────────────────────────────────────────────────────────────────────
# 2b. Linker diagnostics — measure seed coverage without any LLM calls
# ─────────────────────────────────────────────────────────────────────────────
def linker_coverage(df: pd.DataFrame, kg: KG, cfg: Config, linkers=("dict", "fulltext"),
                    n: int | None = None) -> pd.DataFrame:
    sub = df.head(n) if n else df
    if len(sub) == 0:
        raise ValueError("linker_coverage: the DataFrame is empty. If you loaded "
                         "muscle_questions_benchmarks.csv, every row has split='test' — pass "
                         "e.g. df_m[df_m.recommended].sample(200, random_state=9) instead of df_val.")
    rows = []
    prev = cfg.linker
    try:
        for mode in linkers:
            cfg.linker = mode
            for r in sub.itertuples(index=False):
                sd = seed_question(r.question, r.choices, kg, cfg)
                q = sd["q_seeds"]
                opts = [sd["opt_seeds"][L] for L in LETTERS]
                rows.append({"linker": mode, "subject": r.subject, "qid": r.qid,
                             "n_q_seeds": len(q), "any_q": bool(q),
                             "opts_linked": sum(bool(o) for o in opts) / 4,
                             "correct_opt_linked": bool(opts[r.answer]),
                             "q_seeds": q, "correct_opt_seeds": opts[r.answer]})
    finally:
        cfg.linker = prev
    d = pd.DataFrame(rows)
    out = (d.groupby(["linker", "subject"])
             .agg(n=("qid", "size"), pct_q_seeded=("any_q", "mean"),
                  mean_q_seeds=("n_q_seeds", "mean"), pct_opts_linked=("opts_linked", "mean"),
                  pct_correct_opt_linked=("correct_opt_linked", "mean"))
             .round(3))
    tot = (d.groupby("linker")
             .agg(n=("qid", "size"), pct_q_seeded=("any_q", "mean"),
                  mean_q_seeds=("n_q_seeds", "mean"), pct_opts_linked=("opts_linked", "mean"),
                  pct_correct_opt_linked=("correct_opt_linked", "mean"))
             .round(3))
    print("=== Seed coverage by linker (all subjects) ===");  print(tot)
    out.attrs["per_question"] = d          # cov.attrs["per_question"] for spot-checks
    return out


# ─────────────────────────────────────────────────────────────────────────────
# 2c. Retrieval precision — evaluate the retriever alone (no LLM calls)
# ─────────────────────────────────────────────────────────────────────────────
def path_precision(df: pd.DataFrame, kg: KG, cfg: Config, mode: str = "rag_strict",
                   n: int | None = None, verbose: bool = True) -> pd.DataFrame:
    sub = df.head(n) if n else df
    rows = []
    from tqdm import tqdm
    kg._n_timeouts = 0
    for r in tqdm(sub.itertuples(index=False), total=len(sub), desc="path_precision"):
        ret = retrieve_for_question(r.question, r.choices, kg, cfg, mode=mode)
        ps = ret["path_summary"]
        reached = [L for L in LETTERS if ps[L]["n_paths"] > 0]
        top = max(reached, key=lambda L: ps[L]["best_score"]) if reached else None
        rows.append({"qid": r.qid, "subject": r.subject, "gold": r.answer_letter,
                     "n_reached": len(reached), "reached": reached, "top": top,
                     "gold_reached": r.answer_letter in reached,
                     "top_is_gold": top == r.answer_letter if top else None,
                     "q_seeds": ret["q_seeds"], "n_triples": len(ret["context"])})
    d = pd.DataFrame(rows)
    if verbose and len(d):
        cov = (d.n_reached > 0).mean()
        single = d[d.n_reached == 1]
        multi = d[d.n_reached >= 1]
        print(f"questions: {len(d)}   evidence for {cov:.0%}   mean options reached {d.n_reached.mean():.2f}"
              f"   (path queries timed out: {getattr(kg, '_n_timeouts', 0)})")
        print(f"single-option precision : {single.gold_reached.mean() if len(single) else float('nan'):.3f}  (n={len(single)})")
        print(f"top-option precision    : {multi.top_is_gold.mean() if len(multi) else float('nan'):.3f}  (n={len(multi)})")
        print(f"gold reached | any path : {multi.gold_reached.mean() if len(multi) else float('nan'):.3f}")
        print(d.groupby("n_reached").agg(n=("qid", "size"), gold_reached=("gold_reached", "mean"),
                                         top_is_gold=("top_is_gold", "mean")).round(3))
    return d


# ─────────────────────────────────────────────────────────────────────────────
# 3. Modes, retrieval → context → prompt
# ─────────────────────────────────────────────────────────────────────────────
# mode string = tokens joined by "_":
#   norag                       LLM alone
#   rag                         legacy: question/option ego edges + bridging paths + PyKEEN (60 triples)
#   rag_nopykeen                legacy without PyKEEN
#   rag_strict                  bridging paths only (≤ strict_max_triples); no paths → no evidence
#   rag_strict_pykeen           + RotatE fills gaps: options with no curated path get a [predicted] link
#   rag_strict_2pass            + two-pass prompt (commit to prior answer, then weigh evidence)
#   rag_strict_pykeen_2pass     both
#   rag_facts                   OPTION FACTS: no bridging; each option's own strongest curated facts
#                               (drug→target, gene→disease …). The model infers the diagnosis, the graph
#                               only supplies lookups. Combine: rag_facts_2call.
#   + Config.hypothesis_seed    one extra LLM call names the implied diagnosis → extra question seed
#   + Config.twocall_scope      "chosen+top": second call sees only the chosen option and its top rival
#   rag_strict_2call            TWO separate LLM calls: (1) answer with no evidence (= norag; reused from a
#                               prior run when available), (2) shown its own answer + evidence, decide
#                               whether to change. Isolates the prior properly (2pass did not).
def parse_mode(mode: str) -> dict:
    t = set(mode.lower().split("_"))
    if "norag" in t:
        return {"rag": False, "strict": False, "pykeen": False, "twopass": False, "twocall": False, "facts": False}
    if "rag" not in t:
        raise ValueError(f"unknown mode {mode!r}")
    facts = "facts" in t
    strict = "strict" in t or facts                 # facts mode is strict: nothing shown without a fact
    pykeen = ("pykeen" in t) if strict else ("nopykeen" not in t)
    return {"rag": True, "strict": strict, "pykeen": pykeen and not facts,
            "twopass": "2pass" in t, "twocall": "2call" in t, "facts": facts}


def seed_question(question: str, choices: list[str], kg: KG, cfg: Config) -> dict:
    terms = kg.llm_extract_terms(question, choices) if cfg.linker == "llm" else None
    q_seeds = kg.link_entities(question, extra_terms=terms)
    hypothesis, hyp_seeds = None, []
    if cfg.hypothesis_seed:
        hypothesis = kg.llm_hypothesis(question, choices)
        if hypothesis:
            hyp_seeds = [s_ for s_ in kg.link_entities(hypothesis, max_seeds=2)
                         if kg.entity_type(s_) in ("Disease", "Gene", "Protein", "Drug", "Compound")]
            q_seeds = list(dict.fromkeys(hyp_seeds + q_seeds))[: cfg.max_seeds]   # hypothesis first
    opt_seeds = {L: kg.link_entities(_expand_option(c) if cfg.option_alias_expansion else c, max_seeds=4)
                 for L, c in zip(LETTERS, choices)}
    if terms:   # LLM terms may name an option's concept better than the option text does
        for L, c in zip(LETTERS, choices):
            c_stems = {_stem(t) for t in _content_tokens(c)}
            own = [t for t in terms if c_stems & {_stem(x) for x in _content_tokens(t)}]
            if own:
                extra = kg.link_entities(c, max_seeds=4, extra_terms=own)
                opt_seeds[L] = list(dict.fromkeys(opt_seeds[L] + extra))[:6]
    return {"q_seeds": q_seeds, "opt_seeds": opt_seeds, "llm_terms": terms,
            "hypothesis": hypothesis, "hypothesis_seeds": hyp_seeds}


CTX_COLS = ["eid", "head", "relation", "tail", "confidence", "source", "option",
            "db_source", "db_sources", "assertion_id", "evidence_count", "evidence_tier",
            "corroboration_level", "pmid_count", "path_score", "hops"]


def _edge_row(e: dict, source: str, option: str, path_score=None, hops=None) -> dict:
    return {"eid": None, "head": e["head"], "relation": e["relation"], "tail": e["tail"],
            "confidence": float(e.get("confidence", 1.0)), "source": source, "option": option,
            "db_source": e.get("db_source", "unknown"), "db_sources": e.get("db_sources"),
            "assertion_id": e.get("assertion_id"), "evidence_count": e.get("evidence_count"),
            "evidence_tier": _tier_label(e.get("evidence_tier")),
            "corroboration_level": e.get("corroboration_level"), "pmid_count": e.get("pmid_count"),
            "path_score": path_score, "hops": hops}


def retrieve_for_question(question: str, choices: list[str], kg: KG, cfg: Config,
                          mode: str = "rag") -> dict:
    m = parse_mode(mode)
    negated = is_negated_question(question)
    if negated and cfg.negation_gate == "suppress":
        empty = {L: {"n_paths": 0, "best_score": 0.0, "via": [], "suppressed": "negated"} for L in LETTERS}
        return {"q_seeds": [], "opt_seeds": {L: [] for L in LETTERS}, "llm_terms": None, "hypothesis": None,
                "hypothesis_seeds": [], "negated": True,
                "context": pd.DataFrame(columns=CTX_COLS), "path_summary": empty, "mode": mode}
    seeds = seed_question(question, choices, kg, cfg)
    seeds["negated"] = negated
    q_seeds, opt_seeds = seeds["q_seeds"], seeds["opt_seeds"]
    rows, path_summary = [], {}

    if m["facts"]:
        # ── option-fact mode: each option's own curated facts, no stem→option bridging ──
        for L in LETTERS:
            facts, seen = [], set()
            for ent in kg.specific_seeds(opt_seeds[L])[:2]:
                for e in kg.option_facts(ent):
                    k = (e["head"], e["relation"], e["tail"])
                    if k not in seen:
                        seen.add(k); facts.append(e)
            facts = facts[: cfg.facts_per_option]
            best = max((float(e.get("confidence") or 1.0) * _edge_source_weight(e, cfg) for e in facts),
                       default=0.0)
            path_summary[L] = {"n_paths": len(facts), "best_score": best, "via": [], "kind": "facts"}
            for e in facts:
                rows.append(_edge_row(e, "KG-fact", L, best, 1))
        if sum(1 for L in LETTERS if path_summary[L]["n_paths"]) < cfg.facts_min_options:
            rows = []                                          # nothing to compare → show nothing
            for L in LETTERS:
                path_summary[L].update({"n_paths": 0, "best_score": 0.0, "suppressed": True})
        df = pd.DataFrame(rows, columns=CTX_COLS)
        if not df.empty:
            df = df.drop_duplicates(["head", "relation", "tail", "option"]).head(cfg.strict_max_triples).reset_index(drop=True)
            rank = _option_order(path_summary, cfg.evidence_order)
            df["_r"] = df["option"].map(lambda L: rank.get(L, 99))
            df = df.sort_values("_r", kind="stable").drop(columns=["_r"]).reset_index(drop=True)
            df["eid"] = [f"E{i+1}" for i in range(len(df))]
        return {**seeds, "context": df, "path_summary": path_summary, "mode": mode}

    all_paths = {L: (kg.bridging_paths(q_seeds, opt_seeds[L]) if q_seeds and opt_seeds[L] else [])
                 for L in LETTERS}
    if cfg.drop_nondiscriminative:
        # If two options are reached by the SAME best path (e.g. all four hypersensitivity types
        # linking to the node "Hypersensitivity"), the graph cannot tell them apart: show nothing
        # for those options rather than an arbitrary winner.
        sig = {L: frozenset((e["head"], e["relation"], e["tail"]) for e in p[0]["edges"])
               for L, p in all_paths.items() if p}
        dup = {L for L in sig if sum(1 for M in sig if sig[M] == sig[L]) > 1}
        for L in dup:
            all_paths[L] = []
        # options whose seeds are identical are also indistinguishable
        seeds_sig = {L: tuple(opt_seeds[L]) for L in LETTERS if opt_seeds[L]}
        for L in seeds_sig:
            if sum(1 for M in seeds_sig if seeds_sig[M] == seeds_sig[L]) > 1:
                all_paths[L] = []
        # near-ties: if the two best options are within tie_epsilon the graph has no preference;
        # showing both only invites the model to pick one at random (and it picks A)
        best = {L: p[0]["score"] for L, p in all_paths.items() if p}
        if len(best) >= 2:
            top = max(best.values())
            tied = [L for L, sc in best.items() if top - sc <= cfg.tie_epsilon]
            if len(tied) >= 2:
                for L in tied:
                    all_paths[L] = []
    for L in LETTERS:
        paths = all_paths[L]
        path_summary[L] = {"n_paths": len(paths),
                           "best_score": max((p["score"] for p in paths), default=0.0),
                           "via": paths[0]["via"] if paths else []}
        seen = set()
        for p in paths:
            for e in p["edges"]:
                k = (e["head"], e["relation"], e["tail"])
                if k in seen:
                    continue
                seen.add(k)
                rows.append(_edge_row(e, "KG-path", L, p["score"], p["hops"]))

    if m["strict"]:
        if m["pykeen"] and q_seeds:
            # fill gaps: for options with no curated path, ask RotatE for a direct link
            for L in LETTERS:
                if path_summary[L]["n_paths"] == 0 and opt_seeds[L]:
                    for o in opt_seeds[L]:
                        link = kg.pykeen_link(q_seeds[0], o)
                        if link:
                            rows.append(_edge_row(link, "PyKEEN", L, link["confidence"], 1))
                            path_summary[L]["predicted"] = True
                            break
        budget = cfg.strict_max_triples
    else:
        for e in q_seeds:
            rows += [_edge_row(x, "KG", "Q") for x in kg.ego_edges(e)]
            if m["pykeen"]:
                rows += [_edge_row(x, "PyKEEN", "Q") for x in kg.pykeen_edges(e)]
        for L, ents in opt_seeds.items():
            for e in ents:
                rows += [_edge_row(x, "KG", L) for x in kg.ego_edges(e)[: cfg.max_edges_per_seed // 2]]
        budget = cfg.max_context_triples

    df = pd.DataFrame(rows, columns=CTX_COLS)
    if not df.empty:
        order = {"KG-path": 0, "KG": 1, "PyKEEN": 2}
        df["_o"] = df["source"].map(order)
        df["_ps"] = df["path_score"].fillna(0)
        df = (df.sort_values(["_o", "_ps", "confidence"], ascending=[True, False, False])
                .drop_duplicates(["head", "relation", "tail"]))
        if m["strict"] and cfg.max_triples_per_option:
            # cap per option so a well-connected option cannot consume the whole budget
            df = df.groupby("option", sort=False, group_keys=False).head(cfg.max_triples_per_option)
        df = df.head(budget).drop(columns=["_o", "_ps"]).reset_index(drop=True)
        # present options in the configured order (default: best graph score first, NOT A→D —
        # llama3.1 8B otherwise picks whichever option's evidence block comes first)
        rank = _option_order(path_summary, cfg.evidence_order)
        df["_r"] = df["option"].map(lambda L: rank.get(L, 99))
        df = df.sort_values("_r", kind="stable").drop(columns=["_r"]).reset_index(drop=True)   # within-option order preserved
        df["eid"] = [f"E{i+1}" for i in range(len(df))]
    return {**seeds, "context": df, "path_summary": path_summary, "mode": mode}


def _option_order(path_summary: dict, how: str = "score") -> dict:
    if how == "letter":
        letters = list(LETTERS)
    elif how == "reverse":
        letters = list(LETTERS)[::-1]
    else:
        letters = sorted(LETTERS, key=lambda L: (-path_summary.get(L, {}).get("best_score", 0.0), L))
    order = {L: i for i, L in enumerate(letters)}
    order["Q"] = -1
    return order


def verbalise(df: pd.DataFrame, path_summary: dict | None = None, strict: bool = False,
              order: str | None = None) -> str:
    if df is None or df.empty:
        return "(no knowledge-graph evidence connects the question to any option)"
    lines = []
    facts_mode = bool(len(df)) and (df["source"] == "KG-fact").all()
    if facts_mode and path_summary:
        parts = [f"{L}: {path_summary.get(L, {}).get('n_paths', 0)} fact(s)" for L in LETTERS]
        lines.append("Curated facts about each option (a fact about an option is NOT evidence that it answers "
                     "the question — use them to check your own reasoning) — " + "; ".join(parts))
        lines.append("")
    elif strict and path_summary:
        parts = []
        for L in sorted(LETTERS, key=lambda L: _option_order(path_summary, order or "score")[L]):
            ps = path_summary.get(L, {})
            if ps.get("n_paths"):
                parts.append(f"{L}: {ps['n_paths']} path(s), best score {ps['best_score']:.2f}")
            elif ps.get("predicted"):
                parts.append(f"{L}: no curated path; one model-predicted link")
            else:
                parts.append(f"{L}: no path")
        how = {"letter": "listed A→D", "reverse": "listed D→A"}.get(order or "score", "listed by graph score, not by option letter")
        lines.append(f"Graph connectivity from question entities to each option ({how}; "
                     "a path is weak circumstantial evidence, not proof) — " + "; ".join(parts))
        lines.append("")
    if order is None:                       # keep the order retrieve_for_question already applied
        groups = [(o, df[df["option"] == o]) for o in df["option"].drop_duplicates()]
    else:
        rank = _option_order(path_summary or {}, order)
        groups = sorted(((o, g) for o, g in df.groupby("option", sort=False)), key=lambda t: rank.get(t[0], 99))
    for opt, grp in groups:
        if facts_mode:
            hdr = f"Facts about option {opt}"
        else:
            hdr = "Evidence linked to the question" if opt == "Q" else f"Evidence connecting the question to option {opt}"
        lines.append(f"=== {hdr} ===")
        for r in grp.to_dict(orient="records"):          # dicts: 'head'/'tail' clash with Series methods
            verb = RELATION_VERBALISATIONS.get(r["relation"], str(r["relation"]).replace("_", " "))
            if r["source"] == "PyKEEN":
                prov = f"predicted by RotatE, percentile {r['confidence']:.2f}"
                tag = " [predicted]"
            else:
                dbs = r.get("db_sources")
                if isinstance(dbs, str):
                    dbs = [x.strip() for x in re.split(r"[|;,]", dbs) if x.strip()]
                if str(r["db_source"]) == "MULTI_SOURCE" and isinstance(dbs, (list, tuple)) and len(dbs) > 1:
                    parts = [" + ".join(str(d) for d in dbs)]
                else:
                    parts = [str(r["db_source"])]
                if r.get("evidence_tier"):
                    parts.append(f"tier {r['evidence_tier']}")
                try:
                    pm = int(float(r["pmid_count"])) if r.get("pmid_count") not in (None, "", "nan") else 0
                except (TypeError, ValueError):
                    pm = 0
                if pm:
                    parts.append(f"{pm} PMID{'s' if pm != 1 else ''}")
                if r.get("corroboration_level") not in (None, "", "nan"):
                    parts.append(str(r["corroboration_level"]))
                parts.append(f"conf {r['confidence']:.2f}")
                prov = "; ".join(parts)
                tag = ""
            lines.append(f"  [{r['eid']}] {r['head']} {verb} {r['tail']} ({prov}){tag}")
    return "\n".join(lines)


SYSTEM_MCQ = (
    "You are an expert in human biology and medicine answering a multiple-choice exam. "
    "Exactly one option is correct. Think briefly, then respond ONLY with the requested JSON."
)
EVIDENCE_NOTE = (
    " You are also given evidence automatically retrieved from a muscle-biology knowledge graph: "
    "each triple has an ID like [E3] and a source database. The retrieval is imperfect — evidence "
    "may be irrelevant, and many questions have none that matters. Use it only when it bears "
    "directly on an option. Edges marked [predicted] are inferred by an embedding model, not curated."
)
FACTS_NOTE = (
    " You are also given curated facts about each option from a muscle-biology knowledge graph "
    "(each has an ID like [E3] and a source database). These are lookups, not answers: a fact about an "
    "option does not mean that option is correct. First work out what the question is really asking "
    "(the diagnosis, mechanism or target), then use the facts only to confirm or rule out options."
)
TWOPASS_NOTE = (
    " Work in two passes. First decide your answer from your own knowledge (prior_answer). "
    "Then examine the evidence and state which option, if any, it specifically supports "
    "(evidence_supports: a letter, 'none', or 'conflicting'). Change your final_answer from "
    "prior_answer ONLY if the evidence names that option directly and you had low confidence."
)

MCQ_SCHEMA = {"type": "object",
              "properties": {"answer": {"type": "string", "enum": list(LETTERS)},
                             "rationale": {"type": "string"}},
              "required": ["answer"]}
# NB: property ORDER matters — Ollama's grammar emits fields in schema order, so the model must
# name the evidence it relies on BEFORE committing to an answer. minItems=1 forbids the empty-list
# exit the model took in the `covered` run (0 % citations).
MCQ_SCHEMA_EVID = {"type": "object",
                   "properties": {"evidence_used": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                                  "answer": {"type": "string", "enum": list(LETTERS)},
                                  "rationale": {"type": "string"}},
                   "required": ["evidence_used", "answer"]}
MCQ_SCHEMA_2CALL = {"type": "object",
                    "properties": {"evidence_used": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                                   "evidence_supports": {"type": "string",
                                                         "enum": list(LETTERS) + ["none", "conflicting"]},
                                   "keep_previous_answer": {"type": "boolean"},
                                   "final_answer": {"type": "string", "enum": list(LETTERS)},
                                   "rationale": {"type": "string"}},
                    "required": ["evidence_used", "evidence_supports", "keep_previous_answer", "final_answer"]}
MCQ_SCHEMA_2PASS = {"type": "object",
                    "properties": {"prior_answer": {"type": "string", "enum": list(LETTERS)},
                                   "evidence_used": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                                   "evidence_supports": {"type": "string",
                                                         "enum": list(LETTERS) + ["none", "conflicting"]},
                                   "final_answer": {"type": "string", "enum": list(LETTERS)},
                                   "rationale": {"type": "string"}},
                    "required": ["prior_answer", "evidence_supports", "final_answer"]}


SYSTEM_2CALL = (
    "You are an expert in human biology and medicine. You already answered this multiple-choice "
    "question from your own knowledge. You are now shown evidence retrieved automatically from a "
    "muscle-biology knowledge graph. The retrieval is imperfect: in calibration it pointed at a wrong "
    "option roughly half the time, so treat it as a hint, not an authority. First list the evidence "
    "IDs you actually considered, then say which option (if any) the evidence specifically supports. "
    "KEEP your previous answer unless the evidence directly establishes a different option through a "
    "relation that answers the question (e.g. a drug_target edge for a 'mechanism' question) and you "
    "were not confident in your previous answer. Respond ONLY with the requested JSON."
)


def build_2call_prompt(question: str, choices: list[str], context: str, prior: str,
                       facts: bool = False) -> tuple[str, str, dict]:
    opts = "\n".join(f"{L}. {c}" for L, c in zip(LETTERS, choices))
    user = (f"QUESTION:\n{question}\n\nOPTIONS:\n{opts}\n\n"
            f"YOUR PREVIOUS ANSWER (from your own knowledge, no evidence): {prior}\n\n"
            f"KNOWLEDGE GRAPH {'FACTS' if facts else 'EVIDENCE'}:\n{context}\n\n"
            'Respond with JSON only: {"evidence_used": ["E1", ...], "evidence_supports": "<letter|none|conflicting>", '
            '"keep_previous_answer": true|false, "final_answer": "<letter>", "rationale": "<one sentence>"}')
    return SYSTEM_2CALL, user, MCQ_SCHEMA_2CALL


def build_mcq_prompt(question: str, choices: list[str], context: str | None,
                     twopass: bool = False, facts: bool = False) -> tuple[str, str, dict]:
    opts = "\n".join(f"{L}. {c}" for L, c in zip(LETTERS, choices))
    user = f"QUESTION:\n{question}\n\nOPTIONS:\n{opts}\n"
    note = FACTS_NOTE if facts else EVIDENCE_NOTE
    if context is None:
        system, schema = SYSTEM_MCQ, MCQ_SCHEMA
        user += '\nRespond with JSON only: {"answer": "<letter>", "rationale": "<one sentence>"}'
    else:
        user = f"KNOWLEDGE GRAPH {'FACTS' if facts else 'EVIDENCE'}:\n{context}\n\n" + user
        if twopass:
            system, schema = SYSTEM_MCQ + note + TWOPASS_NOTE, MCQ_SCHEMA_2PASS
            user += ('\nRespond with JSON only: {"prior_answer": "<letter>", "evidence_supports": '
                     '"<letter|none|conflicting>", "evidence_used": ["E1", ...], '
                     '"final_answer": "<letter>", "rationale": "<one sentence>"}')
        else:
            system, schema = SYSTEM_MCQ + note, MCQ_SCHEMA_EVID
            user += ('\nRespond with JSON only: {"answer": "<letter>", "evidence_used": ["E1", ...], '
                     '"rationale": "<one sentence>"}')
    return system, user, schema


# ─────────────────────────────────────────────────────────────────────────────
# 4. LLM call + answer parsing
# ─────────────────────────────────────────────────────────────────────────────
_LETTER_RE = re.compile(r"\b([ABCD])\b")


def parse_answer(text: str) -> dict:
    out = {"pred": None, "prior_pred": None, "evidence_supports": None, "evidence_used": []}
    try:
        obj = json.loads(text)
    except Exception:
        obj = {}
        m = re.search(r'"(?:final_)?answer"\s*:\s*"?([ABCD])', text, re.I)
        if m:
            out["pred"] = m.group(1).upper()
        else:
            m2 = _LETTER_RE.findall(text.upper())
            out["pred"] = m2[0] if m2 else None
        return out
    _L = set(LETTERS)                                    # NB: "" in "ABCD" is True; use a set
    a = str(obj.get("final_answer", obj.get("answer", "")) or "").strip().upper()[:1]
    out["pred"] = a if a in _L else None
    pa = str(obj.get("prior_answer", "") or "").strip().upper()[:1]
    out["prior_pred"] = pa if pa in _L else None
    es = obj.get("evidence_supports")
    out["evidence_supports"] = str(es).strip() if es is not None else None
    eu = obj.get("evidence_used", [])
    out["evidence_used"] = [str(x).strip().upper() for x in eu if str(x).strip()] if isinstance(eu, list) else []
    return out


def parse_letter(text: str) -> str | None:          # backwards compatibility
    return parse_answer(text)["pred"]


_ollama_client = None


def _client(cfg: Config):
    global _ollama_client
    import ollama
    if _ollama_client is None or getattr(_ollama_client, "_cfg_timeout", None) != cfg.llm_timeout_s:
        _ollama_client = ollama.Client(timeout=cfg.llm_timeout_s)
        _ollama_client._cfg_timeout = cfg.llm_timeout_s
    return _ollama_client


def ask_llm(system: str, user: str, cfg: Config, schema: dict | None = None,
            seed: int | None = None) -> str:
    schema = schema or MCQ_SCHEMA
    last_err = None
    for attempt in range(cfg.llm_retries + 1):
        try:
            resp = _client(cfg).chat(
                model=cfg.ollama_model,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                format=schema,                       # Ollama structured output (>= 0.5)
                options={"temperature": cfg.temperature,
                         "seed": cfg.seed if seed is None else seed,
                         "num_ctx": cfg.num_ctx, "num_predict": 300},
                keep_alive="30m",
            )
            return resp["message"]["content"]
        except Exception as e:                       # timeout, connection reset, server restart…
            last_err = e
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"Ollama failed after {cfg.llm_retries + 1} attempts: {last_err!r}")


def answer_mcq(question: str, choices: list[str], kg: KG | None, cfg: Config,
               mode: str = "rag", gold: str | None = None, seed: int | None = None,
               prior: str | None = None) -> dict:
    m = parse_mode(mode)
    ret, context = None, None
    if m["rag"]:
        ret = retrieve_for_question(question, choices, kg, cfg, mode=mode)
        ctx = ret["context"]
        context = None if (m["strict"] and ctx.empty) else verbalise(ctx, ret["path_summary"], m["strict"], order=cfg.evidence_order)
        if context is not None and ret.get("negated") and cfg.negation_gate == "flag":
            context = ("WARNING: this question asks which option does NOT / is the EXCEPTION / is ONLY. A fact linking an "
                       "option to the topic therefore argues AGAINST that option being the answer, not for it.\n\n" + context)
    t0 = time.time()
    if m["twocall"]:
        # call 1: the model's own answer, no evidence in sight
        if (prior or "") not in LETTERS:
            sys1, usr1, sch1 = build_mcq_prompt(question, choices, None)
            prior = parse_answer(ask_llm(sys1, usr1, cfg, schema=sch1, seed=seed))["pred"]
        if context is not None and cfg.twocall_scope == "chosen+top" and (prior or "") in LETTERS:
            # verification framing: only the model's own option and its strongest competitor
            ps = ret["path_summary"]
            others = [L for L in LETTERS if L != prior and ps[L]["n_paths"] > 0]
            top = max(others, key=lambda L: ps[L]["best_score"]) if others else None
            keep = {prior} | ({top} if top else set())
            sub = ctx[ctx["option"].isin(keep)].reset_index(drop=True)
            if sub.empty:
                context = None                                   # nothing about the chosen option or a rival
            else:
                sub["eid"] = [f"E{i+1}" for i in range(len(sub))]
                ret["context"] = sub
                context = verbalise(sub, ps, True, order=cfg.evidence_order)
        if context is None or (prior or "") not in LETTERS:
            # nothing to weigh: final = prior (identical to norag), no second call
            raw = json.dumps({"final_answer": prior, "keep_previous_answer": True,
                              "evidence_supports": "none", "evidence_used": [], "rationale": "no evidence"})
        else:
            system, user, schema = build_2call_prompt(question, choices, context, prior, facts=m["facts"])
            raw = ask_llm(system, user, cfg, schema=schema, seed=seed)
        parsed = parse_answer(raw)
        parsed["prior_pred"] = prior
        try:
            parsed["kept_previous"] = bool(json.loads(raw).get("keep_previous_answer"))
        except Exception:
            parsed["kept_previous"] = None
    else:
        system, user, schema = build_mcq_prompt(question, choices, context, twopass=m["twopass"], facts=m["facts"])
        raw = ask_llm(system, user, cfg, schema=schema, seed=seed)
        parsed = parse_answer(raw)
    out = {"mode": mode, "raw": raw, "latency_s": round(time.time() - t0, 2),
           "seed": cfg.seed if seed is None else seed, **parsed}
    if ret is not None:
        ctx = ret["context"]
        ps = ret["path_summary"]
        opts_with_paths = [L for L in LETTERS if ps[L]["n_paths"] > 0]
        out.update({
            "linker": cfg.linker,
            "q_seeds": ret["q_seeds"], "opt_seeds": ret["opt_seeds"], "llm_terms": ret.get("llm_terms"),
            "hypothesis": ret.get("hypothesis"), "hypothesis_seeds": ret.get("hypothesis_seeds"),
            "negated": bool(ret.get("negated")),
            "n_context": int(len(ctx)),
            "n_kg": int((ctx["source"] == "KG").sum()) if len(ctx) else 0,
            "n_path": int((ctx["source"] == "KG-path").sum()) if len(ctx) else 0,
            "n_pykeen": int((ctx["source"] == "PyKEEN").sum()) if len(ctx) else 0,
            "evidence_shown": context is not None,
            "options_with_paths": opts_with_paths,
            "path_to_gold": bool(gold and ps.get(gold, {}).get("n_paths", 0) > 0),
            "path_to_other": bool(any(ps[L]["n_paths"] > 0 for L in LETTERS if L != gold)),
            "path_summary": ps,
            "context": context,
            "context_triples": ctx.to_dict(orient="records") if len(ctx) else [],
        })
        if parsed["evidence_used"] and len(ctx):
            by_id = ctx.set_index("eid")
            cited = [e for e in parsed["evidence_used"] if e in by_id.index]
            out["cited_options"] = sorted({by_id.loc[e, "option"] for e in cited})
            out["cited_db_sources"] = sorted({str(by_id.loc[e, "db_source"]) for e in cited})
            out["cited_supports_gold"] = bool(gold and gold in out["cited_options"])
    return out


def answer_mcq_permuted(question: str, choices: list[str], kg: KG | None, cfg: Config,
                        mode: str = "rag", gold: str | None = None, seed: int | None = None,
                        prior: str | None = None, n: int | None = None) -> dict:
    n = n or cfg.permute_options
    if n <= 1:
        return answer_mcq(question, choices, kg, cfg, mode, gold, seed, prior)
    k_n = len(choices)
    def to_rot(L, k):        # original letter → letter after rotation k
        return None if (not L or L not in LETTERS) else LETTERS[(LETTERS.index(L) - k) % k_n]
    def from_rot(L, k):      # rotated letter → original letter
        return None if (not L or L not in LETTERS) else LETTERS[(LETTERS.index(L) + k) % k_n]
    recs, preds = [], []
    for k in range(n):
        rot = choices[k:] + choices[:k]
        r = answer_mcq(question, rot, kg, cfg, mode, to_rot(gold, k), seed, to_rot(prior, k))
        recs.append(r)
        preds.append(from_rot(r.get("pred"), k))
    out = dict(recs[0])
    valid = [p for p in preds if p]
    if valid:
        counts = {L: valid.count(L) for L in set(valid)}
        best = max(counts.values())
        winners = [L for L, c in counts.items() if c == best]
        maj = preds[0] if preds[0] in winners else sorted(winners)[0]
    else:
        maj = None
    out.update({"pred_unrotated": preds[0], "perm_preds": preds, "pred": maj,
                "perm_agreement": (valid.count(maj) / n) if maj else 0.0,
                "latency_s": round(sum(r.get("latency_s", 0) for r in recs), 2)})
    if out.get("prior_pred") is not None:
        out["prior_pred"] = from_rot(recs[0].get("prior_pred"), 0)
    if gold and out.get("cited_options") is not None:
        out["cited_supports_gold"] = bool(gold in out["cited_options"])
    return out


def available_models() -> set[str]:
    import ollama
    try:
        models = ollama.Client().list().get("models", [])
    except Exception as e:
        print(f"⚠  could not list Ollama models: {e!r}")
        return set()
    out = set()
    for m in models:
        name = m.get("model") or m.get("name") or ""
        out.add(name)
        out.add(name.split(":")[0])
    return out


def compare_models(models: list[str], df: pd.DataFrame, kg, cfg: Config, tag: str,
                   arms=("norag", "rag_facts_2call"), suffix_prefix: str = "cov",
                   pull_missing: bool = False) -> pd.DataFrame:
    import ollama
    base_model = cfg.ollama_model
    have = available_models()
    rows = []
    try:
        for model in models:
            if model not in have and model.split(":")[0] not in have:
                if pull_missing:
                    print(f"⬇  pulling {model} …"); ollama.pull(model); have.add(model)
                else:
                    print(f"⏭  {model}: not pulled (`ollama pull {model}`), skipped"); continue
            cfg.ollama_model = model
            suffix = f"{suffix_prefix}_" + model.replace(":", "-").replace(".", "").replace("/", "_")
            mtag = f"{tag}_{suffix}"
            print(f"\n════ {model} → {mtag} ════")
            try:
                for mode in arms:
                    run_benchmark(df, kg, cfg, mode=mode, tag=mtag, resume=True)
            except Exception as e:
                print(f"⚠  {model}: {e!r} — partial results kept, continuing"); continue
            res = load_results(cfg, mtag); res = res[(res.status == "ok") & (res.replicate == 0)]
            row = {"model": model, "tag": mtag, "n": int(res[res["mode"] == arms[0]].shape[0])}
            for mode in arms:
                r = res[res["mode"] == mode]
                row[f"acc_{mode}"] = round(r.correct.mean(), 3) if len(r) else float("nan")
            if len(arms) >= 2:
                a = res[res["mode"] == arms[0]].set_index("qid").correct
                b = res[res["mode"] == arms[1]].set_index("qid").correct
                j = pd.concat([a, b], axis=1, keys=["base", "other"]).dropna()
                fixes, breaks = int((~j.base.astype(bool) & j.other.astype(bool)).sum()), int((j.base.astype(bool) & ~j.other.astype(bool)).sum())
                row.update({"fixes": fixes, "breaks": breaks, "mcnemar_p": round(mcnemar(fixes, breaks), 4)})
            rows.append(row)
    finally:
        cfg.ollama_model = base_model
    out = pd.DataFrame(rows)
    if len(out):
        print("\n=== Model comparison ==="); print(out.to_string(index=False))
    return out


def _option_rank(pred, gold, scores: dict) -> int:
    if pred == gold:
        return 1
    rest = sorted((L for L in LETTERS if L != pred), key=lambda L: -(scores.get(L) or 0.0))
    return 2 + rest.index(gold)


def rank_metrics(cfg: Config, model_tags: dict, rag_arm: str = "rag_facts_2call",
                 arms=("norag", "rag_facts_2call"), plot: bool = True, title: str | None = None):
    import numpy as np
    rows, pairs = [], {}
    base_model = cfg.ollama_model
    try:
        for model, tag in model_tags.items():
            cfg.ollama_model = model                       # filenames carry the model name
            try:
                res = load_results(cfg, tag)
            except FileNotFoundError:
                print(f"skip {model}: no files under {tag}"); continue
            res = res[(res.status == "ok") & (res.replicate == 0)]
            rag = res[res["mode"] == rag_arm].set_index("qid")
            if rag.empty or "path_summary" not in rag.columns:      # RAG arm not run (yet) for this model
                print(f"{model}: no {rag_arm} rows under {tag} — ranking the non-chosen options in letter order")
                rag = rag.reindex(columns=list(rag.columns) + ["path_summary"]) if "path_summary" not in rag.columns else rag
            scores = {q: {L: (ps.get(L) or {}).get("best_score", 0.0) for L in LETTERS}
                      for q, ps in rag["path_summary"].items() if isinstance(ps, dict)}
            for arm in arms:
                r = res[res["mode"] == arm]
                if r.empty:
                    continue
                ranks = np.array([_option_rank(p, g, scores.get(q, {})) for q, p, g in zip(r.qid, r.pred, r.answer)])
                rows.append(dict(model=model, arm=arm, n=len(r), acc=r.correct.mean(), MRR=(1 / ranks).mean(),
                                 **{f"Hits@{k}": (ranks <= k).mean() for k in (1, 2, 3)}))
            rr = [1 + sorted(LETTERS, key=lambda L: -(scores[q].get(L) or 0)).index(g)
                  for q, g in zip(rag.index, rag.get("answer", pd.Series(dtype=object)))
                  if q in scores and any(scores[q].values())] if len(rag) else []
            if rr:
                rr = np.array(rr)
                rows.append(dict(model=model, arm="retriever only", n=len(rr), acc=np.nan, MRR=(1 / rr).mean(),
                                 **{f"Hits@{k}": (rr <= k).mean() for k in (1, 2, 3)}))
            if len(arms) >= 2:
                a = res[res["mode"] == arms[0]].set_index("qid").correct.astype(bool)
                b = res[res["mode"] == arms[1]].set_index("qid").correct.astype(bool)
                jn = pd.concat([a, b], axis=1, keys=["base", "other"]).dropna()
                pairs[model] = (int((~jn.base & jn.other).sum()), int((jn.base & ~jn.other).sum()))
    finally:
        cfg.ollama_model = base_model
    metrics = pd.DataFrame(rows)
    if metrics.empty:
        print("no results"); return metrics, None
    print(metrics.pivot(index="model", columns="arm", values=["acc", "MRR", "Hits@1", "Hits@2", "Hits@3"]).round(3).to_string())
    fig = None
    if plot:
        import matplotlib.pyplot as plt
        models = [m for m in model_tags if m in set(metrics.model)]
        fig, ax = plt.subplots(figsize=(1.6 * len(models) + 3, 4))
        x = np.arange(len(models)); w = 0.8 / len(arms)
        for i, arm in enumerate(arms):
            err = [1 - float(metrics[(metrics.model == m) & (metrics.arm == arm)].acc.iloc[0])
                   if ((metrics.model == m) & (metrics.arm == arm)).any() else np.nan for m in models]
            ax.bar(x + (i - (len(arms) - 1) / 2) * w, err, w, label=arm)
        for j, m in enumerate(models):
            if m in pairs:
                f_, b_ = pairs[m]
                top = 1 - float(metrics[(metrics.model == m) & (metrics.arm == arms[1])].acc.iloc[0])
                ax.annotate(f"+{f_} / −{b_}", (x[j] + w / 2, top), ha="center", va="bottom", fontsize=9)
        ax.set_xticks(x); ax.set_xticklabels(models)
        ax.set_ylabel("error rate (1 − accuracy)")
        ax.set_title(title or f"loss per model — fixes / breaks vs {arms[0]} annotated")
        ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
    return metrics, fig


def model_tags_on_disk(cfg: Config, tag: str, suffix_prefix: str = "cov") -> dict:
    import glob, json, re
    out = {}
    for f in sorted(glob.glob(str(cfg.results_dir / f"{tag}_{suffix_prefix}*_norag_*.jsonl"))):
        name = os.path.basename(f)
        m = re.match(rf"{re.escape(tag)}_{re.escape(suffix_prefix)}(?:_(.+?))?_norag_", name)
        if not m or (m.group(1) or "").startswith(("scope", "rel")):       # variant suffixes are not models
            continue
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rec = json.loads(line)
                    if rec.get("model"):
                        out.setdefault(rec["model"], name.split("_norag_")[0]); break
    return out


def complementarity(cfg: Config, model_tags: dict, rag_arm: str = "rag_facts_2call") -> pd.DataFrame:
    rows = []
    base_model = cfg.ollama_model
    try:
        for model, tag in model_tags.items():
            cfg.ollama_model = model
            try:
                res = load_results(cfg, tag)
            except FileNotFoundError:
                print(f"skip {model}: no files under {tag}"); continue
            res = res[(res.status == "ok") & (res.replicate == 0)]
            nr = res[res["mode"] == "norag"].set_index("qid")
            rag = res[res["mode"] == rag_arm].set_index("qid")
            if rag.empty or "path_summary" not in rag.columns:
                print(f"skip {model}: no {rag_arm} rows under {tag}"); continue
            top = {q: max(LETTERS, key=lambda L: (ps.get(L) or {}).get("best_score", 0.0))
                   for q, ps in rag["path_summary"].items()
                   if isinstance(ps, dict) and any((ps.get(L) or {}).get("best_score", 0) for L in LETTERS)}
            wrong = nr[(nr.correct == False) & nr.index.isin(top)]
            right = nr[(nr.correct == True) & nr.index.isin(top)]
            resc = int(sum(top[q] == g for q, g in zip(wrong.index, wrong.answer)))
            contra = int(sum(top[q] != g for q, g in zip(right.index, right.answer)))
            rows.append(dict(model=model, scored=len(top), blind_acc=round(len(right) / max(len(top), 1), 3),
                             norag_wrong=len(wrong), rescues=resc, norag_right=len(right), contradicts=contra,
                             oracle_acc=round((len(right) + resc) / max(len(top), 1), 3)))
    finally:
        cfg.ollama_model = base_model
    out = pd.DataFrame(rows)
    if len(out):
        print(out.to_string(index=False))
    return out


# ─────────────────────────────────────────────────────────────────────────────
# 5. Benchmark runner (resumable JSONL, replicates) and scoring
# ─────────────────────────────────────────────────────────────────────────────
def _done_ids(path: Path) -> set:
    if not path.exists():
        return set()
    done = set()
    with open(path, encoding="utf-8") as f:
        for l in f:
            if l.strip():
                r = json.loads(l)
                if r.get("status") == "ok":
                    done.add(r["qid"])
    return done


def _result_path(cfg: Config, tag: str, mode: str, replicate: int | None, model: str | None = None) -> Path:
    rep = f"_rep{replicate}" if replicate is not None else ""
    return cfg.results_dir / f"{tag}_{mode}_{(model or cfg.ollama_model).replace(':', '-')}{rep}.jsonl"


def load_priors(cfg: Config, tag: str, replicate: int = 0, mode: str = "norag") -> dict:
    # replicate 0 may live in either the un-suffixed primary file or …_rep0.jsonl (run_replicates)
    cands = [_result_path(cfg, tag, mode, replicate)]
    if not replicate:
        cands.append(_result_path(cfg, tag, mode, None))
    out = {}
    for p in cands:
        if p.exists():
            with open(p, encoding="utf-8") as f:
                for l in f:
                    if l.strip():
                        r = json.loads(l)
                        if r.get("status") == "ok" and (r.get("pred") or "") in LETTERS:
                            out.setdefault(r["qid"], r["pred"])
    return out


def run_benchmark(df: pd.DataFrame, kg: KG | None, cfg: Config, mode: str = "rag",
                  tag: str = "mmlu", resume: bool = True, verbose_every: int = 25,
                  replicate: int | None = None, priors: dict | None = None) -> Path:
    m = parse_mode(mode)                                      # validate early
    seed = cfg.seed + replicate if replicate is not None else cfg.seed
    if m["twocall"] and priors is None:
        priors = load_priors(cfg, tag, replicate or 0)
        print(f"  reusing {len(priors)} prior answers from the norag run")
    out = _result_path(cfg, tag, mode, replicate)
    done = _done_ids(out) if resume else set()
    if not resume and out.exists():
        out.unlink()
    todo = df[~df["qid"].isin(done)]
    print(f"[{mode}{'' if replicate is None else f' rep{replicate}'}] {len(todo)} to run "
          f"({len(done)} already done) → {out.name}")
    from tqdm import tqdm                                     # text bar: no ipywidgets dependency
    n_ok = n_correct = n_err = 0
    bar = tqdm(todo.itertuples(index=False), total=len(todo), desc=mode)
    with open(out, "a", encoding="utf-8") as f:
        for i, row in enumerate(bar, 1):
            bar.set_postfix_str(f"qid={row.qid} err={n_err}")
            rec = {"qid": int(row.qid), "subject": row.subject, "split": row.split, "mode": mode,
                   "question": row.question, "choices": row.choices,
                   "answer": row.answer_letter, "model": cfg.ollama_model,
                   "replicate": replicate if replicate is not None else 0, "temperature": cfg.temperature,
                   "permute_options": cfg.permute_options}
            for extra in ("source", "source_id", "tier", "match_location"):
                if hasattr(row, extra):
                    rec[extra] = getattr(row, extra)
            try:
                rec.update(answer_mcq_permuted(row.question, row.choices, kg, cfg, mode=mode,
                                               gold=row.answer_letter, seed=seed,
                                               prior=(priors or {}).get(int(row.qid))))
                rec["correct"] = rec["pred"] == row.answer_letter
                if rec.get("prior_pred"):
                    rec["prior_correct"] = rec["prior_pred"] == row.answer_letter
                rec["status"] = "ok"
                n_ok += 1
                n_correct += bool(rec["correct"])
            except Exception as e:                            # keep going, log the failure
                n_err += 1
                rec.update({"pred": None, "correct": None, "status": "error", "error": repr(e)})
                if n_err >= 10 and n_err > n_ok:
                    f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
                    raise RuntimeError(f"{n_err} failures; last: {e!r}. Check `ollama ps` / "
                                       "`journalctl -u ollama`. Re-run with resume=True.") from e
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
            f.flush()
            if verbose_every and i % verbose_every == 0 and n_ok:
                print(f"  {i}/{len(todo)}  running acc = {n_correct / n_ok:.3f}")
    return out


def run_replicates(df: pd.DataFrame, kg: KG | None, cfg: Config, mode: str, tag: str,
                   n: int = 3, temperature: float | None = None) -> list[Path]:
    prev = cfg.temperature
    if temperature is not None:
        cfg.temperature = temperature
    try:
        return [run_benchmark(df, kg, cfg, mode=mode, tag=tag, replicate=k) for k in range(n)]
    finally:
        cfg.temperature = prev


def load_results(cfg: Config, tag: str = "mmlu") -> pd.DataFrame:
    frames = []
    for p in sorted(cfg.results_dir.glob(f"{tag}_*.jsonl")):
        with open(p, encoding="utf-8") as f:
            recs = [json.loads(l) for l in f if l.strip()]
        if not recs:
            continue
        # tag prefixes collide ("smoke" also matches "smoke_reverse_rag_strict_…"): keep a file only
        # if its name is exactly what this tag would have produced for the mode/replicate inside it
        r0 = next((r for r in recs if r.get("mode")), None)     # error rows from old runs may lack `mode`
        if r0 is None:
            continue
        rep = int(r0.get("replicate") or 0)
        model = r0.get("model") or cfg.ollama_model                      # the model that WROTE the file, not cfg's
        expect = {_result_path(cfg, tag, r0["mode"], rep, model).name}   # …_rep{k}.jsonl (run_replicates)
        if rep == 0:
            expect.add(_result_path(cfg, tag, r0["mode"], None, model).name)   # primary run without suffix
        if p.name not in expect:
            continue
        frames.append(pd.DataFrame(recs).assign(file=p.name))
    if not frames:
        raise FileNotFoundError("no result files yet")
    df = pd.concat(frames, ignore_index=True)
    if "replicate" not in df.columns:
        df["replicate"] = 0
    df["replicate"] = df["replicate"].fillna(0).astype(int)
    return df.drop_duplicates(["qid", "mode", "model", "replicate"], keep="last").reset_index(drop=True)


def answers_table(cfg: Config, tag: str = "mmlu", split: str | None = "test",
                  modes: tuple | None = None, replicate: int = 0) -> pd.DataFrame:
    res = load_results(cfg, tag)
    res = res[res["replicate"] == replicate]
    if split:
        avail = res["split"].value_counts().to_dict()
        res = res[res["split"] == split]
        if res.empty:
            raise ValueError(f"answers_table: no rows with split={split!r} for tag={tag!r}. "
                             f"Splits present: {avail}. Use split=None.")
    if modes:
        res = res[res["mode"].isin(modes)]
    pref = ["norag", "rag", "rag_nopykeen", "rag_strict", "rag_strict_pykeen",
            "rag_strict_2pass", "rag_strict_pykeen_2pass", "rag_strict_2call"]
    modes_present = [m for m in pref if m in res["mode"].unique()]
    modes_present += [m for m in res["mode"].unique() if m not in modes_present]
    base = (res.sort_values("qid").drop_duplicates("qid")
               [["qid", "subject", "question", "choices", "answer"]].set_index("qid"))
    base["answer_text"] = [c[LETTERS.index(a)] if isinstance(c, list) and a in LETTERS else None
                           for c, a in zip(base["choices"], base["answer"])]
    for m in modes_present:
        sub = res[res["mode"] == m].set_index("qid")
        base[f"pred_{m}"] = sub["pred"]
        base[f"correct_{m}"] = sub["correct"]
        for col in ("n_context", "path_to_gold", "prior_pred"):
            if col in sub.columns and sub[col].notna().any():
                base[f"{col}_{m}"] = sub[col]
    corr_cols = [f"correct_{m}" for m in modes_present]
    base["n_modes_correct"] = base[corr_cols].fillna(False).astype(bool).sum(axis=1)
    return base.reset_index()


def results_inventory(dirs, recursive: bool = True, exclude: tuple = ("smoke",)) -> pd.DataFrame:
    dirs = [Path(d) for d in (dirs if isinstance(dirs, (list, tuple)) else [dirs])]
    rows = []
    for d in dirs:
        for p in sorted(d.rglob("*.jsonl") if recursive else d.glob("*.jsonl")):
            try:
                with open(p, encoding="utf-8") as f:
                    recs = [json.loads(l) for l in f if l.strip()]
            except Exception:
                continue
            r0 = next((r for r in recs if r.get("mode")), None)
            if r0 is None:
                continue
            mode, model = r0["mode"], str(r0.get("model") or "?")
            rep = int(r0.get("replicate") or 0)
            stem = re.sub(r"_rep\d+$", "", p.stem)
            tail = f"_{mode}_{model.replace(':', '-')}"
            tag = stem[:-len(tail)] if stem.endswith(tail) else stem
            if any(x in tag for x in exclude):
                continue
            ok = [r for r in recs if r.get("status") == "ok"]
            rows.append(dict(tag=tag, mode=mode, model=model, replicate=rep, n=len(recs), n_ok=len(ok),
                             acc=round(float(np.mean([bool(r.get("correct")) for r in ok])), 3) if ok else float("nan"),
                             folder=str(p.parent.relative_to(dirs[0])) if p.is_relative_to(dirs[0]) else str(p.parent),
                             path=str(p)))
    cols = ["tag", "mode", "model", "replicate", "n", "n_ok", "acc", "folder", "path"]
    return pd.DataFrame(rows, columns=cols).sort_values(["tag", "mode", "model", "replicate"]).reset_index(drop=True)


def compare_tags(dirs, base_mode: str = "norag", modes: tuple | None = None, models: tuple | None = None,
                 recursive: bool = True, exclude: tuple = ("smoke",), ks: tuple = (1, 3, 10)) -> pd.DataFrame:
    inv = results_inventory(dirs, recursive=recursive, exclude=exclude)
    if modes:
        inv = inv[inv["mode"].isin(modes) | (inv["mode"] == base_mode)]
    if models:
        inv = inv[inv["model"].isin(models)]
    out = []
    for (tag, model), g in inv.groupby(["tag", "model"]):
        recs, scores = {}, {}
        for r in g.itertuples():
            with open(r.path, encoding="utf-8") as f:
                df = pd.DataFrame([json.loads(l) for l in f if l.strip()])
            if "status" in df.columns:
                df = df[df["status"] == "ok"]
            if df.empty:
                continue
            recs.setdefault(r.mode, {})[r.replicate] = df.set_index("qid")
            if "path_summary" in df.columns and not scores:
                for q, ps in zip(df.qid, df.path_summary):
                    if isinstance(ps, dict) and any((ps.get(L) or {}).get("best_score", 0) for L in LETTERS):
                        scores[q] = {L: (ps.get(L) or {}).get("best_score", 0.0) for L in LETTERS}
        base = recs.get(base_mode, {}).get(0)
        for mode, reps in recs.items():
            accs, mrrs, hits = [], [], {k: [] for k in ks}
            for df in reps.values():
                ranks = np.array([_option_rank(p_, g_, scores.get(q, {})) for q, p_, g_ in zip(df.index, df["pred"], df["answer"])])
                accs.append(float(df["correct"].astype(bool).mean())); mrrs.append(float((1 / ranks).mean()))
                for k in ks:
                    hits[k].append(float((ranks <= k).mean()))
            row = dict(tag=tag, mode=mode, model=model, n_ok=int(len(reps[min(reps)])), n_reps=len(reps),
                       acc=round(float(np.mean(accs)), 3), mrr=round(float(np.mean(mrrs)), 3),
                       **{f"hits@{k}": round(float(np.mean(v)), 3) for k, v in hits.items()})
            if mode != base_mode and base is not None and 0 in reps:
                j = pd.concat([base["correct"].astype(bool), reps[0]["correct"].astype(bool)], axis=1, keys=["b", "o"]).dropna()
                fx, br = int((~j.b & j.o).sum()), int((j.b & ~j.o).sum())
                row.update(fixes=fx, breaks=br, delta=round(float(j.o.mean() - j.b.mean()), 3), mcnemar_p=round(mcnemar(fx, br), 4))
            out.append(row)
    res = pd.DataFrame(out).sort_values(["tag", "model", "mode"]).reset_index(drop=True)
    print(res.to_string(index=False))
    return res


def mcnemar(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def _paired(base: pd.Series, other: pd.Series) -> dict:
    common = base.index.intersection(other.index)
    a, o = base.loc[common].astype(bool), other.loc[common].astype(bool)
    b_ = int((o & ~a).sum()); c_ = int((~o & a).sum())
    return {"n": len(common), "acc_base": round(a.mean(), 3) if len(common) else None,
            "acc_other": round(o.mean(), 3) if len(common) else None,
            "fixes": b_, "breaks": c_, "mcnemar_p": round(mcnemar(b_, c_), 4)}


def score_runs(cfg: Config, tag: str = "mmlu", split: str | None = "test",
               baseline: str = "norag") -> dict:
    df = load_results(cfg, tag)
    df = df[df["status"] == "ok"]
    if split:
        avail = df["split"].value_counts().to_dict()
        df = df[df["split"] == split]
        if df.empty:
            raise ValueError(f"score_runs: no rows with split={split!r} for tag={tag!r}. "
                             f"Splits present: {avail}. Use split=None to score everything.")
    df = df.copy()
    df["correct"] = df["correct"].astype(bool)

    # ---- overall (mean ± sd across replicates) ------------------------------------
    per_rep = df.groupby(["mode", "replicate"])["correct"].agg(n="size", acc="mean").reset_index()
    overall = (per_rep.groupby("mode")
                     .agg(n=("n", "first"), n_reps=("acc", "size"), acc=("acc", "mean"), sd=("acc", "std"))
                     .round(3))
    print("=== Overall accuracy (mean over replicates) ==="); print(overall)

    # letter distribution + option-permutation control (permute_options > 1)
    d0_ = df[df["replicate"] == 0]
    print("\n=== Predicted letter distribution (replicate 0) ===")
    print(pd.crosstab(d0_["mode"], d0_["pred"].fillna("-")))
    if "negated" in df.columns and df["negated"].notna().any():
        neg = d0_[d0_["negated"] == True]
        if len(neg):
            print(f"\n=== Negated / exclusivity questions: {len(neg.qid.unique())} "
                  f"(negation_gate={cfg.negation_gate!r}; evidence suppressed for them when 'suppress') ===")
            print(neg.groupby("mode")["correct"].agg(n="size", acc="mean").round(3))
    if "perm_agreement" in df.columns and df["perm_agreement"].notna().any():
        pm = d0_[d0_["perm_agreement"].notna()].copy()
        pm["unrot_correct"] = pm["pred_unrotated"] == pm["answer"]
        print("\n=== Option-permutation control: majority over rotations vs un-rotated answer ===")
        print(pm.groupby("mode").agg(n=("qid", "size"), acc_majority=("correct", "mean"),
                                     acc_unrotated=("unrot_correct", "mean"),
                                     mean_agreement=("perm_agreement", "mean"),
                                     frac_unanimous=("perm_agreement", lambda s: (s >= 0.999).mean())).round(3))
        print("  low agreement = the answer follows the letter, not the content")

    # majority vote when several replicates exist
    if (per_rep.groupby("mode").size() > 1).any():
        mv = (df.groupby(["mode", "qid"])
                .agg(gold=("answer", "first"),
                     vote=("pred", lambda s: s.value_counts().idxmax()))
                .reset_index())
        mv["correct"] = mv["vote"] == mv["gold"]
        print("\n=== Majority-vote accuracy across replicates ===")
        print(mv.groupby("mode")["correct"].mean().round(3))

    # ---- by subject (primary replicate) --------------------------------------------
    d0 = df[df["replicate"] == 0]
    by_subject = d0.pivot_table(index="subject", columns="mode", values="correct", aggfunc="mean").round(3)
    print("\n=== Accuracy by subject (replicate 0) ==="); print(by_subject)

    # ---- KG addressability: pre-registered by the retriever, not by outcomes -------
    rag = d0[d0["mode"] != baseline]
    addr = None
    if "path_to_gold" in rag.columns and len(rag):
        def _bucket(r):
            if r.get("path_to_gold"):
                return "path→gold"
            if r.get("path_to_other"):
                return "path→other only"
            return "no path"
        rag = rag.assign(bucket=rag.apply(_bucket, axis=1))
        addr = rag.groupby(["mode", "bucket"])["correct"].agg(n="size", acc="mean").round(3)
        print("\n=== RAG accuracy by graph addressability (curated paths) ==="); print(addr)
        base = d0[d0["mode"] == baseline].set_index("qid")["correct"]
        rows = []
        for (m, b), sub in rag.groupby(["mode", "bucket"]):
            p = _paired(base, sub.set_index("qid")["correct"])
            rows.append({"mode": m, "bucket": b, **p})
        if rows:
            print("\n=== Paired vs baseline within each bucket ===")
            print(pd.DataFrame(rows).set_index(["mode", "bucket"]))

    # ---- paired vs baseline (overall) --------------------------------------------
    pairs = {}
    if baseline in d0["mode"].unique():
        base = d0[d0["mode"] == baseline].set_index("qid")["correct"]
        for m in d0["mode"].unique():
            if m != baseline:
                pairs[m] = _paired(base, d0[d0["mode"] == m].set_index("qid")["correct"])
        print(f"\n=== Paired vs {baseline} (replicate 0, McNemar exact) ===")
        print(pd.DataFrame(pairs).T)

    # ---- two-pass diagnostics -------------------------------------------------------
    tp = d0[d0["prior_pred"].notna()] if "prior_pred" in d0.columns else pd.DataFrame()
    if len(tp):
        tp = tp.assign(prior_correct=tp["prior_pred"] == tp["answer"],
                       changed=tp["prior_pred"] != tp["pred"])
        print("\n=== Two-pass: prior (own knowledge) vs final (after evidence) ===")
        print(tp.groupby("mode").agg(n=("qid", "size"), prior_acc=("prior_correct", "mean"),
                                     final_acc=("correct", "mean"), changed=("changed", "sum")).round(3))
        ch = tp[tp["changed"]]
        if len(ch):
            print("changes → correct:", int(ch["correct"].sum()), " changes → wrong:",
                  int((~ch["correct"]).sum()))
        if "evidence_shown" in tp.columns:
            shown = tp[tp["evidence_shown"] == True]
            if len(shown):
                print(f"with evidence shown (n={len(shown)}): prior_acc={shown['prior_correct'].mean():.3f} "
                      f"final_acc={shown['correct'].mean():.3f} changed={int(shown['changed'].sum())}")

    summary = {"overall": overall, "by_subject": by_subject, "addressability": addr, "paired": pairs}
    by_subject.to_csv(cfg.results_dir / f"{tag}_accuracy_by_subject.csv")
    return summary


def provenance_report(cfg: Config, tag: str = "mmlu", split: str | None = "test",
                      mode: str | None = None) -> pd.DataFrame:
    df = load_results(cfg, tag)
    df = df[(df["status"] == "ok") & (df["replicate"] == 0)]
    if split:
        df = df[df["split"] == split]
    if mode:
        df = df[df["mode"] == mode]
    df = df[df["mode"] != "norag"]
    if "context_triples" not in df.columns:
        raise ValueError("no provenance fields in these results — re-run with the current module")
    df = df[df["context_triples"].apply(lambda x: isinstance(x, list) and len(x) > 0)]
    if df.empty:
        print("no RAG rows with evidence"); return df

    # citation behaviour
    cited = df[df["evidence_used"].apply(lambda x: isinstance(x, list) and len(x) > 0)]
    print(f"questions with evidence shown: {len(df)};  model cited ≥1 triple: {len(cited)} "
          f"({len(cited)/len(df):.0%})")
    if len(cited):
        g = cited.groupby("mode").agg(n=("qid", "size"),
                                      cited_supports_gold=("cited_supports_gold", "mean"),
                                      acc=("correct", "mean")).round(3)
        print("\n=== When the model cites evidence ==="); print(g)
        sub = cited.assign(sg=cited["cited_supports_gold"].fillna(False).astype(bool))
        print("\n=== Accuracy when cited evidence points to gold vs. elsewhere ===")
        print(sub.groupby(["mode", "sg"])["correct"].agg(n="size", acc="mean").round(3))

    # per-database usage: shown vs cited
    shown = Counter(); cit = Counter()
    for _, r in df.iterrows():
        by_id = {t["eid"]: t for t in r["context_triples"]}
        for t in r["context_triples"]:
            shown[str(t.get("db_source"))] += 1
        for e in (r["evidence_used"] if isinstance(r["evidence_used"], list) else []):
            if e in by_id:
                cit[str(by_id[e].get("db_source"))] += 1
    dbt = pd.DataFrame({"shown": pd.Series(shown, dtype="int64"), "cited": pd.Series(cit, dtype="int64")}).fillna(0).astype(int)
    dbt["cite_rate"] = (dbt["cited"] / dbt["shown"]).round(3)
    print("\n=== Evidence by source database: shown vs cited ==="); print(dbt.sort_values("shown", ascending=False))
    # same by evidence tier
    ts, tc = Counter(), Counter()
    for _, r in df.iterrows():
        by_id = {t["eid"]: t for t in r["context_triples"]}
        for t in r["context_triples"]:
            ts[str(t.get("evidence_tier") or "unknown")] += 1
        for e in (r["evidence_used"] if isinstance(r["evidence_used"], list) else []):
            if e in by_id:
                tc[str(by_id[e].get("evidence_tier") or "unknown")] += 1
    tt = pd.DataFrame({"shown": pd.Series(ts, dtype="int64"), "cited": pd.Series(tc, dtype="int64")}).fillna(0).astype(int)
    tt["cite_rate"] = (tt["cited"] / tt["shown"]).round(3)
    print("\n=== Evidence by tier: shown vs cited ==="); print(tt.sort_index())
    return df[["qid", "mode", "answer", "pred", "correct", "prior_pred", "evidence_supports",
               "evidence_used", "cited_options", "cited_supports_gold", "path_to_gold",
               "path_to_other", "options_with_paths"]].reset_index(drop=True)