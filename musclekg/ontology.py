#!/usr/bin/env python3
import pandas as pd

ONTOLOGY_LEVELS = ["Genomic", "Transcriptomic", "Proteomic", "Metabolomic", "Pathway", "Cellular", "Clinical"]

# entity_type -> ontology level. Covers all 18 rmMutations node types plus Mutation (present only
# in the wMutations build), so this module works unchanged against either graph.
NODE_ONTOLOGY = {
    "Gene": "Genomic", "Mutation": "Genomic",
    "Protein": "Proteomic", "PTM": "Proteomic", "Complex": "Proteomic",
    "Compound": "Metabolomic", "Drug": "Metabolomic", "Entity": "Metabolomic",
    "Pathway": "Pathway", "GOTerm": "Pathway",
    "CellType": "Cellular", "SubcellularLocation": "Cellular", "SecretomeLocation": "Cellular",
    "Tissue": "Cellular", "Dataset": "Cellular",
    "Disease": "Clinical", "Phenotype": "Clinical", "SideEffect": "Clinical", "Trait": "Clinical",
}

# relationship type -> ontology level.
EDGE_ONTOLOGY = {
    "same_as": "Genomic",
    "expressed_in": "Transcriptomic", "co_expressed_with": "Transcriptomic",
    "enriched_in_cell_type": "Transcriptomic", "expressed_in_tissue": "Transcriptomic",
    "encoded_by": "Proteomic", "interacts_with": "Proteomic", "has_subunit": "Proteomic",
    "form_complex": "Proteomic", "has_ptm_site": "Proteomic",
    "compound_binds_protein": "Metabolomic", "activates": "Metabolomic", "inhibits": "Metabolomic",
    "drug_target": "Metabolomic", "chemical_interaction": "Metabolomic",
    "regulates_positively": "Metabolomic", "regulates_negatively": "Metabolomic",
    "participates_in_pathway": "Pathway", "annotated_with_go_term": "Pathway",
    "localizes_to": "Cellular", "secreted_to": "Cellular", "sampled_from_tissue": "Cellular",
    "associated_with_disease": "Clinical", "associated_with_phenotype": "Clinical",
    "associated_with_trait": "Clinical", "has_phenotype": "Clinical", "has_side_effect": "Clinical",
    "has_indication": "Clinical", "indication": "Clinical", "contraindication": "Clinical",
    "off_label_use": "Clinical", "is_substance_that_treats": "Clinical",
}

# same_as / is_a connect two nodes of the same entity type, so they take that type's level
# (is_a: GOTerm -> Pathway; Disease / Phenotype / SideEffect -> Clinical) rather than having one
# fixed level of their own.
BY_ENDPOINT = {"same_as", "is_a"}
_NODE_ORDER = list(NODE_ONTOLOGY)          # fixed order within a level (dict order above)
_EDGE_ORDER = list(EDGE_ONTOLOGY) + ["is_a"]


def edge_ontology(rel, source_type=None):
    if rel in BY_ENDPOINT:
        if source_type in NODE_ONTOLOGY:
            return NODE_ONTOLOGY[source_type]
        if rel not in EDGE_ONTOLOGY:
            return "Mixed"
    return EDGE_ONTOLOGY.get(rel, "Unassigned")


def ontology_sorted(types):
    rank = {t: i for i, t in enumerate(_NODE_ORDER)}
    return sorted(types, key=lambda t: (rank.get(t, len(rank)), t))


def order_by_ontology(df: pd.DataFrame, col: str, kind: str = "node", type_col: str = None) -> pd.DataFrame:
    df = df.copy()
    if kind == "node":
        df["ontology"] = df[col].map(NODE_ONTOLOGY).fillna("Unassigned")
        within = df[col].map({t: i for i, t in enumerate(_NODE_ORDER)})
    else:
        types = df[type_col] if type_col else [None] * len(df)
        df["ontology"] = [edge_ontology(r, t) for r, t in zip(df[col], types)]
        within = df[col].map({t: i for i, t in enumerate(_EDGE_ORDER)})
    df["ontology"] = pd.Categorical(df["ontology"], categories=ONTOLOGY_LEVELS + ["Mixed", "Unassigned"], ordered=True)
    node_rank = {t: i for i, t in enumerate(_NODE_ORDER)}
    tie = df[type_col].map(node_rank).fillna(len(node_rank)) if (kind == "edge" and type_col) else 0
    df = (df.assign(_w=within.fillna(len(within) + 1), _t=tie)
            .sort_values(["ontology", "_w", "_t"], kind="stable").drop(columns=["_w", "_t"]))
    return df[["ontology"] + [c for c in df.columns if c != "ontology"]].reset_index(drop=True)
