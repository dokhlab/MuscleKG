# MuscleKG

Multiscale biomedical knowledge graph for human skeletal muscle biology,
integrating 27 public datasets across seven biological scales into **541,306
nodes** (18 entity types) and **5,852,955 directed edges** (31 relationship
types). Supports Neo4j graph querying, PyKEEN link prediction, and
graph-grounded question answering (KG-RAG) with local language models.

## Requirements

Tested on Linux with Python 3.11, PyTorch 2.7.0 (CUDA 12.8), PyKEEN 1.11.1,
Neo4j 2026.06.0 (Docker Compose v2), and Ollama 0.33.3. Exact versions are in
`environment.yml`. A GPU is required only for PyKEEN training; graph loading,
verification, and querying run on CPU (Linux, macOS Apple Silicon, or Windows
WSL 2).

### Conda (recommended)

```bash
conda env create -f environment.yml
conda activate musclekg-addition
```

For the Neo4j import and verification pipeline only (without PyTorch/PyKEEN):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-core.txt
```

Check your environment before running anything:

```bash
pytest -q
python run_all.py --sample --doctor
```

## Repository structure

```
musclekg/   core library (paths, ontology ordering, KG-RAG, PyKEEN helpers)
scripts/    Neo4j import, drug-edge overlay, verification, PyKEEN & KG-RAG benchmarks
configs/    Docker Compose configuration for Neo4j 2026.06.0
data/       bundled sample graph, Tier 1 questions, drug and ontology overlays
results/    expected graph counts, SHA-256 data manifest, Supplementary Data 1-7b
tests/      automated pytest suite (portability, CLI, checksums, counts)
```

## Quickstart (bundled sample graph)

`data/sample/` ships a closed subgraph (25,663 nodes, 21,000 input edges) that
runs the full Neo4j import, drug-edge overlay, and verification pipeline in
under a minute without downloading external data:

```bash
python run_all.py --sample
```

Expected verification output:

```
OK: graph matches sample.json — 25,663 nodes, 23,510 edges, 18 node types, 31 relationship types, 4 post-load checks
```

To remove the sample container and volumes when done:

```bash
python run_all.py --clean-sample
```

## Full graph (Zenodo)

The full node and edge tables (~1.9 GB) and the trained `RotatE` checkpoint
(~889 MB) are distributed via Zenodo rather than in the git tree because of
their size. Download `nodes_rmMutations_strict_connected.tsv` and
`assertions_rmMutations.tsv` from Zenodo
([10.5281/zenodo.24633078](https://doi.org/10.5281/zenodo.24633078)) using
`python scripts/get_data.py`, or place them manually in `data/base/`:

| file | size | SHA-256 |
|---|---|---|
| `data/base/nodes_rmMutations_strict_connected.tsv` | 65 MB | `a81ef398b404c801b4d5a2479d5e2a1f482e205cbc7e2397f94d4eb025b3182b` |
| `data/base/assertions_rmMutations.tsv` | 1.8 GB | `ff66d22298c62d1fae41489b95c2faf1f4573c399edfed62ec585b07d019e58a` |

Verify checksums and build the full Neo4j graph (`bolt://localhost:7690`,
`neo4j` / `musclekg_password_2026`; requires >= 14 GB Docker memory):

```bash
python scripts/get_data.py
python run_all.py
```

Expected verification output:

```
OK: graph matches full.json — 541,306 nodes, 5,852,955 edges, 18 node types, 31 relationship types, 4 post-load checks
```

## Link prediction (PyKEEN)

Train and compare all six embedding setups (`RotatE`, `TransE`, `ComplEx_sqrt`,
`ComplEx`, `ComplEx_neg128`, `DistMult`) on the 1.5M-triple subgraph
(`confidence_mean >= 0.70`, 80/10/10 split, seed 9):

```bash
python scripts/analysis/pykeen_round.py
```

`RotatE` achieves `MRR = 0.21` (`0.206`, `Hits@10 = 0.36`) on the storage-order
1.5M subgraph (148,244 entities) and `MRR = 0.043` (`Hits@10 = 0.088`) under
uniform random stratified sampling (194,006 entities).

## KG-RAG evaluation (Ollama)

Pull the three quantized local models (`Q4_K_M`, temperature 0):

```bash
ollama pull llama3.1:latest
ollama pull qwen2.5:14b
ollama pull phi4:14b
```

Run each benchmark tier against the running full Neo4j graph:

```bash
# Tier 1: Clinical vignettes (n = 562, Hypothesis-Guided L4)
python scripts/analysis/tier1_hyp_l4_562.py

# Tier 2: Blind molecular benchmark (n = 200) and temperature sensitivity sweep
python scripts/analysis/blind_generalization_benchmark.py
python scripts/analysis/tier2_temp_sweep.py

# Tier 3: Identifier-grounded lookup and balanced 50/50 abstention (n = 200)
python scripts/analysis/molecular_rag_benchmark.py

# External BiomixQA (n = 306 SPOKE MCQs, shallow L1 and ontology-aware L4)
python scripts/analysis/biomixqa_external_benchmark.py
python scripts/analysis/biomixqa_L4_benchmark.py
```

## External literature validation

```bash
# 160 true MuscleKG edges vs. 80 negative controls + flagship protein case studies
python scripts/analysis/pubmed_edge_validation.py

# Exploratory RotatE novel gene-disease predictions across 6 muscle disorders
export MUSCLEKG_ROTATE_DIR="output/pykeen/pykeen_round/pykeen_RotatE"
python scripts/analysis/rotate_novel_predictions.py
```

## Graph composition

All counts are verified against `results/expected_counts/full.json`
(**541,306** nodes across 18 entity types; **5,852,955** directed edges across
31 relationship types):

- Equivalence & hierarchy: `same_as` 23,161; `is_a` 139,308
- Genomic & transcriptomic: `expressed_in` 942,231; `co_expressed_with` 73,372; `enriched_in_cell_type` 52,085; `expressed_in_tissue` 17,797; `encoded_by` 20,380
- Proteomic: `interacts_with` 1,156,672; `has_ptm_site` 248,970; `has_subunit` 18,371; `form_complex` 1,859
- Metabolomic & pharmacologic: `chemical_interaction` 171,273; `compound_binds_protein` 65,204; `drug_target` 13,472; `activates` 2,447; `inhibits` 8,682; `has_indication` 12,407; `contraindication` 17,995; `is_substance_that_treats` 84
- Pathway & signaling: `regulates_positively` 421,522; `regulates_negatively` 355,969; `annotated_with_go_term` 272,712; `participates_in_pathway` 132,783
- Cellular & tissue: `localizes_to` 27,651; `sampled_from_tissue` 10,678; `secreted_to` 2,505
- Clinical: `associated_with_disease` 1,094,498; `has_phenotype` 252,987; `has_side_effect` 162,364; `associated_with_trait` 121,858; `associated_with_phenotype` 11,658

## Citation

TBD (manuscript in preparation).

## License

MIT — see `LICENSE`. Integrated upstream datasets remain governed by their
respective licenses (listed in `results/supplementary_data/Supplementary_Data_1_Dataset_Catalog.csv`).
