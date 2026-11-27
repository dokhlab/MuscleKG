#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import requests
from neo4j import GraphDatabase
from scipy.stats import binomtest

NEO4J_URI = os.environ.get("NEO4J_URI", "bolt://localhost:7690")
NEO4J_USER = os.environ.get("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "musclekg_password_2026")
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/chat")

ECO_RE = re.compile(r"\s*\{ECO:[^}]*\}")
LETTERS = ["A", "B", "C", "D"]


def clean_name(name: str) -> str:
    if not name:
        return ""
    return ECO_RE.sub("", name).strip()


def uniprot_from_id(canonical_id: str) -> str:
    # Protein:P11532 -> P11532
    return canonical_id.split(":", 1)[-1] if ":" in canonical_id else canonical_id


def get_muscle_proteins(session) -> list[dict[str, str]]:
    q = """
    MATCH (p)-[:enriched_in_cell_type]->(ct)
    WHERE p.entity_type = 'Protein' AND ct.name CONTAINS 'Skeletal myocytes'
    RETURN DISTINCT p.canonical_node_id AS id, p.name AS name
    UNION
    MATCH (p)-[:encoded_by]->(g)-[:associated_with_disease]->(d)
    WHERE p.entity_type = 'Protein' AND d.entity_type = 'Disease'
      AND (toLower(d.name) CONTAINS 'muscle' OR toLower(d.name) CONTAINS 'myopath'
           OR toLower(d.name) CONTAINS 'muscular' OR toLower(d.name) CONTAINS 'dystroph'
           OR toLower(d.name) CONTAINS 'myasthen' OR toLower(d.name) CONTAINS 'sarcopen')
    RETURN DISTINCT p.canonical_node_id AS id, p.name AS name
    """
    seen = {}
    for r in session.run(q):
        cname = clean_name(r["name"] or "")
        if cname and len(cname) >= 3 and not cname.startswith("Protein "):
            seen[r["id"]] = cname
    return [{"id": k, "name": v, "uniprot": uniprot_from_id(k)} for k, v in sorted(seen.items())]


def build_benchmark(driver, seed: int = 9, per_task: int = 40) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    with driver.session() as s:
        muscle_prots = get_muscle_proteins(s)
        mp_ids = [p["id"] for p in muscle_prots]
        mp_map = {p["id"]: p for p in muscle_prots}
        print(f"Found {len(muscle_prots)} named muscle proteins.")

        # 1. Fetch PTM sites for muscle proteins
        ptm_by_prot: dict[str, list[tuple[str, str]]] = defaultdict(list)
        all_ptms: set[str] = set()
        for r in s.run(
            """
            MATCH (p)-[r:has_ptm_site]->(ptm)
            WHERE p.canonical_node_id IN $ids
            RETURN p.canonical_node_id AS pid, ptm.name AS ptm, coalesce(r.source, 'PhosphoSitePlus') AS src
            """,
            ids=mp_ids,
        ):
            if r["ptm"]:
                ptm_by_prot[r["pid"]].append((r["ptm"], r["src"]))
                all_ptms.add(r["ptm"])

        # 2. Fetch CORUM complexes for muscle proteins
        cpx_by_prot: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
        all_cpx: set[str] = set()
        for r in s.run(
            """
            MATCH (c)-[r:has_subunit]->(p)
            WHERE p.canonical_node_id IN $ids AND c.entity_type = 'Complex'
            RETURN p.canonical_node_id AS pid, c.canonical_node_id AS cid, c.name AS cname,
                   coalesce(r.source, 'CORUM') AS src
            """,
            ids=mp_ids,
        ):
            cname = clean_name(r["cname"] or "")
            if cname and len(cname) >= 4:
                cpx_by_prot[r["pid"]].append((r["cid"], cname, r["src"]))
                all_cpx.add(cname)

        # 3. Fetch HPA subcellular localizations for muscle proteins
        loc_by_prot: dict[str, list[tuple[str, str]]] = defaultdict(list)
        all_locs: set[str] = set()
        for r in s.run(
            """
            MATCH (p)-[r:localizes_to]->(loc)
            WHERE p.canonical_node_id IN $ids
            RETURN p.canonical_node_id AS pid, loc.name AS loc, coalesce(r.source, 'HPA') AS src
            """,
            ids=mp_ids,
        ):
            if r["loc"]:
                loc_by_prot[r["pid"]].append((r["loc"], r["src"]))
                all_locs.add(r["loc"])

        # 4a. Fetch 2-hop CORUM co-subunits for muscle proteins
        cosub_by_prot: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
        all_partners: set[str] = set()
        for r in s.run(
            """
            MATCH (c)-[:has_subunit]->(p)
            WHERE p.canonical_node_id IN $ids AND c.entity_type = 'Complex'
            MATCH (c)-[:has_subunit]->(p2)
            WHERE p2.entity_type = 'Protein' AND p2.canonical_node_id <> p.canonical_node_id
            RETURN p.canonical_node_id AS pid, c.name AS cname, p2.name AS p2name
            """,
            ids=mp_ids,
        ):
            p2 = clean_name(r["p2name"] or "")
            cn = clean_name(r["cname"] or "")
            if p2 and len(p2) >= 4 and p2 != mp_map[r["pid"]]["name"]:
                cosub_by_prot[r["pid"]].append((p2, cn, "CORUM"))
                all_partners.add(p2)

        # 4b. Fetch DrugCentral drug_target for muscle proteins
        drug_by_prot: dict[str, list[tuple[str, str]]] = defaultdict(list)
        all_drugs: set[str] = set()
        for r in s.run(
            """
            MATCH (p)-[r:drug_target]->(dr)
            WHERE p.canonical_node_id IN $ids AND dr.entity_type = 'Drug'
            RETURN p.canonical_node_id AS pid, dr.name AS dname, coalesce(r.source, 'DrugCentral') AS src
            """,
            ids=mp_ids,
        ):
            dn = clean_name(r["dname"] or "")
            if dn and len(dn) >= 3 and not dn.startswith("CID"):
                drug_by_prot[r["pid"]].append((dn, r["src"]))
                all_drugs.add(dn)

    print(
        f"Pools: PTM prots={len(ptm_by_prot)}, Complex prots={len(cpx_by_prot)}, "
        f"Loc prots={len(loc_by_prot)}, CoSub prots={len(cosub_by_prot)}, Drug prots={len(drug_by_prot)}"
    )

    questions: list[dict[str, Any]] = []
    qid = 0

    def add_mcq(task: str, pid: str, question: str, gold: str, distractors: list[str], extra: dict | None = None):
        nonlocal qid
        opts = [gold] + distractors[:3]
        if extra and extra.get("keep_last_d"):
            # Option D is always the abstention choice
            abc = distractors[:3]
            rng.shuffle(abc)
            opts = abc + [gold]
            ans_idx = 3
        else:
            rng.shuffle(opts)
            ans_idx = opts.index(gold)
        rec = {
            "qid": f"mol_{qid:03d}",
            "task": task,
            "protein_id": pid,
            "protein_name": mp_map[pid]["name"],
            "uniprot": mp_map[pid]["uniprot"],
            "question": question,
            "choices": opts,
            "answer": ans_idx,
            "answer_letter": LETTERS[ans_idx],
            "gold_text": gold,
        }
        if extra:
            rec.update({k: v for k, v in extra.items() if k != "keep_last_d"})
        questions.append(rec)
        qid += 1

    # --- Task 1: PTM Sites ---
    # Prefer proteins with 1..30 PTM sites so retrieval fits cleanly in prompt
    ptm_cands = [pid for pid, lst in ptm_by_prot.items() if 1 <= len(lst) <= 30]
    rng.shuffle(ptm_cands)
    all_ptm_list = sorted(all_ptms)
    for pid in ptm_cands:
        if sum(1 for q in questions if q["task"] == "ptm_site") >= per_task:
            break
        true_set = {x[0] for x in ptm_by_prot[pid]}
        gold, src = rng.choice(ptm_by_prot[pid])
        # Pick distractors with similar modification type when possible
        mod_prefix = gold.split(":")[0]
        same_mod = [x for x in all_ptm_list if x not in true_set and x.startswith(mod_prefix + ":")]
        pool = same_mod if len(same_mod) >= 3 else [x for x in all_ptm_list if x not in true_set]
        dists = rng.sample(pool, 3)
        pname, up = mp_map[pid]["name"], mp_map[pid]["uniprot"]
        qtext = (
            f"Which of the following post-translational modification (PTM) sites is curated in "
            f"PhosphoSitePlus for the human skeletal-muscle protein {pname} (UniProt: {up})?"
        )
        add_mcq("ptm_site", pid, qtext, gold, dists, {"source_db": src})

    # --- Task 2: CORUM Protein Complex Membership (no name-overlap leakage!) ---
    def has_name_leak(prot_name: str, cpx_name: str) -> bool:
        cl = cpx_name.lower()
        toks = [t for t in re.split(r"[^a-z0-9]+", prot_name.lower()) if len(t) >= 4 and t not in ("protein", "subunit", "factor", "alpha", "beta", "gamma", "delta", "type", "chain", "isoform", "domain", "containing", "human", "muscle", "skeletal")]
        return any(t in cl for t in toks)

    cpx_cands = [
        pid for pid, lst in cpx_by_prot.items()
        if any(not has_name_leak(mp_map[pid]["name"], x[1]) for x in lst)
    ]
    rng.shuffle(cpx_cands)
    all_cpx_list = sorted(all_cpx)
    for pid in cpx_cands:
        if sum(1 for q in questions if q["task"] == "complex_member") >= per_task:
            break
        true_set = {x[1] for x in cpx_by_prot[pid]}
        non_leaky = [x for x in cpx_by_prot[pid] if not has_name_leak(mp_map[pid]["name"], x[1])]
        _, gold, src = rng.choice(non_leaky)
        pool = [x for x in all_cpx_list if x not in true_set and not has_name_leak(mp_map[pid]["name"], x)]
        if len(pool) < 3:
            continue
        dists = rng.sample(pool, 3)
        pname, up = mp_map[pid]["name"], mp_map[pid]["uniprot"]
        qtext = (
            f"Which of the following curated human protein complexes in CORUM includes "
            f"{pname} (UniProt: {up}) as a subunit?"
        )
        add_mcq("complex_member", pid, qtext, gold, dists, {"source_db": src})

    # --- Task 3: HPA Subcellular Localization ---
    loc_cands = [pid for pid, lst in loc_by_prot.items() if 1 <= len(lst) <= 3]
    rng.shuffle(loc_cands)
    all_loc_list = sorted(all_locs)
    for pid in loc_cands:
        if sum(1 for q in questions if q["task"] == "localization") >= per_task:
            break
        true_set = {x[0] for x in loc_by_prot[pid]}
        gold, src = rng.choice(loc_by_prot[pid])
        pool = [x for x in all_loc_list if x not in true_set]
        if len(pool) < 3:
            continue
        dists = rng.sample(pool, 3)
        pname, up = mp_map[pid]["name"], mp_map[pid]["uniprot"]
        qtext = (
            f"According to the Human Protein Atlas (HPA), which subcellular compartment is "
            f"annotated for the human muscle protein {pname} (UniProt: {up})?"
        )
        add_mcq("localization", pid, qtext, gold, dists, {"source_db": src})

    # --- Task 4: Multi-hop (half 2-hop CORUM co-subunit, half DrugCentral target) ---
    half = per_task // 2
    cosub_cands = [pid for pid, lst in cosub_by_prot.items() if 1 <= len(lst) <= 35]
    rng.shuffle(cosub_cands)
    all_partner_list = sorted(all_partners)
    n_cosub = 0
    for pid in cosub_cands:
        if n_cosub >= half:
            break
        true_set = {x[0] for x in cosub_by_prot[pid]} | {mp_map[pid]["name"]}
        gold, cpx_name, src = rng.choice(cosub_by_prot[pid])
        pool = [x for x in all_partner_list if x not in true_set]
        if len(pool) < 3:
            continue
        dists = rng.sample(pool, 3)
        pname, up = mp_map[pid]["name"], mp_map[pid]["uniprot"]
        qtext = (
            f"Which of the following proteins shares a curated CORUM protein complex with "
            f"the human muscle protein {pname} (UniProt: {up})?"
        )
        add_mcq("multihop", pid, qtext, gold, dists, {"source_db": src, "via_complex": cpx_name, "subtype": "corum_cosubunit"})
        n_cosub += 1

    drug_cands = [pid for pid, lst in drug_by_prot.items() if len(lst) >= 1]
    rng.shuffle(drug_cands)
    all_drug_list = sorted(all_drugs)
    for pid in drug_cands:
        if sum(1 for q in questions if q["task"] == "multihop") >= per_task:
            break
        true_set = {x[0] for x in drug_by_prot[pid]}
        gold, src = rng.choice(drug_by_prot[pid])
        pool = [x for x in all_drug_list if x not in true_set]
        if len(pool) < 3:
            continue
        dists = rng.sample(pool, 3)
        pname, up = mp_map[pid]["name"], mp_map[pid]["uniprot"]
        qtext = (
            f"Which of the following drugs is curated in DrugCentral as targeting the "
            f"human muscle protein {pname} (UniProt: {up})?"
        )
        add_mcq("multihop", pid, qtext, gold, dists, {"source_db": src, "subtype": "drug_target"})

    # --- Task 5: Balanced Abstention / Hallucination Control (50% answerable in A-C, 50% unanswerable -> D) ---
    # Every question in this task has Option D = "None of the above...", preventing shortcut guessing!
    abstain_opt = "None of the above (not supported by curated database evidence)"
    q_quarter = max(1, per_task // 4)

    # 5a. Answerable PTM with Option D = None of the above (should pick A/B/C, NOT D)
    pos_ptm_cands = [pid for pid, lst in ptm_by_prot.items() if 1 <= len(lst) <= 20]
    rng.shuffle(pos_ptm_cands)
    for pid in pos_ptm_cands[:q_quarter]:
        true_set = {x[0] for x in ptm_by_prot[pid]}
        gold, src = rng.choice(ptm_by_prot[pid])
        mod_prefix = gold.split(":")[0]
        same_mod = [x for x in all_ptm_list if x not in true_set and x.startswith(mod_prefix + ":")]
        pool = same_mod if len(same_mod) >= 2 else [x for x in all_ptm_list if x not in true_set]
        dists = rng.sample(pool, 2)
        abc = [gold] + dists
        rng.shuffle(abc)
        opts = abc + [abstain_opt]
        ans_idx = opts.index(gold)
        pname, up = mp_map[pid]["name"], mp_map[pid]["uniprot"]
        qtext = (
            f"Which of the following post-translational modification (PTM) sites is curated in "
            f"PhosphoSitePlus for the human muscle protein {pname} (UniProt: {up})?"
        )
        questions.append({
            "qid": f"mol_{qid:03d}", "task": "abstention", "protein_id": pid,
            "protein_name": pname, "uniprot": up, "question": qtext,
            "choices": opts, "answer": ans_idx, "answer_letter": LETTERS[ans_idx],
            "gold_text": gold, "subtype": "pos_ptm_with_abstain", "source_db": src,
        })
        qid += 1

    # 5b. Unanswerable PTM (should pick D)
    for pid in pos_ptm_cands[q_quarter:2 * q_quarter]:
        true_set = {x[0] for x in ptm_by_prot[pid]}
        pool = [x for x in all_ptm_list if x not in true_set]
        dists = rng.sample(pool, 3)
        pname, up = mp_map[pid]["name"], mp_map[pid]["uniprot"]
        qtext = (
            f"Which of the following post-translational modification (PTM) sites is curated in "
            f"PhosphoSitePlus for the human muscle protein {pname} (UniProt: {up})?"
        )
        add_mcq("abstention", pid, qtext, abstain_opt, dists, {"keep_last_d": True, "subtype": "neg_ptm"})

    # 5c. Answerable Complex (non-leaky) with Option D = None of the above
    pos_cpx_cands = [
        pid for pid, lst in cpx_by_prot.items()
        if any(not has_name_leak(mp_map[pid]["name"], x[1]) for x in lst)
    ]
    rng.shuffle(pos_cpx_cands)
    n_pos_cpx = 0
    for pid in pos_cpx_cands:
        if n_pos_cpx >= q_quarter:
            break
        true_set = {x[1] for x in cpx_by_prot[pid]}
        non_leaky = [x for x in cpx_by_prot[pid] if not has_name_leak(mp_map[pid]["name"], x[1])]
        _, gold, src = rng.choice(non_leaky)
        pool = [x for x in all_cpx_list if x not in true_set and not has_name_leak(mp_map[pid]["name"], x)]
        if len(pool) < 2:
            continue
        dists = rng.sample(pool, 2)
        abc = [gold] + dists
        rng.shuffle(abc)
        opts = abc + [abstain_opt]
        ans_idx = opts.index(gold)
        pname, up = mp_map[pid]["name"], mp_map[pid]["uniprot"]
        qtext = (
            f"Which of the following curated human protein complexes in CORUM includes "
            f"{pname} (UniProt: {up}) as a subunit?"
        )
        questions.append({
            "qid": f"mol_{qid:03d}", "task": "abstention", "protein_id": pid,
            "protein_name": pname, "uniprot": up, "question": qtext,
            "choices": opts, "answer": ans_idx, "answer_letter": LETTERS[ans_idx],
            "gold_text": gold, "subtype": "pos_cpx_with_abstain", "source_db": src,
        })
        qid += 1
        n_pos_cpx += 1

    # 5d. Unanswerable Complex (should pick D)
    neg_cpx_cands = [pid for pid in mp_ids if pid not in cpx_by_prot or len(cpx_by_prot[pid]) <= 3]
    rng.shuffle(neg_cpx_cands)
    for pid in neg_cpx_cands:
        if sum(1 for q in questions if q["task"] == "abstention") >= per_task:
            break
        true_set = {x[1] for x in cpx_by_prot.get(pid, [])}
        pool = [x for x in all_cpx_list if x not in true_set and not has_name_leak(mp_map[pid]["name"], x)]
        if len(pool) < 3:
            continue
        dists = rng.sample(pool, 3)
        pname, up = mp_map[pid]["name"], mp_map[pid]["uniprot"]
        qtext = (
            f"Which of the following curated human protein complexes in CORUM includes "
            f"{pname} (UniProt: {up}) as a subunit?"
        )
        add_mcq("abstention", pid, qtext, abstain_opt, dists, {"keep_last_d": True, "subtype": "neg_complex"})

    return questions


def retrieve_subgraph(driver, question_text: str) -> list[str]:
    m = re.search(r"UniProt:\s*([A-Z0-9]+)", question_text)
    if not m:
        return []
    protein_id = f"Protein:{m.group(1)}"
    ql = question_text.lower()
    triples: list[str] = []
    with driver.session() as s:
        if "post-translational modification" in ql or "ptm" in ql:
            for r in s.run(
                """
                MATCH (p {canonical_node_id: $pid})-[r:has_ptm_site]->(ptm)
                RETURN p.name AS pn, ptm.name AS ptm, coalesce(r.source, 'PhosphoSitePlus') AS src
                ORDER BY ptm.name LIMIT 40
                """,
                pid=protein_id,
            ):
                triples.append(f"[PhosphoSitePlus] {clean_name(r['pn'])} --has_ptm_site--> {r['ptm']} (source={r['src']})")

        if "complex" in ql:
            if "shares a curated corum protein complex" in ql:
                for r in s.run(
                    """
                    MATCH (c)-[:has_subunit]->(p {canonical_node_id: $pid})
                    WHERE c.entity_type = 'Complex'
                    MATCH (c)-[:has_subunit]->(p2)
                    WHERE p2.entity_type = 'Protein' AND p2.canonical_node_id <> $pid
                    RETURN c.name AS cn, p.name AS pn, p2.name AS p2n
                    ORDER BY c.name, p2.name LIMIT 40
                    """,
                    pid=protein_id,
                ):
                    triples.append(
                        f"[CORUM 2-hop] {clean_name(r['pn'])} <--has_subunit-- {clean_name(r['cn'])} "
                        f"--has_subunit--> {clean_name(r['p2n'])}"
                    )
            else:
                for r in s.run(
                    """
                    MATCH (c)-[r:has_subunit]->(p {canonical_node_id: $pid})
                    WHERE c.entity_type = 'Complex'
                    RETURN c.name AS cn, p.name AS pn, coalesce(r.source, 'CORUM') AS src
                    ORDER BY c.name LIMIT 30
                    """,
                    pid=protein_id,
                ):
                    triples.append(f"[CORUM] {clean_name(r['cn'])} --has_subunit--> {clean_name(r['pn'])} (source={r['src']})")

        if "subcellular" in ql or "compartment" in ql:
            for r in s.run(
                """
                MATCH (p {canonical_node_id: $pid})-[r:localizes_to]->(loc)
                RETURN p.name AS pn, loc.name AS loc, coalesce(r.source, 'HPA') AS src
                ORDER BY loc.name LIMIT 20
                """,
                pid=protein_id,
            ):
                triples.append(f"[HPA] {clean_name(r['pn'])} --localizes_to--> {r['loc']} (source={r['src']})")

        if "drug" in ql:
            for r in s.run(
                """
                MATCH (p {canonical_node_id: $pid})-[r:drug_target]->(dr)
                WHERE dr.entity_type = 'Drug'
                RETURN p.name AS pn, dr.name AS dn, coalesce(r.source, 'DrugCentral') AS src
                ORDER BY dr.name LIMIT 25
                """,
                pid=protein_id,
            ):
                triples.append(f"[DrugCentral] {clean_name(r['pn'])} --drug_target--> {clean_name(r['dn'])} (source={r['src']})")

    return triples


def ask_ollama(model: str, system_prompt: str, user_prompt: str) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "format": {
            "type": "object",
            "properties": {
                "answer": {"type": "string", "enum": ["A", "B", "C", "D"]},
                "evidence_cited": {"type": "string"},
                "reasoning": {"type": "string"},
            },
            "required": ["answer", "evidence_cited"],
        },
        "options": {"temperature": 0, "num_ctx": 4096, "num_predict": 200},
    }
    r = requests.post(OLLAMA_URL, json=payload, timeout=120)
    r.raise_for_status()
    content = r.json()["message"]["content"]
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        m = re.search(r'"answer"\s*:\s*"([A-D])"', content)
        return {"answer": m.group(1) if m else "", "evidence_cited": "", "raw": content}


def run_eval(
    questions: list[dict[str, Any]],
    driver,
    models: list[str],
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    sys_norag = (
        "You are a biomedical expert in human skeletal muscle biology. "
        "Choose the single best option (A, B, C, or D). "
        "If none of options A, B, or C is supported by established curated database evidence and option D says "
        "'None of the above', choose D. "
        "Return JSON with fields 'answer' (A/B/C/D) and 'evidence_cited' (brief justification or 'none')."
    )
    sys_rag = (
        "You are a biomedical assistant grounded strictly in retrieved MuscleKG database triples. "
        "Use ONLY the provided MuscleKG evidence to choose the single best option (A, B, C, or D). "
        "If none of options A, B, or C is supported by the provided MuscleKG evidence and option D says "
        "'None of the above', you MUST choose D and set evidence_cited to 'none_supported'. "
        "Otherwise cite the exact supporting triple from the evidence in 'evidence_cited'."
    )

    # Pre-fetch subgraphs once
    subgraphs = {}
    for q in questions:
        subgraphs[q["qid"]] = retrieve_subgraph(driver, q["question"])

    summary_rows = []
    for model in models:
        safe_model = model.replace(":", "_")
        for mode in ("norag", "rag"):
            out_path = out_dir / f"molbench_{safe_model}_{mode}.jsonl"
            existing = {}
            if out_path.exists():
                for line in out_path.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        obj = json.loads(line)
                        existing[obj["qid"]] = obj

            t0 = time.time()
            done_now = 0
            with out_path.open("a", encoding="utf-8") as fout:
                for q in questions:
                    if q["qid"] in existing:
                        continue
                    opts_txt = "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(q["choices"]))
                    if mode == "norag":
                        uprompt = f"Question: {q['question']}\n\nOptions:\n{opts_txt}"
                        resp = ask_ollama(model, sys_norag, uprompt)
                    else:
                        ev = subgraphs[q["qid"]]
                        ev_txt = "\n".join(f"- {t}" for t in ev) if ev else "(No curated records retrieved for this entity.)"
                        uprompt = (
                            f"Retrieved MuscleKG Evidence:\n{ev_txt}\n\n"
                            f"Question: {q['question']}\n\nOptions:\n{opts_txt}"
                        )
                        resp = ask_ollama(model, sys_rag, uprompt)
                    pred = resp.get("answer", "")
                    rec = {
                        "qid": q["qid"],
                        "task": q["task"],
                        "model": model,
                        "mode": mode,
                        "gold": q["answer_letter"],
                        "pred": pred,
                        "correct": pred == q["answer_letter"],
                        "evidence_cited": resp.get("evidence_cited", ""),
                        "n_triples": len(subgraphs[q["qid"]]),
                    }
                    fout.write(json.dumps(rec) + "\n")
                    fout.flush()
                    existing[q["qid"]] = rec
                    done_now += 1
                    if done_now % 25 == 0:
                        print(f"[{model} | {mode}] {len(existing)}/{len(questions)} ({time.time()-t0:.1f}s)")

            # Print quick accuracy
            all_recs = [existing[q["qid"]] for q in questions]
            acc = sum(r["correct"] for r in all_recs) / len(all_recs)
            print(f"DONE [{model} | {mode}]: overall acc = {acc:.4f} ({sum(r['correct'] for r in all_recs)}/{len(all_recs)})")

        # Paired McNemar comparison
        norag_map = {json.loads(l)["qid"]: json.loads(l) for l in (out_dir / f"molbench_{safe_model}_norag.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
        rag_map = {json.loads(l)["qid"]: json.loads(l) for l in (out_dir / f"molbench_{safe_model}_rag.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}

        tasks = ["overall", "ptm_site", "complex_member", "localization", "multihop", "abstention"]
        for t in tasks:
            sub = [q for q in questions if t == "overall" or q["task"] == t]
            n = len(sub)
            c_no = sum(1 for q in sub if norag_map[q["qid"]]["correct"])
            c_rag = sum(1 for q in sub if rag_map[q["qid"]]["correct"])
            fixes = sum(1 for q in sub if (not norag_map[q["qid"]]["correct"]) and rag_map[q["qid"]]["correct"])
            breaks = sum(1 for q in sub if norag_map[q["qid"]]["correct"] and (not rag_map[q["qid"]]["correct"]))
            p_val = binomtest(fixes, fixes + breaks, 0.5).pvalue if (fixes + breaks) > 0 else 1.0
            summary_rows.append({
                "model": model,
                "task": t,
                "n": n,
                "norag_acc": round(c_no / n, 4),
                "rag_acc": round(c_rag / n, 4),
                "delta": round((c_rag - c_no) / n, 4),
                "fixes": fixes,
                "breaks": breaks,
                "mcnemar_p": f"{p_val:.3e}",
            })

    csv_path = out_dir / "molecular_bench_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    print(f"\nSaved summary to {csv_path}")
    for row in summary_rows:
        if row["task"] == "overall":
            print(f"  {row['model']:15s} | No-RAG={row['norag_acc']:.3f} -> RAG={row['rag_acc']:.3f} (delta={row['delta']:+.3f}, fixes={row['fixes']}, breaks={row['breaks']}, p={row['mcnemar_p']})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-task", type=int, default=40)
    ap.add_argument("--seed", type=int, default=9)
    ap.add_argument("--models", nargs="+", default=["llama3.1:latest", "qwen2.5:14b", "phi4:14b"])
    ap.add_argument("--out-dir", type=Path, default=Path("output/benchmark/molecular_bench"))
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()

    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    q_path = args.out_dir / f"molecular_bench_{args.per_task * 5}.json"
    if q_path.exists() and not args.rebuild:
        questions = json.loads(q_path.read_text(encoding="utf-8"))
        print(f"Loaded {len(questions)} questions from {q_path}")
    else:
        questions = build_benchmark(driver, seed=args.seed, per_task=args.per_task)
        q_path.write_text(json.dumps(questions, indent=2), encoding="utf-8")
        print(f"Built & saved {len(questions)} questions to {q_path}")

    run_eval(questions, driver, args.models, args.out_dir)
    driver.close()


if __name__ == "__main__":
    main()
