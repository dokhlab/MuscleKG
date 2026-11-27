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


def has_name_leak(prot_name: str, cpx_name: str) -> bool:
    cl = cpx_name.lower()
    stop = {
        "protein", "subunit", "factor", "alpha", "beta", "gamma", "delta",
        "type", "chain", "isoform", "domain", "containing", "human", "muscle",
        "skeletal", "complex", "family", "member", "like", "associated",
    }
    toks = [t for t in re.split(r"[^a-z0-9]+", prot_name.lower()) if len(t) >= 4 and t not in stop]
    return any(t in cl for t in toks)


def get_protein_sets(session) -> tuple[dict[str, str], dict[str, str]]:
    q_muscle = """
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
    muscle = {}
    for r in session.run(q_muscle):
        cn = clean_name(r["name"] or "")
        if cn and len(cn) >= 4 and not cn.startswith("Protein "):
            muscle[r["id"]] = cn

    q_all = """
    MATCH (p)
    WHERE p.entity_type = 'Protein' AND p.name IS NOT NULL
    RETURN p.canonical_node_id AS id, p.name AS name
    """
    non_muscle = {}
    for r in session.run(q_all):
        pid = r["id"]
        if pid in muscle:
            continue
        cn = clean_name(r["name"] or "")
        if cn and len(cn) >= 4 and not cn.startswith("Protein ") and "putative" not in cn.lower() and "uncharacterized" not in cn.lower():
            non_muscle[pid] = cn

    return muscle, non_muscle


def build_domain_questions(
    session,
    domain: str,
    prot_map: dict[str, str],
    rng: random.Random,
    per_task: int = 25,
    start_qid: int = 0,
) -> list[dict[str, Any]]:
    # Sample a manageable subset of non-muscle proteins if huge, for fast DB queries
    all_pids = sorted(prot_map.keys())
    if len(all_pids) > 3000:
        all_pids = rng.sample(all_pids, 3000)

    # Fetch PTM, Complex, Loc, CoSub, Drug edges (NO degree cap on PTMs/CoSubs here — real hub crowding!)
    ptm_by_prot: dict[str, list[str]] = defaultdict(list)
    all_ptms: set[str] = set()
    for r in session.run(
        "MATCH (p)-[:has_ptm_site]->(ptm) WHERE p.canonical_node_id IN $ids RETURN p.canonical_node_id AS pid, ptm.name AS n",
        ids=all_pids,
    ):
        if r["n"]:
            ptm_by_prot[r["pid"]].append(r["n"])
            all_ptms.add(r["n"])

    cpx_by_prot: dict[str, list[str]] = defaultdict(list)
    all_cpx: set[str] = set()
    for r in session.run(
        "MATCH (c)-[:has_subunit]->(p) WHERE p.canonical_node_id IN $ids AND c.entity_type = 'Complex' RETURN p.canonical_node_id AS pid, c.name AS n",
        ids=all_pids,
    ):
        cn = clean_name(r["n"] or "")
        if cn and len(cn) >= 4:
            cpx_by_prot[r["pid"]].append(cn)
            all_cpx.add(cn)

    loc_by_prot: dict[str, list[str]] = defaultdict(list)
    all_locs: set[str] = set()
    for r in session.run(
        "MATCH (p)-[:localizes_to]->(l) WHERE p.canonical_node_id IN $ids RETURN p.canonical_node_id AS pid, l.name AS n",
        ids=all_pids,
    ):
        if r["n"]:
            loc_by_prot[r["pid"]].append(r["n"])
            all_locs.add(r["n"])

    cosub_by_prot: dict[str, list[str]] = defaultdict(list)
    all_partners: set[str] = set()
    for r in session.run(
        """
        MATCH (c)-[:has_subunit]->(p)
        WHERE p.canonical_node_id IN $ids AND c.entity_type = 'Complex'
        MATCH (c)-[:has_subunit]->(p2)
        WHERE p2.entity_type = 'Protein' AND p2.canonical_node_id <> p.canonical_node_id
        RETURN p.canonical_node_id AS pid, p2.name AS p2n
        """,
        ids=all_pids,
    ):
        p2 = clean_name(r["p2n"] or "")
        if p2 and len(p2) >= 4 and p2 != prot_map[r["pid"]]:
            cosub_by_prot[r["pid"]].append(p2)
            all_partners.add(p2)

    drug_by_prot: dict[str, list[str]] = defaultdict(list)
    all_drugs: set[str] = set()
    for r in session.run(
        "MATCH (p)-[:drug_target]->(dr) WHERE p.canonical_node_id IN $ids AND dr.entity_type = 'Drug' RETURN p.canonical_node_id AS pid, dr.name AS dn",
        ids=all_pids,
    ):
        dn = clean_name(r["dn"] or "")
        if dn and len(dn) >= 3 and not dn.startswith("CID"):
            drug_by_prot[r["pid"]].append(dn)
            all_drugs.add(dn)

    qs: list[dict[str, Any]] = []
    qid = start_qid

    def add_q(task: str, pid: str, qtext: str, gold: str, dists: list[str]):
        nonlocal qid
        opts = [gold] + dists[:3]
        rng.shuffle(opts)
        ans = opts.index(gold)
        qs.append({
            "qid": f"blind_{qid:03d}",
            "domain": domain,
            "task": task,
            "protein_id": pid,
            "protein_name": prot_map[pid],
            "question": qtext,
            "choices": opts,
            "answer": ans,
            "answer_letter": LETTERS[ans],
            "gold_text": gold,
        })
        qid += 1

    # Task 1: PTM Sites (no UniProt ID, no degree cap!)
    ptm_cands = list(ptm_by_prot.keys())
    rng.shuffle(ptm_cands)
    all_ptm_list = sorted(all_ptms)
    for pid in ptm_cands:
        if sum(1 for q in qs if q["task"] == "ptm_site") >= per_task:
            break
        tset = set(ptm_by_prot[pid])
        gold = rng.choice(ptm_by_prot[pid])
        pref = gold.split(":")[0]
        same = [x for x in all_ptm_list if x not in tset and x.startswith(pref + ":")]
        pool = same if len(same) >= 3 else [x for x in all_ptm_list if x not in tset]
        dists = rng.sample(pool, 3)
        qtext = f"Which post-translational modification site is curated in PhosphoSitePlus for human {prot_map[pid]}?"
        add_q("ptm_site", pid, qtext, gold, dists)

    # Task 2: CORUM Complex Membership (no UniProt ID, no name overlap)
    cpx_cands = [pid for pid, lst in cpx_by_prot.items() if any(not has_name_leak(prot_map[pid], c) for c in lst)]
    rng.shuffle(cpx_cands)
    all_cpx_list = sorted(all_cpx)
    for pid in cpx_cands:
        if sum(1 for q in qs if q["task"] == "complex_member") >= per_task:
            break
        tset = set(cpx_by_prot[pid])
        non_leaky = [c for c in cpx_by_prot[pid] if not has_name_leak(prot_map[pid], c)]
        gold = rng.choice(non_leaky)
        pool = [x for x in all_cpx_list if x not in tset and not has_name_leak(prot_map[pid], x)]
        if len(pool) < 3:
            continue
        dists = rng.sample(pool, 3)
        qtext = f"Which curated human protein complex in CORUM contains {prot_map[pid]} as a subunit?"
        add_q("complex_member", pid, qtext, gold, dists)

    # Task 3: HPA Subcellular Localization (no UniProt ID)
    loc_cands = [pid for pid, lst in loc_by_prot.items() if 1 <= len(lst) <= 4]
    rng.shuffle(loc_cands)
    all_loc_list = sorted(all_locs)
    for pid in loc_cands:
        if sum(1 for q in qs if q["task"] == "localization") >= per_task:
            break
        tset = set(loc_by_prot[pid])
        gold = rng.choice(loc_by_prot[pid])
        pool = [x for x in all_loc_list if x not in tset]
        if len(pool) < 3:
            continue
        dists = rng.sample(pool, 3)
        qtext = f"According to the Human Protein Atlas, which subcellular compartment is annotated for human {prot_map[pid]}?"
        add_q("localization", pid, qtext, gold, dists)

    # Task 4: Multi-hop (half 2-hop CORUM co-subunit, half DrugCentral target, no UniProt ID)
    half = per_task // 2
    cosub_cands = list(cosub_by_prot.keys())
    rng.shuffle(cosub_cands)
    all_partner_list = sorted(all_partners)
    n_cs = 0
    for pid in cosub_cands:
        if n_cs >= half:
            break
        tset = set(cosub_by_prot[pid]) | {prot_map[pid]}
        gold = rng.choice(cosub_by_prot[pid])
        pool = [x for x in all_partner_list if x not in tset]
        if len(pool) < 3:
            continue
        dists = rng.sample(pool, 3)
        qtext = f"Which protein shares a curated CORUM protein complex with human {prot_map[pid]}?"
        add_q("multihop", pid, qtext, gold, dists)
        n_cs += 1

    drug_cands = list(drug_by_prot.keys())
    rng.shuffle(drug_cands)
    all_drug_list = sorted(all_drugs)
    for pid in drug_cands:
        if sum(1 for q in qs if q["task"] == "multihop") >= per_task:
            break
        tset = set(drug_by_prot[pid])
        gold = rng.choice(drug_by_prot[pid])
        pool = [x for x in all_drug_list if x not in tset]
        if len(pool) < 3:
            continue
        dists = rng.sample(pool, 3)
        qtext = f"Which drug is curated in DrugCentral as targeting human {prot_map[pid]}?"
        add_q("multihop", pid, qtext, gold, dists)

    return qs


def build_name_index(session) -> dict[str, list[str]]:
    idx: dict[str, list[str]] = defaultdict(list)
    for r in session.run("MATCH (p) WHERE p.entity_type = 'Protein' AND p.name IS NOT NULL RETURN p.canonical_node_id AS id, p.name AS name"):
        cn = clean_name(r["name"] or "").lower()
        if cn:
            idx[cn].append(r["id"])
    return idx


def blind_link_entity(question_text: str, name_index: dict[str, list[str]]) -> list[str]:
    ql = question_text.lower()
    # Extract candidate phrase after standard prepositions ('for human ', 'contains ', 'with human ', 'targeting human ')
    matches = []
    for name, pids in name_index.items():
        if len(name) >= 4 and name in ql:
            matches.append((len(name), name, pids))
    if not matches:
        return []
    matches.sort(key=lambda x: x[0], reverse=True)
    # Return top linked protein IDs (take up to 2 if ambiguous)
    return matches[0][2][:2]


def unguided_mixed_retrieve(session, linked_pids: list[str], budget: int = 45) -> list[str]:
    if not linked_pids:
        return []
    triples: list[str] = []
    # Fixed per-layer allocation regardless of question type (true unguided retrieval!)
    # Total budget = 45: up to 12 PTMs, 8 Complexes, 10 2-hop Co-subunits, 5 Localizations, 5 Drugs, 5 PPIs
    q_specs = [
        (
            "MATCH (p)-[r:has_ptm_site]->(x) WHERE p.canonical_node_id IN $pids "
            "RETURN p.name AS a, 'has_ptm_site' AS rel, x.name AS b, coalesce(r.source,'PhosphoSitePlus') AS src LIMIT 12",
            12,
        ),
        (
            "MATCH (c)-[r:has_subunit]->(p) WHERE p.canonical_node_id IN $pids AND c.entity_type='Complex' "
            "RETURN c.name AS a, 'has_subunit' AS rel, p.name AS b, coalesce(r.source,'CORUM') AS src LIMIT 8",
            8,
        ),
        (
            "MATCH (c)-[:has_subunit]->(p) WHERE p.canonical_node_id IN $pids AND c.entity_type='Complex' "
            "MATCH (c)-[:has_subunit]->(p2) WHERE p2.entity_type='Protein' AND p2.canonical_node_id <> p.canonical_node_id "
            "RETURN p.name AS a, 'co_complex_with (' + c.name + ')' AS rel, p2.name AS b, 'CORUM' AS src LIMIT 10",
            10,
        ),
        (
            "MATCH (p)-[r:localizes_to]->(x) WHERE p.canonical_node_id IN $pids "
            "RETURN p.name AS a, 'localizes_to' AS rel, x.name AS b, coalesce(r.source,'HPA') AS src LIMIT 5",
            5,
        ),
        (
            "MATCH (p)-[r:drug_target]->(x) WHERE p.canonical_node_id IN $pids AND x.entity_type='Drug' "
            "RETURN p.name AS a, 'drug_target' AS rel, x.name AS b, coalesce(r.source,'DrugCentral') AS src LIMIT 5",
            5,
        ),
        (
            "MATCH (p)-[r:interacts_with]-(x) WHERE p.canonical_node_id IN $pids AND x.entity_type='Protein' "
            "RETURN p.name AS a, 'interacts_with' AS rel, x.name AS b, coalesce(r.source,'STRING/BioGRID') AS src LIMIT 5",
            5,
        ),
    ]
    for q, _ in q_specs:
        for r in session.run(q, pids=linked_pids):
            triples.append(f"[{r['src']}] {clean_name(r['a'])} --{r['rel']}--> {clean_name(r['b'])}")
    return triples[:budget]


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
            },
            "required": ["answer", "evidence_cited"],
        },
        "options": {"temperature": 0, "num_ctx": 4096, "num_predict": 160},
    }
    r = requests.post(OLLAMA_URL, json=payload, timeout=120)
    r.raise_for_status()
    content = r.json()["message"]["content"]
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        m = re.search(r'"answer"\s*:\s*"([A-D])"', content)
        return {"answer": m.group(1) if m else "", "evidence_cited": ""}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-task", type=int, default=25, help="Per task per domain (25*4*2 = 200 total)")
    ap.add_argument("--seed", type=int, default=9)
    ap.add_argument("--models", nargs="+", default=["llama3.1:latest", "qwen2.5:14b", "phi4:14b"])
    ap.add_argument("--out-dir", type=Path, default=Path("output/benchmark/blind_generalization_200"))
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()

    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    q_path = args.out_dir / "blind_bench_200.json"

    with driver.session() as s:
        if q_path.exists() and not args.rebuild:
            questions = json.loads(q_path.read_text(encoding="utf-8"))
            print(f"Loaded {len(questions)} blind questions from {q_path}")
        else:
            rng = random.Random(args.seed)
            muscle, non_muscle = get_protein_sets(s)
            print(f"Protein pools: muscle={len(muscle)}, non_muscle={len(non_muscle)}")
            q_m = build_domain_questions(s, "muscle", muscle, rng, per_task=args.per_task, start_qid=0)
            q_nm = build_domain_questions(s, "non_muscle", non_muscle, rng, per_task=args.per_task, start_qid=len(q_m))
            questions = q_m + q_nm
            q_path.write_text(json.dumps(questions, indent=2), encoding="utf-8")
            print(f"Built & saved {len(questions)} blind questions ({len(q_m)} muscle, {len(q_nm)} non-muscle)")

        # Blind entity linking + unguided mixed retrieval
        name_idx = build_name_index(s)
        subgraphs = {}
        linker_hit = 0
        gold_in_ctx = 0
        for q in questions:
            linked = blind_link_entity(q["question"], name_idx)
            if q["protein_id"] in linked:
                linker_hit += 1
            ev = unguided_mixed_retrieve(s, linked, budget=45)
            subgraphs[q["qid"]] = ev
            if any(q["gold_text"].lower() in t.lower() for t in ev):
                gold_in_ctx += 1
        print(
            f"Blind Linker exact-protein recall: {linker_hit}/{len(questions)} ({100*linker_hit/len(questions):.1f}%) | "
            f"Unguided 45-triple budget contains gold fact: {gold_in_ctx}/{len(questions)} ({100*gold_in_ctx/len(questions):.1f}%)"
        )

    sys_norag = (
        "You are a biomedical expert in human molecular biology. "
        "Choose the single best option (A, B, C, or D). "
        "Return JSON with 'answer' (A/B/C/D) and 'evidence_cited'."
    )
    sys_rag = (
        "You are a biomedical assistant given a mixed subgraph retrieved from MuscleKG. "
        "If one of the retrieved MuscleKG triples directly supports an option (A, B, C, or D), choose that option and cite the triple. "
        "Because retrieval is capped, if the relevant fact is missing from the retrieved triples, fall back on your biomedical knowledge to choose the best option and set evidence_cited to 'fallback_prior'."
    )

    summary_rows = []
    for model in args.models:
        safe_model = model.replace(":", "_")
        for mode in ("norag", "rag"):
            out_path = args.out_dir / f"blind_{safe_model}_{mode}.jsonl"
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
                        ev_txt = "\n".join(f"- {t}" for t in ev) if ev else "(No graph triples retrieved.)"
                        uprompt = f"Retrieved MuscleKG Subgraph:\n{ev_txt}\n\nQuestion: {q['question']}\n\nOptions:\n{opts_txt}"
                        resp = ask_ollama(model, sys_rag, uprompt)
                    pred = resp.get("answer", "")
                    rec = {
                        "qid": q["qid"],
                        "domain": q["domain"],
                        "task": q["task"],
                        "model": model,
                        "mode": mode,
                        "gold": q["answer_letter"],
                        "pred": pred,
                        "correct": pred == q["answer_letter"],
                        "gold_in_ctx": any(q["gold_text"].lower() in t.lower() for t in subgraphs[q["qid"]]),
                        "evidence_cited": resp.get("evidence_cited", ""),
                    }
                    fout.write(json.dumps(rec) + "\n")
                    fout.flush()
                    existing[q["qid"]] = rec
                    done_now += 1
                    if done_now % 50 == 0:
                        print(f"[{model} | {mode}] {len(existing)}/{len(questions)} ({time.time()-t0:.1f}s)")
            all_recs = [existing[q["qid"]] for q in questions]
            print(f"DONE [{model} | {mode}]: {sum(r['correct'] for r in all_recs)}/{len(all_recs)} ({sum(r['correct'] for r in all_recs)/len(all_recs):.4f})")

        norag_map = {json.loads(l)["qid"]: json.loads(l) for l in (args.out_dir / f"blind_{safe_model}_norag.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
        rag_map = {json.loads(l)["qid"]: json.loads(l) for l in (args.out_dir / f"blind_{safe_model}_rag.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}

        slices = [
            ("all", "overall"),
            ("muscle", "overall"),
            ("non_muscle", "overall"),
            ("all", "ptm_site"),
            ("all", "complex_member"),
            ("all", "localization"),
            ("all", "multihop"),
        ]
        for dom, t in slices:
            sub = [
                q for q in questions
                if (dom == "all" or q["domain"] == dom) and (t == "overall" or q["task"] == t)
            ]
            n = len(sub)
            c0 = sum(1 for q in sub if norag_map[q["qid"]]["correct"])
            c1 = sum(1 for q in sub if rag_map[q["qid"]]["correct"])
            fixes = sum(1 for q in sub if (not norag_map[q["qid"]]["correct"]) and rag_map[q["qid"]]["correct"])
            breaks = sum(1 for q in sub if norag_map[q["qid"]]["correct"] and (not rag_map[q["qid"]]["correct"]))
            p_val = binomtest(fixes, fixes + breaks, 0.5).pvalue if (fixes + breaks) > 0 else 1.0
            in_ctx = sum(1 for q in sub if rag_map[q["qid"]]["gold_in_ctx"])
            summary_rows.append({
                "model": model,
                "domain": dom,
                "task": t,
                "n": n,
                "gold_in_ctx_pct": round(100 * in_ctx / n, 1),
                "norag_acc": round(c0 / n, 4),
                "rag_acc": round(c1 / n, 4),
                "delta": round((c1 - c0) / n, 4),
                "fixes": fixes,
                "breaks": breaks,
                "mcnemar_p": f"{p_val:.3e}",
            })

    csv_path = args.out_dir / "blind_generalization_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    print(f"\nSaved summary to {csv_path}")
    for r in summary_rows:
        if r["task"] == "overall":
            print(
                f"  {r['model']:15s} | {r['domain']:10s} | gold_in_ctx={r['gold_in_ctx_pct']:5.1f}% | "
                f"No-RAG={r['norag_acc']:.3f} -> RAG={r['rag_acc']:.3f} (delta={r['delta']:+.3f}, "
                f"fixes={r['fixes']}, breaks={r['breaks']}, p={r['mcnemar_p']})"
            )
    driver.close()


if __name__ == "__main__":
    main()
