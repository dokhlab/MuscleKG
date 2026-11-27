#!/usr/bin/env python3
import csv, json, os, re, time
from math import comb
from neo4j import GraphDatabase
import ollama

import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "musclekg" / "paths.py").exists())))
from musclekg import paths
OUT_DIR = str(paths.OUT_BENCH / "biomixqa_306")
MODELS = ["llama3.1:latest", "qwen2.5:14b", "phi4:14b"]
STOP = {"out","of","the","given","list","which","gene","is","associated","with","and","in","a","an","for","to","by","or","on","disease","syndrome","disorder"}

def exact_mcnemar_p(b, c):
    n = b + c
    if n == 0: return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(comb(n, i) for i in range(k + 1)) / (2 ** n))

def build_l4_contexts(rows):
    cache = os.path.join(OUT_DIR, "biomixqa_mcq_L4_contexts.json")
    if os.path.exists(cache):
        return json.load(open(cache, encoding="utf-8"))
    driver = GraphDatabase.driver(os.environ.get("NEO4J_URI", "bolt://localhost:7690"), auth=(os.environ.get("NEO4J_USER", "neo4j"), os.environ.get("NEO4J_PASSWORD", "musclekg_password_2026")))
    gene_cache = {}
    contexts = {}
    t0 = time.time()
    with driver.session() as s:
        # Collect unique candidate genes across all 306 questions (~350 unique genes!)
        uniq_genes = sorted({q[f"option_{L}"].strip().lower() for q in rows for L in "ABCDE"})
        print(f"Pre-fetching L4 ontology-aware disease/trait profiles for {len(uniq_genes)} unique genes...", flush=True)
        for gl in uniq_genes:
            rec = s.run("""
                MATCH (g:Gene) WHERE toLower(g.name) IN [$g, "gene " + $g]
                MATCH (g)-[:same_as*0..1]-(g2:Gene)-[r:associated_with_disease|associated_with_trait|associated_with_phenotype]->(t)
                WHERE t.name IS NOT NULL
                OPTIONAL MATCH (t)-[:same_as*0..1]-(t2)
                OPTIONAL MATCH (t2)-[:is_a*1..2]->(tp:Disease)
                WITH collect(DISTINCT [t.name, r.source, "direct"]) AS d0,
                     collect(DISTINCT [t2.name, r.source, "same_as"]) AS d1,
                     collect(DISTINCT [tp.name, r.source, "is_a"]) AS d2
                RETURN d0 + d1 + d2 AS pairs
            """, g=gl).single()
            pairs = rec["pairs"] if rec and rec["pairs"] else []
            # Deduplicate keeping highest-priority depth (direct > same_as > is_a)
            prio = {"direct": 0, "same_as": 1, "is_a": 2}
            best = {}
            for name, src, depth in pairs:
                if not name: continue
                nl = name.lower()
                if nl not in best or prio[depth] < prio[best[nl][2]]:
                    best[nl] = (name, src or "MuscleKG", depth)
            gene_cache[gl] = list(best.values())
    driver.close()
    print(f"Pre-fetched {len(gene_cache)} gene L4 profiles in {time.time()-t0:.1f}s.", flush=True)

    for idx, q in enumerate(rows):
        opts = [q[f"option_{L}"].strip() for L in "ABCDE"]
        m = re.search(r"associated with (.+?)\.\s*Given list", q['text'], re.I)
        q_phrase = m.group(1).lower() if m else q['text'].lower()
        dis_parts = [x.strip() for x in q_phrase.split(" and ") if x.strip()]
        q_tokens = {tok for tok in re.findall(r"[a-z0-9]{3,}", q_phrase) if tok not in STOP}

        lines = []
        any_overlap = False
        for L, gname in zip("ABCDE", opts):
            edges = gene_cache.get(gname.lower(), [])
            scored = []
            for dname, src, depth in edges:
                dl = dname.lower()
                exact_part = sum(1 for dp in dis_parts if dp in dl or dl in dp)
                dtoks = {tok for tok in re.findall(r"[a-z0-9]{3,}", dl) if tok not in STOP}
                ov = len(q_tokens & dtoks)
                if exact_part > 0 or ov > 0:
                    scored.append((exact_part, ov, -({"direct":0,"same_as":1,"is_a":2}[depth]), dname, src, depth))
            scored.sort(key=lambda x: (-x[0], -x[1], -x[2], x[3]))
            top = scored[:10]
            if top:
                any_overlap = True
                ds_str = "; ".join(f"{dn} [{src}, {dp}]" for _, _, _, dn, src, dp in top)
                lines.append(f"Option {L} ({gname}): matching MuscleKG associations -> {ds_str}")
            else:
                lines.append(f"Option {L} ({gname}): no matching MuscleKG disease/trait associations")
        contexts[str(idx)] = {"has_evidence": any_overlap, "text": "\n".join(lines)}

    with open(cache, "w", encoding="utf-8") as f:
        json.dump(contexts, f, indent=2)
    return contexts

def parse_letter(text, opts):
    t = text.strip()
    m = re.search(r"(?:Answer|Final Answer|Option)\s*[:\-]?\s*\**([A-E])\b", t, re.I)
    if m: return m.group(1).upper()
    m = re.match(r"^\**([A-E])\b", t)
    if m: return m.group(1).upper()
    tail = t[-120:].upper()
    for L, g in zip("ABCDE", opts):
        if re.search(rf"\b{re.escape(g.upper())}\b", tail):
            return L
    m2 = re.findall(r"\b([A-E])\b", t)
    return m2[-1].upper() if m2 else "?"

def main():
    argparse.ArgumentParser(description="Run external BiomixQA ontology-aware L4 KG-RAG benchmark.").parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = json.load(open(os.path.join(OUT_DIR, "biomixqa_mcq_306.json"), encoding="utf-8"))
    contexts = build_l4_contexts(rows)
    n_ev = sum(1 for v in contexts.values() if v["has_evidence"])
    print(f"L4 contexts with >=1 matching term: {n_ev}/{len(rows)} ({100*n_ev/len(rows):.1f}%)", flush=True)

    summary = []
    for model in MODELS:
        mtag = model.replace(":", "_")
        nr = {r["idx"]: r for r in map(json.loads, open(os.path.join(OUT_DIR, f"biomixqa_{mtag}_norag.jsonl"), encoding="utf-8"))}
        out_jsonl = os.path.join(OUT_DIR, f"biomixqa_{mtag}_rag_L4.jsonl")
        done = {}
        if os.path.exists(out_jsonl):
            for r in map(json.loads, open(out_jsonl, encoding="utf-8")):
                done[r["idx"]] = r

        t0 = time.time()
        with open(out_jsonl, "a", encoding="utf-8") as f:
            for idx, q in enumerate(rows):
                if idx in done: continue
                opts = [q[f"option_{L}"].strip() for L in "ABCDE"]
                gold_gene = q["correct_answer"].strip()
                gold_letter = next((L for L, g in zip("ABCDE", opts) if g.lower() == gold_gene.lower()), "?")
                ctx_info = contexts[str(idx)]

                if not ctx_info["has_evidence"]:
                    # Clean coverage-gated fallback to unaided prediction
                    rec = dict(nr[idx])
                    rec["mode"] = "rag_L4_fallback"
                else:
                    opt_block = "\n".join(f"{L}. {g}" for L, g in zip("ABCDE", opts))
                    sys_p = (
                        "You are a biomedical expert grounded in MuscleKG ontology-aware evidence "
                        "(direct curated links, same_as synonyms, and is_a ontology parents). "
                        "Identify which candidate gene is associated with BOTH queried diseases. "
                        "If MuscleKG evidence is partial, combine it with your biomedical knowledge. "
                        "Reply with ONLY: Answer: <letter>"
                    )
                    usr_p = (
                        f"MuscleKG Evidence:\n{ctx_info['text']}\n\n"
                        f"Question: {q['text']}\n\nOptions:\n{opt_block}\n\nAnswer:"
                    )
                    resp = ollama.chat(
                        model=model,
                        messages=[{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
                        options={"temperature": 0, "num_predict": 32},
                    )
                    raw = resp["message"]["content"]
                    pred = parse_letter(raw, opts)
                    rec = {
                        "idx": idx, "model": model, "mode": "rag_L4",
                        "gold_letter": gold_letter, "gold_gene": gold_gene,
                        "pred_letter": pred, "correct": int(pred == gold_letter),
                        "raw": raw.strip()[:120],
                    }
                f.write(json.dumps(rec) + "\n")
                f.flush()
                done[idx] = rec

        elapsed = time.time() - t0
        n_nr = sum(nr[i]["correct"] for i in range(len(rows)))
        n_rg = sum(done[i]["correct"] for i in range(len(rows)))
        fixes = sum(1 for i in range(len(rows)) if nr[i]["correct"] == 0 and done[i]["correct"] == 1)
        breaks = sum(1 for i in range(len(rows)) if nr[i]["correct"] == 1 and done[i]["correct"] == 0)
        pval = exact_mcnemar_p(fixes, breaks)
        print(f"==> [L4] {model:16s}: {100*n_nr/len(rows):.1f}% -> {100*n_rg/len(rows):.1f}% (delta={100*(n_rg-n_nr)/len(rows):+.1f}%, fixes={fixes}, breaks={breaks}, p={pval:.3e}) in {elapsed:.1f}s", flush=True)
        summary.append({
            "model": model, "n": len(rows), "norag_acc": round(n_nr/len(rows), 4),
            "rag_L4_acc": round(n_rg/len(rows), 4), "delta": round((n_rg-n_nr)/len(rows), 4),
            "fixes": fixes, "breaks": breaks, "mcnemar_p": f"{pval:.3e}",
        })

    with open(os.path.join(OUT_DIR, "biomixqa_306_L4_summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    print("ALL L4 DONE!", flush=True)

if __name__ == "__main__":
    main()
