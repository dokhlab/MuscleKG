#!/usr/bin/env python3
import csv, json, os, re, time, urllib.request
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
STOP = {"out","of","the","given","list","which","gene","is","associated","with","and","in","a","an","for","to","by","or","on"}

def exact_mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(comb(n, i) for i in range(k + 1)) / (2 ** n))

def fetch_biomixqa_mcq():
    cache = os.path.join(OUT_DIR, "biomixqa_mcq_306.json")
    if os.path.exists(cache):
        return json.load(open(cache, encoding="utf-8"))
    rows = []
    for off in range(0, 306, 100):
        url = f"https://datasets-server.huggingface.co/rows?dataset=kg-rag/BiomixQA&config=mcq&split=train&offset={off}&length=100"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=20) as r:
            rows.extend([x["row"] for x in json.loads(r.read().decode())["rows"]])
    with open(cache, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    return rows

def build_contexts(rows):
    cache = os.path.join(OUT_DIR, "biomixqa_mcq_contexts.json")
    if os.path.exists(cache):
        return json.load(open(cache, encoding="utf-8"))
    driver = GraphDatabase.driver(os.environ.get("NEO4J_URI", "bolt://localhost:7690"), auth=(os.environ.get("NEO4J_USER", "neo4j"), os.environ.get("NEO4J_PASSWORD", "musclekg_password_2026")))
    gene_cache = {}
    contexts = {}
    with driver.session() as s:
        for idx, q in enumerate(rows):
            opts = [q[f"option_{L}"].strip() for L in "ABCDE"]
            # Extract query disease tokens fairly from question text
            m = re.search(r"associated with (.+?)\.\s*Given list", q['text'], re.I)
            q_phrase = m.group(1).lower() if m else q['text'].lower()
            q_tokens = {tok for tok in re.findall(r"[a-z0-9]{3,}", q_phrase) if tok not in STOP}

            lines = []
            for L, gname in zip("ABCDE", opts):
                gl = gname.lower()
                if gl not in gene_cache:
                    res = s.run("""
                        MATCH (g:Gene)
                        WHERE toLower(g.name) IN [$g, "gene " + $g]
                        OPTIONAL MATCH (g)-[:same_as*0..1]-(g2:Gene)-[r:associated_with_disease|associated_with_phenotype]->(d)
                        WHERE d.name IS NOT NULL
                        RETURN DISTINCT d.name AS dname, type(r) AS rel, r.source AS src
                        LIMIT 400
                    """, g=gl).data()
                    gene_cache[gl] = [(r["dname"], r["rel"], r["src"]) for r in res if r["dname"]]
                edges = gene_cache[gl]
                # Score each disease edge by token overlap with the question phrase (symmetric across all 5 options)
                scored = []
                for dname, rel, src in edges:
                    dtoks = {tok for tok in re.findall(r"[a-z0-9]{3,}", dname.lower()) if tok not in STOP}
                    ov = len(q_tokens & dtoks)
                    scored.append((ov, dname, rel, src))
                scored.sort(key=lambda x: (-x[0], x[1]))
                top = scored[:12]
                if top:
                    ds_str = "; ".join(f"{dn} [{src}]" for _, dn, _, src in top)
                    lines.append(f"Option {L} ({gname}): associated diseases/phenotypes -> {ds_str}")
                else:
                    lines.append(f"Option {L} ({gname}): no curated disease associations in MuscleKG")
            contexts[str(idx)] = "\n".join(lines)
    driver.close()
    with open(cache, "w", encoding="utf-8") as f:
        json.dump(contexts, f, indent=2)
    return contexts

def parse_letter(text, opts):
    t = text.strip()
    m = re.search(r"(?:Answer|Final Answer|Option)\s*[:\-]?\s*\**([A-E])\b", t, re.I)
    if m:
        return m.group(1).upper()
    m = re.match(r"^\**([A-E])\b", t)
    if m:
        return m.group(1).upper()
    # Fallback: match gene symbol in last 80 chars
    tail = t[-120:].upper()
    for L, g in zip("ABCDE", opts):
        if re.search(rf"\b{re.escape(g.upper())}\b", tail):
            return L
    m2 = re.findall(r"\b([A-E])\b", t)
    return m2[-1].upper() if m2 else "?"

def main():
    argparse.ArgumentParser(description="Run external BiomixQA shallow L1 KG-RAG benchmark.").parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = fetch_biomixqa_mcq()
    print(f"Loaded {len(rows)} BiomixQA MCQ questions.", flush=True)
    contexts = build_contexts(rows)
    print(f"Built MuscleKG contexts for {len(contexts)} questions.", flush=True)

    summary_rows = []
    for model in MODELS:
        mtag = model.replace(":", "_")
        res_by_mode = {}
        for mode in ("norag", "rag"):
            out_jsonl = os.path.join(OUT_DIR, f"biomixqa_{mtag}_{mode}.jsonl")
            done = {}
            if os.path.exists(out_jsonl):
                with open(out_jsonl, encoding="utf-8") as f:
                    for line in f:
                        r = json.loads(line)
                        done[r["idx"]] = r
            t0 = time.time()
            with open(out_jsonl, "a", encoding="utf-8") as f:
                for idx, q in enumerate(rows):
                    if idx in done:
                        continue
                    opts = [q[f"option_{L}"].strip() for L in "ABCDE"]
                    gold_gene = q["correct_answer"].strip()
                    gold_letter = next((L for L, g in zip("ABCDE", opts) if g.lower() == gold_gene.lower()), "?")
                    opt_block = "\n".join(f"{L}. {g}" for L, g in zip("ABCDE", opts))
                    if mode == "norag":
                        sys_p = "You are a biomedical expert. Answer the multiple-choice question. Reply with ONLY: Answer: <letter>"
                        usr_p = f"Question: {q['text']}\n\nOptions:\n{opt_block}\n\nAnswer:"
                    else:
                        sys_p = (
                            "You are a biomedical expert grounded in MuscleKG evidence. Use the retrieved "
                            "MuscleKG disease associations for each candidate gene to identify which gene is "
                            "associated with the queried diseases. If graph evidence is partial, combine it "
                            "with your biomedical knowledge. Reply with ONLY: Answer: <letter>"
                        )
                        usr_p = (
                            f"MuscleKG Evidence:\n{contexts[str(idx)]}\n\n"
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
                        "idx": idx,
                        "model": model,
                        "mode": mode,
                        "gold_letter": gold_letter,
                        "gold_gene": gold_gene,
                        "pred_letter": pred,
                        "correct": int(pred == gold_letter),
                        "raw": raw.strip()[:120],
                    }
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                    done[idx] = rec
            elapsed = time.time() - t0
            acc = sum(r['correct'] for r in done.values()) / len(rows)
            print(f"[{model}] {mode:5s}: {sum(r['correct'] for r in done.values())}/{len(rows)} ({100*acc:.1f}%) in {elapsed:.1f}s", flush=True)
            res_by_mode[mode] = done

        nr = res_by_mode["norag"]
        rg = res_by_mode["rag"]
        n_nr = sum(nr[i]["correct"] for i in range(len(rows)))
        n_rg = sum(rg[i]["correct"] for i in range(len(rows)))
        fixes = sum(1 for i in range(len(rows)) if nr[i]["correct"] == 0 and rg[i]["correct"] == 1)
        breaks = sum(1 for i in range(len(rows)) if nr[i]["correct"] == 1 and rg[i]["correct"] == 0)
        pval = exact_mcnemar_p(fixes, breaks)
        summary_rows.append({
            "model": model,
            "n": len(rows),
            "norag_correct": n_nr,
            "norag_acc": round(n_nr / len(rows), 4),
            "rag_correct": n_rg,
            "rag_acc": round(n_rg / len(rows), 4),
            "delta": round((n_rg - n_nr) / len(rows), 4),
            "fixes": fixes,
            "breaks": breaks,
            "mcnemar_p": f"{pval:.3e}",
        })
        print(f"==> {model}: {100*n_nr/len(rows):.1f}% -> {100*n_rg/len(rows):.1f}% (delta={100*(n_rg-n_nr)/len(rows):+.1f}%, fixes={fixes}, breaks={breaks}, p={pval:.3e})", flush=True)

    sum_csv = os.path.join(OUT_DIR, "biomixqa_306_summary.csv")
    with open(sum_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    print("DONE! Summary written to", sum_csv, flush=True)

if __name__ == "__main__":
    main()
