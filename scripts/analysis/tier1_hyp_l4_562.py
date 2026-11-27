#!/usr/bin/env python3
import ast
import csv
import json
import os
import re
import time
from math import comb
from neo4j import GraphDatabase
import ollama

import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "musclekg" / "paths.py").exists())))
from musclekg import paths
CSV_PATH = str(paths.BENCH_DIR / "musclekg_benchmark_712.csv")
OUT_DIR = str(paths.OUT_BENCH / "tier1_hyp_l4_562")
os.makedirs(OUT_DIR, exist_ok=True)

MODELS = ["phi4:14b", "qwen2.5:14b", "llama3.1:latest"]


def exact_mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(comb(n, i) for i in range(k + 1)) / (2 ** n))


def find_links(s, seeds, opt_text, cache):
    opt_clean = re.sub(r"[^a-z0-9 \-]", " ", opt_text.lower()).strip()
    if len(opt_clean) < 3:
        return []
    hits = []
    for sd in seeds:
        sdl = sd.strip().lower()
        if len(sdl) < 3:
            continue
        if sdl not in cache:
            res = s.run("""
                MATCH (a) WHERE a.name IS NOT NULL AND (toLower(a.name) = $sd OR toLower(a.name) = "gene " + $sd)
                MATCH (a)-[:same_as*0..1]-(a2)-[r:associated_with_disease|associated_with_trait|has_phenotype|has_indication|drug_target|contraindication|has_side_effect|is_substance_that_treats]-(b)
                WHERE b.name IS NOT NULL
                OPTIONAL MATCH (b)-[:same_as*0..1]-(b2)
                RETURN DISTINCT a2.name AS an, type(r) AS rel, coalesce(b2.name, b.name) AS bn, r.source AS src
                LIMIT 300
            """, sd=sdl).data()
            cache[sdl] = [(r["an"], r["rel"], r["bn"], r["src"] or "MuscleKG") for r in res if r["bn"] and len(r["bn"]) >= 4]
        for an, rel, bn, src in cache[sdl]:
            bnl = bn.lower()
            if opt_clean in bnl or bnl in opt_clean:
                hits.append(f"{an} -[{rel}]-> {bn} [{src}]")
                if len(hits) >= 4:
                    break
    return list(dict.fromkeys(hits))[:4]


def parse_letter(txt):
    m = re.search(r"(?:Answer|Final Answer|Option)\s*[:\-]?\s*\**([A-D])\b", txt, re.I)
    if m:
        return m.group(1).upper()
    m = re.match(r"^\**([A-D])\b", txt.strip())
    if m:
        return m.group(1).upper()
    ms = re.findall(r"\b([A-D])\b", txt)
    return ms[-1].upper() if ms else "?"


def main():
    argparse.ArgumentParser(description="Run Tier 1 clinical vignette Hypothesis-Guided L4 benchmark.").parse_args()
    rows = list(csv.DictReader(open(CSV_PATH, encoding="utf-8")))
    test_rows = [r for r in rows if r.get("split", "").lower() == "test"]
    print(f"Loaded {len(test_rows)} Tier 1 test questions.", flush=True)

    driver = GraphDatabase.driver(os.environ.get("NEO4J_URI", "bolt://localhost:7690"), auth=(os.environ.get("NEO4J_USER", "neo4j"), os.environ.get("NEO4J_PASSWORD", "musclekg_password_2026")))
    seed_cache = {}
    summary = []

    with driver.session() as s:
        for model in MODELS:
            mtag = model.replace(":", "_")
            out_jsonl = os.path.join(OUT_DIR, f"tier1_hyp_l4_{mtag}.jsonl")
            done = {}
            if os.path.exists(out_jsonl):
                for line in open(out_jsonl, encoding="utf-8"):
                    rec = json.loads(line)
                    done[str(rec["qid"])] = rec

            t0 = time.time()
            with open(out_jsonl, "a", encoding="utf-8") as fout:
                for idx, r in enumerate(test_rows):
                    qid = str(r["qid"])
                    if qid in done:
                        continue
                    qtxt = r["question"]
                    opts = ast.literal_eval(r["choices"])
                    gold = r["answer"].strip().upper()
                    if gold in ("0", "1", "2", "3"):
                        gold = "ABCD"[int(gold)]
                    opt_block = "\n".join(f"{L}. {o}" for L, o in zip("ABCD", opts))

                    # Arm 1: Unaided
                    resp1 = ollama.chat(
                        model=model,
                        messages=[
                            {"role": "system", "content": "Answer the medical multiple-choice question. Reply with ONLY: Answer: <letter>"},
                            {"role": "user", "content": f"Question: {qtxt}\n\nOptions:\n{opt_block}\n\nAnswer:"},
                        ],
                        options={"temperature": 0, "num_predict": 24},
                    )["message"]["content"]
                    p1 = parse_letter(resp1)
                    ok1 = int(p1 == gold)

                    # Step 2a: Infer hidden medical entities from vignette stem
                    ent_resp = ollama.chat(
                        model=model,
                        messages=[
                            {"role": "system", "content": "List the 1 to 3 most likely underlying medical diseases, genes, or drugs implied by this clinical vignette. Reply as a comma-separated list ONLY."},
                            {"role": "user", "content": qtxt},
                        ],
                        options={"temperature": 0, "num_predict": 40},
                    )["message"]["content"]
                    seeds = [x.strip(" .-*") for x in re.split(r"[,;\n]+", ent_resp) if len(x.strip()) >= 3][:3]

                    # Step 2b: Query MuscleKG L4 for discriminative links to options
                    ev_by_opt = {}
                    for L, o in zip("ABCD", opts):
                        links = find_links(s, seeds, o, seed_cache)
                        if links:
                            ev_by_opt[L] = links

                    triggered = int(len(ev_by_opt) in (1, 2))
                    if triggered:
                        ev_str = "\n".join(f"Option {L}: " + "; ".join(ls) for L, ls in ev_by_opt.items())
                        seed_str = ", ".join(seeds)
                        usr_msg = (
                            f"Question: {qtxt}\n\nOptions:\n{opt_block}\n\n"
                            f"Your initial answer: {p1}\nInferred entities: {seed_str}\n"
                            f"MuscleKG Verified Evidence:\n{ev_str}\n\nFinal Answer:"
                        )
                        resp2 = ollama.chat(
                            model=model,
                            messages=[
                                {"role": "system", "content": "You are verifying your initial medical MCQ answer against curated MuscleKG edges. Only change your answer if the MuscleKG evidence clearly and specifically confirms a different option. Reply with ONLY: Answer: <letter>"},
                                {"role": "user", "content": usr_msg},
                            ],
                            options={"temperature": 0, "num_predict": 24},
                        )["message"]["content"]
                        p2 = parse_letter(resp2)
                    else:
                        p2 = p1

                    ok2 = int(p2 == gold)
                    rec = {
                        "qid": qid, "model": model, "gold": gold,
                        "norag_pred": p1, "norag_ok": ok1,
                        "hyp_l4_pred": p2, "hyp_l4_ok": ok2,
                        "triggered": triggered, "seeds": seeds,
                    }
                    fout.write(json.dumps(rec) + "\n")
                    fout.flush()
                    done[qid] = rec
                    if (idx + 1) % 100 == 0:
                        cur_nr = sum(v["norag_ok"] for v in done.values())
                        cur_rg = sum(v["hyp_l4_ok"] for v in done.values())
                        print(f"  [{model}] {len(done)}/{len(test_rows)}: {cur_nr} -> {cur_rg} ({time.time()-t0:.0f}s)", flush=True)

            n = len(test_rows)
            n_nr = sum(done[str(r["qid"])]["norag_ok"] for r in test_rows)
            n_rg = sum(done[str(r["qid"])]["hyp_l4_ok"] for r in test_rows)
            trig = sum(done[str(r["qid"])]["triggered"] for r in test_rows)
            fixes = sum(1 for r in test_rows if done[str(r["qid"])]["norag_ok"] == 0 and done[str(r["qid"])]["hyp_l4_ok"] == 1)
            breaks = sum(1 for r in test_rows if done[str(r["qid"])]["norag_ok"] == 1 and done[str(r["qid"])]["hyp_l4_ok"] == 0)
            pval = exact_mcnemar_p(fixes, breaks)
            print(
                f"==> [{model:16s}] n={n} | triggered={trig} | {100*n_nr/n:.1f}% -> {100*n_rg/n:.1f}% "
                f"(delta={100*(n_rg-n_nr)/n:+.2f}%, fixes={fixes}, breaks={breaks}, p={pval:.3e}) in {time.time()-t0:.1f}s",
                flush=True,
            )
            summary.append({
                "model": model, "n": n, "triggered": trig,
                "norag_correct": n_nr, "norag_acc": round(n_nr / n, 4),
                "hyp_l4_correct": n_rg, "hyp_l4_acc": round(n_rg / n, 4),
                "delta": round((n_rg - n_nr) / n, 4),
                "fixes": fixes, "breaks": breaks, "mcnemar_p": f"{pval:.3e}",
            })

    driver.close()
    sum_csv = os.path.join(OUT_DIR, "tier1_hyp_l4_562_summary.csv")
    with open(sum_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    print("ALL 562 TIER 1 DONE! Summary:", sum_csv, flush=True)


if __name__ == "__main__":
    main()
