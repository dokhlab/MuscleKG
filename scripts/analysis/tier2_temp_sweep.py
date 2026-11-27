#!/usr/bin/env python3
import csv
import json
import os
import re
import statistics
import sys
import time
from neo4j import GraphDatabase
import ollama

import argparse
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "musclekg" / "paths.py").exists())))
from musclekg import paths
import blind_generalization_benchmark as bgb

OUT_DIR = str(paths.OUT_BENCH / "blind_generalization_200")
QS = None
MODEL = "llama3.1:latest"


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
    argparse.ArgumentParser(description="Run Tier 2 blind molecular temperature sensitivity sweep.").parse_args()
    global QS
    QS = json.load(open(os.path.join(OUT_DIR, "blind_bench_200.json"), encoding="utf-8"))
    driver = GraphDatabase.driver(os.environ.get("NEO4J_URI", "bolt://localhost:7690"), auth=(os.environ.get("NEO4J_USER", "neo4j"), os.environ.get("NEO4J_PASSWORD", "musclekg_password_2026")))
    contexts = {}
    t0 = time.time()
    with driver.session() as s:
        name_idx = bgb.build_name_index(s)
        for q in QS:
            linked = bgb.blind_link_entity(q["question"], name_idx)
            triples = bgb.unguided_mixed_retrieve(s, linked, budget=45)
            contexts[q["qid"]] = "\n".join(triples) if triples else "No curated triples retrieved."
    driver.close()
    print(f"Prepared 200 blind 45-triple contexts in {time.time()-t0:.1f}s.", flush=True)

    configs = [
        (0.0, [9]),
        (0.3, [101, 102, 103]),
        (0.7, [201, 202, 203]),
    ]

    summary_rows = []
    for temp, seeds in configs:
        nr_accs, rg_accs = [], []
        t1 = time.time()
        for sd in seeds:
            nr_ok = rg_ok = 0
            for q in QS:
                ch = q["choices"]
                opt_block = "\n".join(f"{L}. {c}" for L, c in zip("ABCD", ch))
                gold = q["answer_letter"].upper()

                r1 = ollama.chat(
                    model=MODEL,
                    messages=[
                        {"role": "system", "content": "You are a molecular biology expert. Reply with ONLY: Answer: <letter>"},
                        {"role": "user", "content": f"Question: {q['question']}\n\nOptions:\n{opt_block}\n\nAnswer:"},
                    ],
                    options={"temperature": temp, "seed": sd, "num_predict": 24},
                )["message"]["content"]
                nr_ok += int(parse_letter(r1) == gold)

                r2 = ollama.chat(
                    model=MODEL,
                    messages=[
                        {"role": "system", "content": "You are a molecular biology expert grounded strictly in MuscleKG evidence. Use the retrieved triples to answer accurately. Reply with ONLY: Answer: <letter>"},
                        {"role": "user", "content": f"MuscleKG Evidence:\n{contexts[q['qid']]}\n\nQuestion: {q['question']}\n\nOptions:\n{opt_block}\n\nAnswer:"},
                    ],
                    options={"temperature": temp, "seed": sd, "num_predict": 24},
                )["message"]["content"]
                rg_ok += int(parse_letter(r2) == gold)

            nr_accs.append(100.0 * nr_ok / len(QS))
            rg_accs.append(100.0 * rg_ok / len(QS))

        nr_mean = statistics.mean(nr_accs)
        nr_sd = statistics.stdev(nr_accs) if len(nr_accs) > 1 else 0.0
        rg_mean = statistics.mean(rg_accs)
        rg_sd = statistics.stdev(rg_accs) if len(rg_accs) > 1 else 0.0
        print(
            f"T={temp:.1f} (reps={len(seeds)}): Unaided={nr_mean:.2f}% ± {nr_sd:.2f}% | "
            f"MuscleKG-RAG={rg_mean:.2f}% ± {rg_sd:.2f}% | delta={rg_mean-nr_mean:+.2f}% ({time.time()-t1:.1f}s)",
            flush=True,
        )
        summary_rows.append({
            "model": MODEL, "temperature": temp, "replicates": len(seeds),
            "norag_mean_pct": round(nr_mean, 2), "norag_sd_pct": round(nr_sd, 2),
            "rag_mean_pct": round(rg_mean, 2), "rag_sd_pct": round(rg_sd, 2),
            "delta_pct": round(rg_mean - nr_mean, 2),
            "norag_reps": ";".join(f"{x:.1f}" for x in nr_accs),
            "rag_reps": ";".join(f"{x:.1f}" for x in rg_accs),
        })

    out_csv = os.path.join(OUT_DIR, "tier2_temperature_sensitivity.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    print("DONE! Saved:", out_csv, flush=True)


if __name__ == "__main__":
    main()
