#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Okabe-Ito colorblind-safe palette (matching musclekg/colors.py)
BLUE = "#0072B2"
ORANGE = "#E69F00"
VERMILION = "#D55E00"
BLUISH_GREEN = "#009E73"
SKY_BLUE = "#56B4E9"
PURPLE = "#CC79A7"
GREY = "#7F7F7F"


def main():
    argparse.ArgumentParser(description="Generate Figure 5 link prediction and KG-RAG panels.").parse_args()
    out_dir = Path("output/reports/figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Panel A: Link Prediction (r2_compareMetrics.csv, Table 3)
    models_lp = ["RotatE", "TransE", "ComplEx", "nsxComplEx", "ComplExBCE", "DistMult"]
    mrr = [0.2058, 0.1466, 0.1356, 0.1301, 0.1213, 0.1083]
    h1 = [0.1297, 0.0762, 0.0781, 0.0774, 0.0676, 0.0561]
    h3 = [0.2259, 0.1583, 0.1434, 0.1370, 0.1266, 0.1123]
    h10 = [0.3626, 0.2925, 0.2505, 0.2339, 0.2276, 0.2121]

    # Panel B: 3-Tier KG-RAG Evaluation (mean across Llama 3.1 8B, Qwen 2.5 14B, Phi-4 14B + individual points)
    tiers = [
        "Tier 1: Clinical\nVignettes\n(USMLE, n=562/178)",
        "Tier 2: Blind NL\nMuscle-Core\n(No ID, n=100)",
        "Tier 2: Blind NL\nNon-Muscle\n(No ID, n=100)",
        "Tier 3: Exact-ID\nMolecular + Abstain\n(n=200)",
    ]
    # [Llama 3.1 8B, Qwen 2.5 14B, Phi-4 14B]
    t_norag_pts = [
        [83.2, 81.5, 86.0],
        [55.0, 64.0, 58.0],
        [55.0, 61.0, 58.0],
        [61.0, 62.5, 57.5],
    ]
    t_rag_pts = [
        [79.2, 81.5, 87.1],
        [92.0, 92.0, 90.0],
        [98.0, 99.0, 97.0],
        [99.0, 100.0, 100.0],
    ]
    t_norag = [np.mean(p) for p in t_norag_pts]
    t_rag = [np.mean(p) for p in t_rag_pts]

    # Panel C: Tier 2 Blind Generalization by Task (n=50 per task: 25 muscle + 25 non-muscle) + Tier 3 Abstention (n=40)
    tasks = [
        "PTM Sites\n(Blind, n=50)\n[recall 80%]",
        "Subcellular Loc.\n(Blind, n=50)\n[recall 100%]",
        "Multi-Hop\n(Blind, n=50)\n[recall 80%]",
        "Complex Member\n(Blind, n=50)\n[recall 96%]",
        "Balanced Abstain\n(Exact-ID, n=40)\n[50% neg ctrl]",
    ]
    c_norag_pts = [
        [14.0, 28.0, 26.0],
        [54.0, 62.0, 48.0],
        [64.0, 68.0, 64.0],
        [88.0, 92.0, 94.0],
        [67.5, 65.0, 62.5],
    ]
    c_rag_pts = [
        [86.0, 86.0, 86.0],
        [100.0, 100.0, 100.0],
        [94.0, 96.0, 88.0],
        [100.0, 100.0, 100.0],
        [97.5, 100.0, 100.0],
    ]
    c_norag = [np.mean(p) for p in c_norag_pts]
    c_rag = [np.mean(p) for p in c_rag_pts]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.2,
        "axes.titlesize": 10.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.8,
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.8,
    })

    fig = plt.figure(figsize=(15.0, 9.4), dpi=300)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05], hspace=0.40, wspace=0.25)

    # --- Panel A: Link Prediction ---
    axA = fig.add_subplot(gs[0, 0])
    x = np.arange(len(models_lp))
    w = 0.2
    axA.bar(x - 1.5 * w, mrr, w, label="MRR", color=BLUE)
    axA.bar(x - 0.5 * w, h1, w, label="Hits@1", color=SKY_BLUE)
    axA.bar(x + 0.5 * w, h3, w, label="Hits@3", color=ORANGE)
    axA.bar(x + 1.5 * w, h10, w, label="Hits@10", color=BLUISH_GREEN)
    axA.set_xticks(x)
    axA.set_xticklabels(models_lp, rotation=20, ha="right", fontsize=8.5)
    axA.set_ylabel("Score")
    axA.set_ylim(0, 0.43)
    axA.set_title("A. Link Prediction on Held-Out Triples (1.5M Subgraph)", loc="left", pad=8)
    axA.grid(axis="y", alpha=0.25, linestyle="--")
    axA.spines[["top", "right"]].set_visible(False)
    axA.legend(frameon=False, ncol=4, fontsize=8, loc="upper right")
    axA.text(0 - 1.5 * w, 0.212, "0.21", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=BLUE)
    axA.text(0 + 1.5 * w, 0.369, "0.36", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=BLUISH_GREEN)

    # --- Panel B: 3-Tier KG-RAG Contrast ---
    axB = fig.add_subplot(gs[0, 1])
    xb = np.arange(len(tiers))
    wb = 0.34
    axB.bar(xb - wb / 2, t_norag, wb, label="No-RAG (mean of 3 LLMs)", color="#C8D6E5", edgecolor="#333333", lw=0.7)
    axB.bar(xb + wb / 2, t_rag, wb, label="MuscleKG-RAG (mean of 3 LLMs)", color=BLUE, edgecolor="#333333", lw=0.7)

    markers = [("o", "Llama 3.1 8B", VERMILION), ("s", "Qwen 2.5 14B", ORANGE), ("^", "Phi-4 14B", BLUISH_GREEN)]
    offsets = [-0.07, 0.0, 0.07]
    for m_idx, (mk, mname, col) in enumerate(markers):
        axB.scatter(xb - wb / 2 + offsets[m_idx], [p[m_idx] for p in t_norag_pts], marker=mk, s=38, color=col, edgecolor="black", lw=0.5, zorder=5, label=mname)
        axB.scatter(xb + wb / 2 + offsets[m_idx], [p[m_idx] for p in t_rag_pts], marker=mk, s=38, color=col, edgecolor="black", lw=0.5, zorder=5)

    deltas = ["n.s. / −4%", "+32.3%***", "+40.0%***", "+39.3%***"]
    for i in range(len(tiers)):
        axB.text(xb[i] - wb / 2, max(t_norag_pts[i]) + 2.5, f"{t_norag[i]:.1f}%", ha="center", va="bottom", fontsize=8, color="#333333")
        axB.text(xb[i] + wb / 2, max(t_rag_pts[i]) + 2.5, f"{t_rag[i]:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold", color=BLUE)
        axB.text(xb[i], 113, deltas[i], ha="center", va="bottom", fontsize=8, fontweight="bold", color=GREY if i == 0 else BLUE)

    axB.set_xticks(xb)
    axB.set_xticklabels(tiers, fontsize=8.3)
    axB.set_ylabel("Accuracy (%)")
    axB.set_ylim(0, 128)
    axB.set_title("B. 3-Tier KG-RAG Evaluation: Clinical vs. Blind NL vs. Exact-ID", loc="left", pad=8)
    axB.grid(axis="y", alpha=0.25, linestyle="--")
    axB.spines[["top", "right"]].set_visible(False)
    axB.legend(frameon=True, facecolor="white", edgecolor="#DDDDDD", framealpha=0.95, ncol=2, fontsize=7.6, loc="lower left")

    # --- Panel C: Task Breakdown ---
    axC = fig.add_subplot(gs[1, :])
    xc = np.arange(len(tasks))
    wc = 0.32
    axC.bar(xc - wc / 2, c_norag, wc, label="No-RAG (mean of 3 LLMs)", color=SKY_BLUE, edgecolor="#333333", lw=0.7, alpha=0.9)
    axC.bar(xc + wc / 2, c_rag, wc, label="MuscleKG-RAG (mean of 3 LLMs)", color=BLUE, edgecolor="#333333", lw=0.7)

    for m_idx, (mk, mname, col) in enumerate(markers):
        axC.scatter(xc - wc / 2 + offsets[m_idx], [p[m_idx] for p in c_norag_pts], marker=mk, s=42, color=col, edgecolor="black", lw=0.5, zorder=5, label=mname)
        axC.scatter(xc + wc / 2 + offsets[m_idx], [p[m_idx] for p in c_rag_pts], marker=mk, s=42, color=col, edgecolor="black", lw=0.5, zorder=5)

    for i in range(len(tasks)):
        axC.text(xc[i] - wc / 2, max(c_norag_pts[i]) + 2.5, f"{c_norag[i]:.1f}%", ha="center", va="bottom", fontsize=8.5, color="#333333")
        axC.text(xc[i] + wc / 2, max(c_rag_pts[i]) + 2.5, f"{c_rag[i]:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=BLUE)

    axC.axhline(25.0, color=GREY, linestyle=":", lw=1.0, label="4-option chance (25%)")
    axC.set_xticks(xc)
    axC.set_xticklabels(tasks, fontsize=9.0)
    axC.set_ylabel("Accuracy (%)")
    axC.set_ylim(0, 120)
    axC.set_title("C. Per-Task Molecular Accuracy Under Blind Mixed-Relation Retrieval (Tier 2) & Balanced Abstention (Tier 3)", loc="left", pad=8)
    axC.grid(axis="y", alpha=0.25, linestyle="--")
    axC.spines[["top", "right"]].set_visible(False)
    axC.legend(frameon=True, facecolor="white", edgecolor="#DDDDDD", framealpha=0.95, ncol=3, fontsize=8.2, loc="lower right")

    for ext in ("png", "pdf"):
        out_path = out_dir / f"esd_xxx26-Figure5_updated.{ext}"
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
