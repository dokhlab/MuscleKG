#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "musclekg" / "paths.py").exists())))   # repo root
from musclekg import paths

from fig1a_interactive import render_fig1a_interactive
from fig1c_static import render_fig1c_static
from fig1c_curved import render_fig1c_curved
from fig_style import check_graphviz_font


def main():
    argparse.ArgumentParser(description="Generate MuscleKG summary figures.").parse_args()
    counts = paths.OUT_REPORTS / "counts"
    missing = [n for n in ("node_type_breakdown.csv", "edge_triple_breakdown.csv") if not (counts / n).exists()]
    if missing:
        sys.exit(f"{missing} not in {counts} — run scripts/analysis/graph_inventory.py first")

    ok, raw = check_graphviz_font()
    print(f"Roboto font resolved: {ok} ({raw.strip()})" if ok else
          f"WARNING: Roboto not found by fontconfig ({raw.strip()}); PNG/PDF will use a substitute font")

    base = str(paths.OUTPUT)                       # holds reports/counts (in) and reports/figures (out)
    _, _, out_1a = render_fig1a_interactive(base)
    print(f"Fig 1a -> {out_1a}")
    for name, render in (("Fig 1c static", render_fig1c_static), ("Fig 1c curved", render_fig1c_curved)):
        _, _, out_paths, _, report = render(base)
        for fmt, p in out_paths.items():
            engine, warning = report[fmt]
            print(f"{name} {fmt.upper()} -> {p} (engine: {engine})" + (f"\n  WARNING: {warning}" if warning else ""))


if __name__ == "__main__":
    main()
