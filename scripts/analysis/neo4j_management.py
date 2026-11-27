#!/usr/bin/env python3
import os
import sys
import argparse
import logging
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from neo4j import GraphDatabase

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "musclekg" / "paths.py").exists())))   # repo root
from musclekg import paths
import ontology

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

from musclekg.colors import (NODE_COLORS, DEFAULT_NODE_COLOR as DEFAULT_COLOR, PRIMARY, SECONDARY, ACCENT,  # noqa: E402
                             NEUTRAL, INK, EDGE_COLOR, EDGE_HIGHLIGHT)


def run_query(driver, query, params=None):
    with driver.session() as session:
        result = session.run(query, params or {})
        return pd.DataFrame(result.data())


def create_indexes(driver):
    indexes = [
        "CREATE INDEX IF NOT EXISTS FOR (n:Node) ON (n.canonical_node_id)",
        "CREATE INDEX IF NOT EXISTS FOR (n:Node) ON (n.entity_type)",
        "CREATE INDEX IF NOT EXISTS FOR (n:Node) ON (n.node_type)",
        "CREATE INDEX IF NOT EXISTS FOR (n:Node) ON (n.name)",
        "CREATE INDEX IF NOT EXISTS FOR (r:RELATIONSHIP) ON (r.confidence_mean)",
        "CREATE INDEX IF NOT EXISTS FOR (r:RELATIONSHIP) ON (r.relation)",
    ]
    logger.info("Creating indexes...")
    with driver.session() as session:
        for q in indexes:
            try:
                session.run(q)
                logger.info(f"  ok: {q}")
            except Exception as e:
                if "already exists" in str(e):
                    logger.info(f"  already exists: {q[:60]}...")
                else:
                    logger.warning(f"  failed: {q[:60]}... -> {e}")
    logger.info("Index creation complete.")


def confidence_report(driver, out_dir: Path, threshold: float = 0.70, bins: int = 20):
    conf_hist = run_query(driver, """
        MATCH ()-[r]->() WHERE r.confidence_mean IS NOT NULL
        WITH CASE WHEN r.confidence_mean >= 1.0 THEN $bins - 1
                  ELSE toInteger(floor(r.confidence_mean * $bins)) END AS bin
        RETURN bin, count(*) AS n_edges ORDER BY bin
    """, {"bins": bins})
    conf_hist["bin_start"] = conf_hist["bin"] / bins
    conf_hist["pct"] = 100 * conf_hist["n_edges"] / conf_hist["n_edges"].sum()

    conf_overall = run_query(driver, """
        MATCH ()-[r]->()
        RETURN count(r) AS n_edges, count(r.confidence_mean) AS n_with_confidence,
               round(avg(r.confidence_mean), 3) AS mean,
               round(percentileCont(r.confidence_mean, 0.05), 3) AS p05,
               round(percentileCont(r.confidence_mean, 0.25), 3) AS p25,
               round(percentileCont(r.confidence_mean, 0.50), 3) AS median,
               round(percentileCont(r.confidence_mean, 0.75), 3) AS p75,
               round(percentileCont(r.confidence_mean, 0.95), 3) AS p95,
               round(100.0 * count(CASE WHEN r.confidence_mean >= $thr THEN 1 END) / count(r), 1) AS pct_at_or_above_threshold
    """, {"thr": threshold})

    def conf_by(group_expr, label):
        return run_query(driver, f"""
            MATCH ()-[r]->() WHERE r.confidence_mean IS NOT NULL
            WITH {group_expr} AS {label}, r.confidence_mean AS c
            RETURN {label}, count(*) AS n_edges,
                   round(percentileCont(c, 0.05), 3) AS p05, round(percentileCont(c, 0.25), 3) AS p25,
                   round(percentileCont(c, 0.50), 3) AS median, round(percentileCont(c, 0.75), 3) AS p75,
                   round(percentileCont(c, 0.95), 3) AS p95,
                   round(100.0 * count(CASE WHEN c >= $thr THEN 1 END) / count(*), 1) AS pct_at_or_above_threshold
        """, {"thr": threshold})

    # relationship_type has an ontology mapping (Genomic -> Clinical), so order by that, not by count;
    # source is a database name with no ontology mapping, so keep it in its original count-based order.
    conf_by_type = ontology.order_by_ontology(conf_by("type(r)", "relationship_type"), "relationship_type", kind="edge")
    conf_by_source = conf_by("coalesce(r.source, 'unknown')", "source").sort_values(
        ["median", "n_edges"], ascending=False).reset_index(drop=True)

    logger.info(f"Overall (threshold {threshold}):\n{conf_overall.to_string(index=False)}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw={"width_ratios": [1, 1.3]})
    ax1.bar(conf_hist["bin_start"], conf_hist["pct"], width=1 / bins, align="edge", color=PRIMARY, edgecolor="white")
    ax1.axvline(threshold, color=ACCENT, ls="--", lw=1.5, label=f"retriever threshold {threshold}")
    ax1.set(xlim=(0, 1), xlabel="confidence_mean", ylabel="% of edges", title="Edge confidence distribution")
    ax1.legend(frameon=False)

    spread = conf_by_type.iloc[::-1]   # ontology order, Genomic at the top
    y = range(len(spread))
    ax2.hlines(y, spread["p05"], spread["p95"], color=NEUTRAL, lw=1)
    ax2.barh(y, spread["p75"] - spread["p25"], left=spread["p25"], height=0.6, color=SECONDARY)
    ax2.scatter(spread["median"], y, color=INK, s=14, zorder=3)
    ax2.axvline(threshold, color=ACCENT, ls="--", lw=1.5)
    ax2.set_yticks(list(y))
    ax2.set_yticklabels([f"{r} ({n:,})" for r, n in zip(spread["relationship_type"], spread["n_edges"])], fontsize=8)
    ax2.set(xlim=(0, 1), xlabel="confidence_mean", title="By relationship type, ontology level (p05-p95, IQR, median)")
    plt.tight_layout()

    for name, df in [("confidence_hist", conf_hist), ("confidence_overall", conf_overall),
                      ("confidence_by_type", conf_by_type), ("confidence_by_source", conf_by_source)]:
        path = paths.out("reports", "metrics", f"{name}.csv")
        df.to_csv(path, index=False)
    fig_path = paths.out("reports", "figures", "confidence_distribution.png")
    fig.savefig(fig_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved confidence tables -> {paths.OUT_REPORTS / 'metrics'}, figure -> {fig_path}")


def _load_type_pair_agg():
    counts = paths.OUT_REPORTS / "counts"
    missing = [n for n in ("edge_triple_breakdown.csv", "node_type_breakdown.csv") if not (counts / n).exists()]
    if missing:
        raise FileNotFoundError(f"{missing} not in {counts}: run scripts/analysis/graph_inventory.py first")
    edge_table = (pd.read_csv(counts / "edge_triple_breakdown.csv")
                  .rename(columns={"edge_type": "rel_type", "n_edges": "count"}))
    source_summary = (pd.read_csv(counts / "node_type_breakdown.csv")
                      .rename(columns={"entity_type": "node_type", "n_nodes": "node_count"}))
    agg = (edge_table.groupby(["source_type", "target_type"], as_index=False)
           .agg(total_count=("count", "sum"),
                rel_types=("rel_type", lambda x: ", ".join(sorted(set(x)))),
                n_rel_types=("rel_type", "nunique")))
    return agg, source_summary


def viz_pyvis(out_path: Path = None):
    from pyvis.network import Network
    agg, source_summary = _load_type_pair_agg()

    cnt_min, cnt_max = agg["total_count"].min(), agg["total_count"].max()
    min_w, max_w = 5, 30.0

    def scale_width(v):
        return (min_w + max_w) / 2 if cnt_max == cnt_min else min_w + (max_w - min_w) * (v - cnt_min) / (cnt_max - cnt_min)

    node_cnt = source_summary.set_index("node_type")["node_count"].to_dict()
    cnt_vals = np.array(list(node_cnt.values()))
    cmin, cmax = cnt_vals.min(), cnt_vals.max()

    def scale_node_size(nt):
        c = node_cnt.get(nt, cmin)
        return 60 if cmax == cmin else 80 + 120 * (c - cmin) / (cmax - cmin)

    net = Network(height="700px", width="100%", bgcolor="#1a1a2e", font_color="white",
                  notebook=False, cdn_resources="in_line")
    for nt in sorted(set(agg["source_type"]) | set(agg["target_type"])):
        net.add_node(nt, label=nt, color=NODE_COLORS.get(nt, DEFAULT_COLOR), size=scale_node_size(nt),
                     shape="dot", borderWidth=2, borderWidthSelected=4,
                     font={"size": 22, "color": "black", "face": "Arial", "bold": True, "vadjust": 0})
    for _, row in agg.iterrows():
        net.add_edge(row["source_type"], row["target_type"], width=scale_width(row["total_count"]),
                     title=(f"<b>{row['source_type']} -> {row['target_type']}</b><br>"
                            f"Total connections: {row['total_count']:,}<br>"
                            f"Relationship types ({row['n_rel_types']}):<br>" +
                            "<br>".join(sorted(row["rel_types"].split(", ")))),
                     color={"color": EDGE_COLOR, "highlight": EDGE_HIGHLIGHT, "opacity": 0.85},
                     font={"size": 11, "color": NEUTRAL, "align": "middle"},
                     smooth={"type": "curvedCW", "roundness": 0.2},
                     arrows={"to": {"enabled": True, "scaleFactor": 0.8}})
    net.barnes_hut(gravity=-35000, central_gravity=0.02, spring_length=300, spring_strength=0.005,
                   damping=0.2, overlap=1.5)
    out = str(out_path or paths.out("figures", "simplified1c.html"))
    net.write_html(out, open_browser=False, notebook=False)
    logger.info(f"Interactive graph -> {out}")


def viz_graphviz(out_path: Path = None):
    from graphviz import Digraph
    agg, source_summary = _load_type_pair_agg()

    node_counts = source_summary.set_index("node_type")["node_count"].to_dict()
    deg_triples = {nt: 0 for nt in node_counts}
    for row in agg.itertuples():
        a, b, total = row.source_type, row.target_type, int(row.total_count)
        deg_triples[a] = deg_triples.get(a, 0) + total
        if b != a:
            deg_triples[b] = deg_triples.get(b, 0) + total

    cnt_min, cnt_max = agg.total_count.min(), agg.total_count.max()

    def scale_edge(v):
        return np.interp(v, [cnt_min, cnt_max], [1.5, 8])

    node_size_range = (1, 3)
    dvals = np.array(list(deg_triples.values()), float)
    dmin, dmax = dvals.min(), dvals.max()

    def scale_node(d):
        if dmax == dmin:
            return f"{sum(node_size_range) / 2:.2f}"
        return f"{np.interp(d, [dmin, dmax], node_size_range):.2f}"

    def wrap_label(label):
        return "\n".join(textwrap.wrap(label, width=12))

    label_overrides = {"SubcellularLocation": "Subcell", "SecretomeLocation": "SecLoc"}

    dot = Digraph("NodeTypeGraph", engine="neato")
    dot.attr(overlap="prism", splines="curved", outputorder="edgesfirst", bgcolor="white", pad="0.25")
    dot.attr("node", shape="circle", style="filled", color="#444444", penwidth="1.3",
             fontname="Roboto", fontsize="18", fontcolor="black", fixedsize="true")
    dot.attr("edge", color=EDGE_COLOR, arrowsize="1", arrowhead="normal")

    for nt in sorted(node_counts):
        diameter = scale_node(deg_triples[nt])
        label = wrap_label(label_overrides.get(nt, nt))
        dot.node(nt, label=label, width=diameter, height=diameter, fillcolor=NODE_COLORS.get(nt, DEFAULT_COLOR),
                  tooltip=f"{nt}\ndegree {deg_triples[nt]:,}  |  {node_counts[nt]:,} nodes")
    for _, row in agg.iterrows():
        dot.edge(row.source_type, row.target_type, penwidth=f"{scale_edge(row.total_count):.2f}",
                  tooltip=(f"{row.source_type} -> {row.target_type}\n{row.total_count:,} triples\n\n" +
                           "\n".join(sorted(row.rel_types.split(", ")))))

    out = str(out_path or paths.out("figures", "simplified_graphviz"))
    dot.render(out, format="svg", cleanup=True)
    dot.render(out, format="png", cleanup=True)
    logger.info(f"Saved {out}.svg, {out}.png")


def main():
    parser = argparse.ArgumentParser(description="Neo4j indexes, confidence report, and node-type-graph visualizations")
    parser.add_argument("--uri", default=os.environ.get("NEO4J_URI", "bolt://localhost:7690"))
    parser.add_argument("--username", default=os.environ.get("NEO4J_USER", "neo4j"))
    parser.add_argument("--password", default=os.environ.get("NEO4J_PASSWORD", "musclekg_password_2026"))
    parser.add_argument("--create-indexes", action="store_true")
    parser.add_argument("--confidence-report", action="store_true")
    parser.add_argument("--confidence-threshold", type=float, default=0.70)
    parser.add_argument("--viz-pyvis", action="store_true", help="needs output/reports/counts/ from graph_inventory.py (run it first)")
    parser.add_argument("--viz-graphviz", action="store_true", help="same prerequisite as --viz-pyvis")
    parser.add_argument("--all", action="store_true", help="run every step above")
    args = parser.parse_args()

    if not any([args.create_indexes, args.confidence_report, args.viz_pyvis, args.viz_graphviz, args.all]):
        parser.error("Nothing to do — pass at least one of --create-indexes / --confidence-report / "
                      "--viz-pyvis / --viz-graphviz / --all")

    driver = GraphDatabase.driver(args.uri, auth=(args.username, args.password))
    driver.verify_connectivity()
    logger.info(f"Connected to Neo4j at {args.uri}")
    try:
        if args.create_indexes or args.all:
            create_indexes(driver)
        if args.confidence_report or args.all:
            confidence_report(driver, paths.OUTPUT, threshold=args.confidence_threshold)
        if args.viz_pyvis or args.all:
            viz_pyvis()
        if args.viz_graphviz or args.all:
            viz_graphviz()
    finally:
        driver.close()


if __name__ == "__main__":
    main()
