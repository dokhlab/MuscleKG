from pathlib import Path

import numpy as np

from fig_style import (
    DEFAULT_NODE_COLOR,
    GRAPHVIZ_FONTNAME,
    NODE_COLORS,
    POWERPOINT_SLIDE_HEIGHT_IN,
    aggregate_edges_by_type_pair,
    check_graphviz_font,
    edge_type_breakdown,
    inject_svg_google_font,
    load_entity_type_tables,
    split_compound_label,
)
from fig1c_static import (
    MAX_WIDTH_IN,
    PDF_BACKEND_MARGIN_IN,
    PNG_DPI,
    _render_one_format,
)

# .65 of a PowerPoint slide's height (4.875in), per request -- changed from
# an earlier .5 (half, 3.75in). This variant's own target, independent of
# fig1c_static's 6/10ths (4.5in).
TARGET_HEIGHT_FRACTION = 0.65
TARGET_HEIGHT_IN = POWERPOINT_SLIDE_HEIGHT_IN * TARGET_HEIGHT_FRACTION  # 4.875in

# ~30% larger than fig1c_static's node_diameter_range=(1, 3), per request
# ("make all the node sizes a bit bigger").
NODE_DIAMETER_RANGE = (1.3, 3.9)

# Bumped from fig1c_static's 0.8 -- larger nodes make a same-size arrowhead
# relatively harder to spot where it meets the node, so this compensates.
ARROW_SIZE = 1.1

# Raw Graphviz "fontsize" value, same mechanism as fig1c_static -- see
# module docstring's "tried and reverted" note for why this isn't
# solved/inflated to an exact effective size. 18 -> 20 -> 24 (most recent
# bump alongside the compact-spread layout below, which makes room for it).
NODE_FONTSIZE = 24

# Regular edge color (same as fig1c_static) vs. a darker shade reserved for
# self-loops (e.g. Protein-Protein), per request ("make self-loops have a
# darker blue shade than the others") -- makes a type's self-relationships
# visually distinct from its relationships to other types at a glance.
from musclekg.colors import EDGE_COLOR, EDGE_HIGHLIGHT as SELF_LOOP_EDGE_COLOR   # shared palette (musclekg/colors.py)

# Self-loops get a fixed, modest penwidth instead of being scaled by edge
# count like regular edges (edge_width_range). Found by real-render testing
# while adding the darker self-loop color above: a self-loop's radius is
# tiny and fixed regardless of the node it's on, so scaling its stroke up
# to the same max width as a long regular edge (up to 8pt) makes the stroke
# nearly as wide as the whole loop -- it renders as a solid dark blob, not
# a visible loop with an arrowhead, confirmed worst on Protein-Protein
# (this test data's highest-count edge, so it hit edge_width_range's max).
# A fixed, thinner width reads as a clean small loop at every self-loop,
# regardless of that type's edge count.
SELF_LOOP_PENWIDTH = 2.5

# Graph-level neato "K" (idealized spring length between connected nodes,
# Graphviz default 0.3) -- lowered to compact the overall layout, per
# request ("reduce the spread of the nodes"). 0.3 -> 0.25.
GRAPH_K = 0.25

# Per-edge "len" (ideal edge length in inches) for degree-1 ("leaf") types
# -- pulls a type that connects to only one other type in close, since it
# doesn't need to sit out at the same radius as a many-connection hub type.
LEAF_EDGE_LEN = 0.6

# Per-edge "len" for every other non-leaf, non-self-loop edge -- slightly
# below neato's natural layout length, per request ("keep edge lengths for
# non-leaves at 1").
NORMAL_EDGE_LEN = 1.0


def _compute_degree(agg):
    neighbors = {}
    for _, row in agg.iterrows():
        s, t = row["source_type"], row["target_type"]
        if s != t:
            neighbors.setdefault(s, set()).add(t)
            neighbors.setdefault(t, set()).add(s)
    all_types = set(agg["source_type"]) | set(agg["target_type"])
    return {nt: len(neighbors.get(nt, set())) for nt in all_types}


def build_fig1c_curved_graph(
    edge_table,
    node_table,
    fontname=GRAPHVIZ_FONTNAME,
    node_fontname=GRAPHVIZ_FONTNAME,
    node_fontsize=NODE_FONTSIZE,
    engine="neato",
    edge_width_range=(3, 8),
    node_diameter_range=NODE_DIAMETER_RANGE,
    arrowsize=ARROW_SIZE,
    target_height_in=TARGET_HEIGHT_IN,
    max_width_in=MAX_WIDTH_IN,
    graph_k=GRAPH_K,
    leaf_edge_len=LEAF_EDGE_LEN,
    normal_edge_len=NORMAL_EDGE_LEN,
):
    from graphviz import Digraph

    agg = aggregate_edges_by_type_pair(edge_table)
    breakdown = edge_type_breakdown(edge_table)
    degree = _compute_degree(agg)

    cnt_min, cnt_max = agg["total_count"].min(), agg["total_count"].max()
    min_w, max_w = edge_width_range

    def scale_edge(v):
        if cnt_max == cnt_min:
            return (min_w + max_w) / 2
        return np.interp(v, [cnt_min, cnt_max], [min_w, max_w])

    node_counts = node_table.set_index("entity_type")["n_nodes"].to_dict()
    vals = np.array(list(node_counts.values()))
    vmin, vmax = vals.min(), vals.max()
    min_d, max_d = node_diameter_range

    def scale_node(nt):
        c = node_counts.get(nt, vmin)
        if vmax == vmin:
            return (min_d + max_d) / 2
        return np.interp(c, [vmin, vmax], [min_d, max_d])

    dot = Digraph("Fig1cCurved", engine=engine)
    dot.attr(
        overlap="prism",
        # "curved" draws every edge as a smooth arc instead of
        # fig1c_static's spline-routed-but-mostly-straight lines
        # (splines="true") -- a deliberately different look for the same
        # data, not a routing/overlap-avoidance change.
        splines="curved",
        outputorder="edgesfirst",
        bgcolor="white",
        pad="0.25",
        K=str(graph_k),
        size=f"{max_width_in},{target_height_in}!",
    )
    dot.attr(
        "node",
        shape="circle",
        style="filled",
        penwidth="0",  # no border, same as fig1c_static
        fontname=node_fontname,
        fontsize=str(node_fontsize),
        fontcolor="black",
        fixedsize="true",
    )
    dot.attr(
        "edge",
        color=EDGE_COLOR,
        arrowsize=str(arrowsize),
        arrowhead="normal",
        fontname=fontname,
    )

    all_types = sorted(set(agg["source_type"]) | set(agg["target_type"]))
    for nt in all_types:
        diameter = scale_node(nt)
        dot.node(
            nt,
            label=split_compound_label(nt),
            width=f"{diameter:.2f}",
            height=f"{diameter:.2f}",
            fillcolor=NODE_COLORS.get(nt, DEFAULT_NODE_COLOR),
            tooltip=f"{nt}\n{node_counts.get(nt, 0):,} nodes",
        )

    for _, row in agg.iterrows():
        source_type, target_type = row["source_type"], row["target_type"]
        pair = (source_type, target_type)
        rel_lines = "\n".join(
            f"{edge_type}: {count:,}" for edge_type, count in breakdown.get(pair, [])
        )
        is_self_loop = source_type == target_type
        # A "leaf" edge touches at least one degree-1 type -- pulled in
        # close since that type has nowhere else it needs room to reach.
        is_leaf_edge = (not is_self_loop) and (
            degree.get(source_type, 0) == 1 or degree.get(target_type, 0) == 1
        )

        edge_kwargs = dict(
            penwidth=(
                f"{SELF_LOOP_PENWIDTH}" if is_self_loop
                else f"{scale_edge(row['total_count']):.2f}"
            ),
            color=SELF_LOOP_EDGE_COLOR if is_self_loop else EDGE_COLOR,
            tooltip=(
                f"{source_type} → {target_type}\n"
                f"{row['total_count']:,} edges\n\n{rel_lines}"
            ),
        )
        if is_leaf_edge:
            edge_kwargs["len"] = str(leaf_edge_len)
        elif not is_self_loop:
            edge_kwargs["len"] = str(normal_edge_len)

        dot.edge(source_type, target_type, **edge_kwargs)

    return dot, agg


def render_fig1c_curved(
    base_path, out_name="fig1c_curved", formats=("svg", "png", "pdf"),
    fallback_engine="dot",
    target_height_in=TARGET_HEIGHT_IN,
    max_width_in=MAX_WIDTH_IN,
    pdf_margin_compensation_in=PDF_BACKEND_MARGIN_IN,
    png_dpi=PNG_DPI,
):
    edge_table, node_table = load_entity_type_tables(base_path)
    dot, agg = build_fig1c_curved_graph(
        edge_table, node_table,
        target_height_in=target_height_in, max_width_in=max_width_in,
    )

    figures_dir = Path(base_path) / "reports" / "figures"
    out_paths = {}
    render_report = {}
    compensated_size = (
        f"{max_width_in - pdf_margin_compensation_in},"
        f"{target_height_in - pdf_margin_compensation_in}!"
    )
    for fmt in formats:
        out_paths[fmt] = figures_dir / f"{out_name}.{fmt}"
        if fmt == "pdf":
            dot.attr(size=compensated_size)
        elif fmt == "png":
            dot.attr(dpi=str(png_dpi))
        render_report[fmt] = _render_one_format(
            dot, figures_dir, out_name, fmt, fallback_engine=fallback_engine
        )
        if fmt == "pdf":
            dot.attr(size=f"{max_width_in},{target_height_in}!")
        elif fmt == "png":
            dot.attr(dpi="96")

    if "svg" in out_paths:
        inject_svg_google_font(out_paths["svg"])

    font_check = check_graphviz_font()
    return dot, agg, out_paths, font_check, render_report
