from pathlib import Path

import numpy as np
import pandas as pd

from fig_style import (
    DEFAULT_NODE_COLOR,
    EDGE_COLOR,
    GRAPHVIZ_FONTNAME,
    GRAPHVIZ_FONTNAME_BOLD,
    NODE_COLORS,
    POWERPOINT_SLIDE_HEIGHT_IN,
    POWERPOINT_SLIDE_WIDTH_IN,
    aggregate_edges_by_type_pair,
    check_graphviz_font,
    edge_type_breakdown,
    inject_svg_google_font,
    load_entity_type_tables,
    split_compound_label,
)

TARGET_HEIGHT_FRACTION = 0.6
TARGET_HEIGHT_IN = POWERPOINT_SLIDE_HEIGHT_IN * TARGET_HEIGHT_FRACTION  # 4.5in
MAX_WIDTH_IN = POWERPOINT_SLIDE_WIDTH_IN  # one full 16:9 slide-width, as a horizontal safety cap

# Graphviz's PDF output (via its cairo backend) adds a fixed margin on top of
# whatever "size" asks for -- confirmed empirically in this sandbox across
# three different size/aspect-ratio combinations: the rendered PDF page was
# consistently exactly 1.0in LARGER than the SVG/PNG in *both* width and
# height every time, regardless of which dimension was the binding one or
# what "pad" was set to. SVG and PNG matched the requested size exactly in
# every test; only PDF was offset, by the same fixed amount each time. This
# constant compensates for that by shrinking the "size" box specifically for
# the PDF render, so the final PDF page still ends up at target_height_in.
# Caveat: this was measured against this sandbox's Graphviz 2.43.0 -- it is
# NOT re-verified against whatever Graphviz build Redbuddy has. If the
# delivered fig1c_static.pdf's page height isn't ~4.5in, this constant needs
# adjusting for that machine's Graphviz build (check with `pdfinfo
# fig1c_static.pdf` or your PDF viewer's document-properties page-size field).
PDF_BACKEND_MARGIN_IN = 1.0

# Graphviz's PNG export defaults to 96 dpi (confirmed: a 4.5in-tall render
# came out as a 432px-tall PNG, i.e. exactly 96 px/in) -- fine on a laptop
# screen at 100% zoom, but soft/pixelated once that PNG is dropped into a
# PowerPoint slide or a manuscript and viewed larger, especially on the
# smaller nodes' 18pt labels. "dpi" only changes how many pixels the SAME
# physical size (set by "size" above) gets rasterized into -- it does not
# change node/label sizes or layout, and it has no effect on SVG or PDF,
# which are already vector/resolution-independent. 300 is standard print
# quality (300 * 4.5in = 1350px tall).
PNG_DPI = 300


def build_fig1c_graph(
    edge_table,
    node_table,
    fontname=GRAPHVIZ_FONTNAME,
    node_fontname=GRAPHVIZ_FONTNAME,
    engine="neato",
    edge_width_range=(3, 8),
    node_diameter_range=(1, 3),
    target_height_in=TARGET_HEIGHT_IN,
    max_width_in=MAX_WIDTH_IN,
):
    from graphviz import Digraph

    agg = aggregate_edges_by_type_pair(edge_table)
    breakdown = edge_type_breakdown(edge_table)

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

    dot = Digraph("Fig1cStatic", engine=engine)
    dot.attr(
        overlap="prism",
        splines="true",
        outputorder="edgesfirst",
        bgcolor="white",
        pad="0.25",
        # "!" forces scaling (up or down) so the drawing's height hits
        # target_height_in exactly, preserving aspect ratio; max_width_in is
        # a ceiling so an unusually wide layout can't overflow a slide.
        size=f"{max_width_in},{target_height_in}!",
    )
    dot.attr(
        "node",
        shape="circle",
        style="filled",
        penwidth="0",  # no border -- was color="#444444", penwidth="1.3"
        fontname=node_fontname,
        fontsize="18",
        fontcolor="black",
        fixedsize="true",
    )
    dot.attr(
        "edge",
        color=EDGE_COLOR,
        arrowsize="0.8",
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
        pair = (row["source_type"], row["target_type"])
        rel_lines = "\n".join(
            f"{edge_type}: {count:,}" for edge_type, count in breakdown.get(pair, [])
        )
        dot.edge(
            row["source_type"],
            row["target_type"],
            penwidth=f"{scale_edge(row['total_count']):.2f}",
            tooltip=(
                f"{row['source_type']} → {row['target_type']}\n"
                f"{row['total_count']:,} edges\n\n{rel_lines}"
            ),
        )

    return dot, agg


def _render_one_format(dot, figures_dir, out_name, fmt, fallback_engine="dot"):
    import graphviz

    try:
        dot.render(str(figures_dir / out_name), format=fmt, cleanup=True)
        return dot.engine, None
    except graphviz.CalledProcessError as exc:
        stderr = (exc.stderr or b"").decode(errors="ignore")
        if "no layout engine support" not in stderr.lower():
            raise  # a different failure - don't mask it with a fallback

        warning = (
            f"Graphviz engine '{dot.engine}' is not registered on this machine "
            f"(fc-match-style silent substitution does NOT apply here - this is "
            f"a hard error, which is why you saw it). Raw error: {stderr.strip()!r}\n"
            f"Falling back to engine='{fallback_engine}' so this figure still "
            f"renders, but the layout will look different (more hierarchical, "
            f"less spread out) than the original neato version until this is "
            f"fixed.\n"
            f"Likely fix: run `dot -c` in the same Python environment that "
            f"renders this notebook (regenerates Graphviz's plugin registry - "
            f"a known issue after a conda/miniforge install or an env that was "
            f"copied/relocated). After that, re-run this cell; if it now says "
            f"engine_used='neato' the fix worked."
        )
        original_engine = dot.engine
        dot.engine = fallback_engine
        dot.render(str(figures_dir / out_name), format=fmt, cleanup=True)
        dot.engine = original_engine  # restore so the next format tries neato again
        return fallback_engine, warning


def render_fig1c_static(
    base_path, out_name="fig1c_static", formats=("svg", "png", "pdf"),
    fallback_engine="dot",
    target_height_in=TARGET_HEIGHT_IN,
    max_width_in=MAX_WIDTH_IN,
    pdf_margin_compensation_in=PDF_BACKEND_MARGIN_IN,
    png_dpi=PNG_DPI,
):
    edge_table, node_table = load_entity_type_tables(base_path)
    dot, agg = build_fig1c_graph(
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
            # override the graph's "size" just for this render -- dot.attr()
            # appends a new statement rather than replacing the old one, and
            # the LAST statement for a given attribute wins at render time
            dot.attr(size=compensated_size)
        elif fmt == "png":
            dot.attr(dpi=str(png_dpi))
        render_report[fmt] = _render_one_format(
            dot, figures_dir, out_name, fmt, fallback_engine=fallback_engine
        )
        if fmt == "pdf":
            # restore so any format rendered after this one (if the caller
            # passed a non-default `formats` order) isn't affected
            dot.attr(size=f"{max_width_in},{target_height_in}!")
        elif fmt == "png":
            dot.attr(dpi="96")  # restore Graphviz's default for any later format

    if "svg" in out_paths:
        inject_svg_google_font(out_paths["svg"])

    font_check = check_graphviz_font()
    return dot, agg, out_paths, font_check, render_report
