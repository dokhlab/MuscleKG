from pathlib import Path

import numpy as np

from fig_style import (
    DEFAULT_NODE_COLOR,
    EDGE_COLOR,
    EDGE_HIGHLIGHT,
    NEUTRAL,
    FONT_STACK_CSS,
    NODE_COLORS,
    POWERPOINT_SLIDE_HEIGHT_IN,
    POWERPOINT_SLIDE_WIDTH_IN,
    SCREEN_DPI,
    aggregate_edges_by_type_pair,
    edge_type_breakdown,
    enable_html_tooltips,
    load_entity_type_tables,
    split_compound_label_lines,
)

# kept as aliases so existing calls/imports of these names still work
load_fig1a_data = load_entity_type_tables
build_fig1a_aggregates = aggregate_edges_by_type_pair

TARGET_HEIGHT_FRACTION = 0.6
TARGET_HEIGHT_PX = round(POWERPOINT_SLIDE_HEIGHT_IN * TARGET_HEIGHT_FRACTION * SCREEN_DPI)  # 432px
MAX_WIDTH_PX = round(POWERPOINT_SLIDE_WIDTH_IN * SCREEN_DPI)  # 1280px


def _multiline_label(label):
    return "\n".join(split_compound_label_lines(label))


def _node_hover_details(agg, node_cnt):
    edge_total = {}
    neighbors = {}

    for _, row in agg.iterrows():
        s, t, c = row["source_type"], row["target_type"], row["total_count"]
        if s == t:
            edge_total[s] = edge_total.get(s, 0) + c
            neighbors.setdefault(s, set()).add(s)
        else:
            edge_total[s] = edge_total.get(s, 0) + c
            edge_total[t] = edge_total.get(t, 0) + c
            neighbors.setdefault(s, set()).add(t)
            neighbors.setdefault(t, set()).add(s)

    titles = {}
    for nt in set(agg["source_type"]) | set(agg["target_type"]):
        conn = sorted(neighbors.get(nt, []))
        titles[nt] = (
            f"<b>{nt}</b><br>"
            f"Node count: {node_cnt.get(nt, 0):,}<br>"
            f"Edges touching this type: {edge_total.get(nt, 0):,}<br>"
            f"Degree: {len(conn)}<br>"
            f"Connected to:<br>" + "<br>".join(conn)
        )
    return titles


def build_fig1a_network(edge_table, node_table, node_font_size=64, edge_font_size=16):
    from pyvis.network import Network

    agg = aggregate_edges_by_type_pair(edge_table)

    cnt_min, cnt_max = agg["total_count"].min(), agg["total_count"].max()
    MIN_W, MAX_W = 8, 35.0

    def scale_width(v):
        if cnt_max == cnt_min:
            return (MIN_W + MAX_W) / 2
        return MIN_W + (MAX_W - MIN_W) * (v - cnt_min) / (cnt_max - cnt_min)

    node_cnt = node_table.set_index("entity_type")["n_nodes"].to_dict()
    cnt_vals = np.array(list(node_cnt.values()))
    cmin, cmax = cnt_vals.min(), cnt_vals.max()

    def scale_node_size(nt):
        c = node_cnt.get(nt, cmin)
        if cmax == cmin:
            return 110
        return 130 + 190 * (c - cmin) / (cmax - cmin)

    node_titles = _node_hover_details(agg, node_cnt)
    edge_breakdown = edge_type_breakdown(edge_table)

    # NOTE: deliberately not passing font_color= to Network() here. PyVis has
    # a bug (confirmed by reading pyvis/node.py in this install) where
    # Network(font_color=...) gets forwarded into every add_node() call and
    # unconditionally OVERWRITES that node's own `font` dict with just
    # {"color": font_color} — silently dropping our font size/face/bold/
    # stroke settings below. Each node sets its own font explicitly instead.
    net = Network(
        height=f"{TARGET_HEIGHT_PX}px", width=f"{MAX_WIDTH_PX}px",
        bgcolor="#1a1a2e",
        notebook=True, cdn_resources="in_line",
    )

    all_types = set(agg["source_type"]) | set(agg["target_type"])
    for nt in all_types:
        net.add_node(
            nt,
            label=_multiline_label(nt),
            title=node_titles[nt],
            color=NODE_COLORS.get(nt, DEFAULT_NODE_COLOR),
            size=scale_node_size(nt),
            shape="dot",
            borderWidth=0,  # no border -- was borderWidth=2
            borderWidthSelected=0,  # was borderWidthSelected=4
            font={
                "size": node_font_size,
                "color": "black",
                "face": "Roboto",
                # no "multi" / "<b>" tags -- plain text, not bold (see module docstring)
                "vadjust": 0,
                "strokeWidth": 3,
                "strokeColor": "#ffffff",
            },
        )

    for _, row in agg.iterrows():
        pair = (row["source_type"], row["target_type"])
        rel_lines = "<br>".join(
            f"{edge_type}: {count:,}"
            for edge_type, count in edge_breakdown.get(pair, [])
        )
        net.add_edge(
            row["source_type"],
            row["target_type"],
            width=scale_width(row["total_count"]),
            title=(
                f"<b>{row['source_type']} → {row['target_type']}</b><br>"
                f"Total connections: {row['total_count']:,}<br>"
                f"Relationship types ({row['n_rel_types']}):<br>"
                + rel_lines
            ),
            color={"color": EDGE_COLOR, "highlight": EDGE_HIGHLIGHT, "opacity": 0.85},
            font={"size": edge_font_size, "color": NEUTRAL, "face": "Roboto", "align": "middle"},
            smooth={"type": "curvedCW", "roundness": 0.2},
            arrows={"to": {"enabled": True, "scaleFactor": 0.8}},
        )

    net.barnes_hut(
        gravity=-35000,
        central_gravity=0.02,
        spring_length=300,
        spring_strength=0.005,
        damping=0.2,
        overlap=1.5,
    )
    net.show_buttons(filter_=["physics"])
    return net, agg


def render_fig1a_interactive(
    base_path,
    out_name="fig1a_interactive.html",
    node_font_size=64,
    edge_font_size=16,
):
    edge_table, node_table = load_entity_type_tables(base_path)
    net, agg = build_fig1a_network(
        edge_table, node_table,
        node_font_size=node_font_size,
        edge_font_size=edge_font_size,
    )

    out_path = Path(base_path) / "reports" / "figures" / out_name
    net.save_graph(str(out_path))
    enable_html_tooltips(out_path, font_family=FONT_STACK_CSS)
    return net, agg, out_path
