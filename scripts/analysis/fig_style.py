import re
import subprocess
from pathlib import Path

import pandas as pd

import sys
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "musclekg" / "paths.py").exists())))   # repo root

# PowerPoint slide sizing (shared target for any figure sized to fit a slide)

# Both standard PowerPoint slide sizes (4:3 = 10x7.5in, 16:9 widescreen =
# 13.333x7.5in) share the same 7.5in height, so "N/10ths of the height of a
# PowerPoint" is unambiguous regardless of which aspect ratio the deck uses.
POWERPOINT_SLIDE_HEIGHT_IN = 7.5
POWERPOINT_SLIDE_WIDTH_IN = 13.333  # 16:9 widescreen, used as a width ceiling
SCREEN_DPI = 96  # the standard CSS/canvas-pixel-to-inch conversion

# Font

FONT_FAMILY = "Roboto"
FONT_STACK_CSS = "'Roboto', Arial, sans-serif"  # CSS fallback chain (HTML figures)
GRAPHVIZ_FONTNAME = "Roboto"  # must be installed on the machine running `dot`
GRAPHVIZ_FONTNAME_BOLD = "Roboto Bold"  # the Bold weight/style of the same family;
# same fontconfig-resolution caveat as GRAPHVIZ_FONTNAME above -- if only the
# regular weight is installed on the rendering machine, fontconfig silently
# substitutes something close rather than erroring. check_graphviz_font() can
# be called with font_name="Roboto Bold" to check this weight specifically.

GOOGLE_FONTS_LINK = (
    '<link rel="preconnect" href="https://fonts.googleapis.com">'
    '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
    '<link href="https://fonts.googleapis.com/css2?family=Roboto:wght@400;500;700&display=swap" '
    'rel="stylesheet">'
)

# One-line check to run ON THE MACHINE THAT RENDERS THE FIGURE (Redbuddy),
# not in this sandbox: prints which font file Roboto actually resolves to.
# If the first line doesn't contain "Roboto", the installed font is being
# silently substituted and PNG/PDF output will not actually be in Roboto.
GRAPHVIZ_FONT_CHECK_CMD = "fc-match Roboto"


def check_graphviz_font(font_name=GRAPHVIZ_FONTNAME):
    try:
        result = subprocess.run(
            ["fc-match", font_name],
            capture_output=True, text=True, timeout=10,
        )
        output = result.stdout.strip() or result.stderr.strip()
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        return False, f"could not run fc-match: {exc}"

    resolved_ok = font_name.lower() in output.lower()
    return resolved_ok, output


def inject_svg_google_font(svg_path, family=FONT_FAMILY):
    svg = Path(svg_path).read_text(encoding="utf-8")
    anchor = "<svg"
    idx = svg.find(anchor)
    if idx == -1:
        return False

    tag_end = svg.find(">", idx)
    if tag_end == -1:
        return False

    style_block = (
        f'<defs><style>@import url("https://fonts.googleapis.com/css2?'
        f'family={family.replace(" ", "+")}:wght@400;500;700&amp;display=swap");'
        f"</style></defs>"
    )
    patched = svg[: tag_end + 1] + style_block + svg[tag_end + 1 :]
    Path(svg_path).write_text(patched, encoding="utf-8")
    return True


def enable_html_tooltips(html_path, font_family=FONT_STACK_CSS):
    html = Path(html_path).read_text(encoding="utf-8")

    head_anchor = "<head>"
    body_anchor = "drawGraph();"
    if html.count(head_anchor) < 1 or html.count(body_anchor) != 1:
        return False

    html = html.replace(head_anchor, head_anchor + "\n" + GOOGLE_FONTS_LINK, 1)

    fix_script = f"""
                  // Render HTML in node/edge tooltips (vis-network shows title
                  // strings as plain text by default - XSS-safety change) and
                  // apply the shared figure font to them.
                  (function () {{
                      function htmlTitle(html) {{
                          var el = document.createElement("div");
                          el.style.fontFamily = {font_family!r};
                          el.innerHTML = html;
                          return el;
                      }}
                      var nodeUpdates = nodes.get().filter(function (n) {{
                          return typeof n.title === "string";
                      }}).map(function (n) {{
                          n.title = htmlTitle(n.title);
                          return n;
                      }});
                      if (nodeUpdates.length) {{ nodes.update(nodeUpdates); }}

                      var edgeUpdates = edges.get().filter(function (e) {{
                          return typeof e.title === "string";
                      }}).map(function (e) {{
                          e.title = htmlTitle(e.title);
                          return e;
                      }});
                      if (edgeUpdates.length) {{ edges.update(edgeUpdates); }}

                      // the canvas may have painted with a fallback font
                      // before the webfont finished loading - redraw once ready
                      if (document.fonts && document.fonts.ready) {{
                          document.fonts.ready.then(function () {{ network.redraw(); }});
                      }}
                  }})();
"""
    # fix_script goes AFTER "drawGraph();", not before: pyvis declares
    # `var nodes;` / `var edges;` / `network` in the enclosing scope but only
    # ASSIGNS them inside drawGraph() -- running this script before that call
    # (as an earlier version of this function did) hits them while still
    # `undefined`, raising "Cannot read properties of undefined (reading
    # 'get')" and aborting before the network ever renders. Confirmed via a
    # real headless-Chromium render of actual pyvis-generated output (not a
    # mock): the before-variant produced a blank canvas with exactly that
    # console error; after-variant renders correctly with working tooltips.
    html = html.replace(body_anchor, body_anchor + "\n              " + fix_script)
    Path(html_path).write_text(html, encoding="utf-8")
    return True


# Shared entity-type color palette (keep every figure using the same colors
# for the same node type)

# defined once in musclekg/colors.py (with the Okabe–Ito palette for every other color)
from musclekg.colors import NODE_COLORS, DEFAULT_NODE_COLOR, EDGE_COLOR, EDGE_HIGHLIGHT, NEUTRAL  # noqa: E402,F401


# Node labels — only split concatenated multi-word entity-type names
#
# Entity-type names are PascalCase/CamelCase identifiers where multiple
# concatenated English words (e.g. "SecretomeLocation" = "Secretome" +
# "Location") should each get their own line, but a genuine single word
# (e.g. "Metabolite") or an acronym (e.g. "PTM") should never be broken
# mid-word just because it happens to be long. This finds word boundaries
# via capitalization rather than wrapping at a fixed character width.
# Verified against all 20 entity types in reports/counts/node_type_breakdown
# .csv: the 7 genuine multi-word names split cleanly on their word boundary
# and the other 13 single-word/acronym names are left on one line, with no
# characters lost or reordered either way (checked by rejoining the split
# words and comparing to the original string).

# Matches camelCase/PascalCase word boundaries while keeping an all-caps
# acronym (no lowercase anywhere, e.g. "PTM") as a single token instead of
# splitting it letter by letter.
_CAMEL_WORD_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+")


def split_compound_label_lines(label):
    words = _CAMEL_WORD_RE.findall(label)
    return words if words else [label]


def split_compound_label(label):
    return "\n".join(split_compound_label_lines(label))


# Shared data loading (reports/counts/ — the simplified summary tables)

def load_entity_type_tables(base_path):
    counts_dir = Path(base_path) / "reports" / "counts"
    edge_table = pd.read_csv(counts_dir / "edge_triple_breakdown.csv")
    node_table = pd.read_csv(counts_dir / "node_type_breakdown.csv")
    return edge_table, node_table


def aggregate_edges_by_type_pair(edge_table):
    return (
        edge_table.groupby(["source_type", "target_type"], as_index=False)
        .agg(
            total_count=("n_edges", "sum"),
            rel_types=("edge_type", lambda x: ", ".join(sorted(set(x)))),
            n_rel_types=("edge_type", "nunique"),
        )
    )


def edge_type_breakdown(edge_table):
    breakdown = {}
    for (s, t), group in edge_table.groupby(["source_type", "target_type"]):
        counts = (
            group.groupby("edge_type")["n_edges"].sum().sort_values(ascending=False)
        )
        breakdown[(s, t)] = list(counts.items())
    return breakdown
