# Okabe–Ito (Okabe & Ito 2008), in its usual order
OKABE_ITO = {
    "orange": "#E69F00", "sky_blue": "#56B4E9", "green": "#009E73", "yellow": "#F0E442",
    "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7", "grey": "#999999",
}
PALETTE = list(OKABE_ITO.values())

# Roles
PRIMARY = OKABE_ITO["blue"]            # the main data series (histogram, bars, IQR)
SECONDARY = OKABE_ITO["sky_blue"]      # a second series / lighter fill
ACCENT = OKABE_ITO["vermillion"]       # reference / threshold lines, the series to compare against
NEUTRAL = OKABE_ITO["grey"]            # whiskers, secondary text
INK = "#222222"                        # markers and text that must read as black
EDGE_COLOR = OKABE_ITO["sky_blue"]     # graph edges
EDGE_HIGHLIGHT = OKABE_ITO["blue"]     # highlighted edges / self-loops

# Order for several series in one plot (lines, grouped bars): yellow last, it is faint on white
SERIES = [OKABE_ITO[k] for k in ("blue", "vermillion", "green", "orange", "purple", "sky_blue", "grey", "yellow")]

# One color per node type (pastel, so black labels stay readable on filled nodes)
NODE_COLORS = {
    "Gene":                "#FFB3A7",
    "Mutation":            "#FFCBA4",
    "GOTerm":              "#FFF3A3",
    "Protein":             "#B5EAD7",
    "Complex":             "#C7F2C7",
    "PTM":                 "#D4F1C0",
    "Metabolite":          "#A8E6CF",
    "Compound":            "#B2DFDB",
    "Pathway":             "#AED6F1",
    "BiologicalProcess":   "#C5CAE9",
    "MolecularFunction":   "#B3E5FC",
    "CellType":            "#D7BDE2",
    "SubcellularLocation": "#E8DAEF",
    "SecretomeLocation":   "#F3E5F5",
    "Tissue":              "#CE93D8",
    "Disease":             "#F8BBD0",
    "Phenotype":           "#FFCCBC",
    "SideEffect":          "#FFE0B2",
    "Drug":                "#E1BEE7",
    "Dataset":             "#CFD8DC",
}
DEFAULT_NODE_COLOR = "#E0E0E0"


def node_color(node_type: str) -> str:
    return NODE_COLORS.get(node_type, DEFAULT_NODE_COLOR)
