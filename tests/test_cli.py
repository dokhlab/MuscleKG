import importlib.util

import pytest

from conftest import ROOT, run_py

OPTIONAL = ("torch", "pykeen", "ollama", "optuna", "seaborn", "plotly", "IPython")   # full environment only
LIBRARY = {"fig_style.py", "fig1c_static.py", "fig1c_curved.py", "fig1a_interactive.py"}   # used by make_figures.py
SCRIPTS = sorted(p for p in (ROOT / "scripts").rglob("*.py") if p.name not in LIBRARY)

_spec = importlib.util.spec_from_file_location("verify_graph", ROOT / "scripts" / "qc" / "verify_graph.py")
verify_graph = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(verify_graph)


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: str(p.relative_to(ROOT)))
def test_script_help(script):
    r = run_py(script, "--help")
    if r.returncode and any(f"No module named '{m}" in r.stderr for m in OPTIONAL):
        pytest.skip("needs the full environment (environment.yml)")
    assert r.returncode == 0, r.stdout[-500:] + r.stderr[-1500:]


def test_run_all_dry_run_lists_every_step():
    r = run_py(ROOT / "run_all.py", "--sample", "--dry-run")
    assert r.returncode == 0, r.stderr
    for n in range(1, 8):
        assert f"=== Step {n}:" in r.stdout
    assert "verify_graph.py --expected sample" in r.stdout


def test_compare_reports_every_difference():
    exp = {"total_nodes": 2, "total_edges": 1, "nodes_by_type": {"Gene": 2}, "edges_by_type": {"x": 1}, "checks": {"c": 0}}
    act = {"total_nodes": 3, "total_edges": 1, "nodes_by_type": {"Gene": 2, "Drug": 1}, "edges_by_type": {"x": 1},
           "checks": {"c": 5}}
    diffs = verify_graph.compare(exp, act)
    assert len(diffs) == 3 and any("Drug" in d for d in diffs)
    assert verify_graph.compare(exp, exp) == []
