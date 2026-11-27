import json
import re
from pathlib import Path

from conftest import ROOT, run_py
from musclekg import paths

MACHINE_SPECIFIC = re.compile(r"/home/[a-z]|C:\\\\Users|~/(Documents|Downloads|MuscleKG)|\b100\.87\.|\b10\.40\.|pinky")
CODE_DIRS = ["musclekg", "scripts", "configs", "tests"]
DOCS = ["README.md", "AGENTS.md", "docs", "data/README.md", "environment.yml", "requirements-core.txt"]


def _files(names, suffixes):
    for name in names:
        p = ROOT / name
        for f in ([p] if p.is_file() else p.rglob("*")):
            if f.is_file() and f.suffix in suffixes and "__pycache__" not in f.parts:
                yield f


def test_paths_resolve_inside_repo():
    assert paths.PKG_ROOT == ROOT
    for name in ("DATA", "DATA_BASE", "DATA_SAMPLE", "CONFIGS", "EXPECTED_DIR", "NODES_RMMUT", "ASSERTIONS_RMMUT"):
        assert ROOT in getattr(paths, name).parents, name


def test_external_defaults_are_repo_relative():
    out = run_py(ROOT / "musclekg" / "paths.py", env_extra={"MUSCLEKG_EXTERNAL": "", "PYKEEN_NSX_SRC": ""})
    assert out.returncode == 0, out.stderr


def test_output_override():
    code = "import sys; sys.path.insert(0, sys.argv[1]); from musclekg import paths; print(paths.OUTPUT)"
    r = run_py("-c", code, ROOT, env_extra={"MUSCLEKG_OUTPUT": str(ROOT / "output" / "x")})
    assert Path(r.stdout.strip()) == ROOT / "output" / "x", r.stderr


def test_sample_inputs_present():
    r = run_py(ROOT / "musclekg" / "paths.py", "--check", "--sample")
    assert r.returncode == 0, r.stdout + r.stderr


def test_no_machine_specific_paths_in_code_or_docs():
    hits = []
    for f in _files(CODE_DIRS + DOCS + ["run_all.py", "run_all.sh"], {".py", ".sh", ".yml", ".yaml", ".md", ".txt", ""}):
        if f.name == "test_paths_and_portability.py":
            continue
        for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if MACHINE_SPECIFIC.search(line):
                hits.append(f"{f.relative_to(ROOT)}:{i}: {line.strip()[:100]}")
    assert not hits, "\n".join(hits)


def test_notebook_sources_have_no_machine_specific_paths():
    hits = []
    for nb in (ROOT / "notebooks").glob("*.ipynb"):
        cells = json.loads(nb.read_text(encoding="utf-8"))["cells"]
        for i, c in enumerate(cells):
            if MACHINE_SPECIFIC.search("".join(c["source"])):
                hits.append(f"{nb.name} cell {i}")
    assert not hits, hits


def test_text_files_opened_with_explicit_encoding():
    pattern = re.compile(r"(\bopen\(|\.read_text\(|\.write_text\()")
    hits = []
    for f in _files(["musclekg", "scripts", "run_all.py"], {".py"}):
        for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if pattern.search(line) and "encoding" not in line and not re.search(r"['\"][rw]b['\"]|urlopen|webbrowser", line):
                hits.append(f"{f.relative_to(ROOT)}:{i}: {line.strip()[:100]}")
    assert not hits, "\n".join(hits)
