#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import os
import platform
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
COMPOSE = ["docker", "compose", "-f", str(ROOT / "configs" / "docker-compose.yml")]
PY = os.environ.get("PYTHON", sys.executable)
CORE_PACKAGES = ["pandas", "numpy", "neo4j", "networkx", "rdflib", "matplotlib", "pyvis", "graphviz", "tqdm"]

FULL = dict(instance="musclekg", bolt=7690, http=7477, heap="8g", pagecache="4g", output=ROOT / "output",
            expected="full", disk_gb=11)   # 2 GB data + ~9 GB Neo4j image and database
SAMPLE = dict(instance="musclekg-sample", bolt=7691, http=7478, heap="1g", pagecache="512m",
              output=ROOT / "output" / "sample", expected="sample", disk_gb=2)


def configure(sample: bool) -> dict:
    c = dict(SAMPLE if sample else FULL)
    c["instance"] = os.environ.get("MUSCLEKG_INSTANCE", c["instance"])
    c["bolt"] = int(os.environ.get("NEO4J_BOLT_PORT", c["bolt"]))
    c["http"] = int(os.environ.get("NEO4J_HTTP_PORT", c["http"]))
    c["heap"] = os.environ.get("NEO4J_HEAP", c["heap"])
    c["pagecache"] = os.environ.get("NEO4J_PAGECACHE", c["pagecache"])
    c["output"] = Path(os.environ.get("MUSCLEKG_OUTPUT", c["output"]))
    c["uri"] = os.environ.get("NEO4J_URI", f"bolt://localhost:{c['bolt']}")
    env = dict(os.environ)
    env.update(MUSCLEKG_INSTANCE=c["instance"], NEO4J_BOLT_PORT=str(c["bolt"]), NEO4J_HTTP_PORT=str(c["http"]),
               NEO4J_HEAP=c["heap"], NEO4J_PAGECACHE=c["pagecache"], NEO4J_URI=c["uri"],
               MUSCLEKG_OUTPUT=str(c["output"]),
               PYTHONUTF8="1", PYTHONIOENCODING="utf-8")   # UTF-8 everywhere, also on Windows consoles/pipes
    c["env"] = env
    return c


def gigabytes(size: str) -> float:
    size = size.strip().lower()
    return float(size[:-1]) / (1024 if size.endswith("m") else 1) if size[-1] in "gm" else float(size) / 1e9


class Doctor:

    def __init__(self, c: dict, sample: bool, with_pykeen: bool):
        self.c, self.sample, self.with_pykeen = c, sample, with_pykeen
        self.rows: list[tuple[str, str, str, str]] = []   # status, check, detail, fix

    def add(self, status, check, detail="", fix=""):
        self.rows.append((status, check, detail, fix))

    def run(self) -> bool:
        os_name = {"Darwin": "macOS", "Windows": "Windows"}.get(platform.system(), "Linux")
        self.add("INFO", "platform", f"{os_name} {platform.machine()}, Python {platform.python_version()}")
        if os_name == "macOS" and platform.machine() == "x86_64":
            self.add("FAIL", "platform", "Intel Macs are not supported (PyTorch 2.7 has no Intel-macOS build)",
                     "use a Mac with Apple Silicon, Linux or Windows")
        self.python()
        self.graphviz(os_name)
        if self.docker(os_name):
            self.memory(os_name)
            self.ports()
        self.disk()
        self.data()
        if self.with_pykeen:
            self.gpu()
        self.report()
        return not any(s == "FAIL" for s, *_ in self.rows)

    def python(self):
        if sys.version_info < (3, 11):
            self.add("FAIL", "python", platform.python_version(),
                     "use Python 3.11+: conda env create -f environment.yml && conda activate musclekg-addition")
        missing = [m for m in CORE_PACKAGES if importlib.util.find_spec(m) is None]
        if missing:
            self.add("FAIL", "python packages", "missing: " + ", ".join(missing),
                     "conda activate musclekg-addition (or: pip install -r requirements-core.txt)")
        else:
            self.add("PASS", "python packages", f"{len(CORE_PACKAGES)} core packages import")

    def graphviz(self, os_name):
        if shutil.which("dot"):
            self.add("PASS", "graphviz", "dot found")
        else:
            fix = {"macOS": "brew install graphviz", "Windows": "conda install -c conda-forge graphviz (or winget install graphviz)"}
            self.add("WARN", "graphviz", "`dot` not on PATH — steps 6-7 (figures) will fail",
                     fix.get(os_name, "conda install -c conda-forge graphviz (or sudo apt install graphviz)"))

    def docker(self, os_name) -> bool:
        if not shutil.which("docker"):
            fix = ("install Docker Engine: https://docs.docker.com/engine/install/" if os_name == "Linux"
                   else "install Docker Desktop: https://docs.docker.com/desktop/")
            self.add("FAIL", "docker", "docker not on PATH", fix)
            return False
        r = subprocess.run(["docker", "info", "--format", "{{.MemTotal}}"], capture_output=True, text=True)
        if r.returncode != 0:
            err = (r.stderr or r.stdout).strip().splitlines()[-1:] or [""]
            if "permission denied" in err[0].lower():
                fix = "sudo usermod -aG docker $USER, then log out and in again"
            elif os_name == "Linux":
                fix = "sudo systemctl start docker"
            else:
                fix = "start Docker Desktop and wait until it says it is running"
            self.add("FAIL", "docker daemon", err[0][:120], fix)
            return False
        self.c["docker_mem"] = int(r.stdout.strip() or 0) / 1024 ** 3
        r = subprocess.run(["docker", "compose", "version", "--short"], capture_output=True, text=True)
        if r.returncode != 0:
            self.add("FAIL", "docker compose", "Compose v2 not available",
                     "install the Docker Compose plugin: https://docs.docker.com/compose/install/")
            return False
        self.add("PASS", "docker", f"daemon running, compose {r.stdout.strip()}")
        return True

    def memory(self, os_name):
        need = gigabytes(self.c["heap"]) + gigabytes(self.c["pagecache"]) + 1.5
        have = self.c.get("docker_mem", 0)
        detail = f"Docker can use {have:.1f} GB; Neo4j needs ~{need:.1f} GB (heap {self.c['heap']} + page cache {self.c['pagecache']})"
        if have >= need:
            self.add("PASS", "docker memory", detail)
        else:
            raise_it = {"macOS": "raise Docker Desktop > Settings > Resources > Memory, or ",
                        "Windows": "raise the WSL 2 memory limit (%UserProfile%\\.wslconfig: [wsl2] memory=16GB, then "
                                   "`wsl --shutdown` and restart Docker Desktop), or "}.get(os_name, "")
            smaller = ('$env:NEO4J_HEAP="4g"; $env:NEO4J_PAGECACHE="2g"' if os_name == "Windows"
                       else "export NEO4J_HEAP=4g NEO4J_PAGECACHE=2g")
            self.add("FAIL", "docker memory", detail,
                     f"{raise_it}use less (needs ~7.5 GB; set in the same shell before each run): {smaller}")

    def ports(self):
        r = subprocess.run(["docker", "port", self.c["instance"]], capture_output=True, text=True)
        ours = {int(line.rsplit(":", 1)[1]) for line in r.stdout.splitlines() if ":" in line} if r.returncode == 0 else set()
        for name in ("bolt", "http"):
            port = self.c[name]
            with socket.socket() as s:
                s.settimeout(1)
                busy = s.connect_ex(("127.0.0.1", port)) == 0
            if not busy:
                self.add("PASS", f"port {port}", "free")
            elif port in ours:
                self.add("PASS", f"port {port}", f"held by the {self.c['instance']} container (already running)")
            else:
                env = "NEO4J_BOLT_PORT" if name == "bolt" else "NEO4J_HTTP_PORT"
                self.add("FAIL", f"port {port}", "in use by another program or container (docker ps)",
                         f"stop it, or choose another port: {env}=<port>")

    def disk(self):
        free = shutil.disk_usage(ROOT).free / 1e9
        need = self.c["disk_gb"]
        self.add("PASS" if free >= need else "WARN", "disk space",
                 f"{free:,.0f} GB free (~{need} GB still needed: data tables, Neo4j image and database)",
                 "" if free >= need else "free some disk space")

    def data(self):
        sys.path.insert(0, str(ROOT))
        from musclekg import paths
        required = paths.REQUIRED_SAMPLE if self.sample else paths.REQUIRED
        missing = [p for p in required if not p.exists()]
        if missing:
            names = ", ".join(str(p.relative_to(ROOT)) for p in missing)
            fix = ("these files are part of the repository: restore them (git checkout -- data/) or re-download it"
                   if self.sample else
                   "python scripts/get_data.py   (or try the pipeline first with: python run_all.py --sample)")
            self.add("FAIL", "input data", f"{len(missing)} missing: {names}", fix)
        else:
            self.add("PASS", "input data", f"all {len(required)} inputs present ({'sample' if self.sample else 'full'} graph)")

    def gpu(self):
        try:
            import torch
            ok = torch.cuda.is_available()
            if ok:
                (torch.randn(64, 64, device="cuda") @ torch.randn(64, 64, device="cuda")).sum().item()
            self.add("PASS" if ok else "FAIL", "GPU (PyKEEN)", torch.cuda.get_device_name(0) if ok else "no CUDA GPU",
                     "" if ok else "step 8 needs an NVIDIA GPU with a CUDA 12.8 driver; run without --with-pykeen")
        except Exception as exc:   # torch missing, or kernels not built for this GPU
            self.add("FAIL", "GPU (PyKEEN)", str(exc)[:120], "see docs/environments.md (GPU)")

    def report(self):
        width = max(len(r[1]) for r in self.rows)
        for status, check, detail, fix in self.rows:
            print(f"  [{status:4s}] {check:<{width}}  {detail}")
            if fix:
                print(f"         {'':<{width}}  fix: {fix}")
        n_fail = sum(s == "FAIL" for s, *_ in self.rows)
        n_warn = sum(s == "WARN" for s, *_ in self.rows)
        print(f"  doctor: {n_fail} problem(s), {n_warn} warning(s)" + ("" if n_fail else " — ready to run"))


def run(cmd: list[str], c: dict, dry: bool):
    shown = " ".join(str(x) for x in cmd).replace(PY, "python")
    print(f"+ {shown}", flush=True)
    if dry:
        return
    r = subprocess.run([str(x) for x in cmd], cwd=ROOT, env=c["env"])
    if r.returncode != 0:
        sys.exit(f"\nFAILED (exit {r.returncode}): {shown}\nFix the problem above, then resume with: "
                 f"python run_all.py{' --sample' if c['expected'] == 'sample' else ''} --from-step {c['step']}")


def drug_edges_present(c: dict) -> int:
    from neo4j import GraphDatabase
    auth = (os.environ.get("NEO4J_USER", "neo4j"), os.environ.get("NEO4J_PASSWORD", "musclekg_password_2026"))
    with GraphDatabase.driver(c["uri"], auth=auth) as driver:
        records, _, _ = driver.execute_query(
            "MATCH ()-[r:has_indication|contraindication|is_substance_that_treats]->() RETURN count(r) AS n")
    return records[0]["n"]


def wait_healthy(c: dict, timeout_s: int = 600):
    print("  waiting for Neo4j to report healthy ", end="", flush=True)
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        r = subprocess.run(["docker", "inspect", "-f", "{{.State.Health.Status}}", c["instance"]],
                           capture_output=True, text=True)
        if r.stdout.strip() == "healthy":
            print(f" healthy ({time.time() - t0:.0f} s)")
            return
        print(".", end="", flush=True)
        time.sleep(5)
    sys.exit(f"\nNeo4j not healthy after {timeout_s // 60} min — see: docker logs {c['instance']}")


def main():
    ap = argparse.ArgumentParser(description="Run the MuscleKG Neo4j build, overlay, and verification pipeline.")
    ap.add_argument("--from-step", type=int, default=1, metavar="N", help="start at step N (1-8)")
    ap.add_argument("--with-pykeen", action="store_true", help="also run step 8 (PyKEEN, NVIDIA GPU, ~10-12 h)")
    ap.add_argument("--sample", action="store_true", help="use the bundled sample graph (separate Neo4j container)")
    ap.add_argument("--doctor", action="store_true", help="only check the machine and inputs, then stop")
    ap.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    ap.add_argument("--clean-sample", action="store_true",
                    help="delete the sample container and its database volumes, then stop")
    a = ap.parse_args()

    c = configure(a.sample or a.clean_sample)
    if a.clean_sample:
        if c["instance"] == FULL["instance"]:
            sys.exit("refusing: MUSCLEKG_INSTANCE points at the full graph")
        run([*COMPOSE, "down", "-v"], c, a.dry_run)
        return

    D, A = "scripts/drug_edges", "scripts/analysis"
    sample_import = ["--nodes-file", "data/sample/nodes_sample.tsv", "--edges-file", "data/sample/assertions_sample.tsv"]
    oregano_tsv = c["output"] / "drug_edges" / "oregano_indications.tsv"
    steps = {
        3: ("import nodes + edges" + (" (sample graph)" if a.sample else " (541,306 nodes / 5,818,563 edges, ~12 min)"),
            [[PY, "scripts/build/neo4j_bulk_import.py", *(sample_import if a.sample else [])]]),
        4: ("drug-indication edges (DrugCentral v56 snapshot + OREGANO)",
            [[PY, f"{D}/graph_state.py", "--tag", "before"],
             [PY, f"{D}/extract_oregano_indications.py"],
             [PY, f"{D}/ingest_indications.py", "--apply"],
             [PY, f"{D}/ingest_indications.py", "--oregano", oregano_tsv, "--apply"],
             [PY, f"{D}/add_two_oregano_edges.py", "--apply"],
             [PY, f"{D}/name_drug_nodes.py", "--apply"],
             [PY, f"{D}/graph_state.py", "--tag", "after"],
             [PY, f"{D}/graph_state.py", "--diff", "before", "after"]]),
        5: ("post-load fixes, inventory tables, verify counts",
            [[PY, f"{A}/graph_inventory.py", "--apply-fixes"],
             [PY, f"{A}/graph_inventory.py"],
             [PY, "scripts/qc/verify_graph.py", "--expected", c["expected"]]]),
        6: ("confidence report + node-type graph", [[PY, f"{A}/neo4j_management.py", "--confidence-report", "--viz-graphviz"]]),
        7: ("figures", [[PY, f"{A}/make_figures.py"]]),
        8: ("PyKEEN round: train six models, compare loss / MRR / Hits@k (GPU)", [[PY, f"{A}/pykeen_round.py"]]),
    }

    t_start = time.time()
    print(f"MuscleKG pipeline — {'sample' if a.sample else 'full'} graph, Neo4j container {c['instance']} "
          f"({c['uri']}, browser http://localhost:{c['http']}), output {c['output']}")
    if a.from_step <= 1 or a.doctor:
        c["step"] = 1
        print("\n=== Step 1: check machine and inputs ===")
        if not Doctor(c, a.sample, a.with_pykeen).run() and not a.dry_run:
            sys.exit(f"\nFix the problems above, then run again (python run_all.py{' --sample' if a.sample else ''} "
                     "--doctor re-checks).")
        if a.doctor:
            return
    if a.from_step <= 2:
        c["step"] = 2
        print("\n=== Step 2: start Neo4j ===")
        run([*COMPOSE, "up", "-d", "musclekg"], c, a.dry_run)
        if not a.dry_run:
            wait_healthy(c)
    for n, (title, cmds) in steps.items():
        if n < a.from_step or (n == 8 and not a.with_pykeen):
            continue
        if n == 4 and not a.dry_run and (k := drug_edges_present(c)):
            print(f"\n=== Step 4 skipped: the graph already has {k:,} drug-indication edges (step 4 runs once per database) ===")
            continue
        if n == 8 and a.sample:
            print("\n=== Step 8 skipped: PyKEEN is not run on the sample graph ===")
            continue
        c["step"] = n
        print(f"\n=== Step {n}: {title} ===", flush=True)
        for cmd in cmds:
            run(cmd, c, a.dry_run)
    print(f"\ndone in {(time.time() - t_start) / 60:.1f} min — outputs in {c['output']}; "
          f"Neo4j browser http://localhost:{c['http']} (neo4j / musclekg_password_2026)")


if __name__ == "__main__":
    main()
