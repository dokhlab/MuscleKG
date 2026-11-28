#!/usr/bin/env python3
import argparse
import csv
import hashlib
import os
import shutil
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "musclekg" / "paths.py").exists())))   # repo root
from musclekg import paths

DATA_URL = os.environ.get("MUSCLEKG_DATA_URL", "https://zenodo.org/records/24633078/files")
RECORDS = paths.PKG_ROOT / "results" / "data_manifest.csv"
NEEDED = {paths.NODES_RMMUT, paths.ASSERTIONS_RMMUT}   # the large tables run_all.py needs


def records() -> list[dict]:
    with open(RECORDS, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    print(f"  downloading {url}")
    with urllib.request.urlopen(url) as r, open(part, "wb") as fh:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while chunk := r.read(1 << 22):
            fh.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 1e6:,.0f} / {total / 1e6:,.0f} MB", end="", flush=True)
    print()
    part.replace(dest)


def verify(recs: list[dict]) -> int:
    bad = 0
    for r in recs:
        p = paths.PKG_ROOT / r["record"]
        if not p.exists() or not r["sha256"]:
            continue
        ok = sha256(p) == r["sha256"]
        bad += not ok
        print(f"  {'ok      ' if ok else 'MISMATCH'}  {r['record']}")
    return bad


def main():
    ap = argparse.ArgumentParser(description="Download large Zenodo data tables and verify SHA-256 checksums.")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--all", action="store_true", help="download every large table, not only the two the pipeline needs")
    g.add_argument("--verify", action="store_true", help="only verify checksums of the data files present")
    g.add_argument("--list", action="store_true", help="list the large tables and whether each is present")
    a = ap.parse_args()

    recs = records()
    large = [r for r in recs if r["distribution"] == "data repository"]

    if a.list:
        for r in large:
            p = paths.PKG_ROOT / r["record"]
            need = "needed " if p in NEEDED else "optional"
            print(f"  {'present' if p.exists() else 'MISSING'}  {need}  {float(r['size_mb']):>8,.0f} MB  {r['record']}")
        return

    if a.verify:
        bad = verify(recs)
        print("all present files match data_manifest.csv" if not bad else f"{bad} file(s) do not match data_manifest.csv")
        sys.exit(1 if bad else 0)

    wanted = [r for r in large if a.all or paths.PKG_ROOT / r["record"] in NEEDED]
    missing = [r for r in wanted if not (paths.PKG_ROOT / r["record"]).exists()]
    if missing:
        if not DATA_URL:
            print("The data-repository link has not been published yet (DATA_URL in scripts/get_data.py, or env\n"
                  "MUSCLEKG_DATA_URL). Missing tables — place them at these paths by hand:")
            for r in missing:
                print(f"  {r['record']}  ({float(r['size_mb']):,.0f} MB)")
            sys.exit(1)
        free = shutil.disk_usage(paths.DATA).free / 1e9
        need = sum(float(r["size_mb"]) for r in missing) / 1e3
        if free < need + 1:
            sys.exit(f"Not enough disk space: {need:.1f} GB to download, {free:.1f} GB free")
        for r in missing:
            if "zenodo.org" in DATA_URL:
                url = f"{DATA_URL.rstrip('/')}/{Path(r['record']).name}?download=1"
            else:
                url = f"{DATA_URL.rstrip('/')}/{r['record'].removeprefix('data/')}"
            download(url, paths.PKG_ROOT / r["record"])
    else:
        print("all requested large tables are present")
    print("verifying checksums:")
    bad = verify(wanted)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
