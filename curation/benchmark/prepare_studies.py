#!/usr/bin/env python3
"""Check, and where possible download, the benchmark inputs.

Two of the eleven studies (carnevale, henriksson) are openly licensed and ship in
`benchmark/studies/`. The other nine are not redistributed: each has a `SOURCES.md` that lists
its input files, and `studies/manifest.tsv` holds the size and SHA-256 of every input.

    python benchmark/prepare_studies.py                 # report which inputs are present and correct
    python benchmark/prepare_studies.py --fetch         # download the inputs that have a direct link
    python benchmark/prepare_studies.py --fetch roth legut

`--fetch` only requests files that the publisher or GEO serves openly at a stable address
(supplementary tables on the Elsevier and Springer Nature content servers, GEO series matrices).
It identifies itself honestly, sends no cookies, and stops at the first refusal: a file it
cannot get is reported with the place to obtain it by hand. Whether you may download and use a
file is governed by the publisher's terms and your own access, not by this script.

`manuscript.md` is never downloaded for the nine studies: make it from the article you have
access to (for example `retrieval-agent convert-pdf`, or pass the PDF to `curator run`
directly). The checksum in the manifest identifies the exact text the benchmark used.

Set BENCH_STUDIES to keep the study folders somewhere other than benchmark/studies.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import os
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path

BENCH = Path(__file__).resolve().parent
MANIFEST = BENCH / "studies" / "manifest.tsv"
STUDIES = Path(os.environ.get("BENCH_STUDIES", BENCH / "studies")).expanduser()
USER_AGENT = "immune-screen-standardization-benchmark/1.0 (research use; fetches openly served supplementary files)"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_manifest() -> list[dict]:
    with MANIFEST.open(newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def status(row: dict) -> str:
    p = STUDIES / row["study"] / row["path"]
    if not p.exists():
        return "missing"
    if p.stat().st_size < 1000 and p.read_bytes()[:40].startswith(b"version https://git-lfs"):
        return "lfs-pointer"            # cloned without git-lfs: run `git lfs pull`
    return "ok" if sha256(p) == row["sha256"] else "different"


def fetch(row: dict) -> str:
    """Download one input to its place. Returns a one-word outcome."""
    dest = STUDIES / row["study"] / row["path"]
    url = row["direct_url"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
            shutil.copyfileobj(resp, out)
    except (urllib.error.URLError, OSError) as exc:
        tmp.unlink(missing_ok=True)
        return f"refused ({getattr(exc, 'code', None) or type(exc).__name__})"
    if url.endswith(".gz") and not dest.name.endswith(".gz"):
        raw = tmp.with_name(tmp.name + ".raw")
        with gzip.open(tmp, "rb") as src, raw.open("wb") as out:
            shutil.copyfileobj(src, out)
        tmp.unlink()
        raw.rename(tmp)
    if sha256(tmp) != row["sha256"]:
        # Kept beside the target for inspection; a publisher may have replaced the file.
        tmp.rename(dest.with_name(dest.name + ".downloaded-but-different"))
        return "fetched-different"
    tmp.rename(dest)
    return "fetched"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("studies", nargs="*", help="study keys (default: all eleven)")
    ap.add_argument("--fetch", action="store_true",
                    help="download missing inputs that have a direct link")
    a = ap.parse_args()
    rows = load_manifest()
    known = sorted({r["study"] for r in rows})
    wanted = a.studies or known
    unknown = [s for s in wanted if s not in known]
    if unknown:
        print(f"unknown study: {', '.join(unknown)} (choose from: {', '.join(known)})", file=sys.stderr)
        return 2

    ready = []
    for study in wanted:
        mine = [r for r in rows if r["study"] == study]
        states = {}
        for r in mine:
            st = status(r)
            if st == "missing" and a.fetch and r["direct_url"]:
                st = fetch(r)
                if st == "fetched":
                    st = "ok"
            states[r["path"]] = st
        bad = {p: s for p, s in states.items() if s != "ok"}
        ready.append(not bad)
        print(f"{study:11s} {len(mine) - len(bad)}/{len(mine)} inputs ready"
              + ("" if bad else "   -> can be run"))
        for p, s in bad.items():
            r = next(x for x in mine if x["path"] == p)
            hint = {"lfs-pointer": "Git LFS pointer: run `git lfs install && git lfs pull`",
                    "different": "present, but not the file the benchmark used (checksum differs)",
                    "fetched-different": "downloaded, but the publisher's file no longer matches the "
                                         "checksum; kept as <name>.downloaded-but-different",
                    "missing": ("direct link available: re-run with --fetch" if r["direct_url"]
                                else "obtain by hand; see SOURCES.md")}.get(s, f"{s}; obtain by hand, see SOURCES.md")
            print(f"    {p}: {hint}")
    n = sum(ready)
    print(f"\n{n} of {len(wanted)} studies ready in {STUDIES}")
    if n < len(wanted):
        print("Details and where each file comes from: benchmark/studies/<study>/SOURCES.md")
    return 0 if n == len(wanted) else 1


if __name__ == "__main__":
    raise SystemExit(main())
