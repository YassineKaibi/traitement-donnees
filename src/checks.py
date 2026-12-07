"""Encoding check (rule 1.8) and two-run reproducibility check.

    python -m src.checks encoding
    python -m src.checks repro     # runs src.run_all twice and compares result files byte for byte
"""
import hashlib
import json
import subprocess
import sys
import time

from . import config
from .results import TIMINGS_FILE, read_json, write_json

BOM = b"\xef\xbb\xbf"
NOT_MINE = {"CLAUDE.md"}  # present before this phase, not created here
# Last phase 1 commit: everything changed since then was created or edited in phases 2/3.
# A fixed commit, not "main", so the check still covers every file after the merge.
PHASE1_COMMIT = "3bfbea6"
GENERATED = [config.SPLITS_FILE]
ENCODING_FILE = config.RESULTS_DIR / "encoding_check.json"
REPRO_FILE = config.RESULTS_DIR / "determinism.json"
# Wall-clock times and the checks' own outputs legitimately change between runs.
REPRO_EXCLUDED = {TIMINGS_FILE.name, ENCODING_FILE.name, REPRO_FILE.name}


def _git(*args) -> list:
    out = subprocess.run(["git", *args], cwd=config.ROOT, capture_output=True, text=True, check=True).stdout
    return [l for l in out.splitlines() if l]


def created_files() -> list:
    names = set(_git("diff", "--name-only", PHASE1_COMMIT)) | set(_git("ls-files", "--others", "--exclude-standard"))
    paths = [config.ROOT / n for n in sorted(names - NOT_MINE)]
    paths += [p for p in GENERATED if p.exists()]
    paths += sorted(config.RESULTS_DIR.glob("*"))
    return sorted({p for p in paths if p.exists() and p.is_file()})


def encoding() -> dict:
    import nbformat

    rows = []
    for path in created_files():
        data = path.read_bytes()
        rel = str(path.relative_to(config.ROOT))
        if path.suffix in {".py", ".md", ".csv", ".txt"}:
            rows.append({"file": rel, "rule": "starts with UTF-8 BOM", "ok": data.startswith(BOM)})
        elif path.suffix == ".ipynb":
            nb_ok = True
            try:
                nbformat.validate(nbformat.reads(data.decode("ascii"), as_version=4))
            except Exception:
                nb_ok = False
            rows.append({"file": rel, "rule": "ASCII only and nbformat.validate passes",
                         "ok": nb_ok and max(data) <= 127, "bytes_over_127": sum(b > 127 for b in data)})
        elif path.suffix == ".json":
            ok = not data.startswith(BOM)
            try:
                json.loads(data.decode("utf-8"))
            except ValueError:
                ok = False
            rows.append({"file": rel, "rule": "UTF-8 without BOM, parses as JSON", "ok": ok})
    out = {"files_checked": len(rows), "all_ok": all(r["ok"] for r in rows),
           "failures": [r for r in rows if not r["ok"]], "files": rows}
    write_json(ENCODING_FILE, out)
    return out


def _hashes() -> dict:
    files = [p for p in sorted(config.RESULTS_DIR.glob("*"))
             if p.suffix in {".json", ".csv"} and p.name not in REPRO_EXCLUDED]
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def repro() -> dict:
    runs = []
    for _ in range(2):
        t = time.perf_counter()
        subprocess.run([sys.executable, "-m", "src.run_all"], cwd=config.ROOT, check=True)
        runs.append({"hashes": _hashes(), "wall_seconds": time.perf_counter() - t,
                     "run_all_total_seconds": read_json(TIMINGS_FILE)["run_all"]["total_seconds"]})
    a, b = runs[0]["hashes"], runs[1]["hashes"]
    out = {"files_compared": sorted(a), "identical": a == b,
           "differing": sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k)),
           "excluded": sorted(REPRO_EXCLUDED),
           "run_all_total_seconds": [r["run_all_total_seconds"] for r in runs]}
    write_json(REPRO_FILE, out)
    from . import report

    report.run()
    return out


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "encoding"
    result = encoding() if what == "encoding" else repro()
    print(json.dumps({k: v for k, v in result.items() if k != "files"}, indent=2))
