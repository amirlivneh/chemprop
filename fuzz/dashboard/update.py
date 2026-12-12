#!/usr/bin/env python3
"""Append a fuzzing run to the dashboard's history and refresh the published site.

    python fuzz/dashboard/update.py --artifacts fuzz-out --site site/fuzzing

``--artifacts`` holds one directory per target, each with ``stats.json`` and ``.coverage.<target>``
(the ``fuzz-out-*`` artifacts of .github/workflows/fuzz.yml). ``--site`` is the dashboard's folder
on the gh-pages branch; ``history.json`` there is the dashboard's only state.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
MAX_RUNS = 2000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", type=Path, required=True)
    ap.add_argument("--site", type=Path, required=True)
    args = ap.parse_args()
    site = args.site
    site.mkdir(parents=True, exist_ok=True)

    targets = {}
    cov_files = []
    for stats_path in sorted(args.artifacts.glob("*/stats.json")):
        s = json.loads(stats_path.read_text())
        targets[s["target"]] = s
        cov_files += list(stats_path.parent.glob(".coverage.*"))
    if not targets:
        sys.exit("no stats.json found under " + str(args.artifacts))

    overall = None
    if cov_files:
        with tempfile.TemporaryDirectory() as tmp:
            for f in cov_files:
                shutil.copy(f, tmp)
            data = Path(tmp) / ".coverage"
            cov = [sys.executable, "-m", "coverage"]
            subprocess.run(
                cov
                + ["combine", f"--data-file={data}", "--keep", "-q"]
                + [str(p) for p in Path(tmp).glob(".coverage.*")],
                check=True,
            )
            report = Path(tmp) / "cov.json"
            subprocess.run(
                cov + ["json", f"--data-file={data}", "-o", str(report), "-q"], check=True
            )
            totals = json.loads(report.read_text())["totals"]
            overall = {
                "lines_covered": totals["covered_lines"],
                "lines_total": totals["num_statements"],
                "line_pct": round(totals["percent_covered"], 3),
            }
            shutil.rmtree(site / "coverage", ignore_errors=True)
            subprocess.run(
                cov
                + [
                    "html",
                    f"--data-file={data}",
                    "-d",
                    str(site / "coverage"),
                    "-q",
                    "--title",
                    "chemprop: coverage reached by the fuzzing corpus",
                ],
                check=True,
            )

    server, repo, run_id = (
        os.environ.get(k) for k in ("GITHUB_SERVER_URL", "GITHUB_REPOSITORY", "GITHUB_RUN_ID")
    )
    record = {
        "time": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "commit": os.environ.get("GITHUB_SHA", ""),
        "run_url": f"{server}/{repo}/actions/runs/{run_id}" if run_id else None,
        "coverage_report": "coverage/index.html" if overall else None,
        "overall": overall,
        "targets": {
            t: {k: v for k, v in s.items() if k not in ("target", "time")}
            for t, s in targets.items()
        },
    }

    hist_path = site / "history.json"
    history = json.loads(hist_path.read_text()) if hist_path.exists() else []
    history.append(record)
    hist_path.write_text(json.dumps(history[-MAX_RUNS:], indent=1))
    shutil.copy(HERE / "index.html", site / "index.html")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
