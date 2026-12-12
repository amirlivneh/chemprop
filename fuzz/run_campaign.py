#!/usr/bin/env python3
"""Run one fuzz target for a fixed time, minimize its corpus and measure line coverage.

Used by .github/workflows/fuzz.yml, but works the same locally::

    python fuzz/run_campaign.py molgraph --seconds 60

Writes, under --out (default ``fuzz-out/<target>``):

* ``stats.json``  - numbers for the coverage dashboard
* ``.coverage.<target>`` - coverage.py data from replaying the minimized corpus
* ``findings/``  - one ``finding-*.txt`` + ``.bin`` per unique failure (plus libFuzzer
  ``timeout-*``/``oom-*`` files)

The corpus directory (default ``fuzz-corpus/<target>``) is minimized in place. Exits 0 even when
there are findings so callers can still save the corpus; check ``stats.json`` or the findings dir.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
TARGETS = sorted(p.stem.removeprefix("fuzz_") for p in (HERE / "harnesses").glob("fuzz_*.py"))
DONE_RE = re.compile(r"#(\d+)\s+DONE\s+cov: (\d+) ft: (\d+) corp: (\d+)/")
PROGRESS_RE = re.compile(r"#(\d+)\s+\S+\s+cov: (\d+) ft: (\d+) corp: (\d+)/")


def dir_stats(d: Path) -> tuple[int, int]:
    files = [p for p in d.iterdir() if p.is_file()]
    return len(files), sum(p.stat().st_size for p in files)


def fuzz(harness: Path, corpus: Path, seeds: Path, findings: Path, seconds: int, log: Path) -> dict:
    env = dict(os.environ, FUZZ_FINDINGS_DIR=str(findings))
    cmd = [
        str(harness),
        str(corpus),
        str(seeds),
        f"-max_total_time={seconds}",
        "-timeout=60",
        "-rss_limit_mb=4096",
        "-max_len=4096",
        "-print_final_stats=1",
        f"-artifact_prefix={findings}/",
    ]
    print("+", " ".join(cmd), flush=True)
    with open(log, "w") as fh:
        proc = subprocess.Popen(
            cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        for line in proc.stdout:
            fh.write(line)
            if "NEW" not in line and "REDUCE" not in line:  # keep CI logs readable
                sys.stdout.write(line)
        rc = proc.wait()
    text = log.read_text(errors="replace")
    m = DONE_RE.findall(text) or PROGRESS_RE.findall(text)
    execs, cov, ft, _ = (int(x) for x in m[-1]) if m else (0, 0, 0, 0)
    execs_m = re.findall(r"stat::number_of_executed_units: (\d+)", text)
    return {
        "exit_code": rc,
        "execs": int(execs_m[-1]) if execs_m else execs,
        "edges": cov,
        "features": ft,
    }


def minimize(harness: Path, corpus: Path, seeds: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        merged = Path(tmp) / "merged"
        merged.mkdir()
        cmd = [
            str(harness),
            "-merge=1",
            "-timeout=60",
            "-rss_limit_mb=4096",
            str(merged),
            str(corpus),
            str(seeds),
        ]
        env = dict(os.environ, FUZZ_FINDINGS_DIR=str(Path(tmp) / "ignored"))
        res = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if res.returncode != 0 or not any(merged.iterdir()):
            print(
                "corpus merge failed; keeping the unminimized corpus\n"
                + res.stdout[-2000:]
                + res.stderr[-2000:]
            )
            return
        shutil.rmtree(corpus)
        shutil.copytree(merged, corpus)


def measure_coverage(harness: Path, corpus: Path, data_file: Path) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ, FUZZ_FINDINGS_DIR=str(Path(tmp) / "ignored"))
        subprocess.run(
            [
                sys.executable,
                "-m",
                "coverage",
                "run",
                f"--data-file={data_file}",
                "--source=chemprop",
                str(harness),
                "--replay",
                str(corpus),
            ],
            env=env,
            check=True,
        )
        report = Path(tmp) / "cov.json"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "coverage",
                "json",
                f"--data-file={data_file}",
                "-o",
                str(report),
                "-q",
            ],
            check=True,
        )
        totals = json.loads(report.read_text())["totals"]
    return {
        "lines_covered": totals["covered_lines"],
        "lines_total": totals["num_statements"],
        "line_pct": round(totals["percent_covered"], 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("target", choices=TARGETS)
    ap.add_argument("--seconds", type=int, default=60)
    ap.add_argument("--corpus", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    corpus = (args.corpus or Path("fuzz-corpus") / args.target).resolve()
    out = (args.out or Path("fuzz-out") / args.target).resolve()
    findings = out / "findings"
    for d in (corpus, findings):
        d.mkdir(parents=True, exist_ok=True)
    harness = HERE / "harnesses" / f"fuzz_{args.target}.py"
    seeds = HERE / "seeds" / args.target

    files_before, _ = dir_stats(corpus)
    t0 = time.time()
    run = fuzz(harness, corpus, seeds, findings, args.seconds, out / "fuzz.log")
    minimize(harness, corpus, seeds)
    files, size = dir_stats(corpus)
    cov = measure_coverage(harness, corpus, out / f".coverage.{args.target}")

    finding_files = sorted(findings.iterdir())
    signatures = [p.read_text().splitlines()[0] for p in finding_files if p.suffix == ".txt"]
    signatures += [
        p.name
        for p in finding_files
        if p.name.startswith(("timeout-", "oom-", "crash-", "slow-unit-"))
    ]
    stats = {
        "target": args.target,
        "time": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "seconds": args.seconds,
        "wall_seconds": round(time.time() - t0, 1),
        **run,
        "corpus_files_before": files_before,
        "corpus_files": files,
        "corpus_bytes": size,
        **cov,
        "findings": signatures,
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
