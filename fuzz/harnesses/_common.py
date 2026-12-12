"""Shared entry point for the Atheris fuzz harnesses.

Each harness defines ``test_one_input(data: bytes)`` and calls :func:`run`. Two modes:

* Fuzzing (default): hand control to Atheris/libFuzzer. Any libFuzzer flag works, e.g.
  ``python fuzz/harnesses/fuzz_molgraph.py corpus/ -max_total_time=60``.
* Keep-going: when ``FUZZ_FINDINGS_DIR`` is set, an uncaught exception or failed invariant is
  saved there once per unique signature (exception type + innermost chemprop/harness frame),
  together with the input that triggered it, and fuzzing continues. Without it, the first finding
  stops libFuzzer as usual and writes a ``crash-*`` file.
* Replay: ``python fuzz/harnesses/fuzz_molgraph.py --replay corpus/`` runs every file in the
  given directories through the harness once, without Atheris. CI uses this under coverage.py
  to measure how many lines of chemprop the corpus reaches.

Harnesses must import chemprop inside :func:`instrumented_imports` so Atheris can collect
coverage feedback from chemprop's Python code.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import sys
import traceback
from typing import Callable

REPLAY = "--replay" in sys.argv


def quiet_rdkit() -> None:
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")


@contextlib.contextmanager
def instrumented_imports():
    if REPLAY:
        yield
        return
    import atheris

    with atheris.instrument_imports(include=["chemprop"]):
        yield


def _signature(exc: BaseException) -> str:
    frames = traceback.extract_tb(exc.__traceback__)
    ours = [f for f in frames if "chemprop" in f.filename or "harnesses" in f.filename]
    f = (ours or frames)[-1]
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    rel = os.path.relpath(f.filename, root) if f.filename.startswith(root) else f.filename
    return f"{type(exc).__name__} at {rel}:{f.lineno}"


def keep_going(test_one_input: Callable[[bytes], None], findings_dir: str):
    os.makedirs(findings_dir, exist_ok=True)
    seen: set[str] = set()

    def wrapped(data: bytes) -> None:
        try:
            test_one_input(data)
        except Exception as exc:  # noqa: BLE001 - every unexpected exception is a finding
            sig = _signature(exc)
            if sig in seen:
                return
            seen.add(sig)
            key = hashlib.sha1(sig.encode()).hexdigest()[:12]
            base = os.path.join(findings_dir, f"finding-{key}")
            if not os.path.exists(base + ".txt"):
                with open(base + ".bin", "wb") as fh:
                    fh.write(data)
                with open(base + ".txt", "w") as fh:
                    fh.write(sig + "\n\ninput: " + repr(data) + "\n\n")
                    fh.write("".join(traceback.format_exception(exc)))
            print(f"\n*** FINDING: {sig} (saved to {base}.txt)\n", file=sys.stderr, flush=True)

    return wrapped


def _replay(test_one_input: Callable[[bytes], None], paths: list[str]) -> None:
    n = 0
    for root in paths:
        files = (
            [root]
            if os.path.isfile(root)
            else sorted(os.path.join(dp, f) for dp, _, fs in os.walk(root) for f in fs)
        )
        for path in files:
            with open(path, "rb") as fh:
                test_one_input(fh.read())
            n += 1
    print(f"replayed {n} inputs", file=sys.stderr)


def run(test_one_input: Callable[[bytes], None]) -> None:
    findings_dir = os.environ.get("FUZZ_FINDINGS_DIR")
    if findings_dir:
        test_one_input = keep_going(test_one_input, findings_dir)
    if REPLAY:
        _replay(test_one_input, [a for a in sys.argv[1:] if a != "--replay"])
        return
    import atheris

    atheris.Setup(sys.argv, test_one_input)
    atheris.Fuzz()
