# Fuzzing and formal verification harnesses for chemprop

Fixes for the confirmed issues are on branch `claude/project-thread-ook30q`.

## Requirements
`pip install hypothesis z3-solver pytest`; Quint (`npm i -g @informalsystems/quint`); Java + `tla2tools.jar`.

## Run
- Property-based fuzzing: `cd verification/fuzz && python -m pytest -q -p no:cacheprovider .`
  (`test_metrics.py::test_binary_mcc_vs_sklearn` and `test_r2_per_task` intentionally fail: they document
  the soft binary MCC metric and pooled multi-task R2, which are left as design questions.)
- Repro scripts: `probe*.py`, `perf_split2.py`.
- Z3: `python verification/formal/z3_checks.py`
- Quint: `quint run verification/formal/dataset_cache.qnt --main=buggy --invariant=servedMatchesReported` (violation) and `--main=fixed` (ok)
- TLA+: `cd verification/formal/tla && java -cp tla2tools.jar tlc2.TLC -config Buggy.cfg DataLoaderDropLast` (violation) / `-config Fixed.cfg` (no error)
