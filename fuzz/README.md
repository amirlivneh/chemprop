# Fuzzing

Coverage-guided fuzz harnesses for chemprop, built on [Atheris](https://github.com/google/atheris)
(libFuzzer for Python). They feed generated inputs into chemprop's own code and check invariants
that should always hold, so they catch crashes and wrong results on odd but legal inputs.

**Dashboard:** <https://amirlivneh.github.io/chemprop/fuzzing/> shows how coverage grows from run
to run, the latest findings, and a line-by-line coverage report of what the corpus reaches.

## Targets

| Target | What it exercises | Invariants checked |
| --- | --- | --- |
| `molgraph` | `make_mol` flags + `SimpleMoleculeMolGraphFeaturizer` in every atom-feature mode | shapes match atom/bond counts, edge indices in range, reverse-edge map is an involution, features finite |
| `reaction` | reaction SMILES + `CondensedGraphOfReactionFeaturizer` in every `RxnMode` | shapes, edge indices, reverse-edge map, features finite |
| `mol_featurizers` | Morgan binary/count fingerprints, charge featurizer | lengths, binary bits match positive counts, charge equals sum of formal charges |
| `data_pipeline` | `MoleculeDatapoint` → `MoleculeDataset` → target scaling → `collate_batch` → `make_split_indices` | scale/unscale round trips, NaN targets preserved, batched graphs don't cross molecules, splits are disjoint |
| `metrics` | MSE/MAE/RMSE and bounded variants, quantile loss, R² with random masks and weights | losses finite and non-negative, RMSE = √MSE, bounded ≤ unbounded, MAE ≤ RMSE, perfect prediction scores 0 |

## How CI runs them

[`.github/workflows/fuzz.yml`](../.github/workflows/fuzz.yml) runs every target in parallel, daily
(20 minutes each), on manual dispatch (time is an input), on pushes to `main` that touch `fuzz/`
(5 minutes) and on pull requests that touch `fuzz/` (2 minute smoke run).

* **Corpus.** Each job restores the newest corpus for its target from the Actions cache, fuzzes,
  minimizes the corpus with libFuzzer's `-merge`, and saves it under a new cache key. The workflow
  prunes older corpus caches. The seeds in `seeds/` are always added back, so a cache eviction only
  costs progress, never the starting point. Scheduled runs keep the cache from expiring.
* **Findings.** An uncaught exception or failed invariant is recorded once per unique signature and
  fuzzing continues. The job then fails with one annotation per finding; inputs and tracebacks are
  in the `fuzz-out-<target>` artifact.
* **Dashboard.** On the default branch, a final job combines every target's coverage, appends the
  run to `fuzzing/history.json` on the `gh-pages` branch and refreshes `fuzzing/index.html` and the
  HTML coverage report. GitHub Pages must serve the `gh-pages` branch (Settings → Pages → Deploy
  from a branch → `gh-pages` / root).

## Running locally

```bash
pip install -e . atheris coverage
python fuzz/run_campaign.py molgraph --seconds 60       # fuzz, minimize, measure coverage
./fuzz/harnesses/fuzz_reaction.py fuzz-corpus/reaction fuzz/seeds/reaction  # plain libFuzzer
./fuzz/harnesses/fuzz_reaction.py path/to/finding.bin   # reproduce one input
./fuzz/harnesses/fuzz_reaction.py --replay fuzz-corpus/reaction  # replay without Atheris
```

Harnesses must be run as executables (not `python harness.py`) for libFuzzer's `-merge` to work.

## Adding a harness

Create `harnesses/fuzz_<name>.py` that imports chemprop inside `_common.instrumented_imports()`,
defines `test_one_input(data: bytes)`, and ends with `_common.run(test_one_input)`. Make it
executable, add seeds in `make_seeds.py`, and add `<name>` to the matrix in `fuzz.yml`. Return
early for inputs chemprop rejects by design (such as invalid SMILES raising `RuntimeError`), and
assert only properties that must always hold.
