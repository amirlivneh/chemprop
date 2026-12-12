// Quint model of chemprop.data.datasets.MoleculeDataset feature/caching state.
// Mirrors: V_fs setter -> _init_cache(); cache setter -> _init_cache(); reset() assigns the private
// __V_fs/__E_fs/__V_ds fields directly (no _init_cache()); normalize_inputs() goes through the setter.
// _init_cache() snapshots the current V_fs into mg_cache (MolGraphCache featurizes them eagerly,
// MolGraphCacheOnTheFly copies the list with list(V_fs)), so both cache kinds hold a snapshot.
module dataset_cache {
  type Feat = str            // "raw" | "scaled"
  const FIXED: bool          // true = reset() also calls _init_cache()

  var V_fs: Feat             // what the dataset reports (ds.V_fs)
  var cacheOn: bool
  var mgSnapshot: Feat       // features baked into the MolGraphs served by __getitem__

  action init = all { V_fs' = "raw", cacheOn' = false, mgSnapshot' = "raw" }

  action normalizeVf = all { V_fs' = "scaled", mgSnapshot' = "scaled", cacheOn' = cacheOn }
  action setCache = nondet b = Set(true, false).oneOf()
                    all { cacheOn' = b, mgSnapshot' = V_fs, V_fs' = V_fs }
  action reset = all { V_fs' = "raw", mgSnapshot' = if (FIXED) "raw" else mgSnapshot, cacheOn' = cacheOn }

  action step = any { normalizeVf, setCache, reset }

  // Safety: the graphs served to the model use exactly the features the dataset reports.
  val servedMatchesReported = mgSnapshot == V_fs
}

module buggy { import dataset_cache(FIXED = false).* }
module fixed { import dataset_cache(FIXED = true).* }
