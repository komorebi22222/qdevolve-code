# Adaptive HQD

`adaptive_hqd` keeps the existing QD, HQD, and AdaEvolve implementations
unchanged. It adds a diversity-first pilot before regular HQD:

1. Generate viable structural policy variants from the common initial parent.
2. Record every configured trajectory descriptor for every pilot policy.
3. Select an interpretable descriptor pair using robust spread, uniqueness,
   opponent noise, pair correlation, joint 3 x 3 coverage, grid entropy, and
   preservation of distances in the full behavior vector.
4. Expand the pilot in configured batches when no pair passes. At the maximum
   pilot size, use the explicit fallback pair rather than silently accepting a
   weak projection.
5. Freeze quantile edges, rebuild the persistent archive from the pilot
   policies, and continue with normal HQD niche exploration/refinement.

Selection state and all pilot measurements are checkpointed under
`adaptive_hqd` in `openevolve_native_metadata.json`. The complete winning-pair
report is also written to `adaptive_descriptor_selection.json` in each
checkpoint directory.
