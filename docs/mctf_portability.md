# MCTF source and paper alignment

The MCTF domain combines the prior portable MCTF suite with the existing
single-factor ablation implementation. Sources are listed in `mctf_sources.json`
and `mctf_baseline_sources.json`. No evolved policy or historical game is copied.

Paper settings implemented by the entry point:

- Qwen with thinking, temperature0.7 and top-p0.95;100 proposal slots.
-30Pilot+70Refine; no-Pilot uses0+100 and a predeclared3x3 grid.
- Four training games per candidate for QDCoevolve and AdaEvolve; the Ada native
  search remains intact, with32k generation tokens versus16k for our methods.
- Historical rosters refresh before the first Refine and after every30Refine
  slots; no-history disables both roster transitions and associated reevaluation.
- PyQuaticus3v3,160x80,600 simulated seconds, canonical-side program adaptation.
-24validation games,40Official and42Cross-play appearances. Terminal captures
  determine final points; training composite-score wins are a separate measure.

Implementation defaults, not facts specified in the paper:

- Search seed42; training scene42; validation scenes2000..2002 and test scenes
  22100..22104 (Cross-play uses the first three). The sets are disjoint.
- Five fixed suite training snapshots (initial,30,60,90,100) are validation
  candidates, with identical code deduplicated. Native Open/Shinka use their five
  highest training candidates. This differs from the explicitly specified five
  finalists in cooperation: the paper does not specify competitive finalist sets.
- QD validation uses its native quality ordering, with the success-only variant
  retaining only score-defined wins. Ada/MARL use native mean composite score;
  upstream Open/Shinka select by validation capture points, then capture margin
  and composite score. These are explicit implementation choices because the
  paper gives the24-game panel without a complete validation ordering recipe.
- MARL exposes the existing improved source configuration, including AFP action
  repetition, reward settings, optimizer schedules and imitation initialization.
  Its200k-step default comes from that source config; the paper does not give
  MCTF MARL training steps or the complete initialization protocol. Override
  `--team-steps` explicitly when choosing a documented reproduction budget.
- The final MARL export is a candidate for the common24-game validation. This
  release does not recover or redistribute the historical checkpoint candidates.

The new `suite.panel` accepts only completed training and validation provenance,
freezes policy hashes before testing, checks matched initial states and refuses
incomplete or changed caches. Eight-method Cross-play scores both participants
and checks exactly50% mean points. Ablations reference the same seven main
baseline policies; their focal average has no50% constraint.

The local PyQuaticus package preserves BSD attribution. `setup.sh` builds from
a temporary source copy with an explicit setuptools-scm fallback version, so
installation does not write build metadata into this release. Each launcher
also sets its isolated source path. LLM and embedding weights remain
external dependencies. Offline smoke checks use temporary directories.
