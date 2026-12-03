# Pursuit–escape source migration

The release domain is `experiments/pursuit_escape`.

Source families are `VMASPursuitEscapeUnified` (single canonical environment,
paired evolution/MARL, closed evaluation and pinned native baselines),
`VMASPursuitEscapeAblation` (single-factor archive/database toggles and matched
external-peer ablation evaluation), and `VMASPursuitEscapeMARLTuning`
(`parameters()` numerical A/B profiles). Only code and declarative settings are
carried over; source experiments and result directories remain untouched.
`pursuit_sources.json` records the original copied-file hashes.

Migration changes:

- Version and source fingerprints are distinct from every prior experiment.
- Unified pursuit defaults remain two pursuers, one runner, 220 steps and goal
  extraction with eight valid hold steps. These physics values are recorded as
  implementation defaults because the linked PDF does not enumerate them.
- Production evolution defaults are 100 slots per role and 30 Pilot slots;
  opponent stages end at 30, 60, 90 and 100. No-pilot uses 100 formal slots.
- Qwen generation uses thinking, temperature 0.7 and top-p 0.95 for all methods;
  Ada retains a 32k generation cap and QD uses 16k. Keys and endpoints are
  supplied externally or as local placeholders.
- Candidate quality uses four games (four opponents × one scene). Stage scenes
  rotate for coevolution; Ada/Open/Shinka keep their fixed training panel.
- Default validation is 12 games per role and 24 over both representatives.
  The paper's wording is ambiguous about the role aggregation. The explicit
  `--validation-scenes` / `QDEVOLVE_PURSUIT_VALIDATION_SEEDS` override allows
  24 per role, and becomes part of run identity. Exact scene IDs and default
  evolution seed 42 are implementation choices.
- MARL uses 5M team steps per role, batch size 32, and existing improved A/B
  parameter values. Numerical profiles are code settings, not exported scores.
  The release selects checkpoints on its declared rule validation panel; it
  does not include historical-policy opponents from the old tuning pipeline.
- Final main evaluation retains the same-seed, balanced-role closed round robin
  with 40 Official and 42 Cross-play appearances per method. No old-policy
  import module or result cache is included or accepted by the release panel.
- Ablations evaluate against an explicitly frozen, newly trained seven-baseline
  reference pool. The reference seed is configurable through that main panel;
  it is not hard-coded to a prior result directory.
- Both upstream baseline runtime packages are local source subsets with fixed
  revisions. Retained runtime Python and LICENSE bytes are unchanged. Their
  benchmark READMEs are replaced by source notices, and UI/plot assets are
  excluded. The runtime lock hashes the resulting source-only package.
- No server launcher, local Conda interpreter, model path, symlink, initial
  evolved champion, result table, training weight or cached evaluation is
  embedded. MiniLM weights are resolved through an explicit external path.

Offline verification performed using an existing compatible Python environment:
`run.py check`; six contract tests covering effective configuration/ablation
invariants, validation-count interpretation, numeric profiles, 488-game closed
schedule/42 appearances per method, matched external-peer ablation schedules, and real VMAS physics/observation shapes;
native OpenEvolve/Shinka runner imports; retained upstream vendor hash checks.
No LLM request, training optimization or formal experiment was run. New-machine
dependency installation and full-budget numerical reproduction are not claimed.
