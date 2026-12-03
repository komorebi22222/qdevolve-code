# Hierarchical QD

`hqd` is a two-layer extension of `multiagent_qd`. It keeps the same evaluator,
behavior descriptors, frozen pilot grid, persistent niche elites, island
rotation, and lexicographic quality objective. Only parent/target selection and
phase-specific generation guidance change.

## Layer 1: style exploration

HQD first targets the least occupied behavior cells. Ties are balanced by the
number of previous generation attempts, and the closest available elite is used
as the parent. The generated prompt contains the target cell's measured bounds
and asks for a structural strategy change, such as role assignment,
coordination, switching logic, or tactical organization.

The exploration layer:

- always runs through `hqd_exploration_min_iterations`
- switches on the next iteration when archive coverage reaches
  `hqd_exploration_target_coverage`
- switches after `hqd_exploration_max_iterations` even if the target coverage
  was not reached

The pilot is unchanged and is not counted as HQD exploration when
`exclude_pilot_from_search_budget: true`.

## Layer 2: niche refinement

At the transition, HQD freezes the list of discovered style cells. Refinement
selects the best elite in the target cell as the parent and supplies same-cell,
neighboring, and global-best context. The prompt asks the model to preserve the
target style while improving the existing QD quality objectives.

`hqd_refinement_focus_ratio` controls how often selection focuses on the top
`hqd_refinement_top_niches` cells. The remaining selections are balanced across
the full frozen style portfolio. The inherited `global_best_parent_ratio`
remains active as an explicit global-best refinement branch.

## MCTF baseline

The MCTF configuration is:

```text
benchmarks/multi_agent/pyquaticus/ctf/config_official_easy_2x4_hqd_posture_rotation_v7_local.yaml
```

It matches the current QD baseline except for `search.type: hqd` and these
phase controls:

```yaml
hqd_exploration_min_iterations: 30
hqd_exploration_max_iterations: 50
hqd_exploration_target_coverage: 0.8
hqd_refinement_top_niches: 4
hqd_refinement_focus_ratio: 0.75
```

Run it with a fresh output directory:

```bash
cd /path/to/your/research/project
python -m skydiscover.cli \
  benchmarks/multi_agent/pyquaticus/ctf/initial_program.py \
  benchmarks/multi_agent/pyquaticus/ctf/evaluator.py \
  --config benchmarks/multi_agent/pyquaticus/ctf/config_official_easy_2x4_hqd_posture_rotation_v7_local.yaml \
  --api-base http://127.0.0.1:8001/v1 \
  --output outputs/mctf/hqd_posture_rotation_v7_seed42
```

## Audit and resume

Each retained child records `hqd_phase`, `hqd_target_niche`,
`hqd_actual_niche`, and `hqd_target_hit` in program metadata. Aggregate target
attempts, hits, transition iteration, transition coverage, and the frozen style
portfolio are stored under `hqd` in `openevolve_native_metadata.json`.

HQD checkpoints restore this state. A plain QD or Ada checkpoint cannot be
resumed as HQD because its earlier sampling history has no hierarchy state.
