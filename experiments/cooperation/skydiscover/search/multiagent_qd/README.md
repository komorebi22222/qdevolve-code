# MultiAgent QD

`multiagent_qd` extends `openevolve_native` for coordination-style multi-agent benchmarks.

Compared with plain `openevolve_native`, it adds:

- fixed-range or pilot-calibrated behavior descriptor bins
- direct ingestion of evaluator-provided `artifacts["behavior_descriptor"]`
- niche-level statistics tailored for quality-diversity analysis
- context sampling that prefers nearby niche elites for local QD refinement

## Pilot-calibrated bins

Set `behavior_descriptor_partition: pilot_quantile` to collect the first
`behavior_descriptor_pilot_size` valid, non-migration programs. Quantile cuts
are then computed at `1 / bins`, `2 / bins`, and so on. The cuts are frozen for
the rest of the run, the island feature maps are rebuilt once, and the pilot
state is persisted in `openevolve_native_metadata.json`.

Until the pilot finishes, configured descriptor ranges provide provisional
equal-width bins. `get_statistics()["multiagent_qd"]` reports the pilot count,
frozen state, and final bin edges. Use a fresh output directory when changing
descriptor names, bin count, or partition mode.

For descriptor calibration, `behavior_descriptor_pilot_targets` can contain a
cycle of natural-language behavior targets. While the pilot is active, the
next target is included in the sampled parent's information label so the code
generator can produce a deliberately broad support set. Target labels stop as
soon as the partition freezes and therefore do not constrain formal search.
The evaluator still determines the measured descriptor; a requested target is
never used as the program's bin coordinate.

Set `behavior_descriptor_pilot_parent_mode: initial` to generate every targeted
pilot descendant from the first pilot program. This prevents an early
high-fitness lineage from biasing later calibration targets. The default
`search` mode keeps normal parent selection during the pilot.

For stratified calibration, `behavior_descriptor_pilot_target_ranges` can
provide one measured descriptor-range mapping per target. A generated program
outside any requested range remains auditable in the database but does not
consume a pilot slot; the same target is generated again. Use broad,
behaviorally meaningful ranges to avoid an unbounded warm-up.

Set `exclude_pilot_from_search_budget: true` when the pilot should precede the
configured formal iteration budget rather than consume it.

For reproducible calibration, `behavior_descriptor_pilot_seed_program_paths`
can list deterministic policy files that are evaluated after the initial
program and before formal discovery. Set
`behavior_descriptor_pilot_seed_max_parallel_evaluations` above one to evaluate
them in isolated worker processes, and
`behavior_descriptor_pilot_seed_require_complete: true` to fail fast unless the
suite freezes the partition. The evaluator's measured trajectories remain the
only source of descriptor values.

Set `behavior_descriptor_pilot_seed_retain_in_search: false` for
calibration-only policies. Their programs and measurements remain in the
checkpoint for audit, but they are removed from the breeding population and
archive after the grid freezes. This keeps formal archive coverage meaningful
instead of pre-filling every niche with deliberately weak calibration policies.

The default descriptor space expects three normalized dimensions in `[0, 1]`:

- `task_progress`
- `team_dispersion`
- `safety_margin`

Evaluators can either:

1. return these values directly in `metrics`, or
2. return a structured artifact:

```python
{
    "metrics": {...},
    "artifacts": {
        "behavior_descriptor": {
            "space": "coordination_v1",
            "values": {
                "task_progress": 0.83,
                "team_dispersion": 0.44,
                "safety_margin": 0.91,
            },
        },
    },
}
```
