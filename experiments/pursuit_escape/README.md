# Unified pursuit–escape code

This directory contains source, prompts, initial policies, rule opponents,
configuration and evaluation tools. It contains no experimental results,
evolved policies, training checkpoints, model weights or external source links.

The paper is the PDF linked from <https://komorebi22222.github.io/qdevolve/>.
Its SHA256 is `5c2a28549c1a73fbb17a96608f88fa76b516be3293ed5dafdded015d676e8aba`.

## Paper settings and implementation choices

| Setting | Effective configuration | Source |
|---|---|---|
| Evolution budget, per role | 100 proposals, including 30 Pilot and 70 Refine proposals for QDCoevolve | Paper Sections 5.1/5.3 and Appendix B.3 |
| Other evolution methods | AdaEvolve, OpenEvolve, ShinkaEvolve: 100 proposals per role | Paper Appendix B.3 |
| Generator | Qwen3.6-27B, thinking enabled, temperature 0.7, top-p 0.95 | Paper Appendix B.1 |
| Generation cap | QDCoevolve/Open/Shinka 16,000 tokens; Ada 32,000 | Paper Appendix B.3; baseline adapter default |
| Candidate quality games | Four rule/roster opponents, one training scene | Paper four-game count; scene IDs are implementation defaults |
| Map | Two measured coordinates, three bins per coordinate | Paper Appendix C |
| Opponent-stage endpoints | 30, 60, 90, 100; refresh retained policies before further proposals | Paper Appendix C |
| MARL budget | 5,000,000 team-environment steps per role | Paper Appendix B.1 |
| Validation | Default 12 games per role, 24 for the pair; configurable | Explicit interpretation of an ambiguous paper count |
| Official | Four rules, five scenes, both controlled roles: 40 appearances/method | Paper |
| Cross-play | Seven other methods, three scenes, both role directions: 42 appearances/method | Paper |
| Pooled | Sum of points divided by 82; weights 40/82 and 42/82 | Paper |

The paper does not specify all pursuit physics, seed IDs or MARL
hyperparameters. `references/unified_environment.yaml` therefore records the
existing unified implementation: two pursuers and one runner, 220 steps,
goal extraction with eight consecutive valid hold steps, capture priority and
pursuer victory on timeout. These are implementation defaults, not claims that
the PDF explicitly lists these numbers. All methods use this same environment.

The default evolution seed is 42. Training scenes begin at 1000, validation uses
2000–2002, and final scenes use 22100–22104. The paper does not specify these IDs.
The wording “24 validation games” does not resolve whether the pursuit count is
per role or across two role representatives. This release chooses 12 per role
(four rules × three scenes), totaling 24. Set
`--validation-scenes 2000 2001 2002 2003 2004 2005` for 24 per role. The override
is recorded in run manifests and must be kept fixed when resuming.

`vmas_suite/parameters.py` records the improved numerical MARL profiles used by
the existing tuning implementation. It contains parameter values and role
profile choices only. The paper does not publish the complete hyperparameter
table. The published code does not embed the old profile-selection scores,
historical policy opponents or weights, so running it creates new experiments;
it does not replay the historical training trajectory.

## Install and check

Use the root project's VMAS environment. To install the pinned optional
OpenEvolve/Shinka runtime dependencies from this directory:

```bash
python -m pip install -e native_baselines/vendor/openevolve
python -m pip install -e native_baselines/vendor/ShinkaEvolve
python -m pip install sentence-transformers
python run.py check
python run.py test
```

The native baseline snapshots use the paper revisions OpenEvolve
`411fb59c886c18704caaffb611e17cf9e7d824d2` and ShinkaEvolve
`9912af12d423504b8d580f4179fd15f5f88b8c50`. Runtime Python files and licenses
are preserved; UI/plot assets are excluded, and upstream overview READMEs are
replaced with source/license notices. `native_baselines/locks/upstream.json`
seals every retained vendor file.

Shinka needs an external local MiniLM model. Set `QDEVOLVE_EMBEDDING_MODEL` or
`--embedding-path` to a directory for
`sentence-transformers/all-MiniLM-L6-v2`, revision
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. Model weights are deliberately
external to this source collection. The default location is
`~/.cache/qdevolve/all-MiniLM-L6-v2`.

## Run new experiments

Use an output directory outside this source collection when preserving a clean
code artifact. Each command trains both roles and selects representatives on
validation. It does not open final-test scenes.

```bash
python run.py train --method coevolve --seed 42 --output /new-experiments/pursuit/coevolve/seed42 \
  --api-base http://127.0.0.1:8001/v1
python run.py train --method ada --seed 42 --output /new-experiments/pursuit/ada/seed42
python run.py train --method openevolve --seed 42 --output /new-experiments/pursuit/openevolve/seed42
python run.py train --method shinkaevolve --seed 42 --output /new-experiments/pursuit/shinkaevolve/seed42
python run.py train --method mappo --seed 42 --output /new-experiments/pursuit/mappo/seed42
```

The MARL names are `ippo`, `mappo`, `vdn`, `qmix`. All default to 5M steps per
role and batch size 32. They retain the original learner equations, networks,
observations, rewards and action interface; only numerical training parameters
are selected from the documented profiles. Use the same command plus `--resume`
to continue a matching run. For authenticated model services use
`QDEVOLVE_API_KEY` for QD/Ada and `BASELINES_API_KEY` for Open/Shinka.

## Main evaluation

Create a JSON file listing all eight newly completed run directories, for
example `{"runs":[{"method":"coevolve","seed":42,"run":"/new-experiments/pursuit/coevolve/seed42"}, ...]}`.
Then freeze selected policies and the schedule before testing:

```bash
python -m vmas_suite.common_panel freeze --runs-file /new-experiments/pursuit/runs.json \
  --output /new-experiments/pursuit/panel
python -m vmas_suite.common_panel run --output /new-experiments/pursuit/panel --workers 4
python -m vmas_suite.common_panel report --output /new-experiments/pursuit/panel
```

There are 320 Official and 168 Cross-play physical games. Each Cross-play game
scores both participants, giving 336 Cross-play appearances in total and 42
per method. Complementary win points imply a 50% average over the closed
Cross-play pool. Different evolution seeds form separate same-seed pools before
computing across-seed means. Historical-policy import is not supported here.

## Single-factor ablations

Available conditions are `qd_full`, `qd_success_only`, `qd_no_pilot`, and
`qd_no_curriculum`. Full, success-only and no-curriculum use 30+70 slots.
No-pilot uses all 100 slots for formal search with a predeclared 3×3
`route_side`/`turning` grid. Success-only preserves the behavior archive and
descriptor screening while replacing performance ordering with win rate.
No-curriculum keeps stage boundaries, scene rotation and archive refreshes but
uses four fixed rule opponents. All other code paths are preserved.

```bash
python run.py train --method qd_success_only --seed 42 \
  --output /new-experiments/pursuit/qd_success_only/seed42
```

Train all four conditions and list them in an explicit runs JSON, then use the
seven non-QDCoevolve representatives from the newly frozen main panel:

```bash
python -m vmas_suite.ablation_panel freeze --seeds 42 \
  --runs-file /new-experiments/pursuit/ablation-runs.json \
  --reference-panel /new-experiments/pursuit/panel/manifest.json \
  --output /new-experiments/pursuit/ablation-panel
python -m vmas_suite.ablation_panel run --output /new-experiments/pursuit/ablation-panel --workers 4
```

Ablation Cross-play uses the same seven fixed baseline opponents for every
condition; conditions do not join each other's opponent pool. It is therefore
distinct from the eight-method closed main panel. No result from either panel
is included in this code directory.
