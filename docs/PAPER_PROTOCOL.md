# Paper experiment protocol

This document records experiment settings from the paper linked by the public
[QDEvolve project page](https://komorebi22222.github.io/qdevolve/). It contains no
experimental outcomes, result tables, generated policies, or evaluation records.
Page numbers below are **physical PDF pages**, counting the first page as page 1.

- Paper: [QDEvolve: Two-Stage Behavior-Grounded Program Evolution](https://komorebi22222.github.io/qdevolve/assets/paper.pdf?v=5c2a28549c1a).
- Reference SHA-256: `5c2a28549c1a73fbb17a96608f88fa76b516be3293ed5dafdded015d676e8aba`.
- Reference length: 19 PDF pages.
- Machine-readable settings: [`../configs/paper_protocol.yaml`](../configs/paper_protocol.yaml).

The paper is the authority for explicitly reported settings. Values absent from
the paper must be identified as implementation defaults in the domain configs;
their presence in existing source code does not make them paper specifications.

## Shared search and generation settings

| Setting explicitly specified by the paper | Value | Source |
|---|---|---|
| Program generator | Qwen3.6-27B, thinking enabled | p. 13, B.1 |
| Temperature / nucleus sampling | 0.7 / 0.95 | p. 13, B.1 |
| Search budget | 100 proposal slots per method and task | p. 6, 5.1; p. 13, B.3 |
| Full QDEvolve / QDCoevolve allocation | 30 Pilot + 70 Refine | p. 6, 5.1; p. 13, B.3 |
| Without Pilot | 0 Pilot + 100 Refine | p. 8, 5.6 |
| Competitive pursuit budget | Applied separately to each controlled role | p. 6, 5.1; p. 8, 5.6 |
| Program-evolution baselines | AdaEvolve, OpenEvolve, ShinkaEvolve | p. 6, 5.1 |
| OpenEvolve revision | `411fb59` | p. 13, B.1 |
| ShinkaEvolve revision | `9912af1` | p. 13, B.1 |
| Shinka novelty embeddings | Local MiniLM | p. 13, B.1 |

One proposal slot includes permitted repair attempts and is consumed even if no
valid candidate is obtained. Initial evaluation, fixed-map calibration, opponent
refreshes, validation, and final testing are separate from proposal slots
(p. 13, B.3). The paper does not give a universal repair-attempt limit.

## Cooperative VMAS

The paper specifies **ten custom tasks**, rather than an unmodified upstream VMAS
scenario collection. Every task uses ten robots, a 300-step horizon, a common
`10 x 61` observation matrix, and a `10 x 2` array of continuous forces
(p. 12, A.1 and Table A1). Each observation row contains four self-state features,
nine five-feature neighbor slots, and twelve lidar readings. Public geometry and
stable agent indices are available; private simulator state and split identifiers
are excluded.

| Task | Required collective outcome |
|---|---|
| Aggregation | A connected and compact team |
| Flocking | Cohesion, motion alignment, tracking, and trajectory agreement |
| Shaping | Centered target shape under rigid alignment, without scale fitting |
| Encircling | Required radius and angular coverage around the beacon |
| Crossing | Assigned destinations reached through the opening without contact |
| Coverage | Sensed grid coverage and uniform neighbor spacing |
| Exploration | Every exploration-grid cell actually visited |
| Pursuing | Cohesive tracking of a moving beacon |
| Bridging | Anchored endpoints and bounded gaps |
| Clustering | Every robot reaches its own class region |

Task conditions and absence of contact must hold over the final 20 steps.
Crossing additionally forbids contact throughout the episode. Cooperative
Pursuing is distinct from adversarial pursuit–escape (p. 12, A.1).

Per method and task, the paper specifies eight training scenes, 32 validation
scenes, five training finalists, and 200 held-out test scenes. Validation chooses
one policy from those five finalists, and that frozen policy is tested once.
The generation limit is 16,000 tokens. Task-level success rates are weighted
equally in a macro average (p. 13, B.3).

The cooperative main comparison contains the four program-evolution methods.
The paper introduces MARL baselines for the competitive suites; it does not
specify a cooperative MARL main-comparison protocol (p. 6, 5.1).

### Quality, behavior, and cooperative search

The cooperative quality vector is compared lexicographically, in this order
(p. 13, B.2; p. 14, C.1):

1. Number of successful training scenes.
2. Worst-quality bucket.
3. Mean-quality bucket.
4. Safety bucket.
5. Raw mean quality.
6. Raw worst quality.

Quality buckets have precision 0.01. Safety measures the fraction of contact-free
steps. These quality buckets are distinct from behavioral archive bins.

The cooperative behavior library contains dispersion, motion alignment, speed
heterogeneity, and rotation. Dispersion is mean agent distance from the centroid
divided by 2.5 and clipped to `[0, 1]`. Alignment averages the norm of the team's
mean unit velocity; stationary agents contribute zero. Speed heterogeneity is
the across-agent speed standard deviation divided by 0.5 and clipped to `[0, 1]`.
Measurements are averaged across training episodes, and within-policy episode
standard deviations are retained (p. 14, C.1). The paper names rotation but does
not give its complete numerical implementation.

Before feasibility, refinement uses the best archived representative. Scheduled
clean restarts use the initial program without references: every fourth proposal
is eligible when no representative has raw success at least 0.999 or the task is
Crossing. After feasibility, the five-proposal cycle is local edit, local edit,
recombination, local edit, and less-tried-niche improvement. After at least four
proposals without improvement, the second local edit becomes recombination.
Failure advances the cycle, which does not reset at feasibility
(p. 5, 4.3; p. 15, C.4).

Pilot retains at most two novelty references. Refine retains at most five
references: best representative, non-parent representative farthest in Manhattan
grid distance, then the remaining representatives by quality. Duplicate and
parent-equivalent source is removed. Local edits and recombination use
SEARCH/REPLACE; less-tried-niche improvement permits full rewrites
(p. 15–16, C.4 and C.6).

## QD descriptor selection and archive

Pilot selects two descriptor coordinates for a `3 x 3` grid with nine cells.
One-third and two-thirds quantiles provide interior boundaries. A configured
minimum-span rule handles degenerate intervals; its numerical value and each
suite's fallback coordinate pair are not specified in the paper. The coordinates
and boundaries remain fixed throughout Refine. Fewer than three valid Pilot
records causes failure; a fallback does not extend the budget
(p. 5, 4.2; p. 15, C.5).

| Eligibility condition | Threshold | Source |
|---|---:|---|
| Middle width / configured feature-range width | at least 0.08 | p. 16, Table A3 |
| Robust span / configured feature-range width | at least 0.15 | p. 16, Table A3 |
| Unique-value fraction | at least 0.5 | p. 16, Table A3 |
| Dominant-value mass | at most 0.3 | p. 16, Table A3 |
| Median within-policy standard deviation / middle width | at most 0.5 | p. 16, Table A3 |
| Occupied provisional cells | at least 7 of 9 | p. 16, Table A3 |
| Absolute correlation of the coordinate pair | at most 0.8 | p. 16, Table A3 |

The two coordinates must also come from distinct semantic families. Values are
grouped at eight decimal places when computing uniqueness and dominant mass.
For coordinate `j`, with middle width `w_j`, robust span `r_j`, configured range
width `L_j`, unique fraction `u_j`, and within-policy median standard deviation
`sigma_j`, the suitability is:

```text
d_j = sigma_j / w_j       if w_j > 1e-12, else 1e12
s_j = (w_j + r_j) / L_j + u_j + 1 / (1 + max(0, d_j))
```

For pair `J`, the selection score is:

```text
S(J) = 1.5 * occupied_cells / 9
       + normalized_occupancy_entropy
       + max(0, full_vector_distance_fidelity)
       + (1 - absolute_pair_correlation)
       + 0.25 * mean_coordinate_suitability
       - 0.25 * largest_absolute_quality_correlation
```

Occupancy entropy is divided by `log(9)`. Distance fidelity is Pearson
correlation between projected and full-vector pairwise Euclidean distances,
using 0.1-quantile and robust-span normalization and omitting negligible-span
full-vector coordinates. Each occupied niche retains its best representative;
strict quality improvements replace it and ties preserve the incumbent
(p. 5, 4.3; p. 15, C.5).

## Competitive evaluation shared by pursuit–escape and MCTF

The compared pool contains four program-evolution methods and IPPO, MAPPO, VDN,
and QMIX. One final policy is selected on 24 validation games; pursuit–escape
selects separately for each role. Each method receives:

- **Official:** four rule opponents, two roles/sides, and five matched randomized
  scenes, giving 40 scored appearances.
- **Cross-play:** the other seven methods, two roles/sides, and three matched
  randomized scenes, giving 42 scored appearances; self-play is excluded.
- **Pooled:** all 82 appearances weighted equally, rather than an unweighted
  average of the two percentages.

A win contributes one point, a draw half a point, and a loss zero. The eight-way
Cross-play panel has 168 physical games, with both participants scored. Initial
states must match across compared methods; the MCTF appendix explicitly checks
initial-state hashes and excludes fixed-start games
(p. 6, 5.1; p. 7–8, 5.3–5.4; p. 13, A.2–A.3).

QDCoevolve and AdaEvolve each use four quality-evaluation training games per
candidate. The competitive generation limits are 16,000 tokens for our methods
and 32,000 for AdaEvolve. The paper does not provide equally explicit
competitive generation limits for OpenEvolve and ShinkaEvolve (p. 13, B.3).

### Unified pursuit–escape

All methods share one environment, with each controlled role searched separately.
The paper does not explicitly give the numerical player counts, horizon, exit
geometry, or capture/escape thresholds: use the unified environment's documented
implementation defaults rather than attributing those numbers to the paper.

MARL training uses five million team-environment steps **per role** with
validation checkpoint selection (p. 7, 5.3; p. 13, B.1). Search quality ranks
overall win rate, then mean winning speed (p. 13, B.2).

History stages end at per-role proposal slots 30, 60, 90, and 100. Histories and
both rosters are established before either role searches in a stage, and histories
update only after both roles finish. The roster contains opposite-role rules
0 and 2, the opposite-role champion, and one historical challenger; rule 1 fills
a missing challenger. Each history update adds the champion and up to two
source-distinct niche representatives (p. 16, C.8).

The learner's champion faces eligible historical rivals on four current-stage
scenes to estimate win rate `p_hat`. Challenger weights are
`max(0.025, (1 - p_hat)^2)`, with no uniform mixture. Every candidate plays one
game against each roster member. Behavior is measured separately against four
fixed rule opponents on two fixed probe scenes, independent of the curriculum
(p. 16, C.8).

Pursuit behavior features include route side, turning, idle fraction, and
tangential motion; pursuers additionally include formation width and role
rotation (p. 14, C.1).

### Multi-agent capture the flag

MCTF uses PyQuaticus, three agents per team, a `160 x 80` arena, and a
600-second simulated horizon. Evolution controls blue; final red-side execution
uses a common canonical-side adapter for observations, team semantics, and
actions (p. 13, A.3).

Training quality ranks composite-score win count, worst-opponent capture margin,
mean capture margin, grab margin, and a dense tie-breaker. Final wins and draws
use **capture margin only** (p. 13, B.2).

Pilot uses four rule opponents. The first historical roster is formed before
Refine and refreshed every 30 completed Refine slots. It contains two rotating
rule opponents, the champion, and a historical challenger. Rules fill shortages.
Updates add the champion and up to two source-distinct niche representatives.
Each candidate faces all four roster members once as blue; historical policies
use the common red-side adapter (p. 16, C.8).

The challenger mixture uses squared difficulty weights, weight floor `eta = 0`,
and uniform mixing `lambda = 0.15`. Estimates use the current champion's results
against the preceding roster with win/draw/loss points `1/0.5/0`; unobserved
historical candidates receive estimate `0.5`, and zero total weight falls back
to uniform sampling (p. 16, C.8).

After every roster change, retained programs are reevaluated before quality
ranking and parent selection. MCTF behaviors are also remeasured; niche membership
may change even though descriptor coordinates and bin boundaries stay fixed.
Fixed-opponent QDEvolve retains the official roster. The separately mentioned
fixed-map control uses 100 proposals **after** calibration on the initial policy
and 19 predefined policies (p. 13, B.3; p. 16, C.8).

Competitive refinement uses global-best probability `0.15` when the corresponding
niche remains eligible, then a conditional probability `0.75` of choosing the
least-requested niche among the best four eligible niches; the remaining branch
uses all eligible niches. References prioritize other representatives of the
target niche, adjacent niches, and the global best, with at most five records
(p. 16, C.7).

## Component controls

| Suite | Configurations | Budget | Source |
|---|---|---|---|
| Cooperative | Full; success-only ranking; without Pilot; without both | 30+70 with Pilot, otherwise 0+100 | p. 8–9, 5.6 and Table 4 |
| Pursuit–escape | Full; success-only ranking; without Pilot; without history and reevaluation | Same allocation, separately per role | p. 8–9, 5.6 and Table 5 |
| MCTF | Full; success-only ranking; without Pilot; without history and reevaluation | Same allocation | p. 8–9, 5.6 and Table 6 |

The ranking ablation changes quality ranking to success-only; it does not mean
removing the behavioral archive. Competitive variants face the same four rule
opponents and seven main baseline methods as full QDCoevolve, with matched
scenes and balanced roles. Do not form an ablation-only opponent pool
(p. 8, 5.6; p. 13, B.3).

## Additional behavioral evaluation

Appendix E specifies an MCTF behavioral cohort: eight selected policies, each
playing 20 blue-side games against four rule opponents on five matched scenes.
All methods use identical initial states, role, horizon, and evaluator. The
six coordinates on fixed `[0, 1]` scales are attack commitment, formation spread,
coordinated attack, defensive anchoring, role specialization, and anchor-role
rotation. The last is normalized entropy of the identity of the rearmost active
agent, not a temporal switching rate. No method-specific rescaling, grid
coverage, or dimensionality reduction is part of this analysis
(p. 16–17, E and E.1). This describes an analysis protocol, not supplied data.

## Unspecified details and implementation defaults

The paper does **not** specify concrete random seeds, the number of independent
search seeds, the full pursuit physics configuration, full MARL network/optimizer/
reward/action settings, MCTF MARL training steps, all repair limits, every
fallback descriptor pair, the minimum-span constant, or package versions beyond
the two upstream revisions above. The corresponding executable configs must
state these values as implementation defaults or expose them to the caller.

The source workspace also contains experimental versions with 100-step
cooperative tasks, task-specific observation dimensions, 40+60 or 20+30 search
allocations, OSS generators, and 300-scene testing. Those settings are not the
paper protocol recorded here. They must not silently replace the paper's uniform
300-step/61-feature cooperative interface, 30+70 allocation, Qwen generator, or
200-scene final evaluation. No claim of reproduced numerical outcomes follows
from assembling code or passing smoke checks.
