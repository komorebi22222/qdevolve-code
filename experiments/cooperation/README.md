# Cooperative VMAS experiments

This domain implements the custom ten-task suite described in the linked
paper, Section5.2 and Appendices A–C. It uses the original300-step environment,
ten robots,61 features per robot and continuous two-dimensional force commands.
It does not substitute the later100-step Fresh task collection.

All four methods use Qwen3.6-27B, thinking enabled, temperature0.7, top-p0.95,
a16000-token generation limit and100 outer proposal slots. QDEvolve uses
30 Pilot and70 Refine slots; each ablation without Pilot uses100 Refine slots.
Each candidate uses eight training scenes. The five unique training finalists
are compared on32 validation scenes, then one selected policy is tested on200
scenes. The task panels are disjoint and stored in `coopbench/spec.py`.
The paper does not specify the numeric scene IDs or require three evolution
seeds; the retained source panels and defaultseed42 are explicit implementation
choices. Pass `--seed` to start an independent run.

```bash
python paper.py check
python paper.py check --search
python paper.py run --method QDEvolve --task crossing --output /tmp/qd_crossing --dry-run
python paper.py run --method QDEvolve --task crossing --output outputs/qd_crossing
python paper.py run --method AdaEvolve --task exploration --output outputs/ada_exploration
python paper.py run --method QDEvolve --variant no_mpe --task coverage --output outputs/no_mpe_coverage
python paper.py run --method QDEvolve --variant no_pilot --task coverage --output outputs/no_pilot_coverage
python paper.py run --method QDEvolve --variant no_both --task coverage --output outputs/no_both_coverage
```

`check` makes no model requests and leaves no persistent experiment artifacts.
`check --search` additionally exercises QDEvolve, AdaEvolve and the three
ablations with mocked LLM answers, shortened episodes and temporary outputs.
Actual runs create new outputs only when explicitly invoked.

## Upstream baselines

The baseline search implementations are external pinned dependencies:

```bash
python -m pip install 'openevolve @ git+https://github.com/codelion/openevolve.git@411fb59c886c18704caaffb611e17cf9e7d824d2'
python -m pip install 'shinka-evolve @ git+https://github.com/SakanaAI/ShinkaEvolve.git@9912af12d423504b8d580f4179fd15f5f88b8c50'
python -m pip install sentence-transformers
python paper.py run --method OpenEvolve --task aggregation --output outputs/open_aggregation
python paper.py run --method ShinkaEvolve --task aggregation --embedding-path /path/to/all-MiniLM-L6-v2 --output outputs/shinka_aggregation
```

Install these in a dedicated compatible environment if their dependencies
conflict with a simulator environment. `QDEVOLVE_COOP_PYTHON` can name the
simulator interpreter for isolated baseline evaluations. Alternatively point
`QDEVOLVE_OPENEVOLVE_SOURCE` and `QDEVOLVE_SHINKA_SOURCE` to clean Git checkouts
at the exact revisions above. The adapters reject unverified upstream versions.
No external Git checkout, embedding model or generated program is shipped.
Original upstream licenses are retained in `licenses/`.

## Interpretation and scope

The optimized QDEvolve source retains its task-specific controller guidance,
including Crossing's public geometry schedule and AST checks; this is disclosed
by the paper and has not been silently removed. The component variants retain
the behavioral archive. `no_mpe` uses success count only for ranking, gates and
final selection; diagnostics stay visible. `no_pilot` starts directly with the
fixed dispersion/alignment3×3 grid on public unit ranges.

The paper's cooperative main table contains four program-evolution methods.
It specifies MARL baselines for competitive experiments; this domain does not
invent a cooperative MARL protocol. No paper performance values, historical
results, learned policies, weights, videos or checkpoints are included.
