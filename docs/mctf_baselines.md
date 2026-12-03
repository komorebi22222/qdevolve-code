# MCTF native OpenEvolve and ShinkaEvolve

`experiments/mctf/native_baselines` adapts the paper's two upstream search
implementations to the same MCTF evaluator, initial policy, four official
opponents, and canonical blue/red interface used by the other methods. It does
not implement another evolutionary search algorithm and does not contain
AlphaEvolve, archived results, checkpoints, videos, or model weights.

## Install the native search dependencies

After installing the project's MCTF dependencies, use an interpreter with Python
3.10 or newer and install the exact upstream revisions:

```bash
python -m pip install -r experiments/mctf/native_baselines/requirements-native.txt
```

The dependency file pins OpenEvolve to
`411fb59c886c18704caaffb611e17cf9e7d824d2` and ShinkaEvolve to
`9912af12d423504b8d580f4179fd15f5f88b8c50`, matching Appendix B.1. These are
external package dependencies; upstream repositories, examples, and `.git`
directories are not copied into the code release. Search verifies the installed
commit using pip's direct-URL metadata or an existing editable Git checkout.
Source provenance is recorded in [`mctf_baseline_sources.json`](mctf_baseline_sources.json).

Shinka requires a separate local SentenceTransformer export of
`sentence-transformers/all-MiniLM-L6-v2`. Set `QDEVOLVE_EMBEDDING_PATH` to that
directory or pass `--embedding-path`. The release contains no embedding weights.
The adapter fingerprints the model files at preparation, uses CPU embeddings,
and pools all code chunks rather than truncating a program to its first chunk.

The native search process and the MCTF worker may use different interpreters.
Use `--domain-python /path/to/mctf/python` or `QDEVOLVE_MCTF_PYTHON` for the
worker. The default is the current interpreter. Worker `PYTHONPATH` is resolved
from the checked-out MCTF domain and its existing `pyquaticus` directory.
There is no dependency on the source workspace's Conda paths or snapshots.

## Inspect and prepare

From the project root:

```bash
cd experiments/mctf
python -m native_baselines config

python -m native_baselines prepare \
  --algorithm openevolve \
  --api-base http://127.0.0.1:8000/v1 \
  --model-name qwen3.6-27b \
  --output /path/to/new-runs/mctf/openevolve/seed42

python -m native_baselines prepare \
  --algorithm shinkaevolve \
  --api-base http://127.0.0.1:8000/v1 \
  --model-name qwen3.6-27b \
  --embedding-path /path/to/models/all-MiniLM-L6-v2 \
  --output /path/to/new-runs/mctf/shinkaevolve/seed42
```

`config` is read-only: it checks the declared protocol and installed dependency
metadata without constructing runners, querying the LLM, loading embeddings, or
simulating games. `prepare` writes a new manifest, marked initial policy, task
prompt, and source fingerprints. It does not request a generated program or run
any games. It refuses to overwrite a nonempty output directory.

Paper defaults are 100 proposal slots, Qwen3.6-27B with thinking enabled,
temperature 0.7, top-p 0.95, and a 16,000-token generation limit. The served model
alias can be set independently with `--model-name`. If the endpoint needs an API
key, supply `QDEVOLVE_API_KEY` or `OPENAI_API_KEY` in the environment; credentials
are not written into manifests or source files.

The following unspecified details are explicit **implementation defaults**:

- Evolution seed: 42, configurable using `--seed`.
- Training panel: environment seed 42, four official opponents, blue side,
  fixed starts, giving four games per candidate.
- Validation panel: seeds 2000, 2001, and 2002, four official opponents, both
  roles, randomized starts, giving 24 games. Override all three seeds together
  using `--validation-seeds`; training and validation may not overlap.
- Five training finalists selected by the upstream scalar training fitness.
- Validation chooses by capture-margin points, mean capture margin, mean
  original combined score, then a stable source-hash tie break. This does not
  use the held-out test panel.
- OpenEvolve database defaults: population 40, archive 100, three islands, top
  references 3, diverse references 2, and one evaluation worker.
- Shinka defaults: three islands, archive 100, and one proposal/evaluation/
  database worker. Native parent selection, novelty filtering, patch proposals,
  meta recommendations, and failure handling remain upstream. The generator
  pool has the paper's single common model.

Both adapters use the original mean `combined_score` as scalar training
fitness. This is distinct from QDCoevolve's lexicographic quality vector. The
shared simulator still records capture margins; capture-margin wins and draws
are used for validation selection and the independent final panel.

## Execute, resume, and select

Use `run` instead of `prepare` to prepare and execute in one command, or resume
an already prepared run:

```bash
python -m native_baselines resume /path/to/new-runs/mctf/openevolve/seed42
python -m native_baselines resume /path/to/new-runs/mctf/shinkaevolve/seed42
```

`run` accepts the same arguments as `prepare`. Initial evaluation is separate
from the 100 proposal slots. OpenEvolve retains its native checkpoints. Shinka
uses 101 native generations including the initial program, leaving 100 search
proposal slots. Native repair, novelty, and meta calls are separately recorded;
equal proposal counts do not imply equal token or simulator costs.

By default, completed search runs validation selection. `--skip-final` defers
this selection. To select later:

```bash
python -m native_baselines finalize /path/to/new-runs/mctf/openevolve/seed42
```

Finalization requires a completed search and writes `best_program.py` and
`selected.json`. The selection record includes:

```text
program, sha256, canonical_blue_frame=true,
method=OpenEvolve|ShinkaEvolve, training_seed,
validation_games=24, selection_uses_test=false
```

The root MCTF panel can consume these frozen programs alongside the other six
methods. The native adapter exposes only training and validation evaluation;
there is no `--split test` option. It does not run the 40-game Official panel or
42-game Cross-play panel, and cannot silently select against test opponents.
Use the shared `suite.panel` entry point for final evaluation after all compared
policies are frozen. New run outputs should be kept outside the release folder.

## Validation performed for the code release

Python syntax, scene-count and train/validation separation checks, dependency
metadata, upstream imports, shared evaluator/initial-policy/four-opponent imports,
and both adapters' preparation/configuration paths were checked. Verification
used temporary output directories. A synthetic regression also checked deferred
CLI finalization's status update and handoff to the shared panel. No LLM request, evolutionary search,
simulator game, or final test was started; therefore these checks are not a claim
of reproduced paper outcomes.
