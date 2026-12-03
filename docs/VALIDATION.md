# Validation scope

The source organization was checked on2026-12-03 using the existing compatible
VMAS and MCTF Python environments. Every generated artifact was placed in a
temporary directory outside this source folder and removed after checking.
No production LLM requests,100-slot searches or MARL training were started.

Checks completed:

- Root launcher: six contracts for domain-isolated imports, supported methods,
  ablation mapping, dry-run behavior and exclusion of results/weights/symlinks.
- Cooperation: all ten task interfaces and8/32/200 disjoint panels;41 existing
  environment/optimization/ablation regressions. QDEvolve,three ablations and Ada
  completed temporary mock search/validation/testing. OpenEvolve and ShinkaEvolve
  each completed a two-slot native mock pipeline at the paper's pinned revision.
- Pursuit: six contracts for unified physics,100/30budgets,component switches,
  model/token settings,validation interpretation and the complete488-game schedule;
  all four learning algorithms and both upstream runners import successfully.
- MCTF: paper configurations and a headless initial-policy game. Full QDCoevolve,
  no-Pilot and no-history completed temporary mock search and24-game smoke
  validation. The main-panel schedule has320Official and168Cross-play physical
  games; synthetic wins/draws verify complementary scoring. An incomplete training
  directory and stale selection provenance are rejected.
- MCTF native baselines: pinned imports,real prepare/verify and validation-only
  finalization contracts. A temporary synthetic cache exercises the actual CLI
  finalize→selected-record→panel verification path; it is a software check,not an
  experimental policy evaluation.
- PyQuaticus: a wheel built from a temporary copy without.git metadata. Runtime
  subpackages,including dynamics and environments,are included. The build does
  not mutate source version files or leave build metadata here.
- Static release audit: Python syntax,JSON parsing,source hashes,resource
  allowlist,personal machine paths,obvious embedded secrets,learned-weight
  payloads,generated directories and symbolic links.

These checks demonstrate runnable interfaces and bookkeeping. They do not
establish that new runs reproduce the paper's numerical findings. A clean-host
Conda installation with all packages freshly downloaded was not performed.
External LLM/embedding weights and GPU inference services remain user-provided.

Recheck the source delivery with:

```bash
python3 scripts/verify_package.py
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests -v
```

The default verifier requires a source-only delivery. For a working copy that has
subsequently generated `outputs/`,use `--allow-generated` to audit its source
inventory;the archiver always excludes generated directories.
